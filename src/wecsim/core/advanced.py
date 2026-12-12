"""Advanced WEC-Sim body features as solver plugins.

Every class here is a :class:`~wecsim.core.solver.ForcePlugin`; :func:`auto_plugins` instantiates
the plugins that the body/simulation settings ask for (it is called by ``core.plugins``).

Implemented (spec section / WEC-Sim source mirrored):

* :class:`MorisonPlugin`         -- Morison elements option 1/2 (``regWaveMorison.m``,
  ``irregWaveMorison.m``, ``noWaveMorison.m``; spec 2.7), current profiles, zero-order hold at
  ``simu.morisonDt`` for the wave variants.
* :class:`NonlinearHydroPlugin`  -- nonlinear buoyancy + Froude-Krylov on STL panels
  (``nonLinearBuoyancy.m``, ``nonFKForce.m``, ``waveElevation.m``; spec 2.3.7 / 2.4), held at
  ``simu.nonlinearDt``; cell pressures when ``simu.pressure == 1``.
* :class:`YawExcitationPlugin`   -- passive-yaw excitation with the threshold/Memory logic of
  ``regnLYaw.m`` / ``irregnLYaw.m`` (spec 2.3.3); kinematic/force yaw transforms live in the solver.
* :class:`FullDirExcitationPlugin` -- full directional spectra (``irregExcFullDirF.m``; 2.3.4).
* :class:`QTFPlugin`             -- second-order excitation (``secondOrderExt.m``; spec 2.3.8),
  pre-processing in :mod:`wecsim.core.qtf`.
* :class:`GBMPlugin`             -- generalized body modes / flexible bodies (spec 2.10).
* variable hydro (spec 2.10) is handled in the solver (``BodyModel.select``/``ConvolutionSurface``),
  with the index from ``body.variableHydro['hydroForceIndexFunction'](t, disp, vel, prevIndex)``.
* cables (spec 5.3) are built by the solver (``WecSimModel(..., cables=[cableClass])``: two drag
  bodies + prismatic joint with the ``calcCableTens.m`` actuation), see :mod:`wecsim.objects.cable`.
* passive-yaw kinematic/force transforms (spec 2.9), ``largeXYDisplacement`` (``Excitation``),
  nonlinear-hydro restoring replacement and the CIC ``simu.cicExtrapolation`` option live in
  ``core.solver``/``core.hydro``.
"""
from __future__ import annotations

import warnings

import numpy as np

from .hydro import ramp
from .solver import ForcePlugin, _eul_xyz_rotmat


# ------------------------------------------------------------------------------------------
# helpers
# ------------------------------------------------------------------------------------------
def _hit(t, t0, dt_s, dt):
    """True if ``t`` is a sample hit of a discrete block with period ``dt_s`` (offset ``t0``)."""
    if dt_s is None or dt_s <= dt * (1 + 1e-9):
        return True
    n = np.round((t - t0) / dt_s)
    return abs(t - t0 - n * dt_s) <= 1e-6 * dt


def _rows(a, ncol=3):
    a = np.asarray(a, float)
    if a.ndim == 1:
        a = a.reshape(1, -1) if a.size == ncol or ncol is None else a.reshape(-1, ncol)
    return a


def _rotmax(disp):
    """``RotMax`` of the Morison functions: (Rx(phi) Ry(theta) Rz(psi))^T written out explicitly."""
    return _eul_xyz_rotmat(disp[3], disp[4], disp[5]).T


def _rot_fixed_xyz(phi, theta, psi):
    """rotateXYZ about fixed x, then y, then z: Rz(psi) Ry(theta) Rx(phi)."""
    ca, sa, cb, sb, cc, sc = np.cos(phi), np.sin(phi), np.cos(theta), np.sin(theta), np.cos(psi), np.sin(psi)
    Rx = np.array([[1, 0, 0], [0, ca, -sa], [0, sa, ca]])
    Ry = np.array([[cb, 0, sb], [0, 1, 0], [-sb, 0, cb]])
    Rz = np.array([[cc, -sc, 0], [sc, cc, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def _wrap180(a):
    a = np.asarray(a, float)
    w = np.mod(a + 180.0, 360.0) - 180.0
    return np.where((w == -180.0) & (a > 0), 180.0, w)


def _wave_kind(wv):
    tn = int(getattr(wv, "typeNum", 0))
    if tn < 10:
        return "noWave"
    if tn < 20:
        return "regular"
    if tn < 30:
        return "irregular"
    if tn < 40:
        return "fullDir"
    return "elevationImport"


# ==========================================================================================
# Morison elements
# ==========================================================================================
def morison_force(option, kind, t, disp, vel, acc, me, wave, current, rho, g, rampTime):
    """Total Morison wrench (6,) on the body, about the CG, World axes.

    Vectorised transcription of ``regWaveMorison.m`` / ``irregWaveMorison.m`` /
    ``noWaveMorison.m``. ``me`` holds (n_el, 3) arrays ``rgME``, ``z``, ``cd``, ``ca``, ``area``
    and (n_el,) ``VME``. ``wave`` is a dict of wave constants; ``current`` = (speed, direction,
    depth, option). ``acc`` is the (transport-delayed) body acceleration.
    """
    r, zax = me["rgME"], me["z"]
    Cd, Ca, Area, Vol = me["cd"], me["ca"], me["area"], me["VME"]
    ne = r.shape[0]
    RotMax = _rotmax(disp)
    rRot = r @ RotMax.T                       # RotMax * r_i
    pos = disp[:3][None, :] + rRot            # ShiftCg
    zRot = zax @ RotMax.T
    om = vel[3:6]
    wxr = np.cross(om[None, :], r)            # NOTE: unrotated r (as in WEC-Sim)
    V_b = vel[None, :3] + wxr
    A_b = acc[None, :3] + np.cross(acc[3:6][None, :], r) + np.cross(om[None, :], wxr)
    # ---- current
    cs, cdir, cdep, copt = current
    pz = pos[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        rel = 1 + pz / cdep if cdep else np.full(ne, np.inf)
        if copt == 0:
            usp = np.full(ne, float(cs))
        elif copt == 1:
            usp = np.where(pz > -cdep, cs * np.abs(rel) ** (1 / 7), 0.0)
        elif copt == 2:
            usp = np.where(pz > -cdep, cs * rel, 0.0)
        else:
            usp = np.zeros(ne)
    rr = ramp(t, rampTime)
    curr = (usp * rr)[:, None] * np.array([np.cos(np.deg2rad(cdir)), np.sin(np.deg2rad(cdir)), 0.0])[None, :]

    # ---- fluid kinematics: list over directions of (fluidV, fluidA) each (ne,3)
    fl = []
    if kind == "regular":
        A, w, k, h, beta = wave["A"], wave["w"], wave["k"], wave["h"], np.deg2rad(wave["dir"][0])
        ph = w * t - k * (pos[:, 0] * np.cos(beta) + pos[:, 1] * np.sin(beta))
        kh, kz = k * h, k * pz
        if kh > np.pi:
            ch = cv = np.exp(kz)
        else:
            ch = np.cosh(kz + kh) / np.cosh(kh)
            cv = np.sinh(kz + kh) / np.cosh(kh)
        ra = A * rr
        uh = ra * ch * np.cos(ph) * g * k / w
        fV = np.stack([uh * np.cos(beta), uh * np.sin(beta), -ra * cv * np.sin(ph) * g * k / w], 1)
        ah = -ra * ch * np.sin(ph) * g * k
        fA = np.stack([ah * np.cos(beta), ah * np.sin(beta), -ra * cv * np.cos(ph) * g * k], 1)
        fl.append((fV + curr, fA))
    elif kind == "irregular":
        A, w, k, h, dw = wave["A"], wave["w"], wave["k"], wave["h"], wave["dw"]
        ph0 = wave["phase"][:, 0]                 # only the first direction's phase column (quirk)
        kh = k * h
        kz = k[None, :] * pz[:, None]             # (ne, nw)
        deep = (kh > np.pi)[None, :]
        with np.errstate(over="ignore", invalid="ignore"):
            ch = np.where(deep, np.exp(kz), np.cosh(kz + kh[None, :]) / np.cosh(kh)[None, :])
            cv = np.where(deep, np.exp(kz), np.sinh(kz + kh[None, :]) / np.cosh(kh)[None, :])
        for a, d in enumerate(wave["dir"]):
            beta = np.deg2rad(d)
            amp = np.sqrt(wave["spread"][a] * A * dw) * rr                    # (nw,)
            ph = w[None, :] * t - k[None, :] * (pos[:, 0:1] * np.cos(beta) + pos[:, 1:2] * np.sin(beta)) + ph0[None, :]
            uh = (amp * g * k / w)[None, :] * ch * np.cos(ph)
            fV = np.stack([uh.sum(1) * np.cos(beta), uh.sum(1) * np.sin(beta),
                           (-(amp * g * k / w)[None, :] * cv * np.sin(ph)).sum(1)], 1)
            ah = (-(amp * g * k)[None, :] * ch * np.sin(ph)).sum(1)
            fA = np.stack([ah * np.cos(beta), ah * np.sin(beta), (-(amp * g * k)[None, :] * cv * np.cos(ph)).sum(1)], 1)
            fl.append((fV + curr, fA))
    else:  # no wave
        fl.append((curr, np.zeros((ne, 3))))

    F = np.zeros((ne, 3))
    for fV, fA in fl:
        if option == 2:
            nz2 = np.sum(zRot * zRot, 1)[:, None]
            proj = lambda v: (np.sum(zRot * v, 1)[:, None] / nz2) * zRot  # noqa: E731
            VbT = proj(V_b); VbN = V_b - VbT
            AbT = proj(A_b); AbN = A_b - AbT
            if kind == "noWave":
                # noWaveMorison option 2 ignores the current
                FdN = 0.5 * rho * (Cd[:, 0] * Area[:, 0])[:, None] * np.linalg.norm(VbN, axis=1)[:, None] * -VbN
                FdT = 0.5 * rho * (Cd[:, 1] * Area[:, 1])[:, None] * np.linalg.norm(VbT, axis=1)[:, None] * -VbT
                Fi = rho * (Vol * Ca[:, 0])[:, None] * -AbN + rho * (Vol * Ca[:, 1])[:, None] * -AbT
                F += FdN + FdT + Fi
            else:
                vT = proj(fV); vN = fV - vT
                aT = proj(fA); aN = fA - aT
                dN, dT = vN - VbN, vT - VbT
                FdN = 0.5 * rho * (Cd[:, 0] * Area[:, 0])[:, None] * dN * np.linalg.norm(dN, axis=1)[:, None]
                FdT = 0.5 * rho * (Cd[:, 1] * Area[:, 1])[:, None] * dT * np.linalg.norm(dT, axis=1)[:, None]
                Fi = rho * (Vol * Ca[:, 0])[:, None] * (aN - AbN) + rho * (Vol * Ca[:, 1])[:, None] * (aT - AbT)
                F += FdN + FdT + Fi + rho * Vol[:, None] * fA
        else:
            areaRot = np.abs(Area @ RotMax)
            CdRot = np.abs(Cd) @ RotMax
            CaRot = np.abs(Ca @ RotMax)
            dv = fV - V_b
            da = fA - A_b
            Fe = 0.5 * np.abs(dv) * dv * rho * CdRot * areaRot + da * rho * Vol[:, None] * CaRot
            if kind != "noWave":
                Fe = Fe + fA * Vol[:, None] * rho
            F += Fe
    wet = pz <= 0
    F = F * wet[:, None]
    M = np.cross(rRot, F)
    return np.concatenate([F.sum(0), M.sum(0)])


class MorisonPlugin(ForcePlugin):
    """Morison elements (``body.morisonElement.option`` 1 or 2) on body ``bi`` (0-based).

    Contributes ``-F_morison`` to ``forceMorisonAndViscous``. The regular/irregular variants are
    discrete blocks at ``simu.morisonDt`` (zero-order hold between hits); the no-wave variant is
    continuous. The body acceleration input is the 1e-7 s transport-delayed acceleration.
    """

    def __init__(self, bi):
        self.bi = bi

    def setup(self, model):
        b = model.bodies[self.bi]
        me = b.morisonElement
        self.option = int(me["option"])
        r = _rows(me["rgME"])
        ne = r.shape[0]
        z = _rows(me.get("z", np.tile([0.0, 0.0, 1.0], (ne, 1))))
        if z.shape[0] != ne:
            z = np.tile(z[0], (ne, 1))
        vme = np.asarray(me["VME"], float).ravel()
        self.me = dict(rgME=r, z=z, cd=_rows(me["cd"]), ca=_rows(me["ca"]), area=_rows(me["area"]),
                       VME=np.broadcast_to(vme, (ne,)).astype(float) if vme.size in (1, ne) else vme[:ne])
        if self.option == 2:
            for key in ("cd", "ca", "area"):
                if self.me[key].shape[1] == 2:
                    self.me[key] = np.c_[self.me[key], np.zeros(ne)]
        simu = model.simu
        wv = model.waves_list[0]
        self.kind = _wave_kind(wv)
        if self.kind not in ("noWave", "regular", "irregular"):
            raise NotImplementedError(f"Morison elements are not available for wave type {wv.type!r} "
                                      "(WEC-Sim has no Morison variant for it)")
        if b.yaw["option"] == 1 and self.kind != "noWave":
            warnings.warn("WEC-Sim's Morison variants are disabled when passive yaw is on "
                          "(sv_regular/irregularWaves_b<i> require yaw==0); pywecsim still applies them.")
        cur = wv.current
        self.current = (float(cur["speed"]), float(cur["direction"]), float(cur["depth"]), int(cur["option"]))
        wdepth = wv.waterDepth
        h = float(wdepth) if wdepth is not None and not isinstance(wdepth, str) else np.inf
        self.wave = dict(dir=np.atleast_1d(np.asarray(wv.direction, float)).ravel(), h=h)
        if self.kind == "regular":
            self.wave.update(A=float(np.atleast_1d(wv.amplitude)[0]), w=float(np.atleast_1d(wv.omega)[0]),
                             k=float(np.atleast_1d(wv.wavenumber)[0]))
        elif self.kind == "irregular":
            ph = np.asarray(wv.phase, float)
            ph = ph[:, None] if ph.ndim == 1 else ph
            w = np.asarray(wv.omega, float).ravel()
            dw = np.asarray(wv.dOmega, float).ravel()
            self.wave.update(A=np.asarray(wv.amplitude, float).ravel(), w=w,
                             dw=dw if dw.size == w.size else np.full_like(w, dw[0]),
                             k=np.asarray(wv.wavenumber, float).ravel(), phase=ph,
                             spread=np.atleast_1d(np.asarray(wv.spread, float)).ravel())
        self.rho, self.g, self.rampTime = simu.rho, simu.gravity, simu.rampTime
        self.dt_s, self.t0, self.dt = simu.morisonDt, simu.startTime, simu.dt
        self.held = np.zeros(6)

    def _compute(self, model, ctx):
        acc = model.delayed_acc(ctx.t)[self.bi]
        return morison_force(self.option, self.kind, ctx.t, ctx.disp[self.bi], ctx.vel[self.bi], acc,
                             self.me, self.wave, self.current, self.rho, self.g, self.rampTime)

    def major_update(self, model, ctx):
        if self.kind != "noWave" and _hit(ctx.t, self.t0, self.dt_s, self.dt):
            self.held = self._compute(model, ctx)

    def forces(self, model, ctx):
        F = self._compute(model, ctx) if self.kind == "noWave" else self.held
        return [(self.bi, "mv", -F)]

    def outputs(self, model, ctx):
        F = self._compute(model, ctx) if self.kind == "noWave" else self.held
        return {f"body{self.bi + 1}_forceMorison": F.copy()}


# ==========================================================================================
# Nonlinear hydrostatics / Froude-Krylov
# ==========================================================================================
def panel_pose(center, norm, x, cg):
    """Rotate STL centres/normals about fixed x, y, z by x[3:6] and offset by x[:3] + cg."""
    R = _rot_fixed_xyz(x[3], x[4], x[5])
    return center @ R.T + (np.asarray(x[:3]) + cg)[None, :], norm @ R.T


def nonlinear_buoyancy(x, elv, center, norm, area, rho, g, cg, mass):
    """``nonLinearBuoyancy.m``: returns (F_Restoring (6,), panel pressure p)."""
    c, n = panel_pose(center, norm, x, cg)
    av = n * area[:, None]
    z = c[:, 2].copy()
    z[(z - elv) > 0] = 0.0
    pv = rho * g * (-z)[:, None] * -av
    p = rho * g * -z
    f = np.zeros(6)
    f[:3] = pv.sum(0)
    f[3:] = np.cross(c - (np.asarray(x[:3]) + cg)[None, :], pv).sum(0)
    return -f + np.array([0, 0, g * mass, 0, 0, 0]), p


def _pdis(center, elv, elvCorr, wave, t, rho, g):
    """``pDis`` sub-function of nonFKForce.m (quirks preserved)."""
    npnl = center.shape[0]
    f = np.zeros(npnl)
    z = np.zeros(npnl)
    tn, h, deep = wave["typeNum"], wave["h"], wave["deep"]
    elv = np.broadcast_to(np.asarray(elv, float), (npnl,)) if np.ndim(elv) else float(elv)
    if tn < 10:
        pass
    elif tn < 20:
        k = wave["k"][0]
        f = rho * g * elv * np.ones(npnl)
        if not deep:
            z = (center[:, 2] - elv * elvCorr) * h / (h + elv * elvCorr)
            f = f * (np.cosh(k * (z + h)) / np.cosh(k * h))
        else:
            z = center[:, 2] - elv * elvCorr
            f = f * np.exp(k * z)
    elif tn < 30:
        A, w, dw, k, ph = wave["A"], wave["w"], wave["dw"], wave["k"], wave["phase"]
        cx, cy = center[:, 0], center[:, 1]
        fk = np.zeros(npnl)
        shallow = (not deep) & (h <= 0.5 * np.pi / k)          # per frequency
        for kk, d in enumerate(wave["dir"]):
            X = cx * np.cos(np.deg2rad(d)) + cy * np.sin(np.deg2rad(d))
            amp = rho * g * np.sqrt(wave["spread"][kk] * A * dw)           # (nw,)
            # shallow branch uses phaseRand(i,kk), deep branch phaseRand(i) (= column 1)
            phs = np.where(shallow, ph[:, kk], ph[:, 0])
            zs = (center[:, 2] - elv * elvCorr) * h / (h + elv * elvCorr) if np.isfinite(h) else center[:, 2] - elv * elvCorr
            zd = center[:, 2] - elv * elvCorr
            arg = k[None, :] * X[:, None] - w[None, :] * t - phs[None, :]
            ftmp = amp[None, :] * np.cos(arg)
            with np.errstate(over="ignore", invalid="ignore"):
                fac = np.where(shallow[None, :],
                               np.cosh(k[None, :] * (np.asarray(zs)[:, None] + h)) / np.cosh(k * h)[None, :]
                               if np.isfinite(h) else 0.0,
                               np.exp(k[None, :] * np.asarray(zd)[:, None]))
            fk = fk + (ftmp * fac).sum(1)
            f = fk + f                                    # accumulates fk across directions (quirk)
            z = np.asarray(zs if shallow[-1] else zd) * np.ones(npnl)  # z of the last (kk, i) iteration
    f = np.where(z > 0, 0.0, f)
    return f


def _fk(center, instcg, av, wp):
    pv = wp[:, None] * -av
    f = np.zeros(6)
    f[:3] = pv.sum(0)
    f[3:] = np.cross(center - instcg[None, :], pv).sum(0)
    return f


def nonlinear_fk(x, elv, center, norm, area, rho, g, cg, wave, t):
    """``nonFKForce.m``: returns (F_nlFK correction (6,), wp, wpMeanFS)."""
    cMean = center + cg[None, :]
    avMean = norm * area[:, None]
    c, n = panel_pose(center, norm, x, cg)
    av = n * area[:, None]
    wpMean = _pdis(cMean, elv, 0, wave, t, rho, g)
    wp = _pdis(c, elv, 1, wave, t, rho, g)
    f = _fk(c, np.asarray(x[:3]) + cg, av, wp) - _fk(cMean, cg, avMean, wpMean)
    return f, wp, wpMean


def wave_elevation_panels(x, center, cg, wave, t, rampTime):
    """``waveElevation.m``: instantaneous elevation at the (moved) panel centres."""
    R = _rot_fixed_xyz(x[3], x[4], x[5])
    c = center @ R.T + (np.asarray(x[:3]) + cg)[None, :]
    f = np.zeros(c.shape[0])
    tn = wave["typeNum"]
    for kk, d in enumerate(wave["dir"]):
        X = c[:, 0] * np.cos(np.deg2rad(d)) + c[:, 1] * np.sin(np.deg2rad(d))
        if tn < 10:
            fk = np.zeros_like(X)
        elif tn < 20:
            fk = wave["A"][0] * np.cos(wave["k"][0] * X - wave["w"][0] * t)
        elif tn < 30:
            amp = np.sqrt(wave["spread"][kk] * wave["A"] * wave["dw"])
            fk = np.cos(wave["k"][None, :] * X[:, None] - (wave["w"] * t + wave["phase"][:, kk])[None, :]) @ amp
        else:
            fk = np.zeros_like(X)
        f = f + fk
    if t <= rampTime:
        f = f * (1 + np.cos(np.pi + np.pi * t / rampTime)) / 2 if rampTime > 0 else f
    return f


class NonlinearHydroPlugin(ForcePlugin):
    """``body.nonlinearHydro`` 1 (mean free surface) or 2 (instantaneous free surface)."""

    def __init__(self, bi):
        self.bi = bi

    def setup(self, model):
        b = model.bodies[self.bi]
        self.mode = int(b.nonlinearHydro)
        geo = b.geometry
        if geo.center is None:
            raise ValueError(f"body {b.name}: nonlinearHydro needs body.geometryFile (STL)")
        self.center = np.asarray(geo.center, float)
        self.norm = np.asarray(geo.norm, float)
        self.area = np.asarray(geo.area, float).ravel()
        self.cg_body = np.asarray(b.centerGravity, float).ravel()
        hd = b.hydroData[0]
        self.cg_hd = np.asarray(hd.properties.centerGravity, float).ravel()
        bm = model.bm[self.bi]
        self.cg_hf = bm.cg_bem
        hf = bm.hf
        self.mass = float(getattr(hf, "mass", b.mass))
        simu = model.simu
        wv = model.waves_list[0]
        self.rho, self.g, self.rampTime = simu.rho, simu.gravity, simu.rampTime
        wd = wv.waterDepth
        h = float(wd) if wd is not None and not isinstance(wd, str) else np.inf
        ph = np.asarray(wv.phase, float) if np.ndim(wv.phase) else np.zeros((np.size(wv.omega), 1))
        ph = ph[:, None] if ph.ndim == 1 else ph
        w = np.atleast_1d(np.asarray(wv.omega, float)).ravel()
        dw = np.atleast_1d(np.asarray(wv.dOmega, float)).ravel()
        self.wave = dict(typeNum=int(wv.typeNum), h=h, deep=bool(int(wv.deepWater or 0)),
                         A=np.atleast_1d(np.asarray(wv.amplitude, float)).ravel() if wv.amplitude is not None else np.zeros(1),
                         w=w, dw=dw if dw.size == w.size else np.full_like(w, dw[0]),
                         k=np.atleast_1d(np.asarray(wv.wavenumber, float)).ravel() if wv.wavenumber is not None else np.zeros_like(w),
                         phase=ph, dir=_wrap_dir(wv.direction),
                         spread=np.atleast_1d(np.asarray(wv.spread, float)).ravel())
        if self.wave["typeNum"] >= 30:
            raise NotImplementedError("nonlinear hydro is only defined for noWave/regular/irregular waves")
        self.pressure = int(getattr(simu, "pressure", 0)) == 1
        self.dt_s, self.t0, self.dt = simu.nonlinearDt, simu.startTime, simu.dt
        npnl = self.center.shape[0]
        self.F_rest = np.zeros(6)
        self.F_fk = np.zeros(6)
        self.p_hs = np.zeros(npnl); self.wp = np.zeros(npnl); self.wpMean = np.zeros(npnl)
        self._init = False

    def _update(self, model, ctx):
        i = self.bi
        disp = ctx.disp[i]
        t = ctx.t
        # Nonlinear Wave Elevation block: x = disp - [body.cg 0 0 0], cg = body.cg
        if self.mode == 2:
            x_e = disp.copy(); x_e[:3] -= self.cg_body
            elv = wave_elevation_panels(x_e, self.center, self.cg_body, self.wave, t, self.rampTime)
        else:
            elv = 0.0
        # restoring: x = dispLoc - [hf.cg 0 0 0], cg = body.cg, mass = hf.mass
        dloc = model.yaw_disp_local(i, ctx.disp)
        x_r = dloc.copy(); x_r[:3] -= self.cg_hf
        Fr, p = nonlinear_buoyancy(x_r, elv, self.center, self.norm, self.area, self.rho, self.g,
                                   self.cg_body, self.mass)
        # FK: x = disp - [hydroData.cg 0 0 0], cg = hydroData.cg
        x_f = disp.copy(); x_f[:3] -= self.cg_hd
        Ff, wp, wpm = nonlinear_fk(x_f, elv, self.center, self.norm, self.area, self.rho, self.g,
                                   self.cg_hd, self.wave, t)
        self.F_rest, self.F_fk = Fr, Ff
        self.p_hs, self.wp, self.wpMean = p, wp, wpm
        self._init = True

    def major_update(self, model, ctx):
        if not self._init or _hit(ctx.t, self.t0, self.dt_s, self.dt):
            self._update(model, ctx)

    def forces(self, model, ctx):
        i = self.bi
        r = ramp(ctx.t, self.rampTime)
        return [(i, "rest", model.yaw_global(i, ctx.disp, self.F_rest)),
                (i, "exc", r * model.yaw_global(i, ctx.disp, self.F_fk))]

    def outputs(self, model, ctx):
        if not self.pressure:
            return {}
        p = f"body{self.bi + 1}_"
        return {p + "cellPressures_hydrostatic": self.p_hs.copy(),
                p + "cellPressures_waveLinear": self.wpMean.copy(),
                p + "cellPressures_waveNonLinear": self.wp.copy()}


def _wrap_dir(d):
    return np.atleast_1d(np.asarray(d, float)).ravel()


# ==========================================================================================
# Passive yaw excitation
# ==========================================================================================
class YawExcitationPlugin(ForcePlugin):
    """Linear excitation with passive yaw (``regnLYaw.m`` / ``irregnLYaw.m``).

    The Memory blocks (previous yaw and coefficients) hold the values of the previous *major*
    step; RK stages see the memory of the last major output. The force is computed in the
    yaw-local frame and rotated to World (``fYawTransforms``)."""

    def __init__(self, bi):
        self.bi = bi

    def setup(self, model):
        b = model.bodies[self.bi]
        bm = model.bm[self.bi]
        hf = bm.hf
        self.thr = float(b.yaw.get("threshold", 1.0))
        self.dirGRD = np.asarray(hf.wrappedDirection, float).ravel()
        fe = hf.fExt
        self.RE, self.IM, self.MD = (np.asarray(a, float)[:6] for a in (fe.fEHRE, fe.fEHIM, fe.fEHMD))  # (dof, ndir, nw)
        simu = model.simu
        self.rampTime = simu.rampTime
        self.cg = np.asarray(b.centerGravity, float).ravel()
        self.largeXY = int(b.largeXYDisplacement.get("option", 0)) == 1
        self.waves = []
        for wv in model.waves_list:
            kind = _wave_kind(wv)
            if kind not in ("regular", "irregular"):
                if kind == "noWave":
                    continue
                raise NotImplementedError(f"passive yaw is not available for wave type {wv.type!r}")
            w = np.atleast_1d(np.asarray(wv.omega, float)).ravel()
            d = dict(kind=kind, A=np.atleast_1d(np.asarray(wv.amplitude, float)).ravel(), w=w,
                     k=np.atleast_1d(np.asarray(wv.wavenumber, float)).ravel(),
                     dir=_wrap180(np.atleast_1d(np.asarray(wv.direction, float)).ravel()),
                     dir_raw=np.atleast_1d(np.asarray(wv.direction, float)).ravel(),
                     spread=np.atleast_1d(np.asarray(wv.spread, float)).ravel())
            if kind == "irregular":
                ph = np.asarray(wv.phase, float)
                d["phase"] = ph[:, None] if ph.ndim == 1 else ph
                dw = np.atleast_1d(np.asarray(wv.dOmega, float)).ravel()
                d["dw"] = dw if dw.size == w.size else np.full_like(w, dw[0])
            # Memory blocks (initial condition 0)
            d["mem"] = (0.0, 0.0, 0.0, 0.0)
            self.waves.append(d)
        self._major_t = None
        if len(self.waves) > 1:
            warnings.warn("passive yaw with several wave objects: each wave instance keeps its own memory")

    def _coeffs(self, relYaw, prevYaw, prevMD, prevRE, prevIM):
        """Threshold logic shared by regnLYaw/irregnLYaw. Returns (MD, RE, IM, relYawLast);
        coefficient arrays are (nw, dof)."""
        dirGRD = self.dirGRD.copy()
        I = np.arange(dirGRD.size)
        if relYaw > dirGRD.max():
            idx = int(np.argmin(dirGRD)); dirGRD[idx] += 360.0
            I = np.argsort(dirGRD, kind="stable"); dirGRD = dirGRD[I]
        elif relYaw < dirGRD.min():
            idx = int(np.argmax(dirGRD)); dirGRD[idx] -= 360.0
            I = np.argsort(dirGRD, kind="stable"); dirGRD = dirGRD[I]
        dmin = np.min(np.abs(relYaw - dirGRD))
        if abs(relYaw - prevYaw) > self.thr and dmin > self.thr:
            # interpn linear in direction (exact on the dof and frequency grids)
            j = np.searchsorted(dirGRD, relYaw) - 1
            j = int(np.clip(j, 0, dirGRD.size - 2))
            d0, d1 = dirGRD[j], dirGRD[j + 1]
            a = (relYaw - d0) / (d1 - d0) if d1 != d0 else 0.0
            if relYaw < dirGRD[0] or relYaw > dirGRD[-1]:
                nan = np.full((self.RE.shape[2], self.RE.shape[0]), np.nan)
                return nan, nan, nan, relYaw
            c = lambda T: ((1 - a) * T[:, I[j], :] + a * T[:, I[j + 1], :]).T  # noqa: E731
            return c(self.MD), c(self.RE), c(self.IM), relYaw
        if dmin > self.thr:
            return prevMD, prevRE, prevIM, prevYaw
        idx = int(np.argmin(np.abs(relYaw - dirGRD)))
        c = lambda T: T[:, I[idx], :].T  # noqa: E731
        return c(self.MD), c(self.RE), c(self.IM), dirGRD[idx]

    def forces(self, model, ctx):
        i = self.bi
        disp = ctx.disp[i]
        t = ctx.t
        F = np.zeros(6)
        xcg = disp[:2] - self.cg[:2]
        # Simulink Memory semantics (verified against IrrYaw_org.mat to machine precision): the
        # major output at t_n sees the value latched at t_{n-1}, and so do all RK stages of the
        # step t_n -> t_{n+1}; the value computed at t_n only becomes visible at t_{n+1}.
        for wd in self.waves:
            prevYaw, pMD, pRE, pIM = wd["mem"] if ctx.major else wd.get("mem_old", wd["mem"])
            new_mem = wd["mem"]
            if wd["kind"] == "regular":
                relYaw = wd["dir"][0] - disp[5] * 180 / np.pi
                MD, RE, IM, last = self._coeffs(relYaw, prevYaw, pMD, pRE, pIM)
                MD, RE, IM = (np.asarray(c, float).reshape(-1, 6)[0] if np.ndim(c) else np.full(6, c) for c in (MD, RE, IM))
                phase = 0.0
                if self.largeXY:
                    b = np.deg2rad(wd["dir_raw"][0])
                    phase = -wd["k"][0] * (xcg[0] * np.cos(b) + xcg[1] * np.sin(b))
                A, w = wd["A"][0], wd["w"][0]
                F += MD * A ** 2 + A * RE * np.cos(w * t + phase) - A * IM * np.sin(w * t + phase)
                new_mem = (last, MD, RE, IM)
            else:
                Fw = np.zeros(6)
                last, MDl, REl, IMl = 0.0, 0.0, 0.0, 0.0
                for ii, dd in enumerate(wd["dir"]):
                    relYaw = dd - disp[5] * 180 / np.pi
                    MD, RE, IM, last = self._coeffs(relYaw, prevYaw, pMD, pRE, pIM)
                    nw = wd["w"].size
                    MD, RE, IM = (np.broadcast_to(np.asarray(c, float), (nw, 6)) for c in (MD, RE, IM))
                    ph = wd["phase"][:, ii].copy()
                    if self.largeXY:
                        b = np.deg2rad(wd["dir_raw"][ii])
                        ph = ph - wd["k"] * (xcg[0] * np.cos(b) + xcg[1] * np.sin(b))
                    C0 = wd["A"] * wd["spread"][ii] * wd["dw"]
                    C1 = np.sqrt(C0)
                    arg = wd["w"] * t + ph
                    E = MD * C0[:, None] + np.cos(arg)[:, None] * RE * C1[:, None] \
                        - np.sin(arg)[:, None] * IM * C1[:, None]
                    Fw += E.sum(0)
                    MDl, REl, IMl = MD, RE, IM
                F += Fw
                new_mem = (last, MDl, REl, IMl)
            if ctx.major:
                wd["mem_next"] = new_mem
        if ctx.major:
            self._major_t = t
            for wd in self.waves:
                wd["mem_old"] = wd["mem"]
                wd["mem"] = wd.pop("mem_next", wd["mem"])
        return [(i, "exc", ramp(t, self.rampTime) * model.yaw_global(i, ctx.disp, F))]


# ==========================================================================================
# Second-order (QTF) excitation
# ==========================================================================================
class QTFPlugin(ForcePlugin):
    """``secondOrderExt.m``: nearest-sample lookup on the 0.1 s QTF time base, rotated by
    eulXYZ2RotMat(phi, theta, psi), ramped and added to the excitation."""

    def __init__(self, bi):
        self.bi = bi

    def setup(self, model):
        b = model.bodies[self.bi]
        q = model.bm[self.bi].hf.QTF
        self.time = np.asarray(q.time, float).ravel()
        self.fast = np.asarray(q.fFastVaryingForces, float)
        self.slow = np.asarray(q.fSlowVaryingForces, float)
        self.rampTime = model.simu.rampTime
        self.dof = b.dof

    def force_at(self, t, disp):
        idx = int(np.argmin(np.abs(self.time - t)))
        f = self.fast[idx] + self.slow[idx]
        R = _eul_xyz_rotmat(disp[3], disp[4], disp[5])
        out = np.zeros(6)
        out[:3] = R @ f[:3]
        out[3:6] = R @ f[3:6]
        return out

    def forces(self, model, ctx):
        i = self.bi
        F = self.force_at(ctx.t, ctx.disp[i])
        return [(i, "exc", ramp(ctx.t, self.rampTime) * model.yaw_global(i, ctx.disp, F))]



# ==========================================================================================
# Generalized body modes (flexible bodies)
# ==========================================================================================
class GBMPlugin(ForcePlugin):
    """Generalized body modes of a hydro body with ``dof > 6`` ("Flex Body", spec 2.10).

    States ``[q; qdot]`` (n = dof-6 modes). Structural equation (``hf.gbm.state_space``)::

        M_ff qddot = F_gbm - K q - C qdot,     M_ff = A_gbm,gbm + gbm.mass

    with ``F_gbm`` the GBM rows of ``F_exc - F_rad - F_am - F_rest - F_mv - F_ld`` evaluated with
    the full dof-vectors ``[rigid; q]`` (the GBM-GBM added-mass block was moved into ``M_ff`` by
    ``hydroForcePre``). The rigid rows receive the GBM-column couplings (radiation, added mass with
    the delayed modal acceleration, restoring, drag); the solver keeps the rigid 6x6 blocks.
    """

    def __init__(self, bi):
        self.bi = bi
        self.n_states = 0
        #: optional user force on the modes that, as in a modified Flex Body block (e.g.
        #: OWC/OrificeModel), enters only the *signal* modal acceleration (``Response_Flex.acc``,
        #: fed back through the added-mass transport delay and logged) but not the GBM state
        #: equation. Set by another plugin at every evaluation before this plugin's ``forces``.
        self.extra_acc_force = None

    @staticmethod
    def n_modes(body):
        return int(body.dof) - 6

    def setup(self, model):
        b = model.bodies[self.bi]
        bm = model.bm[self.bi]
        hf = bm.hf
        self.n = self.n_modes(b)
        self.dof = int(b.dof)
        self.A = np.asarray(hf.fAddedMass, float)[:self.dof, :self.dof]
        self.Khs = np.asarray(hf.linearHydroRestCoef, float)[:self.dof, :self.dof]
        self.QD = np.asarray(hf.quadDrag, float)[:self.dof, :self.dof]
        self.LD = np.asarray(hf.linearDamping, float)[:self.dof, :self.dof]
        g = hf.gbm
        self.Minv = np.asarray(g.mass_ff_inv, float)
        self.Ks = np.asarray(g.stiffness, float)
        self.Cs = np.asarray(g.damping, float)
        self.rad_mode = model.rad_mode
        if model.b2b:
            raise NotImplementedError("generalized body modes with simu.b2b are not supported")
        if self.rad_mode == "constant":
            self.B = np.asarray(hf.fDamping, float)[:self.dof, :self.dof]
        elif self.rad_mode == "convolution":
            from .hydro import ConvolutionRadiation
            K = np.asarray(hf.irkb, float).copy()
            K[:, :6, :6] = 0.0                       # rigid-rigid block handled by the solver
            self.cic = ConvolutionRadiation(K, model.simu.cicTime, self.dof,
                                            getattr(model.simu, "cicExtrapolation", "pchip"))
        else:
            raise NotImplementedError(f"generalized body modes with radiation mode {self.rad_mode!r}")
        self._acc_buf = []
        self.tdelay = model.tdelay

    def initial_states(self, model):
        return np.zeros(2 * self.n)

    def _qdd_delayed(self, t):
        buf = self._acc_buf
        td = t - self.tdelay
        if not buf or td < buf[0][0]:
            return np.zeros(self.n)
        if len(buf) == 1:
            return buf[0][1]
        (t1, a1), (t2, a2) = buf[-2], buf[-1]
        return a1 + (a2 - a1) * (td - t1) / (t2 - t1)

    def _full(self, model, ctx):
        i = self.bi
        xs = ctx.plugin_states(self)
        q, qd = xs[:self.n], xs[self.n:]
        v = np.concatenate([ctx.vel[i], qd])
        xr = ctx.disp[i].copy()
        xr[:3] -= model.bm[i].cg_bem
        xr = np.concatenate([xr, q])
        a = np.concatenate([model.delayed_acc(ctx.t)[i] if model.am_mode == "wecsim" else np.zeros(6),
                            self._qdd_delayed(ctx.t)])
        return q, qd, v, xr, a

    def _gbm_forces(self, model, ctx):
        i = self.bi
        q, qd, v, xr, a = self._full(model, ctx)
        exc = model.bm[i].exc(ctx.t, ctx.disp[i])[:self.dof]
        if self.rad_mode == "constant":
            rad = self.B @ v
            rad_rigid = self.B[:6, 6:] @ qd
        else:
            Fc = self.cic.force(ctx.t)
            rad, rad_rigid = Fc, Fc[:6]
        am = self.A @ a
        rest = self.Khs @ xr
        mv = self.QD @ (v * np.abs(v))
        ld = self.LD @ v
        Fg = (exc - rad - am - rest - mv - ld)[6:]
        cpl = dict(rad=rad_rigid, am=self.A[:6, 6:] @ a[6:], rest=self.Khs[:6, 6:] @ xr[6:],
                   mv=(self.QD @ (v * np.abs(v)))[:6] - self.QD[:6, :6] @ (v[:6] * np.abs(v[:6])),
                   ld=self.LD[:6, 6:] @ qd)
        qdd = self.Minv @ (Fg - self.Ks @ q - self.Cs @ qd)
        return qdd, cpl, dict(exc=exc[6:], rad=rad[6:], am=am[6:], rest=rest[6:], mv=mv[6:], ld=ld[6:])

    def major_update(self, model, ctx):
        if self.rad_mode == "convolution":
            xs = ctx.plugin_states(self)
            self.cic.major_update(ctx.t, np.concatenate([ctx.vel[self.bi], xs[self.n:]]))

    def _signal_acc(self, qdd):
        if self.extra_acc_force is None:
            return qdd
        return qdd + self.Minv @ np.atleast_1d(np.asarray(self.extra_acc_force, float))

    def forces(self, model, ctx):
        qdd, cpl, _ = self._gbm_forces(model, ctx)
        self._qdd = qdd
        if ctx.major:
            self._acc_buf.append((ctx.t, self._signal_acc(qdd).copy()))
            if len(self._acc_buf) > 3:
                self._acc_buf.pop(0)
        return [(self.bi, k, f) for k, f in cpl.items()]

    def state_derivative(self, model, ctx, xs):
        return np.concatenate([xs[self.n:], self._qdd])

    def outputs(self, model, ctx):
        xs = ctx.plugin_states(self)
        qdd, _, comp = self._gbm_forces(model, ctx)
        p = f"body{self.bi + 1}_"
        out = {p + "positionGBM": xs[:self.n].copy(), p + "velocityGBM": xs[self.n:].copy(),
               p + "accelerationGBM": self._signal_acc(qdd)}
        for k, f in comp.items():
            out[p + "forceGBM_" + k] = f
        return out


# ==========================================================================================
# Full directional spectrum excitation
# ==========================================================================================
class FullDirExcitationPlugin(ForcePlugin):
    """``spectrumImportFullDir`` excitation (``irregExcFullDirF.m``, spec 2.3.4).

    Coefficients are linearly interpolated (``interpn``) in direction from the ``fEH*`` tables at
    the relative bin directions ``directions - psi``: once at the first call without passive yaw,
    or whenever ``max|relYaw - prevYaw| > yaw.threshold`` with passive yaw (Memory semantics as
    in :class:`YawExcitationPlugin`). Force (quirk: no ``dTheta``)::

        F_k = sum_{w,b} MD A dw + sqrt(A dw) (RE cos(w t + phi) - IM sin(w t + phi))
    """

    def __init__(self, bi):
        self.bi = bi

    def setup(self, model):
        b = model.bodies[self.bi]
        hf = model.bm[self.bi].hf
        wv = model.waves_list[0]
        self.passiveYaw = int(b.yaw.get("option", 0)) == 1
        self.thr = float(b.yaw.get("threshold", 1.0))
        self.dirGRD = np.asarray(hf.wrappedDirection, float).ravel()
        fe = hf.fExt
        self.RE, self.IM, self.MD = (np.asarray(a, float)[:6] for a in (fe.fEHRE, fe.fEHIM, fe.fEHMD))
        self.dirs = np.asarray(wv.fullDirectionalSpectrum.directions, float).ravel()
        self.A = np.asarray(wv.amplitude, float)                      # (nw, nbins)
        self.w = np.asarray(wv.omega, float).ravel()
        dw = np.asarray(wv.dOmega, float).ravel()
        self.dw = dw if dw.size == self.w.size else np.full_like(self.w, dw[0])
        self.k = np.asarray(wv.wavenumber, float).ravel()
        ph = np.asarray(wv.phase, float)
        self.phase = ph if ph.ndim == 2 else ph[:, None]
        self.C0 = self.A * self.dw[:, None]
        self.C1 = np.sqrt(self.C0)
        self.largeXY = int(b.largeXYDisplacement.get("option", 0)) == 1
        self.cg = np.asarray(b.centerGravity, float).ravel()
        self.rampTime = model.simu.rampTime
        nb, nw = self.dirs.size, self.w.size
        z = np.zeros((nb, nw, 6))
        self.mem = (np.zeros(nb), z, z, z)
        self.mem_old = self.mem

    def interp(self, relYaw):
        """interpn(dof, dir, w) at (all dof, relYaw per bin, all w) -> (nbins, nw, dof) x3."""
        g = self.dirGRD
        if relYaw.max() > g.max() or relYaw.min() < g.min():
            relYaw = np.sort(_wrap180(relYaw))          # (WEC-Sim sorts and loses the bin order)
        j = np.clip(np.searchsorted(g, relYaw) - 1, 0, g.size - 2)
        a = (relYaw - g[j]) / (g[j + 1] - g[j])
        out = []
        for T in (self.MD, self.RE, self.IM):
            c = (1 - a)[None, :, None] * T[:, j, :] + a[None, :, None] * T[:, j + 1, :]   # (dof, nb, nw)
            out.append(np.moveaxis(c, 0, -1))
        return out, relYaw

    def forces(self, model, ctx):
        i = self.bi
        disp = ctx.disp[i]
        t = ctx.t
        prevYaw, pMD, pRE, pIM = self.mem if ctx.major else self.mem_old
        relYaw = self.dirs - disp[5] * 180 / np.pi
        if self.passiveYaw:
            if np.max(np.abs(relYaw - prevYaw)) > self.thr:
                (MD, RE, IM), last = self.interp(relYaw)
            else:
                MD, RE, IM, last = pMD, pRE, pIM, prevYaw
        else:
            if np.sum(prevYaw) == 0:
                (MD, RE, IM), _ = self.interp(relYaw)
            else:
                MD, RE, IM = pMD, pRE, pIM
            last = relYaw
        ph = self.phase
        if self.largeXY:
            x = disp[:2] - self.cg[:2]
            b = np.deg2rad(self.dirs)
            ph = ph - self.k[:, None] * (x[0] * np.cos(b) + x[1] * np.sin(b))[None, :]
        arg = self.w[:, None] * t + ph                                   # (nw, nb)
        cs, sn = np.cos(arg).T, np.sin(arg).T                            # (nb, nw)
        C0, C1 = self.C0.T, self.C1.T
        F = np.einsum("bwk,bw->k", MD, C0) + np.einsum("bwk,bw->k", RE, C1 * cs) \
            - np.einsum("bwk,bw->k", IM, C1 * sn)
        if ctx.major:
            self.mem_old = self.mem
            self.mem = (last, MD, RE, IM)
        return [(i, "exc", ramp(t, self.rampTime) * model.yaw_global(i, ctx.disp, F))]


# ==========================================================================================
# registry
# ==========================================================================================
def auto_plugins(simu, waves_list, bodies):
    """Instantiate the plugins required by the body settings (called by core.plugins)."""
    out = []
    for i, b in enumerate(bodies):
        if int(b.morisonElement["option"]) in (1, 2):
            out.append(MorisonPlugin(i))
        if b.nonHydro == 0:
            if int(b.nonlinearHydro or 0) > 0:
                out.append(NonlinearHydroPlugin(i))
            if _wave_kind(waves_list[0]) == "fullDir":
                out.append(FullDirExcitationPlugin(i))
            elif int(b.yaw.get("option", 0)) == 1:
                out.append(YawExcitationPlugin(i))
            if int(b.QTFs or 0) > 0:
                out.append(QTFPlugin(i))
        if b.nonHydro == 0 and int(b.dof) > 6:
            p = GBMPlugin(i)
            p.n_states = 2 * GBMPlugin.n_modes(b)
            out.append(p)
    return out
