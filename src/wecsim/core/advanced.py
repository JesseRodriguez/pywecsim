"""Advanced WEC-Sim body features as solver plugins.

Every class here is a :class:`~wecsim.core.solver.ForcePlugin`; :func:`auto_plugins` instantiates
the plugins that the body/simulation settings ask for (it is called by ``core.plugins``).

Implemented (spec section / WEC-Sim source mirrored):

* :class:`MorisonPlugin`         -- Morison elements option 1/2 (``regWaveMorison.m``,
  ``irregWaveMorison.m``, ``noWaveMorison.m``; spec 2.7), current profiles, zero-order hold at
  ``simu.morisonDt`` for the wave variants.
* :class:`PanelDragPlugin`       -- panel-wise Morison drag on the STL mesh with relative fluid
  velocity (``body.panelDrag``; ProteusDS / Zou et al. 2024 Eq. 12). Not a WEC-Sim feature.
* :class:`PanelInertiaPlugin`    -- panel-wise Froude-Krylov + added-mass inertia for bodies
  without BEM data (``body.panelInertia``; ProteusDS manual 6.3.3/6.3.5). Not a WEC-Sim feature.
  Morison elements and panel drag accept Re/KC/seabed-gap coefficient laws
  (:mod:`wecsim.core.coefficients`).
* :class:`~wecsim.core.seabed.SeabedContactPlugin` -- rigid-body seabed contact (penalty normal
  pressure + regularised Coulomb friction, flat/plane/grid bathymetry; ``body.seabedContact``;
  ProteusDS manual 3.6). Not a WEC-Sim feature; lives in :mod:`wecsim.core.seabed`.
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
from types import SimpleNamespace

import numpy as np

from .hydro import ramp
from .solver import ForcePlugin, _eul_xyz_rotmat
from ..currents import CurrentProfile, active_current, current_velocity  # noqa: F401  (re-export)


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
# Fluid kinematics (shared by Morison elements and panel drag)
# ==========================================================================================
def wave_kinematics(kind, t, pos, wave, g, rampTime, per_dir_phase=False, with_eta=False):
    """Linear (Airy) incident-wave kinematics at points ``pos`` (N,3), World axes.

    Returns a list over wave directions of ``(fluidV, fluidA)`` (each (N,3); ``fluidA`` is the
    local acceleration du/dt at a fixed point). ``kind`` is ``'regular'`` or ``'irregular'``,
    ``wave`` the constants dict built by :func:`morison_wave_constants`. Deep-water formulas are
    used when ``k h > pi`` (as ``regWaveMorison.m``/``irregWaveMorison.m``).

    If ``wave['nl']`` holds a nonlinear regular wave (``waves.stokes``, :mod:`wecsim.stokes`) its
    series kinematics (including the wave-induced Eulerian mean flow) replace the Airy formulas.

    ``per_dir_phase=False`` reproduces WEC-Sim's Morison quirk of using only the first phase
    column for every direction; ``True`` uses ``phase[:, a]`` for direction ``a`` (consistent with
    ``waveElevation.m``). With ``with_eta=True`` returns ``(list, eta)`` where ``eta`` (N,) is the
    total ramped free-surface elevation at the points' (x, y).
    """
    pz = pos[:, 2]
    rr = ramp(t, rampTime)
    fl = []
    eta = np.zeros(pos.shape[0]) if with_eta else None
    if kind == "regular" and wave.get("nl") is not None:
        # nonlinear regular wave (Stokes / stream function, wecsim.stokes): exact series kinematics
        fV, fA, eta_nl = wave["nl"].kinematics(pos, t, ramp=rr)
        fl.append((fV, fA))
        if with_eta:
            eta = eta + eta_nl
    elif kind == "regular":
        A, w, k, h, beta = wave["A"], wave["w"], wave["k"], wave["h"], np.deg2rad(wave["dir"][0])
        ph = w * t - k * (pos[:, 0] * np.cos(beta) + pos[:, 1] * np.sin(beta))
        kh, kz = k * h, k * pz
        if kh > np.pi:
            ch = cv = np.exp(kz)
        else:
            ch = np.cosh(kz + kh) / np.cosh(kh)
            cv = np.sinh(kz + kh) / np.cosh(kh)
        ra = A * rr
        sg = wave.get("sigma", w)       # intrinsic frequency (wave-current interaction), else w
        uh = ra * ch * np.cos(ph) * g * k / sg
        fV = np.stack([uh * np.cos(beta), uh * np.sin(beta), -ra * cv * np.sin(ph) * g * k / sg], 1)
        ah = -ra * ch * np.sin(ph) * g * k
        fA = np.stack([ah * np.cos(beta), ah * np.sin(beta), -ra * cv * np.cos(ph) * g * k], 1)
        fl.append((fV, fA))
        if with_eta:
            eta = eta + ra * np.cos(ph)
    elif kind == "irregular":
        A, w, k, h, dw = wave["A"], wave["w"], wave["k"], wave["h"], wave["dw"]
        phase = wave["phase"]
        ph0 = phase[:, 0]                         # only the first direction's phase column (quirk)
        kh = k * h
        kz = k[None, :] * pz[:, None]             # (ne, nw)
        deep = (kh > np.pi)[None, :]
        with np.errstate(over="ignore", invalid="ignore"):
            ch = np.where(deep, np.exp(kz), np.cosh(kz + kh[None, :]) / np.cosh(kh)[None, :])
            cv = np.where(deep, np.exp(kz), np.sinh(kz + kh[None, :]) / np.cosh(kh)[None, :])
        for a, d in enumerate(wave["dir"]):
            beta = np.deg2rad(d)
            if per_dir_phase:
                ph0 = phase[:, min(a, phase.shape[1] - 1)]
            amp = np.sqrt(wave["spread"][a] * A * dw) * rr                    # (nw,)
            ph = w[None, :] * t - k[None, :] * (pos[:, 0:1] * np.cos(beta) + pos[:, 1:2] * np.sin(beta)) + ph0[None, :]
            sg = wave.get("sigma", w)
            uh = (amp * g * k / sg)[None, :] * ch * np.cos(ph)
            fV = np.stack([uh.sum(1) * np.cos(beta), uh.sum(1) * np.sin(beta),
                           (-(amp * g * k / sg)[None, :] * cv * np.sin(ph)).sum(1)], 1)
            ah = (-(amp * g * k)[None, :] * ch * np.sin(ph)).sum(1)
            fA = np.stack([ah * np.cos(beta), ah * np.sin(beta), (-(amp * g * k)[None, :] * cv * np.cos(ph)).sum(1)], 1)
            fl.append((fV, fA))
            if with_eta:
                eta = eta + np.cos(ph) @ amp
    else:
        raise ValueError(f"wave_kinematics: unsupported wave kind {kind!r}")
    return (fl, eta) if with_eta else fl


def _irregular_kinematics_fast(t, pos, wave, g, rampTime, ref=None):
    """Irregular-wave velocity, local acceleration and elevation summed over directions.

    Same physics as :func:`wave_kinematics` (``per_dir_phase=True``) but vectorised for many
    points x many frequencies: the phase is split as (w t + phi - k ref.e) - k (x - ref).e with the
    first (per-frequency) part in double precision and the small per-point remainder evaluated in
    single precision (angle-sum identity), and the frequency sums are mat-mat products. Relative
    error vs. the double-precision sum ~1e-6. ``ref`` (3,) defaults to the mean of the points.
    """
    A, w, k, h, dw = wave.get("A"), wave["w"], wave["k"], wave["h"], wave["dw"]
    phase = wave["phase"]
    n = pos.shape[0]
    ref = pos.mean(0) if ref is None else np.asarray(ref, float)
    rel = (pos - ref[None, :]).astype(np.float32)
    rr = ramp(t, rampTime)
    k32 = k.astype(np.float32)
    kh = k * h
    deep = kh > np.pi
    kz = k32[None, :] * pos[:, 2].astype(np.float32)[:, None]
    if deep.all():
        ch = np.exp(kz)
        cv = None
    else:
        ch = np.empty_like(kz)
        cv = np.empty_like(kz)
        ch[:, deep] = np.exp(kz[:, deep])
        cv[:, deep] = ch[:, deep]
        sh = ~deep
        with np.errstate(over="ignore", invalid="ignore"):
            arg = kz[:, sh] + kh[None, sh].astype(np.float32)
            den = np.cosh(kh[sh]).astype(np.float32)[None, :]
            ch[:, sh] = np.cosh(arg) / den
            cv[:, sh] = np.sinh(arg) / den
    u = np.zeros((n, 3)); a = np.zeros((n, 3)); eta = np.zeros(n)
    for d_i, d in enumerate(wave["dir"]):
        beta = np.deg2rad(d)
        cb, sb = np.cos(beta), np.sin(beta)
        ph0 = phase[:, min(d_i, phase.shape[1] - 1)]
        if "A2d" in wave:
            amp = np.sqrt(wave["A2d"][:, d_i] * dw * wave["dTheta"][d_i]) * rr
        else:
            amp = np.sqrt(wave["spread"][d_i] * A * dw) * rr
        ap = w * t + ph0 - k * (ref[0] * cb + ref[1] * sb)                  # (nw,) float64
        ca, sa = np.cos(ap), np.sin(ap)
        # e^{i(ap - k s)} = (ca + i sa)(C - i S)
        ks = k32[None, :] * (rel[:, 0] * np.float32(cb) + rel[:, 1] * np.float32(sb))[:, None]
        C, S = np.cos(ks), np.sin(ks)
        c1, c2 = amp * g * k / wave.get("sigma", w), amp * g * k
        # columns: weights giving Re/Im of sum c e^{i ph}:  Re = X@[c ca] + Y@[c sa], Im = X@[c sa] - Y@[c ca]
        W = np.stack([c1 * ca, c1 * sa, c2 * ca, c2 * sa, amp * ca, amp * sa], 1).astype(np.float32)
        E = (C @ W[:, 4:]).astype(float); F = (S @ W[:, 4:]).astype(float)
        eta += E[:, 0] + F[:, 1]
        X = (ch * C) @ W[:, :4]
        Y = (ch * S) @ W[:, :4]
        reP = X[:, 0] + Y[:, 1]; reQ_im = X[:, 3] - Y[:, 2]          # Re sum c1.., Im sum c2..
        if cv is None:
            imP = X[:, 1] - Y[:, 0]; reQ = X[:, 2] + Y[:, 3]
        else:
            Xv = (cv * C) @ W[:, :4]
            Yv = (cv * S) @ W[:, :4]
            imP = Xv[:, 1] - Yv[:, 0]; reQ = Xv[:, 2] + Yv[:, 3]
        u[:, 0] += reP * cb; u[:, 1] += reP * sb; u[:, 2] -= imP
        a[:, 0] -= reQ_im * cb; a[:, 1] -= reQ_im * sb; a[:, 2] -= reQ
    return u, a, eta


def fluid_kinematics(points, t, kind, wave, current, g, rampTime, ref=None):
    """Total undisturbed fluid velocity, local acceleration and free-surface elevation at ``points``.

    ``points`` (N,3) World coordinates. Returns ``(u, dudt, eta)`` with ``u``/``dudt`` (N,3) summed
    over all wave directions (each direction with its own phase column) plus the current, and
    ``eta`` (N,) the ramped incident-wave elevation at the points' horizontal positions. ``kind``
    is ``'noWave'``, ``'regular'`` or ``'irregular'``; for irregular waves the per-point phase is
    evaluated in single precision relative to ``ref`` (default: centroid of the points), relative
    error ~1e-6 (see :func:`_irregular_kinematics_fast`). Points above z = 0 are evaluated as given
    (linear-theory extrapolation); callers wanting constant extrapolation should clip z first.
    """
    pos = np.asarray(points, float).reshape(-1, 3)
    n = pos.shape[0]
    u = current_velocity(pos[:, 2], t, current, rampTime)
    a = np.zeros((n, 3))
    eta = np.zeros(n)
    if kind == "regular":
        fl, eta = wave_kinematics(kind, t, pos, wave, g, rampTime, per_dir_phase=True, with_eta=True)
        for fV, fA in fl:
            u = u + fV
            a = a + fA
    elif kind in ("irregular", "fullDir"):
        du, da, eta = _irregular_kinematics_fast(t, pos, wave, g, rampTime, ref)
        u = u + du
        a = a + da
    elif kind != "noWave":
        raise NotImplementedError(f"fluid kinematics are not available for wave kind {kind!r}")
    return u, a, eta


def morison_wave_constants(wv):
    """(kind, wave constants dict, current tuple) of a :class:`waveClass` for the kinematics functions."""
    kind = _wave_kind(wv)
    current = active_current(wv)
    wdepth = wv.waterDepth
    h = float(wdepth) if wdepth is not None and not isinstance(wdepth, str) else np.inf
    wave = dict(dir=np.atleast_1d(np.asarray(wv.direction, float)).ravel(), h=h)
    if kind == "regular":
        wave.update(A=float(np.atleast_1d(wv.amplitude)[0]), w=float(np.atleast_1d(wv.omega)[0]),
                    k=float(np.atleast_1d(wv.wavenumber)[0]))
        if getattr(wv, "nonlinearWave", None) is not None:
            wave["nl"] = wv.nonlinearWave
    elif kind == "irregular":
        ph = np.asarray(wv.phase, float)
        ph = ph[:, None] if ph.ndim == 1 else ph
        w = np.asarray(wv.omega, float).ravel()
        dw = np.asarray(wv.dOmega, float).ravel()
        wave.update(A=np.asarray(wv.amplitude, float).ravel(), w=w,
                    dw=dw if dw.size == w.size else np.full_like(w, dw[0]),
                    k=np.asarray(wv.wavenumber, float).ravel(), phase=ph,
                    spread=np.atleast_1d(np.asarray(wv.spread, float)).ravel())
    elif kind == "fullDir":
        # spectrumImportFullDir: per-direction amplitudes A(w, theta), component amplitude
        # sqrt(A dw dTheta) as in the wave elevation (waveClass._waveElevFullDir)
        ph = np.asarray(wv.phase, float)
        ph = ph[:, None] if ph.ndim == 1 else ph
        w = np.asarray(wv.omega, float).ravel()
        dw = np.asarray(wv.dOmega, float).ravel()
        wave.update(dir=np.asarray(wv.fullDirectionalSpectrum.directions, float).ravel(),
                    A2d=np.asarray(wv.amplitude, float).reshape(w.size, -1), w=w,
                    dw=dw if dw.size == w.size else np.full_like(w, dw[0]),
                    dTheta=np.asarray(wv.dTheta, float).ravel(),
                    k=np.asarray(wv.wavenumber, float).ravel(), phase=ph)
    sigma = getattr(wv, "intrinsicOmega", None)
    if getattr(wv, "waveCurrentInteraction", False) and sigma is not None and kind in ("regular", "irregular"):
        sg = np.asarray(sigma, float).ravel()
        wave["sigma"] = float(sg[0]) if kind == "regular" else sg
    return kind, wave, current


# ==========================================================================================
# Morison elements
# ==========================================================================================
def morison_force(option, kind, t, disp, vel, acc, me, wave, current, rho, g, rampTime, coef=None):
    """Total Morison wrench (6,) on the body, about the CG, World axes.

    Vectorised transcription of ``regWaveMorison.m`` / ``irregWaveMorison.m`` /
    ``noWaveMorison.m``. ``me`` holds (n_el, 3) arrays ``rgME``, ``z``, ``cd``, ``ca``, ``area``
    and (n_el,) ``VME``. ``wave`` is a dict of wave constants; ``current`` = (speed, direction,
    depth, option). ``acc`` is the (transport-delayed) body acceleration.

    ``coef`` (optional) is a callable ``coef(t, disp, vel) -> (cd, ca)`` returning the (n_el, 3)
    coefficient arrays to use instead of ``me['cd']``/``me['ca']`` (Re/KC/seabed laws, see
    :mod:`wecsim.core.coefficients`); ``None`` keeps the constant WEC-Sim coefficients.
    """
    r, zax = me["rgME"], me["z"]
    Cd, Ca, Area, Vol = me["cd"], me["ca"], me["area"], me["VME"]
    if coef is not None:
        Cd, Ca = coef(t, disp, vel)
    ne = r.shape[0]
    RotMax = _rotmax(disp)
    rRot = r @ RotMax.T                       # RotMax * r_i
    pos = disp[:3][None, :] + rRot            # ShiftCg
    zRot = zax @ RotMax.T
    om = vel[3:6]
    wxr = np.cross(om[None, :], r)            # NOTE: unrotated r (as in WEC-Sim)
    V_b = vel[None, :3] + wxr
    A_b = acc[None, :3] + np.cross(acc[3:6][None, :], r) + np.cross(om[None, :], wxr)
    pz = pos[:, 2]
    curr = current_velocity(pz, t, current, rampTime)
    # ---- fluid kinematics: list over directions of (fluidV, fluidA) each (ne,3)
    if kind in ("regular", "irregular"):
        fl = [(fV + curr, fA) for fV, fA in wave_kinematics(kind, t, pos, wave, g, rampTime)]
    else:  # no wave
        fl = [(curr, np.zeros((ne, 3)))]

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
            # WEC-Sim: |Ca RotMax|. With coefficient laws Ca may be negative (Cm < 1, Keulegan &
            # Carpenter 1958), so the row is rotated as the diagonal of R diag(Ca) R^T instead
            CaRot = np.abs(Ca @ RotMax) if coef is None else Ca @ (RotMax * RotMax)
            dv = fV - V_b
            da = fA - A_b
            Fe = 0.5 * np.abs(dv) * dv * rho * CdRot * areaRot + da * rho * Vol[:, None] * CaRot
            if kind != "noWave" and me.get("froudeKrylov", True):
                Fe = Fe + fA * Vol[:, None] * rho
            F += Fe
    wet = pz <= 0
    F = F * wet[:, None]
    M = np.cross(rRot, F)
    return np.concatenate([F.sum(0), M.sum(0)])


def morison_relative_velocity(kind, t, disp, vel, me, wave, current, g, rampTime):
    """(pos, zRot, RotMax, u - V_b) at the Morison elements (World axes, current counted once)."""
    r = me["rgME"]
    RotMax = _rotmax(disp)
    pos = disp[:3][None, :] + r @ RotMax.T
    zRot = me["z"] @ RotMax.T
    V_b = vel[None, :3] + np.cross(vel[3:6][None, :], r)
    u = current_velocity(pos[:, 2], t, current, rampTime)
    if kind in ("regular", "irregular"):
        for fV, _ in wave_kinematics(kind, t, pos, wave, g, rampTime):
            u = u + fV
    return pos, zRot, RotMax, u - V_b


def _coef_wave_context(wv, kind):
    """(finite water depth or None, wave period or None) for the coefficient laws."""
    h = wv.waterDepth
    h = float(h) if h is not None and not isinstance(h, str) and np.isfinite(float(h)) else None
    T = None
    if kind != "noWave":
        try:
            T = float(np.atleast_1d(wv.period)[0])
        except (TypeError, ValueError, IndexError):
            T = None
        T = T if T and np.isfinite(T) and T > 0 else None
    return h, T


class MorisonCoefficients:
    """Re/KC/seabed-dependent Cd, Ca for Morison elements (``morisonElement['coefficients']``).

    Option 2: the laws act on the normal coefficients (column 0) with the relative velocity
    normal to the element axis; option 1: on the body-frame axes ``coefficients['axes']``
    (default all three, one scalar factor per element) with the relative velocity components on
    those axes. See :mod:`wecsim.core.coefficients`.
    """

    def __init__(self, cfg, option, me, kind, wave, current, g, rampTime, disp0, waterDepth, period):
        from .coefficients import CoefficientModel, sea_state_moments
        self.option = option
        self.me = me
        self.kind, self.wave, self.current, self.g, self.rampTime = kind, wave, current, g, rampTime
        ne = me["rgME"].shape[0]
        self.axes = np.ones(3) if cfg.get("axes") is None else np.asarray(cfg["axes"], float).ravel()
        if self.axes.size != 3:
            raise ValueError("morisonElement['coefficients']['axes'] must have 3 entries")

        def kc_init():
            pos, zRot, RotMax, _ = morison_relative_velocity(kind, 0.0, disp0, np.zeros(6), me, wave,
                                                             current, g, rampTime)
            return sea_state_moments(pos, self._projector(zRot, RotMax), kind, wave, current, g)

        self.model = CoefficientModel(cfg, ne, waterDepth, period, allow_ca=True, kc_init=kc_init)

    def _projector(self, zRot, RotMax):
        ne = zRot.shape[0]
        if self.option == 2:
            n = zRot / np.linalg.norm(zRot, axis=1)[:, None]
            return np.eye(3)[None, :, :] - n[:, :, None] * n[:, None, :]
        Pb = np.diag(self.axes)
        return np.broadcast_to(RotMax.T @ Pb @ RotMax, (ne, 3, 3))

    def _perp(self, dv, zRot, RotMax):
        return np.einsum("nij,nj->ni", self._projector(zRot, RotMax), dv)

    def update(self, t, disp, vel):
        if self.model.kc_est is None:
            return
        _, zRot, RotMax, dv = morison_relative_velocity(self.kind, t, disp, vel, self.me, self.wave,
                                                        self.current, self.g, self.rampTime)
        self.model.kc_est.update(t, self._perp(dv, zRot, RotMax))

    def numbers(self, t, disp, vel):
        pos, zRot, RotMax, dv = morison_relative_velocity(self.kind, t, disp, vel, self.me, self.wave,
                                                          self.current, self.g, self.rampTime)
        return self.model.numbers(self._perp(dv, zRot, RotMax), z_gap=pos[:, 2] - 0.5 * self.model.D)

    def __call__(self, t, disp, vel):
        nums = self.numbers(t, disp, vel)
        cd = np.array(self.me["cd"], float, copy=True)
        ca = np.array(self.me["ca"], float, copy=True)
        cols = [0] if self.option == 2 else [j for j in range(3) if self.axes[j] != 0]
        for j in cols:
            cd[:, j] = self.model.apply("cd", cd[:, j], nums)
            ca[:, j] = self.model.apply("ca", ca[:, j], nums)
        return cd, ca


class MorisonCoefficientGroups:
    """Several coefficient configs on disjoint subsets of the Morison elements.

    ``morisonElement['coefficients']`` may be a list of configs, each with an ``elements`` list of
    0-based element indices (default: all elements); e.g. a heave-plate KC law on the heave axis
    of one subset and a surge law on another. Elements not covered keep their constant Cd/Ca.
    """

    def __init__(self, cfgs, option, me, kind, wave, current, g, rampTime, disp0, waterDepth, period):
        ne = me["rgME"].shape[0]
        self.me = me
        self.ne = ne
        self.groups = []
        seen = np.zeros(ne, bool)
        for cfg in cfgs:
            cfg = dict(cfg)
            idx = np.asarray(cfg.pop("elements", range(ne)), int).ravel()
            if idx.size == 0 or idx.min() < 0 or idx.max() >= ne:
                raise ValueError(f"coefficients['elements'] must index the {ne} Morison elements")
            if np.any(seen[idx]):
                raise ValueError("coefficient groups must not overlap")
            seen[idx] = True
            sub = {k: (v[idx] if isinstance(v, np.ndarray) and v.ndim >= 1 and v.shape[0] == ne else v)
                   for k, v in me.items()}
            c = MorisonCoefficients(cfg, option, sub, kind, wave, current, g, rampTime, disp0, waterDepth, period)
            if c.model.active:
                self.groups.append((idx, c))
        self.model = SimpleNamespace(active=bool(self.groups))

    def update(self, t, disp, vel):
        for _, c in self.groups:
            c.update(t, disp, vel)

    def numbers(self, t, disp, vel):
        out = {}
        for idx, c in self.groups:
            for key, val in c.numbers(t, disp, vel).items():
                out.setdefault(key, np.full(self.ne, np.nan))[idx] = val
        return out

    def __call__(self, t, disp, vel):
        cd = np.array(self.me["cd"], float, copy=True)
        ca = np.array(self.me["ca"], float, copy=True)
        for idx, c in self.groups:
            cdi, cai = c(t, disp, vel)
            cd[idx], ca[idx] = cdi, cai
        return cd, ca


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
        # pywecsim extension: froudeKrylov = 0 drops the rho V du/dt term (option 1), e.g. for
        # elements that only add a Ca correction to a body whose excitation comes from the BEM
        self.me["froudeKrylov"] = bool(me.get("froudeKrylov", 1)) if hasattr(me, "get") else True
        if self.option == 2:
            for key in ("cd", "ca", "area"):
                if self.me[key].shape[1] == 2:
                    self.me[key] = np.c_[self.me[key], np.zeros(ne)]
        simu = model.simu
        wv = model.waves_list[0]
        self.kind = _wave_kind(wv)
        if self.kind not in ("noWave", "regular", "irregular", "fullDir"):
            raise NotImplementedError(f"Morison elements are not available for wave type {wv.type!r} "
                                      "(WEC-Sim has no Morison variant for it)")
        if b.yaw["option"] == 1 and self.kind != "noWave":
            warnings.warn("WEC-Sim's Morison variants are disabled when passive yaw is on "
                          "(sv_regular/irregularWaves_b<i> require yaw==0); pywecsim still applies them.")
        _, self.wave, self.current = morison_wave_constants(wv)
        self.rho, self.g, self.rampTime = simu.rho, simu.gravity, simu.rampTime
        self.dt_s, self.t0, self.dt = simu.morisonDt, simu.startTime, simu.dt
        self.held = np.zeros(6)
        self.coef = None
        ccfg = me.get("coefficients") if hasattr(me, "get") else None
        if ccfg:
            disp0 = np.zeros(6)
            disp0[:3] = np.asarray(b.centerGravity, float).ravel() + np.asarray(b.initial["displacement"], float)
            h, T = _coef_wave_context(wv, self.kind)
            if isinstance(ccfg, dict) and "elements" not in ccfg:
                self.coef = MorisonCoefficients(ccfg, self.option, self.me, self.kind, self.wave, self.current,
                                                self.g, self.rampTime, disp0, h, T)
            else:
                self.coef = MorisonCoefficientGroups([ccfg] if isinstance(ccfg, dict) else list(ccfg), self.option,
                                                     self.me, self.kind, self.wave, self.current, self.g,
                                                     self.rampTime, disp0, h, T)
            if not self.coef.model.active:
                self.coef = None

    def _compute(self, model, ctx):
        acc = model.delayed_acc(ctx.t)[self.bi]
        return morison_force(self.option, self.kind, ctx.t, ctx.disp[self.bi], ctx.vel[self.bi], acc,
                             self.me, self.wave, self.current, self.rho, self.g, self.rampTime, self.coef)

    def major_update(self, model, ctx):
        if self.coef is not None:
            self.coef.update(ctx.t, ctx.disp[self.bi], ctx.vel[self.bi])
        if self.kind != "noWave" and _hit(ctx.t, self.t0, self.dt_s, self.dt):
            self.held = self._compute(model, ctx)

    def forces(self, model, ctx):
        F = self._compute(model, ctx) if self.kind == "noWave" else self.held
        return [(self.bi, "mv", -F)]

    def outputs(self, model, ctx):
        F = self._compute(model, ctx) if self.kind == "noWave" else self.held
        out = {f"body{self.bi + 1}_forceMorison": F.copy()}
        if self.coef is not None:
            p = f"body{self.bi + 1}_"
            nums = self.coef.numbers(ctx.t, ctx.disp[self.bi], ctx.vel[self.bi])
            cd, ca = self.coef(ctx.t, ctx.disp[self.bi], ctx.vel[self.bi])
            for key, val in nums.items():
                out[p + {"re": "reynoldsMorison", "kc": "kcMorison", "seabed": "gapRatioMorison"}[key]] = val.copy()
            out[p + "cdMorison"] = cd.copy()
            out[p + "caMorison"] = ca.copy()
        return out


# ==========================================================================================
# Panel-wise Morison drag (ProteusDS / Zou et al. 2024, Eq. 12)
# ==========================================================================================
PANEL_DRAG_DEFAULTS = {"cd": None, "formulation": "relative", "mesh": None, "wetted": "instantaneous",
                       "max_panels": None, "update": "step", "side": "both", "coefficients": None}


def body_panels(b, mesh=None, what="panel model"):
    """(center, unit normal, area) of the body's panels (body frame, about the CG).

    ``mesh``: STL path; ``None`` uses ``b.geometry`` if already read, else ``b.geometryFile``.
    """
    from ..io.stl import read_stl
    if mesh is None and b.geometry.center is not None:
        return (np.asarray(b.geometry.center, float), np.asarray(b.geometry.norm, float),
                np.asarray(b.geometry.area, float).ravel())
    path = mesh if mesh is not None else b.geometryFile
    if path in (None, "", "NONE"):
        raise ValueError(f"body {b.name}: {what} needs a 'mesh' or body.geometryFile (STL)")
    V, F = read_stl(path)
    c = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    nn = np.linalg.norm(c, axis=1)
    area = 0.5 * nn
    with np.errstate(invalid="ignore", divide="ignore"):
        norm = np.where(nn[:, None] > 0, c / nn[:, None], 0.0)
    return V[F].mean(axis=1), norm, area


def merge_panels(center, norm, area, max_panels):
    """Cluster panels on a voxel grid (separately per normal octant) until <= ``max_panels`` remain.

    Returns ``(center, norm, area_proj)``: projected areas ``|n_k| A`` (N,3) are summed per cluster
    (the total projected area is preserved exactly), centroids are projected-area weighted and the
    normal is the area-weighted mean normal.
    """
    area_proj = np.abs(norm) * area[:, None]
    n = center.shape[0]
    if max_panels is None or n <= int(max_panels):
        return center, norm, area_proj
    max_panels = int(max_panels)
    wgt = area_proj.sum(1)
    lo, hi = center.min(0), center.max(0)
    ext = hi - lo
    span = np.sort(ext)[::-1]
    h = np.sqrt(max(span[0] * span[1], 1e-12) * 2.0 / max_panels)       # surface-like estimate
    octant = (norm > 0).astype(np.int64)
    for _ in range(200):
        keys = np.c_[np.floor((center - lo[None, :]) / h).astype(np.int64), octant]
        _, inv = np.unique(keys, axis=0, return_inverse=True)
        inv = inv.ravel()
        m = inv.max() + 1
        if m <= max_panels:
            break
        h *= 1.1
    W = np.bincount(inv, wgt, m)
    c = np.stack([np.bincount(inv, wgt * center[:, k], m) for k in range(3)], 1) / np.where(W > 0, W, 1)[:, None]
    A = np.stack([np.bincount(inv, area_proj[:, k], m) for k in range(3)], 1)
    nv = np.stack([np.bincount(inv, area * norm[:, k], m) for k in range(3)], 1)
    nn = np.linalg.norm(nv, axis=1)
    nv = np.where(nn[:, None] > 0, nv / np.where(nn > 0, nn, 1)[:, None], 0.0)
    return c, nv, A


def panel_drag_force(R, rc, v, w, r_body, CdA, u, wet, formulation="relative", norm=None):
    """Panel-wise quadratic drag wrench (6,) about the CG, World axes.

    ``R`` body->World rotation, ``rc`` CG position, ``v``/``w`` CG translational/angular velocity
    (World), ``r_body`` (N,3) panel centroids relative to the CG (body frame), ``CdA`` (N,3)
    ``0.5 rho Cd_k |n_k| A`` (body frame), ``u`` (N,3) fluid velocity at the panels (World),
    ``wet`` (N,) bool/float mask. If ``norm`` (N,3, body frame outward normals) is given, only
    upstream panels (moving into the fluid, n . (v_p - u) > 0) contribute. Returns
    ``(F6, F_panels_world (N,3))``.

    ``formulation='relative'``: F_i = CdA_i * dv |dv| with dv = R^T (u - v - w x r) (full panel
    velocity relative to the fluid). ``'paper'``: Zou et al. (2024) Eq. 12,
    F_i = CdA_i * [(u - v)|u - v| - (w x r)|w x r|] (body-frame components).
    """
    rw = r_body @ R.T
    wxr = np.cross(w[None, :], rw)
    if norm is not None:
        dvp = (u - v[None, :] - wxr) @ R
        wet = np.asarray(wet, bool) & (np.einsum("ij,ij->i", norm, dvp) < 0)
    if formulation == "relative":
        dv = (u - v[None, :] - wxr) @ R                  # R^T (.) row-wise -> body frame
        Fb = CdA * dv * np.sqrt(np.einsum("ij,ij->i", dv, dv))[:, None]
    elif formulation == "paper":
        dv = (u - v[None, :]) @ R
        rot = wxr @ R
        Fb = CdA * (dv * np.sqrt(np.einsum("ij,ij->i", dv, dv))[:, None]
                    - rot * np.sqrt(np.einsum("ij,ij->i", rot, rot))[:, None])
    else:
        raise ValueError(f"panelDrag formulation must be 'relative' or 'paper', got {formulation!r}")
    Fb = Fb * np.asarray(wet, float)[:, None]
    Fw = Fb @ R.T
    return np.concatenate([Fw.sum(0), np.cross(rw, Fw).sum(0)]), Fw


class PanelDragPlugin(ForcePlugin):
    """Panel-wise Morison viscous drag with relative fluid velocity (``body.panelDrag``).

    For every wetted STL panel (centroid r_i relative to the CG, area A_i, unit normal n_i, body
    frame) with projected areas A_i,k = |n_i,k| A_i and body-frame drag coefficients Cd_k::

        F_i,k = 1/2 rho Cd_k A_i,k (u - v_p)_k |u - v_p|,     v_p = v_cg + w x r_i

    (``formulation='relative'``, default) or Zou et al. (2024) Eq. 12 with separate translational
    and rotational terms (``formulation='paper'``). ``u`` is the undisturbed incident-wave plus
    current velocity at the panel centroid (linear wave theory, kinematics held constant above
    z = 0). The wrench sum_i F_i, sum_i r_i x F_i (World axes, about the CG) is applied to the body
    and logged with a minus sign in ``forceMorisonAndViscous`` (WEC-Sim convention). Extra outputs
    (``output.bodies[i].<name>``, one row per time step):

    * ``forcePanelDrag`` (nt,6): the drag wrench actually applied to the body (+ sign).
    * ``powerPanelDrag`` (nt,): F . (v_cg - u_cg) (Zou et al. Eq. 16); negative = dissipated.
    * ``powerPanelDragBody`` (nt,): F6 . vel6 (power done on the body, includes M . w).
    * ``fluidVelocityPanelDragCG`` (nt,3): u at the CG (z clipped to 0).
    * ``wettedPanelsPanelDrag`` (nt,): number of wetted panels.

    ``side='both'`` (default, Eq. 12 as published) sums every wetted panel, so for a closed body the
    projected area is counted on both the upstream and the downstream face (twice the frontal
    area); ``side='upstream'`` keeps only panels moving into the fluid (n . (v_p - u) > 0), for
    which the panel sum reproduces 1/2 rho Cd A_frontal v|v| with a classical Cd.

    ``update='step'`` (default) evaluates the wave kinematics and wetted set once per major step
    and extrapolates u linearly with the local acceleration inside the step (the body velocity is
    used continuously); ``update='continuous'`` re-evaluates everything at every force call.

    ``coefficients`` (optional dict, :mod:`wecsim.core.coefficients`) makes Cd_k a function of the
    panel Reynolds number, a running Keulegan-Carpenter estimate (per panel) and the panel gap to
    the seabed; extra outputs ``cdPanelDragMean`` (nt,3: wetted-area weighted mean Cd) and
    ``reynoldsPanelDragMean`` / ``kcPanelDragMean`` when those laws are used.
    """

    def __init__(self, bi):
        self.bi = bi

    def setup(self, model):
        b = model.bodies[self.bi]
        cfg = dict(PANEL_DRAG_DEFAULTS)
        cfg.update(b.panelDrag or {})
        if cfg["cd"] is None:
            raise ValueError(f"body {b.name}: panelDrag['cd'] is required")
        cd = np.broadcast_to(np.asarray(cfg["cd"], float).ravel(), (3,)).astype(float)
        self.formulation = str(cfg["formulation"]).lower()
        if self.formulation not in ("relative", "paper"):
            raise ValueError("panelDrag['formulation'] must be 'relative' or 'paper'")
        self.wetted = str(cfg["wetted"]).lower()
        if self.wetted not in ("instantaneous", "mean"):
            raise ValueError("panelDrag['wetted'] must be 'instantaneous' or 'mean'")
        self.update = str(cfg["update"]).lower()
        if self.update not in ("step", "continuous"):
            raise ValueError("panelDrag['update'] must be 'step' or 'continuous'")
        center, norm, area = body_panels(b, cfg["mesh"], "panelDrag")
        self.side = str(cfg["side"]).lower()
        if self.side not in ("both", "upstream"):
            raise ValueError("panelDrag['side'] must be 'both' or 'upstream'")
        keep = area > 0
        self.r, self.n, Aproj = merge_panels(center[keep], norm[keep], area[keep], cfg["max_panels"])
        self.npanel = self.r.shape[0]
        simu = model.simu
        self.rho, self.g, self.rampTime = simu.rho, simu.gravity, simu.rampTime
        self.CdA = 0.5 * self.rho * cd[None, :] * Aproj
        wv = model.waves_list[0]
        self.kind, self.wave, self.current = morison_wave_constants(wv)
        if self.kind not in ("noWave", "regular", "irregular", "fullDir"):
            raise NotImplementedError(f"panelDrag: wave type {wv.type!r} not supported "
                                      "(noWave, regular and irregular only)")
        self.held = None
        self.F6 = np.zeros(6)
        self.cd = cd
        self.Aproj = Aproj
        self.coef = None
        if cfg["coefficients"]:
            from .coefficients import CoefficientModel, sea_state_moments
            ccfg = cfg["coefficients"]
            self.axes = np.ones(3) if ccfg.get("axes") is None else np.asarray(ccfg["axes"], float).ravel()
            h, T = _coef_wave_context(wv, self.kind)
            cg0 = np.asarray(b.centerGravity, float).ravel() + np.asarray(b.initial["displacement"], float)
            P = np.broadcast_to(np.diag(self.axes), (self.npanel, 3, 3))
            self.coef = CoefficientModel(
                ccfg, self.npanel, h, T, allow_ca=False,
                kc_init=lambda: sea_state_moments(self.r + cg0[None, :], P, self.kind, self.wave,
                                                  self.current, self.g))
            if not self.coef.active:
                self.coef = None

    # ----------------------------------------------------------------------------------
    def _rel_perp(self, R, rc, v, w, u):
        """Body-frame relative velocity u - v_p of every panel, masked by the law axes."""
        dv = (u - v[None, :] - np.cross(w[None, :], self.r @ R.T)) @ R
        return dv * self.axes[None, :]

    def _cda(self, R, rc, v, w, u):
        """Panel 0.5 rho Cd A (N,3) with the coefficient laws, plus the numbers dict."""
        nums = self.coef.numbers(self._rel_perp(R, rc, v, w, u), z_gap=(self.r @ R.T + rc[None, :])[:, 2])
        cd = np.empty((self.npanel, 3))
        for j in range(3):
            base = np.full(self.npanel, self.cd[j])
            cd[:, j] = self.coef.apply("cd", base, nums) if self.axes[j] != 0 else base
        return 0.5 * self.rho * cd * self.Aproj, cd, nums

    def _kin(self, ctx):
        kin = ctx.kin
        return kin.R[self.bi], np.asarray(kin.r[self.bi], float), np.asarray(kin.v[self.bi], float), \
            np.asarray(kin.w[self.bi], float)

    def _fluid(self, t, R, rc):
        """Fluid velocity, local acceleration and wetted mask at the moved panel centroids."""
        p = self.r @ R.T + rc[None, :]
        z = p[:, 2]
        q = p.copy()
        nl = self.wave.get("nl")
        if nl is not None and self.wetted == "instantaneous":
            # nonlinear wave: the series is valid up to the instantaneous surface -> clip there
            q[:, 2] = np.minimum(z, nl.elevation(p[:, 0], p[:, 1], t, ramp(t, self.rampTime)))
        else:
            q[:, 2] = np.minimum(z, 0.0)
        u, a, eta = fluid_kinematics(q, t, self.kind, self.wave, self.current, self.g, self.rampTime, ref=rc)
        wet = z <= (eta if self.wetted == "instantaneous" else 0.0)
        return u, a, wet

    def _compute(self, ctx):
        R, rc, v, w = self._kin(ctx)
        if self.update == "continuous" or self.held is None:
            u, _, wet = self._fluid(ctx.t, R, rc)
        else:
            th, uh, ah, wet = self.held
            u = uh + (ctx.t - th) * ah
        CdA = self.CdA if self.coef is None else self._cda(R, rc, v, w, u)[0]
        F6, _ = panel_drag_force(R, rc, v, w, self.r, CdA, u, wet, self.formulation,
                                 self.n if self.side == "upstream" else None)
        return F6, wet

    def major_update(self, model, ctx):
        if self.update == "step" or (self.coef is not None and self.coef.kc_est is not None):
            R, rc, v, w = self._kin(ctx)
            u, a, wet = self._fluid(ctx.t, R, rc)
            if self.update == "step":
                self.held = (ctx.t, u, a, wet)
            if self.coef is not None and self.coef.kc_est is not None:
                self.coef.kc_est.update(ctx.t, self._rel_perp(R, rc, v, w, u))

    def forces(self, model, ctx):
        F6, _ = self._compute(ctx)
        return [(self.bi, "mv", -F6)]

    def outputs(self, model, ctx):
        F6, wet = self._compute(ctx)
        R, rc, v, w = self._kin(ctx)
        q = rc.copy(); q[2] = min(q[2], 0.0)
        ucg, _, _ = fluid_kinematics(q[None, :], ctx.t, self.kind, self.wave, self.current, self.g, self.rampTime)
        ucg = ucg[0]
        p = f"body{self.bi + 1}_"
        out = {p + "forcePanelDrag": F6.copy(),
               p + "powerPanelDrag": float(F6[:3] @ (v - ucg)),
               p + "powerPanelDragBody": float(F6[:3] @ v + F6[3:] @ w),
               p + "fluidVelocityPanelDragCG": ucg.copy(),
               p + "wettedPanelsPanelDrag": int(np.count_nonzero(wet))}
        if self.coef is not None:
            u, _, _ = self._fluid(ctx.t, R, rc)
            _, cd, nums = self._cda(R, rc, v, w, u)
            wa = np.asarray(wet, float)[:, None] * self.Aproj
            sw = np.where(wa.sum(0) > 0, wa.sum(0), 1.0)
            out[p + "cdPanelDragMean"] = (cd * wa).sum(0) / sw
            aw = wa.sum(1)
            for key in ("re", "kc"):
                if key in nums:
                    val = np.where(np.isfinite(nums[key]), nums[key], 0.0)
                    out[p + {"re": "reynoldsPanelDragMean", "kc": "kcPanelDragMean"}[key]] = \
                        float((val * aw).sum() / aw.sum()) if aw.sum() > 0 else 0.0
        return out


# ==========================================================================================
# Panel-wise Morison inertia: Froude-Krylov + added mass (ProteusDS manual Sec. 6.3.3, 6.3.5)
# ==========================================================================================
PANEL_INERTIA_DEFAULTS = {"ca": None, "mesh": None, "froude_krylov": "pressure", "rotation": "full",
                          "wetted": "instantaneous", "apex": "auto", "added_mass": True}


def dynamic_pressure(points, t, kind, wave, rho, g, rampTime):
    """Linear (Airy) dynamic pressure of the incident waves at ``points`` (N,3), ramped.

    p = rho g sum_i a_i Z_i(z) cos(w_i t - k_i x.e_i + phi_i), Z = cosh(k(z+h))/cosh(kh) (exp(kz)
    when kh > pi); same amplitudes/phases as :func:`fluid_kinematics`, so that -grad p = rho du/dt.
    """
    pos = np.asarray(points, float).reshape(-1, 3)
    n = pos.shape[0]
    p = np.zeros(n)
    if kind == "noWave":
        return p
    rr = ramp(t, rampTime)
    if kind == "regular":
        A, w, k, h = wave["A"], wave["w"], wave["k"], wave["h"]
        beta = np.deg2rad(wave["dir"][0])
        kh, kz = k * h, k * pos[:, 2]
        ch = np.exp(kz) if kh > np.pi else np.cosh(kz + kh) / np.cosh(kh)
        ph = w * t - k * (pos[:, 0] * np.cos(beta) + pos[:, 1] * np.sin(beta))
        return rho * g * A * rr * ch * np.cos(ph)
    if kind not in ("irregular", "fullDir"):
        raise NotImplementedError(f"dynamic pressure is not available for wave kind {kind!r}")
    w, k, h, dw, phase = wave["w"], wave["k"], wave["h"], wave["dw"], wave["phase"]
    kh = k * h
    kz = k[None, :] * pos[:, 2:3]
    deep = (kh > np.pi)[None, :]
    with np.errstate(over="ignore", invalid="ignore"):
        ch = np.where(deep, np.exp(kz), np.cosh(kz + kh[None, :]) / np.cosh(kh)[None, :])
    for d_i, d in enumerate(wave["dir"]):
        b = np.deg2rad(d)
        ph0 = phase[:, min(d_i, phase.shape[1] - 1)]
        if "A2d" in wave:
            amp = np.sqrt(wave["A2d"][:, d_i] * dw * wave["dTheta"][d_i]) * rr
        else:
            amp = np.sqrt(wave["spread"][d_i] * wave["A"] * dw) * rr
        ph = w[None, :] * t + ph0[None, :] - k[None, :] * (pos[:, 0:1] * np.cos(b) + pos[:, 1:2] * np.sin(b))
        p += rho * g * (ch * np.cos(ph)) @ amp
    return p


def _skew(v):
    v = np.asarray(v, float)
    S = np.zeros(v.shape[:-1] + (3, 3))
    S[..., 0, 1], S[..., 0, 2] = -v[..., 2], v[..., 1]
    S[..., 1, 0], S[..., 1, 2] = v[..., 2], -v[..., 0]
    S[..., 2, 0], S[..., 2, 1] = -v[..., 1], v[..., 0]
    return S


def panel_added_mass(center, norm, area, ca, rho, apex=(0.0, 0.0, 0.0), rotation="full"):
    """Panel-wise Morison added-mass matrix (ProteusDS manual Eq. 6.31-6.38), body frame, about the CG.

    Every panel j defines a tetrahedron with the ``apex`` (volume V_j = A_j n_j.(c_j - apex)/3,
    centroid C_j = apex + 3/4 (c_j - apex)) filled with added mass rho V_j diag(Ca): the
    translational block is exactly rho V diag(Ca) (V = enclosed volume), the coupling blocks use
    the first moments rho V_j C_j and the rotational block the tetrahedron second moments
    S_j = V_j/20 (p p^T + 3 c c^T + (p + 3c)(p + 3c)^T) (p apex, c panel centroid; exact up to
    the in-panel spread), i.e. -rho sum_j [r]x diag(Ca) [r]x integrated over the volume.
    (ProteusDS Eq. 6.35 lumps each tetrahedron at its centroid, which under-estimates the
    rotational inertia by the factor 9/16 : 3/5.)
    ``rotation='full'`` (default) keeps the rigid lever arm; ``'normal'`` scales the moment arm
    of panel j by CI_j = |C_j x n_j| / |C_j| (ProteusDS Eq. 6.38), which removes the added inertia
    of bodies of revolution about their axis but also most of the end-cap contribution of
    elongated bodies; ``'none'`` drops the rotational added mass. Returns
    ``(M (6,6), V (N,), C (N,3), CI (N,))``.
    """
    c = np.asarray(center, float)
    n = np.asarray(norm, float)
    A = np.asarray(area, float).ravel()
    ap = np.asarray(apex, float).ravel()
    V = A * np.einsum("ij,ij->i", n, c - ap[None, :]) / 3.0
    C = ap[None, :] + 0.75 * (c - ap[None, :])
    if rotation == "full":
        CI = np.ones(len(A))
    elif rotation == "normal":
        cn = np.linalg.norm(C, axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            CI = np.where(cn > 0, np.linalg.norm(np.cross(C, n), axis=1) / np.where(cn > 0, cn, 1.0), 0.0)
    elif rotation == "none":
        CI = np.zeros(len(A))
    else:
        raise ValueError("panelInertia['rotation'] must be 'normal', 'full' or 'none'")
    D = np.diag(np.broadcast_to(np.asarray(ca, float).ravel(), (3,)))
    w = rho * V
    M = np.zeros((6, 6))
    M[:3, :3] = w.sum() * D
    S = _skew((w * CI) @ C)
    M[:3, 3:] = -D @ S
    M[3:, :3] = S @ D
    q = ap[None, :] + 3.0 * c
    wc = w * CI / 20.0
    S2 = (wc.sum() * np.outer(ap, ap) + 3.0 * np.einsum("n,ni,nj->ij", wc, c, c)
          + np.einsum("n,ni,nj->ij", wc, q, q))                       # rho sum CI_j int r r^T dV
    eps = np.zeros((3, 3, 3))
    eps[0, 1, 2] = eps[1, 2, 0] = eps[2, 0, 1] = 1.0
    eps[0, 2, 1] = eps[2, 1, 0] = eps[1, 0, 2] = -1.0
    M[3:, 3:] = -np.einsum("ijm,kln,jk,mn->il", eps, eps, D, S2)
    return M, V, C, CI


class PanelInertiaPlugin(ForcePlugin):
    """Panel-wise Morison inertia (``body.panelInertia``): Froude-Krylov + added mass on the mesh.

    For bodies without BEM data (``nonHydro`` bodies), following the ProteusDS mesh model:

    * Froude-Krylov force of the undisturbed incident waves: ``froude_krylov='pressure'``
      (default, ProteusDS Eq. 6.22) integrates the linear dynamic pressure over the wetted panels,
      F = -sum p(c_j) A_j n_j; ``'volume'`` uses rho V_j du/dt at the tetrahedron centroids;
      ``'none'`` switches it off. (Hydrostatics stay with the body's constant buoyancy.)
    * added-mass (fluid-acceleration) force sum rho V_j diag(Ca) du/dt(C_j) (Eq. 6.34) -- logged
      with the excitation -- and the body-acceleration part as a constant body-frame 6x6 added-mass
      matrix (Eq. 6.33/6.35, :func:`panel_added_mass`) that the solver adds to the body mass
      (implicit, no transport delay; logged in ``forceAddedMass``).

    The tetrahedra are built from the panels wetted at the initial (mean) position with apex
    ``'auto'``: the CG for a fully submerged body, the point of the mean waterplane above/below
    the CG for a surface-piercing one (no initial rotation assumed), so that sum V_j is the
    submerged volume. Ca is given in body axes (scalar or 3 values). Outputs:
    ``forcePanelInertia`` (excitation wrench, + applied) and ``forcePanelAddedMass`` (-M a).
    """

    def __init__(self, bi):
        self.bi = bi

    def setup(self, model):
        b = model.bodies[self.bi]
        cfg = dict(PANEL_INERTIA_DEFAULTS)
        cfg.update(b.panelInertia or {})
        unknown = set(cfg) - set(PANEL_INERTIA_DEFAULTS)
        if unknown:
            raise ValueError(f"body {b.name}: unknown panelInertia keys {sorted(unknown)}")
        if cfg["ca"] is None:
            raise ValueError(f"body {b.name}: panelInertia['ca'] is required")
        if b.nonHydro == 0:
            warnings.warn(f"body {b.name}: panelInertia on a body with BEM data double-counts the "
                          "Froude-Krylov force and the added mass")
        self.ca = np.broadcast_to(np.asarray(cfg["ca"], float).ravel(), (3,)).astype(float)
        self.fk = str(cfg["froude_krylov"]).lower()
        if self.fk not in ("pressure", "volume", "none"):
            raise ValueError("panelInertia['froude_krylov'] must be 'pressure', 'volume' or 'none'")
        self.wetted = str(cfg["wetted"]).lower()
        if self.wetted not in ("instantaneous", "mean"):
            raise ValueError("panelInertia['wetted'] must be 'instantaneous' or 'mean'")
        center, norm, area = body_panels(b, cfg["mesh"], "panelInertia")
        keep = area > 0
        self.c, self.n, self.A = center[keep], norm[keep], area[keep]
        simu = model.simu
        self.rho, self.g, self.rampTime = simu.rho, simu.gravity, simu.rampTime
        cg0 = np.asarray(b.centerGravity, float).ravel() + np.asarray(b.initial["displacement"], float)
        wet0 = self.c[:, 2] + cg0[2] <= 0.0
        if not wet0.any():
            raise ValueError(f"body {b.name}: panelInertia: no panel is below z = 0 at the initial position")
        apex = cfg["apex"]
        if isinstance(apex, str):
            if apex != "auto":
                raise ValueError("panelInertia['apex'] must be 'auto' or a body-frame point")
            apex = np.zeros(3) if wet0.all() else np.array([0.0, 0.0, -cg0[2]])
        self.apex = np.asarray(apex, float).ravel()
        self.wet0 = wet0
        M, V, C, CI = panel_added_mass(self.c[wet0], self.n[wet0], self.A[wet0], self.ca, self.rho,
                                       self.apex, str(cfg["rotation"]).lower())
        if V.sum() <= 0:
            raise ValueError(f"body {b.name}: panelInertia: the wetted tetrahedra have a non-positive total "
                             "volume (outward panel normals required)")
        self.Mb = M if cfg["added_mass"] else np.zeros((6, 6))
        self.V, self.Ct, self.CI = V, C, CI
        self.volume = float(V.sum())
        wv = model.waves_list[0]
        self.kind, self.wave, self.current = morison_wave_constants(wv)
        if self.kind not in ("noWave", "regular", "irregular", "fullDir"):
            raise NotImplementedError(f"panelInertia: wave type {wv.type!r} not supported")

    def mass_matrix(self, model, ctx):
        """Added-mass matrix (World axes, about the CG) to add to the body mass (solver hook)."""
        R = ctx.kin.R[self.bi]
        T = np.zeros((6, 6))
        T[:3, :3] = R
        T[3:, 3:] = R
        return [(self.bi, T @ self.Mb @ T.T)]

    def excitation(self, t, R, rc):
        """Froude-Krylov + added-mass fluid-acceleration wrench (6,), World axes, about the CG."""
        if self.kind == "noWave":
            return np.zeros(6)
        rc = np.asarray(rc, float)
        F = np.zeros(3)
        M = np.zeros(3)
        Cw = self.Ct @ R.T                     # tetrahedron centroids (World, relative to the CG)
        q = Cw + rc[None, :]
        q[:, 2] = np.minimum(q[:, 2], 0.0)
        _, a, _ = fluid_kinematics(q, t, self.kind, self.wave, self.current, self.g, self.rampTime, ref=rc)
        Dw = R @ np.diag(self.ca) @ R.T
        fam = self.rho * self.V[:, None] * (a @ Dw.T)
        F += fam.sum(0)
        M += np.cross(Cw * self.CI[:, None], fam).sum(0)
        if self.fk == "volume":
            ffk = self.rho * self.V[:, None] * a
            F += ffk.sum(0)
            M += np.cross(Cw, ffk).sum(0)
        elif self.fk == "pressure":
            cw = self.c @ R.T
            pts = cw + rc[None, :]
            if self.wetted == "instantaneous":
                _, _, eta = fluid_kinematics(pts, t, self.kind, self.wave, self.current, self.g,
                                             self.rampTime, ref=rc)
                wet = pts[:, 2] <= eta
            else:
                wet = pts[:, 2] <= 0.0
            pz = pts.copy()
            pz[:, 2] = np.minimum(pz[:, 2], 0.0)
            pdyn = dynamic_pressure(pz, t, self.kind, self.wave, self.rho, self.g, self.rampTime)
            f = -(pdyn * self.A * wet)[:, None] * (self.n @ R.T)
            F += f.sum(0)
            M += np.cross(cw, f).sum(0)
        return np.concatenate([F, M])

    def forces(self, model, ctx):
        return [(self.bi, "exc", self.excitation(ctx.t, ctx.kin.R[self.bi], ctx.kin.r[self.bi]))]

    def outputs(self, model, ctx):
        p = f"body{self.bi + 1}_"
        acc = np.asarray(ctx.extra.get("acc", np.zeros(6 * (self.bi + 1))), float).ravel()
        a6 = acc[6 * self.bi:6 * self.bi + 6]
        Mw = self.mass_matrix(model, ctx)[0][1]
        return {p + "forcePanelInertia": self.excitation(ctx.t, ctx.kin.R[self.bi], ctx.kin.r[self.bi]),
                p + "forcePanelAddedMass": -(Mw @ a6)}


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


def _stokes_pressures(c, cMean, elv, wave, t, rho, g, shift=(0.0, 0.0)):
    """Nonlinear-wave FK pressures (unramped): full series dynamic pressure on the instantaneous
    wetted panels (centroid below ``elv``) and the linear first-harmonic pressure (the part already
    in the linear BEM excitation) on the mean wetted panels.  The linear term is evaluated with the
    wave phase at the body's current horizontal position (``shift`` = horizontal displacement), so
    that a slow surge/sway drift does not turn the phase difference between the two terms into a
    spurious first-order force (WEC-Sim's linear variant does the same implicitly by using the
    elevation at the moved panels)."""
    nl = wave["nl"]
    wp = nl.dynamic_pressure(c, t, rho)
    elv = np.broadcast_to(np.asarray(elv, float), (c.shape[0],))
    wp = np.where(c[:, 2] > elv, 0.0, wp)
    a, k, w, h = 0.5 * nl.H, wave["k"][0], wave["w"][0], wave["h"]
    b = np.deg2rad(nl.direction)
    xs, ys = cMean[:, 0] + shift[0], cMean[:, 1] + shift[1]
    ph = k * (xs * np.cos(b) + ys * np.sin(b)) - w * t
    zm = np.minimum(cMean[:, 2], 0.0)
    if wave["deep"] or not np.isfinite(h):
        K = np.exp(k * zm)
    else:
        K = np.cosh(k * (zm + h)) / np.cosh(k * h)
    wpMean = np.where(cMean[:, 2] > 0, 0.0, rho * g * a * np.cos(ph) * K)
    return wp, wpMean


def nonlinear_fk(x, elv, center, norm, area, rho, g, cg, wave, t):
    """``nonFKForce.m``: returns (F_nlFK correction (6,), wp, wpMeanFS).

    With a nonlinear regular wave (``wave['nl']``) the instantaneous pressure is the full Stokes /
    stream-function dynamic pressure on the panels below the (nonlinear) surface ``elv`` and the
    subtracted mean-surface term is the linear first-harmonic Froude-Krylov pressure, so that
    linear BEM excitation + this correction = nonlinear FK + linear diffraction."""
    cMean = center + cg[None, :]
    avMean = norm * area[:, None]
    c, n = panel_pose(center, norm, x, cg)
    av = n * area[:, None]
    if wave.get("nl") is not None:
        wp, wpMean = _stokes_pressures(c, cMean, elv, wave, t, rho, g, shift=(x[0], x[1]))
    else:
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
        elif tn < 20 and wave.get("nl") is not None:
            fk = wave["nl"].elevation(c[:, 0], c[:, 1], t) if kk == 0 else np.zeros_like(X)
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
        if getattr(wv, "nonlinearWave", None) is not None and 10 <= self.wave["typeNum"] < 20:
            self.wave["nl"] = wv.nonlinearWave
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
    in :class:`YawExcitationPlugin`). Force (quirk: no ``dTheta``, unless
    ``waves.fullDirIncludeDTheta`` is set, which multiplies ``A dw`` by ``dTheta``)::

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
        if getattr(wv, "fullDirIncludeDTheta", False):   # physical scaling (WEC-Sim omits dTheta)
            self.C0 = self.C0 * np.asarray(wv.dTheta, float).ravel()[None, :]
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
        if getattr(b, "panelDrag", None):
            out.append(PanelDragPlugin(i))
        if getattr(b, "windLoad", None):
            from .wind_loads import WindLoadPlugin
            out.append(WindLoadPlugin(i))
        if getattr(b, "panelInertia", None):
            out.append(PanelInertiaPlugin(i))
        if getattr(b, "seabedContact", None):
            from .seabed import SeabedContactPlugin
            out.append(SeabedContactPlugin(i))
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
