"""``MOST_Lib.slx / Wind turbine`` as a pywecsim solver plugin.

Simscape topology reproduced (``w.r.f`` = the WEC-Sim body's ``Conn`` frame, i.e. the body-fixed
frame that coincides with the World origin at t = 0)::

    w.r.f ─ T([offset_plane 0]) ─ T(0,0,tower.offset) ═Weld═ Tower (CoG at +tower.cog_rel)
          ─ T(0,0,tower.height) ─ Yaw Joint (revolute about z; prescribed motion = 2nd-order filtered DeltaYaw
            from the Yaw Control PID when YawControlFlag=1, locked otherwise)
          ═ Nacelle (CoG at +nacelle.cog_rel) + yaw-bearing point mass at the tower top
          ─ T(0,0,Twr2Shft)+Ry(tilt) ─ Generator Joint (revolute about shaft +x, torque = -GenTorque,
            damping 0.001 N·m/(deg/s), initial speed omega0)
          ─ T(overhang,0,0) ═ Hub ─ [Rx(0/120/240°) ─ Ry(-precone) ─ T(0,0,Rhub)] ═Weld═ Blade k
                                                                   (CoG at +blade.cog_rel)

Gravity (``-m g`` along World z) is applied to every turbine body (Simscape gravity is off in
WEC-Sim). Blade aero loads ``F_aero(:,k)`` act at the blade-root frame, resolved in that frame.

Signals (``Aerodynamics + Control`` subsystem):

* ``Hub States (no tilt)`` = Transform Sensor World→(tower top ∘ T(Twr2Shft)Ry(tilt) ∘ T(overhang)
  ∘ Ry(-tilt)) with every output negated: ``q = [x y z, a b c, ẋ ẏ ż, ωx ωy ωz]`` where
  ``R_hub = Rx(a) Ry(b) Rz(c)`` (World axes).
* aero: BEM MATLAB Function (``aeroLoadsType = 1``) or look-up tables on the blade-averaged
  relative wind (``aeroLoadsType = 0``), see :mod:`wecsim.most.bem`.
* control: Baseline (``control = 0``) or ROSCO (``control = 1``), see :mod:`wecsim.most.control`.
* outputs (``windTurbine<i>_out`` To Workspace at ``simu.dtOut``): ``windSpeed`` (hub-height wind
  at the rest position), ``turbinePower`` [MW], ``rotorSpeed`` [rpm], ``bladePitch`` [deg],
  ``nacelleAcceleration`` (World→nacelle-CoG sensor, i.e. ``-a_nacelle``), ``NacXdot``,
  ``towerBaseLoad`` / ``towerTopLoad`` / ``blade1RootLoad`` (joint wrench of the follower on the
  base, base-frame axes, moment about the joint origin), ``genTorque`` [N·m], ``azimuth`` [rad],
  ``blade<k>AeroLoad``, ``DeltaYaw``.
"""
from __future__ import annotations

import math

import numpy as np

from ..core.multibody import Joint, RigidBody
from ..core.rotations import rotmat_xyz_to_euler
from ..core.solver import ForcePlugin
from .bem import bem_blade_loads, relative_wind
from .control import BaselineController, ROSCOController

__all__ = ["WindTurbinePlugin", "TurbineJoint"]


def _Rx(p):
    c, s = math.cos(p), math.sin(p)
    return np.array([[1.0, 0, 0], [0, c, -s], [0, s, c]])


def _Ry(p):
    c, s = math.cos(p), math.sin(p)
    return np.array([[c, 0, s], [0, 1.0, 0], [-s, 0, c]])


def _inertia(moments, products=(0, 0, 0)):
    """Simscape MomentsOfInertia [Ixx Iyy Izz] / ProductsOfInertia [Iyz Izx Ixy] -> 3x3."""
    m = np.asarray(moments, float).ravel()
    p = np.asarray(products if products is not None else (0, 0, 0), float).ravel()
    if p.size != 3:
        p = np.zeros(3)
    return np.array([[m[0], p[2], p[1]], [p[2], m[1], p[0]], [p[1], p[0], m[2]]])


class TurbineJoint:
    """Owner object of a turbine joint in the solver's joint list (kind ``'plugin'``)."""

    def __init__(self, name, jtype):
        self.name = name
        self._jt = jtype
        self.hardStops = {}

    def jointType(self):
        return self._jt


class WindTurbinePlugin(ForcePlugin):
    """One MOST wind turbine attached to WEC-Sim body ``windTurbine.body``.

    ``windTurbine`` must be initialised (see :func:`wecsim.most.initialize_most`), ``wind`` must
    have run ``computeWindInput``. Outputs are collected in :attr:`output` (MATLAB
    ``windTurbine<i>_out`` layout, sampled every ``simu.dtOut``).
    """

    def __init__(self, windTurbine, wind, simu):
        self.wt = windTurbine
        self.wind = wind
        self.simu = simu
        self.ctrl = (ROSCOController(windTurbine, simu) if int(windTurbine.control) == 1
                     else BaselineController(windTurbine, simu))
        self.yawctl = int(windTurbine.YawControlFlag) > 0
        self.nc = self.ctrl.n_states
        # Yaw Control (YawControlFlag = 1): PID integrator, PID derivative filter, plant TF,
        # yaw integrator, 2nd-order Simulink-PS input filter (2) -> prescribed yaw-joint motion
        self.n_states = self.nc + (6 if self.yawctl else 0)
        self._yaw_tau_ps = 0.1
        self._yaw_torque = 0.0
        self.yawTorque = []
        self.dec = max(1, int(round(simu.dtOut / simu.dt)))
        self._k = 0
        self._rows = []
        self.output = None

    # ------------------------------------------------------------------------------ geometry
    def add_bodies(self, model, rbs):
        wt = self.wt
        g = self.simu.gravity
        self.pb = int(getattr(wt, "body", 1)) - 1           # platform (WEC-Sim body) index
        ox, oy = np.asarray(wt.offset_plane, float).ravel()[:2]
        tw, nc, hb, bl = wt.tower, wt.nacelle, wt.hub, wt.blade
        tilt = math.radians(float(nc["tiltangle"]))
        prec = math.radians(float(hb["precone"]))
        P_base = np.array([ox, oy, float(tw["offset"])])
        P_top = P_base + np.array([0, 0, float(tw["height"])])
        R_s = _Ry(tilt)
        S0 = P_top + np.array([0, 0, float(nc["Twr2Shft"])])
        H = S0 + R_s @ np.array([float(hb["overhang"]), 0, 0])
        self.ref = dict(P_base=P_base, P_top=P_top, S0=S0, H=H, R_s=R_s)
        I3 = np.eye(3)
        start = len(rbs)

        def add(name, m, I, cg, R0=I3):
            # Simscape inertia is given in the body frame; RigidBody wants it in World axes at the
            # reference configuration
            R0 = np.asarray(R0, float)
            rbs.append(RigidBody(f"{wt.name}_{name}", float(m), R0 @ I @ R0.T, np.asarray(cg, float), R0))
            return len(rbs) - 1

        ib = {}
        ib["tower"] = add("tower", tw["mass"], _inertia(tw["inertia"], tw.get("inertiaProducts")),
                          P_base + np.asarray(tw["cog_rel"], float))
        ib["nacelle"] = add("nacelle", nc["mass"], _inertia(nc["inertia"], nc.get("inertiaProducts")),
                            P_top + np.asarray(nc["cog_rel"], float))
        ib["yawBearing"] = add("yawBearing", nc["mass_yawBearing"], np.zeros((3, 3)), P_top)
        ib["hub"] = add("hub", hb["mass"], _inertia(hb["inertia"], hb.get("inertiaProducts")), H, R_s)
        self.root_ref = []
        for k in range(3):
            Rr = R_s @ _Rx(2 * math.pi / 3 * k) @ _Ry(-prec)
            pr = H + Rr @ np.array([0, 0, float(hb["Rhub"])])
            self.root_ref.append((pr, Rr))
            ib[f"blade{k + 1}"] = add(f"blade{k + 1}", bl["mass"],
                                      _inertia(bl["inertia"], bl.get("inertiaProducts")),
                                      pr + Rr @ np.asarray(bl["cog_rel"], float), Rr)
        self.ib = ib
        self.body_idx = list(range(start, len(rbs)))
        self.masses = {i: rbs[i].mass for i in self.body_idx}
        self.rbs = rbs
        self.gravity = g
        # joints (parent -> child); the platform is WEC-Sim body ``pb``
        self.j_owner = {
            "towerBase": TurbineJoint(f"{wt.name}_TowerBase", "fixed"),
            "yaw": TurbineJoint(f"{wt.name}_YawJoint", "revolute" if self.yawctl else "fixed"),
            "yawBearing": TurbineJoint(f"{wt.name}_YawBearing", "fixed"),
            "generator": TurbineJoint(f"{wt.name}_GeneratorJoint", "revolute"),
        }
        joints = [
            (Joint(self.j_owner["towerBase"].name, self.pb, ib["tower"], P_base, I3, []), self.j_owner["towerBase"]),
            (Joint(self.j_owner["yaw"].name, ib["tower"], ib["nacelle"], P_top, I3,
                   [("R", np.array([0, 0, 1.0]))] if self.yawctl else []), self.j_owner["yaw"]),
            (Joint(self.j_owner["yawBearing"].name, ib["nacelle"], ib["yawBearing"], P_top, I3, []),
             self.j_owner["yawBearing"]),
            (Joint(self.j_owner["generator"].name, ib["nacelle"], ib["hub"], S0, R_s, [("R", np.array([1.0, 0, 0]))]),
             self.j_owner["generator"]),
        ]
        for k in range(3):
            o = TurbineJoint(f"{wt.name}_Blade{k + 1}Root", "fixed")
            self.j_owner[f"blade{k + 1}"] = o
            pr, Rr = self.root_ref[k]
            joints.append((Joint(o.name, ib["hub"], ib[f"blade{k + 1}"], pr, Rr, []), o))
        return joints

    def setup(self, model):
        # joint indices in the solver's tree
        self.jidx = {k: model._joint_index(o) for k, o in self.j_owner.items()}
        jt = model.mbs.joints[self.jidx["generator"]]
        self.gq = jt.q_slice.start
        self.gu = model.mbs.nq + jt.u_slice.start
        self.wfield = self.wind.field
        f = self.wfield
        self.WX, self.WY, self.WZ = (np.ascontiguousarray(a, float) for a in (f.X, f.Y, f.Z))
        wt = self.wt
        self.hub_pt = np.array([*np.asarray(wt.offset_plane, float).ravel()[:2], float(wt.hub["height"])])
        self.damp = 0.001 * 180.0 / math.pi      # N*m/(deg/s) -> N*m/(rad/s)
        if int(wt.aeroLoadsType) == 1 and not wt.BEMstruct:
            wt.createBEMstruct(f.X, f.Y, f.Z)
        self.ctrl.setup(model, self)
        self._cache_t = None
        if self.yawctl:
            jy = model.mbs.joints[self.jidx["yaw"]]
            self.yq, self.yu = jy.q_slice.start, jy.u_slice.start
            self.YC = {k: float(np.asarray(v).ravel()[0]) for k, v in wt.YawControl.items()}

    def adjust_initial_state(self, model, x):
        x[self.gu] = float(self.wt.omega0)        # Generator Joint velocity target (rad/s)

    def initial_states(self, model):
        x = np.asarray(self.ctrl.initial_states(), float)
        return np.concatenate([x, np.zeros(6)]) if self.yawctl else x

    # ---------------------------------------------------------------- Yaw Control (flag = 1)
    def _yaw_outputs(self, xy, hubw, hub_yaw):
        """``Aerodynamics + Control / Yaw Control``: PID (parallel, filtered D, N = 100, output
        limited to ±maxYawRate, clamping anti-windup) on atan2(V,U) - hub yaw, then
        1/(tau_system s + 1) and an integrator -> DeltaYaw; Simulink-PS Converter with
        2nd-order input filter (tau = 0.1 s): 1/((tau s)^2/2 + tau s + 1)."""
        C = self.YC
        e = math.atan2(hubw[1], hubw[0]) - hub_yaw
        N = 100.0
        dD = N * (C["Kd"] * e - xy[1])
        pre = C["Kp"] * e + xy[0] + dD
        lim = C["maxYawRate"]
        out = min(max(pre, -lim), lim)
        dI = C["Ki"] * e
        if out != pre and np.sign(dI) == np.sign(pre):
            dI = 0.0
        tau = self._yaw_tau_ps
        cmd = xy[3]                                   # Switch: YawControlFlag > 0 -> integrator
        yfdd = (cmd - xy[4] - tau * xy[5]) / (tau * tau / 2)
        d = np.array([dI, dD, (out - xy[2]) / C["tau_system"], xy[2], xy[5], yfdd])
        return d, (xy[4], xy[5], yfdd)

    def prescribed(self, model, t, q, u):
        if not self.yawctl:
            return []
        yf, yfd, yfdd = self._yaw_ref
        return [(self.yu, q[self.yq], u[self.yu], yf, yfd, yfdd)]

    def prescribed_forces(self, model, forces):
        if forces:
            self._yaw_torque = float(forces[0])

    # ------------------------------------------------------------------------------ sensors
    def _frame(self, kin, bi, p_ref, R_ref):
        rb = self.rbs[bi]
        Rrel = kin.R[bi] @ rb.R0.T
        p = kin.r[bi] + Rrel @ (p_ref - rb.cg0)
        return p, Rrel @ R_ref

    def hub_states(self, kin):
        n = self.ib["nacelle"]
        p, R = self._frame(kin, n, self.ref["H"], np.eye(3))
        w = kin.w[n]
        v = kin.v[n] + np.cross(w, p - kin.r[n])
        ang = -np.asarray(rotmat_xyz_to_euler(R.T), float)       # R = Rx(a) Ry(b) Rz(c)
        return np.concatenate([p, ang, v, w])

    def wind_at(self, t):
        return self.wfield.at(t)

    def hub_wind(self, W):
        from .bem import _interp3
        x, y, z = self.hub_pt
        return np.array([_interp3_lin(self.WX, self.WY, self.WZ, W, x, y, z, k) for k in range(3)])

    def aero(self, t, kin, x):
        """F_aero (6,3), hub states q (14,), wind field at t."""
        W = self.wind_at(t)
        q = np.concatenate([self.hub_states(kin), [x[self.gq], x[self.gu]]])
        return q, W

    def aero_loads(self, t, q, W, pitch):
        wt = self.wt
        if int(wt.aeroLoadsType) == 1:
            return bem_blade_loads(W, self.WX, self.WY, self.WZ, q, pitch, wt.BEMstruct)
        bl = wt.blade
        vrel = relative_wind(W, self.WX, self.WY, self.WZ, q, math.radians(float(wt.nacelle["tiltangle"])),
                             math.radians(float(wt.hub["precone"])), bl["bladeDiscr"], bl["BlCrvAC"],
                             bl["BlSwpAC"], bl["BlCrvAng"])
        return lut_loads(wt.aeroLoads, vrel, q[13], pitch)

    # ------------------------------------------------------------------------------ dynamics
    def _evaluate(self, model, ctx):
        """All block outputs at (t, x); cached per evaluation."""
        x = ctx.x
        kin = ctx.kin
        t = ctx.t
        q, W = self.aero(t, kin, x)
        omega = x[self.gu]
        hubw = self.hub_wind(W)
        nac = self.ib["nacelle"]
        nac_xdot = kin.v[nac][0]
        xs = ctx.plugin_states(self)
        u = self.ctrl.outputs(t, ctx.major, xs[:self.nc], omega, hubw, nac_xdot)
        if self.yawctl:
            self._yaw_d, self._yaw_ref = self._yaw_outputs(xs[self.nc:], hubw, q[5])
        F = self.aero_loads(t, q, W, u["pitch"])
        return dict(q=q, W=W, hubw=hubw, F=F, ctrl=u, omega=omega, nac_xdot=nac_xdot)

    def major_update(self, model, ctx):
        self.ctrl.commit(ctx)            # Memory / Unit Delay / Rate Limiter updates of t_{n-1}

    def forces(self, model, ctx):
        e = self._evaluate(model, ctx)
        self._last = e
        kin = ctx.kin
        g = self.gravity
        out = []
        for bi in self.body_idx:
            out.append((bi, "ext", np.array([0, 0, -self.masses[bi] * g, 0, 0, 0])))
        F = e["F"]
        hubb = self.ib["hub"]
        for k in range(3):
            bi = self.ib[f"blade{k + 1}"]
            pr, Rr = self._frame(kin, hubb, *self.root_ref[k])
            f = Rr @ F[:3, k]
            m = Rr @ F[3:, k] + np.cross(pr - kin.r[bi], f)
            out.append((bi, "ext", np.concatenate([f, m])))
        tq = -e["ctrl"]["genTorque"] - self.damp * e["omega"]
        out.append((self.j_owner["generator"], "joint", np.array([tq])))
        if ctx.major:
            self.ctrl.latch(ctx, e)
        return out

    def state_derivative(self, model, ctx, xs):
        d = self.ctrl.derivative(ctx.t, xs[:self.nc], self._last)
        return np.concatenate([d, self._yaw_d]) if self.yawctl else d

    # ------------------------------------------------------------------------------ outputs
    def _joint_load(self, ctx, key, base_R):
        """Follower-on-base wrench of joint ``key`` in base-frame axes (moment about joint origin)."""
        w = ctx.extra["reac"][self.jidx[key]]
        return np.concatenate([-(base_R.T @ w[:3]), -(base_R.T @ w[3:])])

    def outputs(self, model, ctx):
        k = self._k
        self._k += 1
        if k % self.dec:
            return {}
        e = self._last
        kin = ctx.kin
        acc = ctx.extra["acc"].reshape(-1, 6)
        nac = self.ib["nacelle"]
        pb = self.pb
        Rp = kin.R[pb] @ self.rbs[pb].R0.T                       # Conn/Offset frame of the platform
        Rt = kin.R[self.ib["tower"]] @ self.rbs[self.ib["tower"]].R0.T
        _, Rroot1 = self._frame(kin, self.ib["hub"], *self.root_ref[0])
        u = e["ctrl"]
        T, w = u["genTorque"], e["omega"]
        row = np.concatenate([
            e["hubw"], [T * w * self.wt.generatorEfficiency * 1e-6, w * 30 / math.pi, math.degrees(u["pitch"])],
            -acc[nac, :3], [kin.v[nac][0]],
            self._joint_load(ctx, "towerBase", Rp), self._joint_load(ctx, "yaw", Rt),
            self._joint_load(ctx, "blade1", Rroot1),
            [T, ctx.x[self.gq]], e["F"][:, 0], e["F"][:, 1], e["F"][:, 2],
            [ctx.x[self.yq] if self.yawctl else 0.0]])
        self.yawTorque.append(self._yaw_torque if self.yawctl else 0.0)
        self._rows.append((ctx.t, row))
        return {}

    def finalize(self):
        """MATLAB ``windTurbine<i>_out`` struct (time + signals.values [Nt x 51])."""
        t = np.array([r[0] for r in self._rows])
        vals = np.array([r[1] for r in self._rows])
        self.output = dict(name=self.wt.name, time=t, signals=dict(values=vals),
                           yawTorque=np.asarray(self.yawTorque, float))  # not logged by MOST_Lib
        return self.output


# ------------------------------------------------------------------------------------------------
def _interp3_lin(X, Y, Z, W, x, y, z, k):
    """Simulink n-D Lookup (linear interpolation, linear extrapolation) on W[:,:,:,k]."""
    def br(g, v):
        n = g.size
        if n == 1:
            return 0, 0, 0.0
        i = int(np.clip(np.searchsorted(g, v, side="right") - 1, 0, n - 2))
        return i, i + 1, (v - g[i]) / (g[i + 1] - g[i])
    ix, jx, wx = br(X, x)
    iy, jy, wy = br(Y, y)
    iz, jz, wz = br(Z, z)
    V = W[..., k]
    c00 = V[ix, iy, iz] * (1 - wx) + V[jx, iy, iz] * wx
    c10 = V[ix, jy, iz] * (1 - wx) + V[jx, jy, iz] * wx
    c01 = V[ix, iy, jz] * (1 - wx) + V[jx, iy, jz] * wx
    c11 = V[ix, jy, jz] * (1 - wx) + V[jx, jy, jz] * wx
    return (c00 * (1 - wy) + c10 * wy) * (1 - wz) + (c01 * (1 - wy) + c11 * wy) * wz


def _lin1(xg, yg, x):
    """1-D lookup, linear interpolation + linear extrapolation (Simulink default)."""
    xg = np.asarray(xg, float); yg = np.asarray(yg, float)
    i = int(np.clip(np.searchsorted(xg, x, side="right") - 1, 0, xg.size - 2))
    return yg[i] + (x - xg[i]) * (yg[i + 1] - yg[i]) / (xg[i + 1] - xg[i])


def lut_loads(A, vrel, omega, pitch):
    """``Look-up Tables/LUT``: F_aero(i, k) = F_aero_table(v_k, ω-ω_ss(v_k), θ-θ_ss(v_k), i) (clipped)."""
    from scipy.interpolate import RegularGridInterpolator
    key = id(A)
    cache = lut_loads.__dict__.setdefault("_c", {})
    if key not in cache:
        Fa = np.asarray(A["F_aero"], float)
        g = (np.asarray(A["wind_vec"], float), np.asarray(A["omegaerr"], float), np.asarray(A["bladepitcherr"], float))
        cache[key] = (g, [RegularGridInterpolator(g, Fa[..., i], method="linear") for i in range(6)])
    g, interps = cache[key]
    F = np.zeros((6, 3))
    for k in range(3):
        v = vrel[k]
        p = np.array([np.clip(v, g[0][0], g[0][-1]),
                      np.clip(omega - _lin1(A["wind_vec"], A["omega_vec"], v), g[1][0], g[1][-1]),
                      np.clip(pitch - _lin1(A["wind_vec"], A["bladepitch_vec"], v), g[2][0], g[2][-1])])
        for i in range(6):
            F[i, k] = interps[i](p)[0]
    return F
