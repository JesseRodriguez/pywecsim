"""Time-domain WEC-Sim model.

Replaces the Simulink model + Simscape Multibody. The dataflow follows
``docs/simulink_spec.md`` (§2 body block, §3 constraints, §4 PTOs, §5 moorings, §6 outputs,
§7 solver), including WEC-Sim's added-mass splitting with the 1e-7 s transport delay, the
pchip-extrapolated convolution integral, and the output sign conventions.

Sign convention of logged hydro forces (as WEC-Sim): ``forceExcitation`` is applied with +,
``forceRadiationDamping``, ``forceAddedMass``, ``forceRestoring``, ``forceMorisonAndViscous`` and
``forceLinearDamping`` are *subtracted*:

    F_total = F_exc - F_rad - F_am - F_rest - F_mv - F_ld

Plugins (``model.plugins``) can contribute to any of these categories, see :class:`ForcePlugin`.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .hydro import ConvolutionRadiation, Excitation, StateSpaceRadiation, ramp
from .integrators import FIXED_STEP, integrate_fixed, integrate_variable
from .multibody import Joint, MultibodySystem, RigidBody, joint_primitives
from .rotations import axis_angle_to_rotmat, quat_to_rotmat, rotmat_to_axis_angle, rotmat_xyz_to_euler

CATS = ("exc", "rad", "am", "rest", "mv", "ld")


def _resolve_body(ref, bodies):
    """'world' | None -> -1 ; body object -> index ; 1-based int -> index ; 'body(2)' -> index."""
    if ref is None or (isinstance(ref, str) and ref.lower() in ("world", "global", "ground", "global reference frame")):
        return -1
    if isinstance(ref, (int, np.integer)):
        return int(ref) - 1
    if isinstance(ref, str) and ref.startswith("body("):
        return int(ref[5:-1]) - 1
    for i, b in enumerate(bodies):
        if b is ref:
            return i
    raise ValueError(f"cannot resolve body reference {ref!r}")


def _smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


def _hardstop_force(hs, q, qd, scale=1.0):
    """Simscape joint-limit spring/damper (coefficients ramp in over the transition width).

    ``scale`` converts the joint coordinate into the units of the limit parameters
    (1 for m, 180/pi for rad->deg). Returns the force/torque in coordinate units (N or N*m).
    """
    f = 0.0
    qq, qqd = q * scale, qd * scale
    if str(hs.get("upperLimitSpecify", "off")).lower() == "on":
        p = qq - hs["upperLimitBound"]
        if p > 0:
            s = _smoothstep(p / max(hs["upperLimitTransitionRegionWidth"], 1e-12))
            f += -s * (hs["upperLimitStiffness"] * p + hs["upperLimitDamping"] * qqd)
    if str(hs.get("lowerLimitSpecify", "off")).lower() == "on":
        p = hs["lowerLimitBound"] - qq
        if p > 0:
            s = _smoothstep(p / max(hs["lowerLimitTransitionRegionWidth"], 1e-12))
            f += s * (hs["lowerLimitStiffness"] * p - hs["lowerLimitDamping"] * qqd)
    return f * scale if scale != 1.0 else f


@dataclass
class Context:
    """Everything a force evaluation may need (also passed to plugins)."""
    t: float
    major: bool
    kin: object
    disp: np.ndarray          # (N,6) absolute CG position + ZYX angles (WEC-Sim 'disp')
    vel: np.ndarray           # (N,6) world-frame CG velocity [v; w]
    acc_delayed: np.ndarray   # (N,6) transport-delayed acceleration
    x: np.ndarray             # full state
    extra: dict = field(default_factory=dict)


class ForcePlugin:
    """Base class for additional force models (Morison, nonlinear hydro, QTF, cables, ...)."""

    def setup(self, model):  # noqa: D401
        pass

    def major_update(self, model, ctx: Context):
        pass

    def forces(self, model, ctx: Context):
        """Return iterable of (body_index, category, F6). category in CATS or 'ext'
        ('ext' = applied force not part of the logged hydro total, e.g. cables)."""
        return ()

    def outputs(self, model, ctx: Context) -> dict:
        return {}


class BodyModel:
    """Per-body hydro data prepared from bodyClass.hydroForce."""

    def __init__(self, idx, body, simu, waves_list, rad_mode):
        self.idx = idx
        self.body = body
        self.hydro = body.nonHydro == 0
        rho, g = simu.rho, simu.gravity
        self.g = g
        self.mass = float(body.mass)                     # nominal mass (gravity)
        iH = body.variableHydro["hydroForceIndexInitial"]
        hf = body._hf(iH) if body.hydroForce else None
        self.hf = hf
        if self.hydro:
            self.exc = Excitation(body, waves_list, simu, iH)
            self.Khs = np.asarray(hf.linearHydroRestCoef, float)[:6, :6]
            self.volume = hf.volume
            self.cb = np.asarray(hf.centerBuoyancy, float).ravel()
            self.cg_bem = np.asarray(hf.centerGravity, float).ravel()
            self.fDamping = np.asarray(hf.fDamping, float)
            self.fAddedMass = np.asarray(hf.fAddedMass, float)   # original (unadjusted)
            self.cic = self.ss = None
            if rad_mode == "convolution":
                self.cic = ConvolutionRadiation(hf.irkb, simu.cicTime, hf.irkb.shape[2])
            elif rad_mode == "statespace":
                ss = hf.ssRadf
                self.ss = StateSpaceRadiation(ss.A, ss.B, ss.C, ss.D)
            elif rad_mode == "fir":
                self.irkb = np.asarray(hf.irkb, float)
        else:
            self.exc = None
            self.Khs = np.zeros((6, 6))
            vol = body.volume if body.volume is not None else self.mass / rho
            self.volume = float(vol)
            self.cg_bem = np.asarray(body.centerGravity, float).ravel()
            cb = body.centerBuoyancy if body.centerBuoyancy is not None and np.size(body.centerBuoyancy) else body.centerGravity
            self.cb = np.asarray(cb, float).ravel()
        if hf is not None and hasattr(hf, "quadDrag"):
            self.quadDrag = np.asarray(hf.quadDrag, float)[:6, :6]
            self.linDamp = np.asarray(hf.linearDamping, float)[:6, :6]
        else:
            qd = body.quadDrag if isinstance(body.quadDrag, dict) else body.quadDrag[0]
            d = np.asarray(qd["drag"], float)
            self.quadDrag = d[:6, :6] if np.any(d) else np.diag(0.5 * rho * np.asarray(qd["cd"], float)
                                                                * np.asarray(qd["area"], float))[:6, :6]
            self.linDamp = np.asarray(body.linearDamping, float)[:6, :6]
        B = rho * g * self.volume
        self.netBuoy = np.zeros(6)
        self.netBuoy[2] = self.mass * g - B
        self.netBuoy[3:] = np.cross([0.0, 0.0, B], self.cb - self.cg_bem)


class WecSimModel:
    """Assembled time-domain model."""

    def __init__(self, simu, waves_list, bodies, constraints=None, ptos=None, moorings=None,
                 plugins=None):
        self.simu = simu
        self.waves_list = waves_list if isinstance(waves_list, (list, tuple)) else [waves_list]
        self.bodies = bodies
        self.constraints = list(constraints or [])
        self.ptos = list(ptos or [])
        self.moorings = list(moorings or [])
        self.plugins = list(plugins or [])
        wv = self.waves_list[0]
        if wv.type in ("noWave", "regular"):
            self.rad_mode = "constant"
        elif simu.stateSpace == 1:
            self.rad_mode = "statespace"
        elif getattr(simu, "FIR", 0) == 1:
            self.rad_mode = "fir"
        else:
            self.rad_mode = "convolution"
        self.b2b = simu.b2b == 1
        self.am_mode = getattr(simu, "addedMassMethod", "wecsim")
        nb = self.nb = len(bodies)
        self.hydro_idx = [i for i, b in enumerate(bodies) if b.nonHydro == 0]
        nh = self.nh = len(self.hydro_idx)
        self.bm = [BodyModel(i, b, simu, self.waves_list, self.rad_mode) for i, b in enumerate(bodies)]

        # ---------------------------------------------------- added-mass matrices (hydro bodies)
        # A_full (nh*6 x nh*6) world frame. Without b2b only diagonal blocks.
        Afull = np.zeros((6 * nh, 6 * nh))
        Bfull = np.zeros((6 * nh, 6 * nh))
        for k, i in enumerate(self.hydro_idx):
            m = self.bm[i]
            A, B = m.fAddedMass[:6], m.fDamping[:6]
            if self.b2b and A.shape[1] == 6 * nh:
                Afull[6 * k:6 * k + 6, :] = A
                Bfull[6 * k:6 * k + 6, :] = B
            else:
                Afull[6 * k:6 * k + 6, 6 * k:6 * k + 6] = A[:, :6]
                Bfull[6 * k:6 * k + 6, 6 * k:6 * k + 6] = B[:, :6]
        self.Afull, self.Bconst = Afull, Bfull
        sim_mass, sim_inertia = [], []
        self.dM_lumped = []          # per hydro body: (adjMass, rotational block) moved into the body
        Aadj = Afull.copy()
        for i, b in enumerate(bodies):
            I = b.inertia_matrix()
            m = float(b.mass)
            if i in self.hydro_idx and self.am_mode == "wecsim":
                k = self.hydro_idx.index(i)
                A = Afull[6 * k:6 * k + 6, 6 * k:6 * k + 6]
                adj = b.adjMassFactor * (A[0, 0] + A[1, 1] + A[2, 2])
                rot = np.zeros((3, 3))
                rot[np.diag_indices(3)] = np.diag(A)[3:]
                for (r, c) in ((0, 1), (0, 2), (1, 2)):
                    rot[r, c] = rot[c, r] = A[3 + r, 3 + c]
                m = m + adj
                I = I + rot
                blk = Aadj[6 * k:6 * k + 6, 6 * k:6 * k + 6]
                blk[0, 0] -= adj; blk[1, 1] -= adj; blk[2, 2] -= adj
                blk[3:, 3:] -= rot
                self.dM_lumped.append((adj, rot))
            elif i in self.hydro_idx:
                self.dM_lumped.append((0.0, np.zeros((3, 3))))
            sim_mass.append(m)
            sim_inertia.append(I)
        self.Aadj = Aadj  # residual applied on delayed acceleration (wecsim mode)

        # ------------------------------------------------------------------ multibody system
        rbs = []
        for i, b in enumerate(bodies):
            cg = np.asarray(b.centerGravity, float).ravel() + np.asarray(b.initial["displacement"], float)
            R0 = axis_angle_to_rotmat(b.initial.get("axis", [0, 1, 0]), float(b.initial.get("angle", 0.0)))
            rbs.append(RigidBody(b.name or f"body{i+1}", sim_mass[i], sim_inertia[i], cg, R0))
        joints = []
        self.joint_owner = []
        for kind, objs in (("constraint", self.constraints), ("pto", self.ptos)):
            for o in objs:
                o.setOrientation()
                if kind == "pto" and hasattr(o, "setPretension"):
                    o.setPretension()
                parent = _resolve_body(o.base, bodies)
                child = _resolve_body(o.follower, bodies)
                if child < 0:
                    raise ValueError(f"{kind} {o.name}: follower must be a body")
                loc = np.asarray(o.location, float) + np.asarray(o.initial["displacement"], float)
                jt = Joint(o.name, parent, child, loc, o.orientation["rotationMatrix"],
                           joint_primitives(o.jointType()))
                joints.append(jt)
                self.joint_owner.append((kind, o))
        self.mbs = MultibodySystem(rbs, joints)
        self.joint_kind = [o.jointType() for _, o in self.joint_owner]

        # -------------------------------------------------------------------------- state
        n = self.mbs.nq + self.mbs.nu
        self.ss_slices = [None] * nb
        if self.rad_mode == "statespace":
            for i in self.hydro_idx:
                self.ss_slices[i] = slice(n, n + self.bm[i].ss.n)
                n += self.bm[i].ss.n
        self.nx = n
        self.tdelay = 1e-7
        self._acc_buf = []
        self._fir_hist = None
        # ------------------------------------------------------------------------- moorings
        self.mooring_models = []
        for m in self.moorings:
            from ..mooring import make_mooring_model
            bi = _resolve_body(m.follower, bodies)
            if bi < 0:
                raise ValueError(f"mooring {m.name}: follower must be a body")
            m.setLoc()
            # body-fixed mooring point: starts at location + initial displacement
            p0 = np.asarray(m.location, float) + np.asarray(m.initial["displacement"], float)
            off = rbs[bi].R0.T @ (p0 - rbs[bi].cg0)
            self.mooring_models.append((bi, off, make_mooring_model(m, simu, self.waves_list[0])))
        for p in self.plugins:
            p.setup(self)

    # ======================================================================================
    def initial_state(self):
        q, u = self.mbs.initial_state()
        # initial joint extension targets
        for j, (kind, o) in enumerate(self.joint_owner):
            ext = getattr(o, "extension", None)
            if ext and ext.get("PositionTargetSpecify", 0):
                jt = self.mbs.joints[j]
                val = float(ext["PositionTargetValue"])
                kind_j = self.joint_kind[j]
                if kind_j in ("translational", "prismatic"):
                    q[jt.q_slice][0] = val
                elif kind_j in ("rotational", "revolute"):
                    q[jt.q_slice][0] = np.deg2rad(val)
        x = np.zeros(self.nx)
        x[:self.mbs.nq] = q
        x[self.mbs.nq:self.mbs.nq + self.mbs.nu] = u
        return x

    def _split(self, x):
        nq, nu = self.mbs.nq, self.mbs.nu
        return x[:nq], x[nq:nq + nu]

    def disp_vel(self, kin):
        nb = self.nb
        disp = np.zeros((nb, 6)); vel = np.zeros((nb, 6))
        for i in range(nb):
            disp[i, :3] = kin.r[i]
            disp[i, 3:] = rotmat_xyz_to_euler(kin.R[i])
            vel[i, :3] = kin.v[i]
            vel[i, 3:] = kin.w[i]
        return disp, vel

    # --------------------------------------------------------------------- delay buffer
    def delayed_acc(self, t):
        """Simulink Transport Delay (1e-7 s): linear inter/extrapolation of stored major-step accelerations."""
        buf = self._acc_buf
        td = t - self.tdelay
        if not buf or td < buf[0][0]:
            return np.zeros((self.nb, 6))
        if len(buf) == 1:
            return buf[0][1]
        k = len(buf) - 1
        while k > 1 and buf[k - 1][0] > td:
            k -= 1
        (t1, a1), (t2, a2) = buf[k - 1], buf[k]
        return a1 + (a2 - a1) * (td - t1) / (t2 - t1)

    # --------------------------------------------------------------------- PTO force laws
    def joint_forces(self, t, q, u):
        """Generalized forces from PTO internal mechanics, actuation and hard stops."""
        Q = np.zeros(self.mbs.nu)
        info = []
        for j, (kind, o) in enumerate(self.joint_owner):
            jt = self.mbs.joints[j]
            jk = self.joint_kind[j]
            qj, uj = q[jt.q_slice], u[jt.u_slice]
            internal = np.zeros(jt.nu)
            act = np.zeros(jt.nu)
            hs = np.zeros(jt.nu)
            if jk in ("translational", "prismatic"):
                if kind == "pto":
                    internal[0] = -o.stiffness * (qj[0] - o.equilibriumPosition) - o.damping * uj[0]
                hs[0] = _hardstop_force(o.hardStops, qj[0], uj[0])
            elif jk in ("rotational", "revolute"):
                if kind == "pto":
                    # WEC-Sim pitch theta = -q_joint; spring centre at theta = -equilibriumPosition [deg]
                    internal[0] = -o.stiffness * (qj[0] + np.deg2rad(o.equilibriumPosition)) - o.damping * uj[0]
                # limits act on the Simscape joint coordinate q_joint = -theta, in degrees
                hs[0] = -_hardstop_force(o.hardStops, -qj[0], -uj[0], scale=180.0 / np.pi)
            elif jt.rot_kind == "S" and kind == "pto":
                quat = qj[len(jt.lin_axes):len(jt.lin_axes) + 4]
                ax, ang = rotmat_to_axis_angle(quat_to_rotmat(quat))
                nl = len(jt.lin_axes)
                internal[nl:] = -o.stiffness * ax * ang - o.damping * uj[nl:]
            if kind == "pto" and getattr(o, "controller", None) is not None:
                fa = np.atleast_1d(np.asarray(o.controller(t, qj.copy(), uj.copy()), float))
                act[:fa.size] = fa
            Q[jt.u_slice] += internal + act + hs
            info.append((internal + hs, act))
        return Q, info

    # ======================================================================================
    def evaluate(self, t, x, major=False, log=False):
        q, u = self._split(x)
        kin = self.mbs.kinematics(q, u)
        disp, vel = self.disp_vel(kin)
        nb = self.nb
        acc_del = self.delayed_acc(t) if self.am_mode == "wecsim" else np.zeros((nb, 6))
        ctx = Context(t, major, kin, disp, vel, acc_del, x)
        comp = {c: np.zeros((nb, 6)) for c in CATS}
        F_ext = np.zeros((nb, 6))            # forces not part of the hydro total (mooring, cables...)
        xdot = np.zeros_like(x)
        vstack = vel[self.hydro_idx].ravel()
        astack = acc_del[self.hydro_idx].ravel()
        Frad_const = self.Bconst @ vstack if self.rad_mode == "constant" else None
        Fam = self.Aadj @ astack if self.am_mode == "wecsim" else None
        for k, i in enumerate(self.hydro_idx):
            m = self.bm[i]
            s6 = slice(6 * k, 6 * k + 6)
            comp["exc"][i] = m.exc(t)[:6]
            if self.rad_mode == "constant":
                comp["rad"][i] = Frad_const[s6]
            elif self.rad_mode == "convolution":
                comp["rad"][i] = m.cic.force(t)[:6]
            elif self.rad_mode == "statespace":
                vin = vstack if m.ss.B.shape[1] == 6 * self.nh else vel[i]
                xr = x[self.ss_slices[i]]
                comp["rad"][i] = m.ss.force(xr, vin)[:6]
                xdot[self.ss_slices[i]] = m.ss.deriv(xr, vin)
            elif self.rad_mode == "fir":
                comp["rad"][i] = self._fir_force[i]
            if Fam is not None:
                comp["am"][i] = Fam[s6]
            x_rel = disp[i].copy()
            x_rel[:3] -= m.cg_bem
            comp["rest"][i] = m.Khs @ x_rel + m.netBuoy
        for i, m in enumerate(self.bm):
            if not m.hydro:
                comp["rest"][i] = m.netBuoy
            v = vel[i]
            comp["mv"][i] = m.quadDrag @ (v * np.abs(v))
            comp["ld"][i] = m.linDamp @ v
        for p in self.plugins:
            for bi, cat, F6 in p.forces(self, ctx):
                if cat == "ext":
                    F_ext[bi] += F6
                else:
                    comp[cat][bi] += F6
        # moorings (force at body-fixed mooring point, World axes)
        moor_log = []
        for bi, off, mm in self.mooring_models:
            p = kin.r[bi] + kin.R[bi] @ off
            pose = np.concatenate([p, disp[bi, 3:]])
            vp = np.concatenate([kin.v[bi] + np.cross(kin.w[bi], p - kin.r[bi]), kin.w[bi]])
            Fm = np.asarray(mm.force(t, pose, vp), float)
            F_ext[bi, :3] += Fm[:3]
            F_ext[bi, 3:] += Fm[3:] + np.cross(p - kin.r[bi], Fm[:3])
            moor_log.append((pose, vp, Fm))
        Ftot = comp["exc"] - comp["rad"] - comp["am"] - comp["rest"] - comp["mv"] - comp["ld"]
        Q, jinfo = self.joint_forces(t, q, u)
        Mextra = None
        if self.am_mode == "implicit" and self.nh:
            Mextra = np.zeros((6 * nb, 6 * nb))
            idx = np.concatenate([np.arange(6 * i, 6 * i + 6) for i in self.hydro_idx])
            Mextra[np.ix_(idx, idx)] = self.Afull
        Fb = (Ftot + F_ext).ravel()
        udot, acc, Mb, gyro = self.mbs.accelerations(kin, Fb, Q, Mextra)
        xdot[:self.mbs.nq] = self.mbs.qdot(q, u)
        xdot[self.mbs.nq:self.mbs.nq + self.mbs.nu] = udot
        if not log:
            return xdot
        acc6 = acc.reshape(nb, 6)
        if self.am_mode == "implicit" and self.nh:
            comp["am"][self.hydro_idx] = (self.Afull @ acc6[self.hydro_idx].ravel()).reshape(-1, 6)
            Ftot = comp["exc"] - comp["rad"] - comp["am"] - comp["rest"] - comp["mv"] - comp["ld"]
        reac = self.mbs.joint_reactions(kin, acc, Fb, Mb, gyro)
        out = dict(t=t, disp=disp, vel=vel, acc=acc6, comp=comp, Ftot=Ftot, q=q.copy(), u=u.copy(),
                   udot=udot, reac=reac, jinfo=jinfo, moor=moor_log, kin=kin)
        for p in self.plugins:
            out.update(p.outputs(self, ctx))
        return xdot, out

    # --------------------------------------------------------------------------------------
    def deriv(self, t, x):
        return self.evaluate(t, x)

    def post_step(self, x):
        self.mbs.normalize(x[:self.mbs.nq])
        return x

    def major_update(self, t, x):
        """Discrete-state updates at a major step (before outputs are computed)."""
        q, u = self._split(x)
        kin = self.mbs.kinematics(q, u, want_jacobian=False)
        disp, vel = self.disp_vel(kin)
        vstack = vel[self.hydro_idx].ravel()
        if self.rad_mode == "convolution":
            for i in self.hydro_idx:
                m = self.bm[i]
                nv = m.cic.irkb.shape[2]
                m.cic.major_update(t, vstack if nv == 6 * self.nh else vel[i])
        elif self.rad_mode == "fir":
            self._fir_update(vel)
        ctx = Context(t, True, kin, disp, vel, self.delayed_acc(t), x)
        for p in self.plugins:
            p.major_update(self, ctx)
        for bi, off, mm in self.mooring_models:
            p = kin.r[bi] + kin.R[bi] @ off
            pose = np.concatenate([p, disp[bi, 3:]])
            vp = np.concatenate([kin.v[bi] + np.cross(kin.w[bi], p - kin.r[bi]), kin.w[bi]])
            mm.major_update(t, pose, vp)

    def _fir_update(self, vel):
        if self._fir_hist is None:
            self._fir_hist = {}
            self._fir_force = np.zeros((self.nb, 6))
        dtc = self.simu.cicDt
        for i in self.hydro_idx:
            m = self.bm[i]
            nv = m.irkb.shape[2]
            v = vel[self.hydro_idx].ravel() if nv == 6 * self.nh else vel[i]
            h = self._fir_hist.get(i)
            if h is None:
                h = np.zeros((m.irkb.shape[0], nv))
            h = np.roll(h, 1, axis=0); h[0] = v
            self._fir_hist[i] = h
            self._fir_force[i] = np.einsum("tij,tj->i", m.irkb, h)[:6] * dtc

    def output_hook(self, i, t, x, logs):
        """Called at every major step after major_update: log and push acceleration into the delay buffer."""
        _, out = self.evaluate(t, x, major=True, log=True)
        logs.append(out)
        self._acc_buf.append((t, out["acc"].copy()))
        if len(self._acc_buf) > 3:
            self._acc_buf.pop(0)

    # --------------------------------------------------------------------------------------
    def run(self):
        simu = self.simu
        x0 = self.initial_state()
        if self.rad_mode == "fir":
            self._fir_force = np.zeros((self.nb, 6))
        q0, u0 = self._split(x0)
        kin0 = self.mbs.kinematics(q0, u0, want_jacobian=False)
        disp0, _ = self.disp_vel(kin0)
        for bi, off, mm in self.mooring_models:
            p = kin0.r[bi] + kin0.R[bi] @ off
            mm.initialize(simu.startTime, np.concatenate([p, disp0[bi, 3:]]))
        logs = []
        cb = lambda i, t, x: self.output_hook(i, t, x, logs)  # noqa: E731
        if simu.solver in FIXED_STEP:
            n = int(round((simu.endTime - simu.startTime) / simu.dt))
            integrate_fixed(self, x0, simu.startTime, simu.dt, n, simu.solver, callback=cb)
        else:
            integrate_variable(self, x0, simu.startTime, simu.endTime, simu.dt, simu.solver,
                               max_step=simu.dt, callback=cb)
        for _, _, mm in self.mooring_models:
            mm.finalize()
        return logs
