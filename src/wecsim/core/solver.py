"""Time-domain WEC-Sim model: assembles bodies, hydro forces, PTOs, constraints, moorings and
integrates the equations of motion (replaces the Simulink model + Simscape Multibody).
"""
from __future__ import annotations

import numpy as np

from .hydro import ConvolutionRadiation, Excitation, StateSpaceRadiation
from .integrators import FIXED_STEP, integrate_fixed, integrate_variable
from .multibody import Joint, MultibodySystem, RigidBody, joint_primitives
from .rotations import rotmat_xyz_to_euler


def _resolve_body(ref, bodies):
    """'world' | None -> -1 ; body object -> index ; 1-based int -> index ; 'body(2)' -> index."""
    if ref is None or (isinstance(ref, str) and ref.lower() in ("world", "global", "ground")):
        return -1
    if isinstance(ref, (int, np.integer)):
        return int(ref) - 1
    if isinstance(ref, str) and ref.startswith("body("):
        return int(ref[5:-1]) - 1
    for i, b in enumerate(bodies):
        if b is ref:
            return i
    raise ValueError(f"cannot resolve body reference {ref!r}")


class BodyForces:
    """Per-body hydrodynamic force bookkeeping."""

    def __init__(self, idx, body, simu, waves_list, rad_mode):
        self.idx = idx
        self.body = body
        self.hydro = body.nonHydro == 0
        self.dof = 6
        iH = body.variableHydro["hydroForceIndexInitial"]
        hf = body._hf(iH) if (self.hydro or body.hydroForce) else None
        self.hf = hf
        rho, g = simu.rho, simu.gravity
        self.g = g
        self.mass = float(body.mass)
        if self.hydro:
            self.exc = Excitation(body, waves_list, simu, iH)
            self.Khs = np.asarray(hf.linearHydroRestCoef, float)[:6, :6]
            self.volume = hf.volume
            self.cb = np.asarray(hf.centerBuoyancy, float)
            self.cg = np.asarray(hf.centerGravity, float)
            self.buoyancy = rho * g * self.volume
            self.rad_mode = rad_mode
            self.fDamping = np.asarray(hf.fDamping, float)
            self.fAddedMass = np.asarray(hf.fAddedMass, float)
            if rad_mode == "convolution":
                self.cic = ConvolutionRadiation(hf.irkb, simu.cicTime, hf.irkb.shape[2])
            elif rad_mode == "statespace":
                ss = hf.ssRadf
                self.ss = StateSpaceRadiation(ss.A, ss.B, ss.C, ss.D)
        else:
            self.exc = None
            self.Khs = np.zeros((6, 6))
            self.buoyancy = 0.0
            self.cb = self.cg = None
            self.rad_mode = None
            self.fAddedMass = None
        if hf is not None and hasattr(hf, "quadDrag"):
            self.quadDrag = np.asarray(hf.quadDrag, float)[:6, :6]
            self.linDamp = np.asarray(hf.linearDamping, float)[:6, :6]
        else:
            self.quadDrag = np.zeros((6, 6))
            self.linDamp = np.asarray(body.linearDamping, float)[:6, :6]


class WecSimModel:
    """Assembled model. Build with :func:`build_model`, run with :meth:`run`."""

    def __init__(self, simu, waves_list, bodies, constraints, ptos, moorings):
        self.simu = simu
        self.waves_list = waves_list
        self.bodies = bodies
        self.constraints = constraints or []
        self.ptos = ptos or []
        self.moorings = moorings or []
        wv = waves_list[0]
        typeNum = getattr(wv, "typeNum", None)
        if wv.type in ("noWave", "regular"):
            self.rad_mode = "constant"
        elif simu.stateSpace == 1:
            self.rad_mode = "statespace"
        else:
            self.rad_mode = "convolution"
        self.b2b = simu.b2b == 1
        nb = len(bodies)
        self.nb = nb
        # ------------------------------------------------------------------ multibody system
        self.am_mode = getattr(simu, "addedMassMethod", "wecsim")
        rbs = []
        for i, b in enumerate(bodies):
            cg = np.asarray(b.centerGravity, float).ravel() + np.asarray(b.initial["displacement"], float)
            rbs.append(RigidBody(b.name or f"body{i+1}", float(b.mass), b.inertia_matrix(), cg))
        joints = []
        self.joint_owner = []
        for kind, objs in (("constraint", self.constraints), ("pto", self.ptos)):
            for o in objs:
                o.setOrientation()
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
        self.forces = [BodyForces(i, b, simu, waves_list, self.rad_mode) for i, b in enumerate(bodies)]
        # added-mass coupling matrix (world frame, 6N x 6N)
        self.Madd = np.zeros((6 * nb, 6 * nb))
        for i, f in enumerate(self.forces):
            if f.fAddedMass is None:
                continue
            A = f.fAddedMass
            if A.shape[1] == 6 * nb and self.b2b:
                self.Madd[6 * i:6 * i + 6, :] = A[:6, :]
            else:
                self.Madd[6 * i:6 * i + 6, 6 * i:6 * i + 6] = A[:6, :6]
        self.Mres = np.zeros((6 * nb, 6 * nb))
        if self.am_mode == "wecsim":
            # WEC-Sim (bodyClass.adjustMassMatrix): move dM into the body mass, keep the rest as an
            # explicit force on the transport-delayed (1e-7 s) acceleration.
            dM = np.zeros((6 * nb, 6 * nb))
            for i, (f, b) in enumerate(zip(self.forces, bodies)):
                if f.fAddedMass is None:
                    continue
                c0 = 6 * i if self.Madd[6 * i:6 * i + 6].shape[1] == 6 * nb else 6 * i
                A = self.Madd[6 * i:6 * i + 6, c0:c0 + 6]
                Y = (A[0, 0] + A[1, 1] + A[2, 2]) * b.adjMassFactor
                d = np.zeros((6, 6))
                d[0, 0] = d[1, 1] = d[2, 2] = Y
                d[3, 3], d[4, 4], d[5, 5] = A[3, 3], A[4, 4], A[5, 5]
                d[3, 4] = d[4, 3] = A[3, 4]
                d[3, 5] = d[5, 3] = A[3, 5]
                d[4, 5] = d[5, 4] = A[4, 5]
                dM[6 * i:6 * i + 6, 6 * i:6 * i + 6] = d
            self.Mres = self.Madd - dM
            self.Madd = dM
        self.tdelay = 1e-7
        self._acc_buf = []  # [(t, acc6N)] stored at major steps (Simulink Transport Delay buffer)
        self.Bconst = np.zeros((6 * nb, 6 * nb))
        if self.rad_mode == "constant":
            for i, f in enumerate(self.forces):
                if not f.hydro:
                    continue
                B = f.fDamping
                if B.shape[1] == 6 * nb and self.b2b:
                    self.Bconst[6 * i:6 * i + 6, :] = B[:6, :]
                else:
                    self.Bconst[6 * i:6 * i + 6, 6 * i:6 * i + 6] = B[:6, :6]
        # state-space radiation states
        self.ss_slices = []
        n = self.mbs.nq + self.mbs.nu
        for f in self.forces:
            if f.hydro and self.rad_mode == "statespace":
                self.ss_slices.append(slice(n, n + f.ss.n))
                n += f.ss.n
            else:
                self.ss_slices.append(None)
        self.nx = n
        # mooring models
        self.mooring_models = []
        if self.moorings:
            from ..mooring import make_mooring_model
            for m in self.moorings:
                bi = _resolve_body(m.follower, bodies)
                self.mooring_models.append((bi, make_mooring_model(m, simu, waves_list[0])))
        self._log = None

    # ------------------------------------------------------------------------------------
    def initial_state(self):
        q, u = self.mbs.initial_state()
        x = np.zeros(self.nx)
        x[:self.mbs.nq] = q
        x[self.mbs.nq:self.mbs.nq + self.mbs.nu] = u
        return x

    def _split(self, x):
        nq, nu = self.mbs.nq, self.mbs.nu
        return x[:nq], x[nq:nq + nu]

    def body_motion(self, kin):
        """Displacement (6N) from reference and velocity (6N), WEC-Sim DOF order."""
        nb = self.nb
        X = np.zeros(6 * nb)
        V = np.zeros(6 * nb)
        for i, rb in enumerate(self.mbs.bodies):
            X[6 * i:6 * i + 3] = kin.r[i] - rb.cg0
            X[6 * i + 3:6 * i + 6] = rotmat_xyz_to_euler(kin.R[i] @ rb.R0.T)
            V[6 * i:6 * i + 3] = kin.v[i]
            V[6 * i + 3:6 * i + 6] = kin.w[i]
        return X, V

    def evaluate(self, t, x, log=False):
        q, u = self._split(x)
        kin = self.mbs.kinematics(q, u)
        X, V = self.body_motion(kin)
        nb = self.nb
        F = np.zeros(6 * nb)
        comp = {} if log else None
        xdot_ss = []
        Fexc_all = np.zeros(6 * nb); Frad_all = np.zeros(6 * nb); Fres_all = np.zeros(6 * nb)
        Fvisc_all = np.zeros(6 * nb); Flin_all = np.zeros(6 * nb); Fmoor_all = np.zeros(6 * nb)
        Fgrav_all = np.zeros(6 * nb)
        # radiation (constant coefficient) coupling
        Frad_const = -self.Bconst @ V if self.rad_mode == "constant" else None
        for i, f in enumerate(self.forces):
            s = slice(6 * i, 6 * i + 6)
            Xi, Vi = X[s], V[s]
            Fg = np.zeros(6)
            Fg[2] = -f.mass * f.g
            if f.hydro:
                Fexc = f.exc(t)[:6]
                if self.rad_mode == "constant":
                    Frad = Frad_const[s]
                elif self.rad_mode == "convolution":
                    Frad = -f.cic.force(t)[:6]
                else:
                    vin = V if (self.b2b and f.ss.B.shape[1] == 6 * nb) else Vi
                    xr = x[self.ss_slices[i]]
                    Frad = -f.ss.force(xr, vin)[:6]
                    xdot_ss.append((self.ss_slices[i], f.ss.deriv(xr, vin)))
                # hydrostatic restoring + buoyancy (gravity applied separately)
                Fres = -f.Khs @ Xi
                Fres[2] += f.buoyancy
                d = f.cb - f.cg
                Fres[3:] += np.cross(d, np.array([0.0, 0.0, f.buoyancy]))
            else:
                Fexc = np.zeros(6); Frad = np.zeros(6); Fres = np.zeros(6)
            Fvisc = -(f.quadDrag @ (np.abs(Vi) * Vi))
            Flin = -(f.linDamp @ Vi)
            F[s] = Fexc + Frad + Fres + Fvisc + Flin + Fg
            Fexc_all[s] = Fexc; Frad_all[s] = Frad; Fres_all[s] = Fres
            Fvisc_all[s] = Fvisc; Flin_all[s] = Flin; Fgrav_all[s] = Fg
        # moorings (applied at mooring location on follower body)
        for bi, mm in self.mooring_models:
            Fm = mm.force(t, X[6 * bi:6 * bi + 6], V[6 * bi:6 * bi + 6])
            F[6 * bi:6 * bi + 6] += Fm
            Fmoor_all[6 * bi:6 * bi + 6] += Fm
        # PTO generalized forces
        Q = np.zeros(self.mbs.nu)
        pto_data = []
        for j, (kind, o) in enumerate(self.joint_owner):
            if kind != "pto":
                continue
            jt = self.mbs.joints[j]
            qj, uj = q[jt.q_slice], u[jt.u_slice]
            if jt.rot_kind == "S":
                raise NotImplementedError("spherical PTO force law")
            if o.controller is not None:
                fj = np.atleast_1d(o.controller(t, qj.copy(), uj.copy())).astype(float)
            else:
                fj = -np.asarray(o.stiffness, float) * (qj - o.equilibriumPosition) - np.asarray(o.damping, float) * uj
            Q[jt.u_slice] += fj
            pto_data.append((j, qj, uj, fj))
        Madd = self.Madd
        Fam_res = np.zeros(6 * nb)
        if self.am_mode == "wecsim":
            a_del = self.delayed_acc(t)
            Fam_res = -(self.Mres @ a_del)
            F = F + Fam_res
        udot, acc, Mb, gyro = self.mbs.accelerations(kin, F, Q, Madd)
        xdot = np.zeros_like(x)
        xdot[:self.mbs.nq] = self.mbs.qdot(q, u)
        xdot[self.mbs.nq:self.mbs.nq + self.mbs.nu] = udot
        for sl, d in xdot_ss:
            xdot[sl] = d
        if log:
            Fam = -(Madd @ acc) + Fam_res
            reac = self.mbs.joint_reactions(kin, acc, F, Mb, gyro)
            comp = dict(X=X, V=V, A=acc, Fexc=Fexc_all, Frad=Frad_all, Fam=Fam, Fres=Fres_all + Fgrav_all,
                        Fvisc=Fvisc_all, Flin=Flin_all, Fmoor=Fmoor_all, kin=kin, reac=reac,
                        pto=pto_data, q=q, u=u, udot=udot)
            return xdot, comp
        return xdot

    def delayed_acc(self, t):
        """Simulink Transport Delay output a(t - 1e-7): linear inter/extrapolation of the buffer."""
        buf = self._acc_buf
        td = t - self.tdelay
        if not buf or td < buf[0][0]:
            return np.zeros(6 * self.nb)
        if len(buf) == 1:
            return buf[0][1]
        (t1, a1), (t2, a2) = buf[-2], buf[-1]
        if td <= t1:
            # look back further (only happens for variable-step solvers)
            for k in range(len(buf) - 2, 0, -1):
                if buf[k - 1][0] <= td:
                    (t1, a1), (t2, a2) = buf[k - 1], buf[k]
                    break
        return a1 + (a2 - a1) * (td - t1) / (t2 - t1)

    # ------------------------------------------------------------------------------------
    def deriv(self, t, x):
        return self.evaluate(t, x)

    def post_step(self, x):
        self.mbs.normalize(x[:self.mbs.nq])
        return x

    def major_update(self, t, x):
        if self.rad_mode == "convolution" or self.mooring_models:
            q, u = self._split(x)
            kin = self.mbs.kinematics(q, u, want_jacobian=False)
            X, V = self.body_motion(kin)
            if self.rad_mode == "convolution":
                for i, f in enumerate(self.forces):
                    if f.hydro:
                        vin = V if (self.b2b and f.cic.irkb.shape[2] == 6 * self.nb) else V[6 * i:6 * i + 6]
                        f.cic.major_update(t, vin[:f.cic.irkb.shape[2]])
            for bi, mm in self.mooring_models:
                mm.major_update(t, X[6 * bi:6 * bi + 6], V[6 * bi:6 * bi + 6])

    # ------------------------------------------------------------------------------------
    def run(self):
        simu = self.simu
        x0 = self.initial_state()
        for bi, mm in self.mooring_models:
            mm.initialize(simu.startTime, np.zeros(6))
        logs = []

        def cb(i, t, x):
            _, comp = self.evaluate(t, x, log=True)
            comp["t"] = t
            logs.append(comp)
            self._acc_buf.append((t, comp["A"].copy()))
            if len(self._acc_buf) > 4:
                self._acc_buf.pop(0)

        if simu.solver in FIXED_STEP:
            n = int(round((simu.endTime - simu.startTime) / simu.dt))
            X = integrate_fixed(self, x0, simu.startTime, simu.dt, n, simu.solver, callback=cb)
        else:
            X = integrate_variable(self, x0, simu.startTime, simu.endTime, simu.dtOut, simu.solver,
                                   max_step=simu.dt, callback=cb)
        for bi, mm in self.mooring_models:
            mm.finalize()
        return X, logs
