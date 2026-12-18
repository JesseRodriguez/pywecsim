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

Plugin interface (summary)
--------------------------
* ``setup(model)`` once; ``major_update(model, ctx)`` at every major step before the outputs
  (discrete states, sample-and-hold); ``forces(model, ctx)`` at every evaluation (major output
  and RK stages); ``outputs(model, ctx) -> dict`` at logged major steps (keys ``body<i>_<name>``
  become ``output.bodies(i).<name>``).
* ``forces`` yields ``(body_index, category, F6)`` with category in ``CATS`` (hydro bus, logged)
  or ``'ext'`` (applied at the CG, not in forceTotal), or ``(joint_ref, 'joint', f_gen)`` to add a
  generalized force on a PTO/constraint joint (``joint_ref`` = 0-based joint index in
  ``model.joint_owner`` or the pto/constraint object). Joint forces are treated like
  ``pto.controller`` actuation: added to the joint's generalized forces and logged in
  ``forceActuation``.
* Continuous states: a plugin may set ``n_states > 0`` and implement
  ``initial_states(model) -> (n_states,)`` and ``state_derivative(model, ctx, xs) -> (n_states,)``.
  The solver allocates ``plugin.state_slice`` in the global state vector and integrates them with
  the multibody states; current values are available as ``ctx.plugin_states(plugin)`` (also
  ``ctx.extra['states'][plugin]``).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .hydro import ConvolutionRadiation, ConvolutionSurface, Excitation, StateSpaceRadiation, ramp
from .integrators import FIXED_STEP, integrate_fixed, integrate_variable
from .multibody import Joint, MultibodySystem, RigidBody, _cross, joint_primitives
from .rotations import axis_angle_to_rotmat, quat_to_rotmat, rotmat_to_axis_angle, rotmat_xyz_to_euler

CATS = ("exc", "rad", "am", "rest", "mv", "ld")


def _eul_xyz_rotmat(phi, theta, psi):
    """eulXYZ2RotMat.m: Rx(phi) Ry(theta) Rz(psi)."""
    ca, sa, cb, sb, cc, sc = np.cos(phi), np.sin(phi), np.cos(theta), np.sin(theta), np.cos(psi), np.sin(psi)
    return np.array([[cb * cc, -cb * sc, sb],
                     [ca * sc + sa * sb * cc, ca * cc - sa * sb * sc, -sa * cb],
                     [sa * sc - ca * sb * cc, sa * cc + ca * sb * sc, ca * cb]])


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

    def plugin_states(self, plugin):
        """Current continuous states of ``plugin`` (empty array if it has none)."""
        sl = getattr(plugin, "state_slice", None)
        return self.x[sl] if sl is not None else np.zeros(0)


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

    #: number of continuous states owned by the plugin (allocated by the solver)
    n_states = 0

    def initial_states(self, model):
        return np.zeros(self.n_states)

    def state_derivative(self, model, ctx: Context, xs):
        return np.zeros(self.n_states)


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
        # passive yaw (spec 2.9): kinematic/force yaw transforms around the linear hydro blocks
        self.yaw = self.hydro and int(body.yaw.get("option", 0)) == 1
        # full directional spectrum: excitation provided by core.advanced.FullDirExcitationPlugin
        self.fulldir = self.hydro and waves_list[0].type == "spectrumImportFullDir"
        # nonlinear hydro (spec 2.4): linear restoring replaced by the STL-based plugin force
        self.nonlinear = int(body.nonlinearHydro or 0)
        if self.hydro:
            exc_waves = waves_list if body.incidentWave is None else [body.incidentWave]   # setIncidentWave
            self.exc = Excitation(body, exc_waves, simu, iH)
            self.Khs = np.asarray(hf.linearHydroRestCoef, float)[:6, :6]
            self.volume = hf.volume
            self.cb = np.asarray(hf.centerBuoyancy, float).ravel()
            self.cg_bem = np.asarray(hf.centerGravity, float).ravel()
            self.fDamping = np.asarray(hf.fDamping, float)
            self.fAddedMass = np.asarray(hf.fAddedMass, float)   # original (unadjusted)
            self.cic = self.ss = None
            # flexible bodies (dof > 6, generalized body modes): the solver handles the rigid
            # 6x6 block; GBM rows/columns are added by core.advanced.GBMPlugin
            self.flex = int(body.dof) > 6
            irkb = np.asarray(hf.irkb, float) if hasattr(hf, "irkb") else None
            if self.flex and irkb is not None:
                if irkb.shape[2] != body.dof:
                    raise NotImplementedError("generalized body modes with simu.b2b are not supported")
                irkb = irkb[:, :6, :6]
            if rad_mode == "convolution":
                self.cic = ConvolutionRadiation(irkb, simu.cicTime, irkb.shape[2],
                                                getattr(simu, "cicExtrapolation", "pchip"))
            elif rad_mode == "statespace":
                if self.flex:
                    raise NotImplementedError("generalized body modes with state-space radiation are not supported")
                ss = hf.ssRadf
                self.ss = StateSpaceRadiation(ss.A, ss.B, ss.C, ss.D)
            elif rad_mode == "fir":
                self.irkb = irkb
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
        self.netBuoy = self._net_buoy(self.mass, self.volume, self.cb, self.cg_bem, rho, g)
        # ------------------------------------------------ variable hydrodynamics (spec 2.10)
        vh = body.variableHydro
        self.vh = self.hydro and int(vh.get("option", 0)) == 1
        if self.vh:
            if rad_mode in ("statespace", "fir"):
                raise NotImplementedError("variable hydro is only available with constant or convolution radiation")
            self.iH = self.iH_major = int(iH)
            #: pywecsim: user function f(t, disp6, vel6, previousIndex) -> 1-based hydroForceIndex
            #: (replaces the user's Simulink logic feeding Goto ``body<i>_hydroForceIndex``)
            self.index_fn = vh.get("hydroForceIndexFunction")
            self.sets = []
            for k in range(1, len(body.hydroData) + 1):
                h = body._hf(k)
                cbk = np.asarray(h.centerBuoyancy, float).ravel()
                cgk = np.asarray(h.centerGravity, float).ravel()
                mk = float(getattr(h, "mass", self.mass))
                self.sets.append(dict(
                    exc=Excitation(body, exc_waves, simu, k), Khs=np.asarray(h.linearHydroRestCoef, float)[:6, :6],
                    cg_bem=cgk, netBuoy=self._net_buoy(mk, float(h.volume), cbk, cgk, rho, g),
                    quadDrag=np.asarray(h.quadDrag, float)[:6, :6], linDamp=np.asarray(h.linearDamping, float)[:6, :6],
                    fDamping=np.asarray(h.fDamping, float), fAddedMass=np.asarray(h.fAddedMass, float),
                    irkb=np.asarray(h.irkb, float) if rad_mode == "convolution" else None))
            if rad_mode == "convolution":
                self.cic = ConvolutionSurface([st["irkb"] for st in self.sets], simu.cicTime,
                                              self.sets[0]["irkb"].shape[2], self.iH,
                                              getattr(simu, "cicExtrapolation", "pchip"))

    @staticmethod
    def _net_buoy(mass, volume, cb, cg, rho, g):
        B = rho * g * volume
        nb = np.zeros(6)
        nb[2] = mass * g - B
        nb[3:] = np.cross([0.0, 0.0, B], cb - cg)
        return nb

    def select(self, k):
        """Multiport switch on hydroForce.hf<k> (variable hydro)."""
        st = self.sets[k - 1]
        self.iH = k
        self.exc, self.Khs, self.cg_bem, self.netBuoy = st["exc"], st["Khs"], st["cg_bem"], st["netBuoy"]
        self.quadDrag, self.linDamp = st["quadDrag"], st["linDamp"]

    def current_index(self, t, disp_i, vel_i):
        if self.index_fn is None:
            return self.iH_major
        k = int(self.index_fn(t, disp_i.copy(), vel_i.copy(), self.iH_major))
        return min(max(k, 1), len(self.sets))


class WecSimModel:
    """Assembled time-domain model."""

    def __init__(self, simu, waves_list, bodies, constraints=None, ptos=None, moorings=None,
                 plugins=None, cables=None):
        self.simu = simu
        self.cables = list(cables or [])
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
        # variable hydro: per hydroForce set row blocks [B ; A_adj] (Simscape mass stays at the
        # initial set's adjusted mass, but each set's fAddedMass is reduced by its *own* lump)
        for k, i in enumerate(self.hydro_idx):
            m = self.bm[i]
            if not getattr(m, "vh", False):
                continue
            m.rows = []
            for st in m.sets:
                A, B = st["fAddedMass"][:6], st["fDamping"][:6]
                Arow = np.zeros((6, 6 * nh)); Brow = np.zeros((6, 6 * nh))
                if self.b2b and A.shape[1] == 6 * nh:
                    Arow[:], Brow[:] = A, B
                else:
                    Arow[:, 6 * k:6 * k + 6] = A[:, :6]; Brow[:, 6 * k:6 * k + 6] = B[:, :6]
                if self.am_mode == "wecsim":
                    blk = Arow[:, 6 * k:6 * k + 6]
                    adj = bodies[i].adjMassFactor * (blk[0, 0] + blk[1, 1] + blk[2, 2])
                    rot = np.zeros((3, 3)); rot[np.diag_indices(3)] = np.diag(blk)[3:]
                    for (r, c) in ((0, 1), (0, 2), (1, 2)):
                        rot[r, c] = rot[c, r] = blk[3 + r, 3 + c]
                    blk[0, 0] -= adj; blk[1, 1] -= adj; blk[2, 2] -= adj
                    blk[3:, 3:] -= rot
                m.rows.append((Brow, Arow))

        # ------------------------------------------------------------------ multibody system
        rbs = []
        for i, b in enumerate(bodies):
            cg = np.asarray(b.centerGravity, float).ravel() + np.asarray(b.initial["displacement"], float)
            R0 = axis_angle_to_rotmat(b.initial.get("axis", [0, 1, 0]), float(b.initial.get("angle", 0.0)))
            rbs.append(RigidBody(b.name or f"body{i+1}", sim_mass[i], sim_inertia[i], cg, R0))
        # cables (spec 5.3): two drag bodies per cable, appended after the WEC-Sim bodies
        self.cable_bodies = []
        for kc, cb in enumerate(self.cables):
            cb.preprocess(simu.rho, kc + 1)
            R0 = axis_angle_to_rotmat(cb.initial.get("axis", [0, 1, 0]), float(cb.initial.get("angle", 0.0)))
            ids = []
            for side in ("base", "follower"):
                cg = np.asarray(cb.__dict__[side]["centerGravity"], float) + np.asarray(cb.initial["displacement"], float)
                ids.append(len(rbs))
                rbs.append(RigidBody(f"{cb.name}_{side}DragBody", float(cb.mass), cb.inertia_matrix(), cg, R0))
            self.cable_bodies.append(tuple(ids))
        # plugin-provided rigid bodies + joints (e.g. the MOST wind turbine), appended last.
        # ``plugin.add_bodies(model, rbs)`` appends RigidBody objects to ``rbs`` and returns
        # [(Joint, owner)]; ``owner`` needs ``name``, ``jointType()`` and ``hardStops``.
        plugin_joints = []
        for p in self.plugins:
            if hasattr(p, "add_bodies"):
                plugin_joints += list(p.add_bodies(self, rbs))

        conns = {}
        for kind, objs in (("constraint", self.constraints), ("pto", self.ptos)):
            for k, o in enumerate(objs, start=1):
                conns[f"{kind}({k})"] = o
        self._virtual = {}

        def _conn_obj(ref):
            if isinstance(ref, str) and ref in conns:
                return conns[ref]
            for o in conns.values():
                if ref is o:
                    return o
            return None

        def resolve(ref, conn, role):
            for kc, cb in enumerate(self.cables):
                if ref is cb or (isinstance(ref, str) and ref == f"cable({kc + 1})"):
                    if conn is cb.base.get("object"):
                        return self.cable_bodies[kc][0]
                    if conn is cb.follower.get("object"):
                        return self.cable_bodies[kc][1]
                    # connection's F port -> cable B port (base drag body) and vice versa
                    return self.cable_bodies[kc][0] if role == "follower" else self.cable_bodies[kc][1]
            other = _conn_obj(ref)
            if other is not None:
                # joint-to-joint connection: a (nearly) massless intermediate frame shared by both
                key = frozenset((id(conn), id(other)))
                if key not in self._virtual:
                    loc = np.asarray(conn.location, float) + np.asarray(conn.initial["displacement"], float)
                    self._virtual[key] = len(rbs)
                    rbs.append(RigidBody(f"frame_{conn.name}_{other.name}", 1e-3, 1e-3 * np.eye(3), loc))
                return self._virtual[key]
            return _resolve_body(ref, bodies)

        all_joints, all_owner = [], []
        for kind, objs in (("constraint", self.constraints), ("pto", self.ptos)):
            for o in objs:
                o.setOrientation()
                if kind == "pto" and hasattr(o, "setPretension"):
                    o.setPretension()
                parent = resolve(o.base, o, "base")
                child = resolve(o.follower, o, "follower")
                if child < 0:
                    raise ValueError(f"{kind} {o.name}: follower must be a body")
                loc = np.asarray(o.location, float) + np.asarray(o.initial["displacement"], float)
                all_joints.append(Joint(o.name, parent, child, loc, o.orientation["rotationMatrix"],
                                        joint_primitives(o.jointType())))
                all_owner.append((kind, o))
        for kc, cb in enumerate(self.cables):
            ib, iff = self.cable_bodies[kc]
            loc = np.asarray(cb.location, float) + np.asarray(cb.initial["displacement"], float)
            all_joints.append(Joint(cb.name, ib, iff, loc, cb.orientation["rotationMatrix"],
                                    joint_primitives("translational")))
            all_owner.append(("cable", cb))
        for jt_p, owner_p in plugin_joints:
            all_joints.append(jt_p)
            all_owner.append(("plugin", owner_p))
        # spanning tree from the world along base->follower; extra inboard joints close loops
        placed, tree, cut = {-1}, [], []
        pending = list(range(len(all_joints)))
        progress = True
        while pending and progress:
            progress = False
            for j in list(pending):
                jt = all_joints[j]
                if jt.parent in placed:
                    pending.remove(j)
                    progress = True
                    if jt.child in placed:
                        cut.append(j)
                    else:
                        placed.add(jt.child)
                        tree.append(j)
        if pending:
            raise ValueError("constraints/PTOs do not connect every body to the world: "
                             + ", ".join(all_joints[j].name for j in pending))
        loose = [rb.name for i, rb in enumerate(rbs) if i not in placed]
        if loose:
            raise ValueError(f"bodies not connected to the world by any constraint/PTO: {loose}")
        self.nmb = len(rbs)
        joints = [all_joints[j] for j in tree]
        self.joint_owner = [all_owner[j] for j in tree]
        self.cut_owner = [all_owner[j] for j in cut]
        self.mbs = MultibodySystem(rbs, joints, cut_joints=[all_joints[j] for j in cut],
                                   baumgarte=(1.0 / (2 * simu.dt), 1.0 / (2 * simu.dt)))
        self.joint_kind = [o.jointType() for _, o in self.joint_owner]

        # -------------------------------------------------------------------------- state
        n = self.mbs.nq + self.mbs.nu
        self.ss_slices = [None] * nb
        if self.rad_mode == "statespace":
            for i in self.hydro_idx:
                self.ss_slices[i] = slice(n, n + self.bm[i].ss.n)
                n += self.bm[i].ss.n
        for p in self.plugins:
            ns = int(getattr(p, "n_states", 0) or 0)
            p.state_slice = slice(n, n + ns) if ns > 0 else None
            n += ns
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
        # 'Actuation Motion' PTOs start on their prescribed trajectory
        t0 = self.simu.startTime
        for j, (kind, o) in enumerate(self.joint_owner):
            if kind == "pto" and "actuation motion" in str(o.type).lower() and getattr(o, "motion", None):
                jt = self.mbs.joints[j]
                sign = -1.0 if self.joint_kind[j] in ("rotational", "revolute") else 1.0
                x_t, v_t, _ = (float(np.atleast_1d(z)[0]) for z in o.motion(t0))
                q[jt.q_slice.start] = sign * x_t
                u[jt.u_slice.start] = sign * v_t
        x = np.zeros(self.nx)
        x[:self.mbs.nq] = q
        x[self.mbs.nq:self.mbs.nq + self.mbs.nu] = u
        for p in self.plugins:
            if getattr(p, "state_slice", None) is not None:
                x[p.state_slice] = np.asarray(p.initial_states(self), float)
        for p in self.plugins:
            if hasattr(p, "adjust_initial_state"):      # e.g. initial joint speeds of plugin joints
                p.adjust_initial_state(self, x)
        return x

    def _joint_index(self, ref):
        if isinstance(ref, (int, np.integer)):
            return int(ref)
        for j, (_, o) in enumerate(self.joint_owner):
            if o is ref:
                return j
        for k, (_, o) in enumerate(getattr(self, "cut_owner", [])):
            if o is ref:
                return ("cut", k)
        raise ValueError(f"plugin joint force: unknown joint {ref!r}")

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

    # --------------------------------------------------------------------- passive yaw
    @staticmethod
    def yaw_rot(psi):
        """Rz(psi) used by kinYawTransform*/fYawTransforms.m."""
        c, s_ = np.cos(psi), np.sin(psi)
        return np.array([[c, -s_, 0.0], [s_, c, 0.0], [0.0, 0.0, 1.0]])

    def yaw_local(self, i, disp, vec_stack):
        """kinYawTransformNoB2B/B2B: rotate every 6-block of ``vec_stack`` by Rz(psi_i)^T."""
        if not self.bm[i].yaw:
            return vec_stack
        Rt = self.yaw_rot(disp[i, 5]).T
        v = vec_stack.reshape(-1, 3) @ Rt.T
        return v.ravel()

    def yaw_disp_local(self, i, disp):
        """dispLoc of kinYawTransform*: [Rz^T x ; rotMatXYZ2Eul(Rz^T eulXYZ2RotMat(phi,theta,psi))]."""
        d = disp[i].copy()
        if not self.bm[i].yaw:
            return d
        Rt = self.yaw_rot(d[5]).T
        out = np.empty(6)
        out[:3] = Rt @ d[:3]
        Rl = Rt @ _eul_xyz_rotmat(d[3], d[4], d[5])
        out[3] = np.arctan2(-Rl[1, 2], Rl[2, 2])
        out[4] = np.arcsin(np.clip(Rl[0, 2], -1.0, 1.0))
        out[5] = np.arctan2(-Rl[0, 1], Rl[0, 0])
        return out

    def yaw_global(self, i, disp, F6):
        """fYawTransforms.m: F_global = blkdiag(Rz, Rz) F_local (identity when yaw is off)."""
        if not self.bm[i].yaw:
            return F6
        R = self.yaw_rot(disp[i, 5])
        return np.concatenate([R @ F6[:3], R @ F6[3:6]])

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
    def joint_forces(self, t, q, u, extra=None):
        """Generalized forces from PTO internal mechanics, actuation and hard stops.

        ``extra``: {joint_index: f_gen} plugin actuation added to (and logged as) actuation."""
        Q = np.zeros(self.mbs.nu)
        info = []
        for j, (kind, o) in enumerate(self.joint_owner):
            jt = self.mbs.joints[j]
            jk = self.joint_kind[j]
            qj, uj = q[jt.q_slice], u[jt.u_slice]
            internal = np.zeros(jt.nu)
            act = np.zeros(jt.nu)
            hs = np.zeros(jt.nu)
            if kind == "cable":
                from ..objects.cable import calc_cable_tension
                act[0] = calc_cable_tension(o.stiffness, o.damping, o.cableLength, o.initialLength, qj[0], uj[0])
            elif jk in ("translational", "prismatic"):
                if kind == "pto":
                    internal[0] = -o.stiffness * (qj[0] - o.equilibriumPosition) - o.damping * uj[0]
                hs[0] = _hardstop_force(o.hardStops, qj[0], uj[0])
            elif jk in ("rotational", "revolute"):
                if kind == "pto":
                    # WEC-Sim pitch theta = -q_joint; spring centre at theta = -equilibriumPosition [deg]
                    internal[0] = -o.stiffness * (qj[0] + np.deg2rad(o.equilibriumPosition)) - o.damping * uj[0]
                # limits act on the Simscape joint coordinate q_joint = -theta, in degrees
                hs[0] = -_hardstop_force(o.hardStops, -qj[0], -uj[0], scale=180.0 / np.pi)
            elif jk == "universal":
                # Universal PTO: Rx & Ry revolutes, stiffness N*m/deg, damping N*m/(deg/s) (spec 4.5)
                if kind == "pto":
                    internal[:] = -(o.stiffness * np.rad2deg(qj) + o.damping * np.rad2deg(uj))
            elif jt.rot_kind == "S" and kind == "pto":
                quat = qj[len(jt.lin_axes):len(jt.lin_axes) + 4]
                ax, ang = rotmat_to_axis_angle(quat_to_rotmat(quat))
                nl = len(jt.lin_axes)
                internal[nl:] = -o.stiffness * ax * ang - o.damping * uj[nl:]
            if kind == "pto" and getattr(o, "controller", None) is not None:
                fa = np.atleast_1d(np.asarray(o.controller(t, qj.copy(), uj.copy()), float))
                act[:fa.size] = fa
            if extra and j in extra:
                fe = np.atleast_1d(np.asarray(extra[j], float))
                act[:fe.size] += fe
            Q[jt.u_slice] += internal + act + hs
            info.append((internal + hs, act))
        return Q, info

    def prescribed_motion(self, t, q, u):
        """'PTO Actuation Motion' blocks: ``pto.motion(t) -> (position, velocity, acceleration)``
        of the Simscape joint coordinate (as fed to the Simulink block; for rotational PTOs this is
        the joint angle about -Y, i.e. minus WEC-Sim pitch)."""
        rows, owners = [], []
        for j, (kind, o) in enumerate(self.joint_owner):
            if kind != "pto" or "actuation motion" not in str(o.type).lower():
                continue
            fn = getattr(o, "motion", None)
            if fn is None:
                raise ValueError(f"{o.name}: 'Actuation Motion' PTO needs pto.motion = f(t) -> (x, v, a)")
            x_t, v_t, a_t = (float(np.atleast_1d(z)[0]) for z in fn(t))
            jt = self.mbs.joints[j]
            sign = -1.0 if self.joint_kind[j] in ("rotational", "revolute") else 1.0
            iu, iq = jt.u_slice.start, jt.q_slice.start
            rows.append((iu, q[iq], u[iu], sign * x_t, sign * v_t, sign * a_t))
            owners.append((j, 0))
        return rows, owners

    # ======================================================================================
    def evaluate(self, t, x, major=False, log=False):
        q, u = self._split(x)
        kin = self.mbs.kinematics(q, u)
        disp, vel = self.disp_vel(kin)
        nb = self.nb
        acc_del = self.delayed_acc(t) if self.am_mode == "wecsim" else np.zeros((nb, 6))
        ctx = Context(t, major, kin, disp, vel, acc_del, x)
        ctx.extra["states"] = {p: x[p.state_slice] for p in self.plugins
                               if getattr(p, "state_slice", None) is not None}
        comp = {c: np.zeros((nb, 6)) for c in CATS}
        jextra = {}
        F_ext = np.zeros((self.nmb, 6))      # forces not part of the hydro total (mooring, cables...)
        xdot = np.zeros_like(x)
        for i in self.hydro_idx:
            m = self.bm[i]
            if m.vh:
                m.select(m.current_index(t, disp[i], vel[i]))
                if major:
                    m.iH_major = m.iH
        vstack = vel[self.hydro_idx].ravel()
        astack = acc_del[self.hydro_idx].ravel()
        any_yaw = any(self.bm[i].yaw or self.bm[i].vh for i in self.hydro_idx)
        Frad_const = self.Bconst @ vstack if self.rad_mode == "constant" and not any_yaw else None
        Fam = self.Aadj @ astack if self.am_mode == "wecsim" and not any_yaw else None
        for k, i in enumerate(self.hydro_idx):
            m = self.bm[i]
            s6 = slice(6 * k, 6 * k + 6)
            if m.yaw:
                vin = self.yaw_local(i, disp, vstack)
                ain = self.yaw_local(i, disp, astack)
                dloc = self.yaw_disp_local(i, disp)
            else:
                vin, ain, dloc = vstack, astack, disp[i]
            # linear excitation (passive-yaw excitation is provided by a plugin, already global)
            if not (m.yaw or m.fulldir):
                comp["exc"][i] = m.exc(t, disp[i])[:6]
            Frad = np.zeros(6)
            Brow, Arow = m.rows[m.iH - 1] if m.vh else (self.Bconst[s6], self.Aadj[s6])
            if self.rad_mode == "constant":
                Frad = Frad_const[s6] if Frad_const is not None else Brow @ vin
            elif self.rad_mode == "convolution":
                Frad = m.cic.force(t)[:6]
            elif self.rad_mode == "statespace":
                v_ss = vin if m.ss.B.shape[1] == 6 * self.nh else vin[s6]
                xr = x[self.ss_slices[i]]
                Frad = m.ss.force(xr, v_ss)[:6]
                xdot[self.ss_slices[i]] = m.ss.deriv(xr, v_ss)
            elif self.rad_mode == "fir":
                Frad = self._fir_force[i]
            Fam_i = np.zeros(6)
            if self.am_mode == "wecsim":
                Fam_i = Fam[s6] if Fam is not None else Arow @ ain
            if m.nonlinear == 0:
                x_rel = dloc.copy()
                x_rel[:3] -= m.cg_bem
                Frest = m.Khs @ x_rel + m.netBuoy
            else:
                Frest = np.zeros(6)
            if m.yaw:
                Frad = self.yaw_global(i, disp, Frad)
                Fam_i = self.yaw_global(i, disp, Fam_i)
                Frest = self.yaw_global(i, disp, Frest)
            comp["rad"][i] = Frad
            comp["am"][i] = Fam_i
            comp["rest"][i] = Frest
        for i, m in enumerate(self.bm):
            if not m.hydro:
                comp["rest"][i] = m.netBuoy
            v = vel[i]
            comp["mv"][i] = m.quadDrag @ (v * np.abs(v))
            comp["ld"][i] = m.linDamp @ v
        for p in self.plugins:
            for bi, cat, F6 in p.forces(self, ctx):
                if cat == "joint":
                    jj = self._joint_index(bi)
                    jextra[jj] = jextra.get(jj, 0.0) + np.asarray(F6, float)
                elif cat == "ext":
                    F_ext[bi] += F6
                else:
                    comp[cat][bi] += F6
        # moorings (force at body-fixed mooring point, World axes)
        moor_log = []
        for bi, off, mm in self.mooring_models:
            p = kin.r[bi] + kin.R[bi] @ off
            pose = np.concatenate([p, disp[bi, 3:]])
            vp = np.concatenate([kin.v[bi] + _cross(kin.w[bi], p - kin.r[bi]), kin.w[bi]])
            Fm = np.asarray(mm.force(t, pose, vp), float)
            F_ext[bi, :3] += Fm[:3]
            F_ext[bi, 3:] += Fm[3:] + _cross(p - kin.r[bi], Fm[:3])
            moor_log.append((pose, vp, Fm))
        Ftot = comp["exc"] - comp["rad"] - comp["am"] - comp["rest"] - comp["mv"] - comp["ld"]
        Q, jinfo = self.joint_forces(t, q, u, jextra)
        for p in self.plugins:
            if getattr(p, "state_slice", None) is not None:
                xdot[p.state_slice] = p.state_derivative(self, ctx, x[p.state_slice])
        Mextra = None
        if self.am_mode == "implicit" and self.nh:
            Mextra = np.zeros((6 * self.nmb, 6 * self.nmb))
            idx = np.concatenate([np.arange(6 * i, 6 * i + 6) for i in self.hydro_idx])
            Mextra[np.ix_(idx, idx)] = self.Afull
        # plugin added-mass matrices (``plugin.mass_matrix(model, ctx) -> [(body, 6x6 World)]``,
        # e.g. panel-wise Morison inertia): implicit, logged in forceAddedMass
        plugin_am = []
        for p in self.plugins:
            if hasattr(p, "mass_matrix"):
                for bi, M6 in p.mass_matrix(self, ctx):
                    if Mextra is None:
                        Mextra = np.zeros((6 * self.nmb, 6 * self.nmb))
                    Mextra[6 * bi:6 * bi + 6, 6 * bi:6 * bi + 6] += M6
                    plugin_am.append((bi, M6))
        Fb = np.zeros((self.nmb, 6))
        Fb[:nb] = Ftot + F_ext[:nb]
        for kc, cb in enumerate(self.cables):
            QD = np.asarray(cb.quadDrag["drag"], float); LD = np.asarray(cb.linearDamping, float)
            for j in self.cable_bodies[kc]:
                v6 = np.concatenate([kin.v[j], kin.w[j]])
                # drag body: F_total = -F_MV - F_LD (no excitation/radiation; neutrally buoyant)
                Fb[j] = -(QD @ (v6 * np.abs(v6))) - LD @ v6
        Fb[nb:] += F_ext[nb:]                # 'ext' plugin forces on non-WEC-Sim bodies
        cut_info = self.cut_joint_forces(t, kin, Fb, jextra)
        Fb = Fb.ravel()
        prescribed, presc_j = self.prescribed_motion(t, q, u)
        # plugin-prescribed joint coordinates: ``plugin.prescribed(model, t, q, u) -> rows``
        # (same row format); the constraint forces go back via ``plugin.prescribed_forces``
        presc_p = []
        for p in self.plugins:
            if hasattr(p, "prescribed"):
                rows = list(p.prescribed(self, t, q, u))
                presc_p.append((p, len(prescribed), len(rows)))
                prescribed = list(prescribed) + rows
        udot, acc, Mb, gyro = self.mbs.accelerations(kin, Fb, Q, Mextra, prescribed=prescribed)
        for p, i0, n_ in presc_p:
            if hasattr(p, "prescribed_forces"):
                p.prescribed_forces(self, list(self.mbs.last_prescribed_force[i0:i0 + n_]))
        for (j, r), f in zip(presc_j, self.mbs.last_prescribed_force):
            internal, act = jinfo[j]
            act = act.copy(); act[r] += f
            jinfo[j] = (internal, act)
        xdot[:self.mbs.nq] = self.mbs.qdot(q, u)
        xdot[self.mbs.nq:self.mbs.nq + self.mbs.nu] = udot
        if not log:
            return xdot
        acc6 = acc.reshape(-1, 6)[:nb]
        if self.am_mode == "implicit" and self.nh:
            comp["am"][self.hydro_idx] = (self.Afull @ acc6[self.hydro_idx].ravel()).reshape(-1, 6)
            Ftot = comp["exc"] - comp["rad"] - comp["am"] - comp["rest"] - comp["mv"] - comp["ld"]
        if plugin_am:
            for bi, M6 in plugin_am:
                comp["am"][bi] = comp["am"][bi] + M6 @ acc6[bi]
            Ftot = comp["exc"] - comp["rad"] - comp["am"] - comp["rest"] - comp["mv"] - comp["ld"]
        reac =self.mbs.joint_reactions(kin, acc, Fb, Mb, gyro)
        out = dict(t=t, disp=disp, vel=vel, acc=acc6, comp=comp, Ftot=Ftot, q=q.copy(), u=u.copy(),
                   udot=udot, reac=reac, jinfo=jinfo, moor=moor_log, kin=kin, cut=cut_info,
                   cut_wrench=[w.copy() for w in self.mbs.last_cut_wrench])
        for i in self.hydro_idx:
            if self.bm[i].vh:
                out[f"body{i+1}_hydroForceIndex"] = self.bm[i].iH
            if self.bm[i].yaw:
                out[f"body{i+1}_positionLocal"] = self.yaw_disp_local(i, disp)
                out[f"body{i+1}_velocityLocal"] = self.yaw_local(i, disp, vel[i])
                out[f"body{i+1}_accelerationLocal"] = self.yaw_local(i, disp, acc6[i])
        for p in self.plugins:
            ctx.extra.update(acc=acc, reac=reac)    # for plugin outputs (sensors, joint loads)
            out.update(p.outputs(self, ctx))
        return xdot, out

    def cut_joint_forces(self, t, kin, Fb, jextra=None):
        """PTO/hard-stop/actuation forces of loop-closing (cut) joints, applied as wrench pairs.

        Only 1-DOF translational/rotational joints carry a force law. Returns per cut joint
        (q, qd, f_internal, f_actuation) with q, qd the relative joint coordinate and rate.
        """
        info = []
        for k, (kind, o) in enumerate(self.cut_owner):
            jt = self.mbs.cut_joints[k]
            jk = o.jointType()
            rel = self.mbs.cut_relative(kin, k)
            if jk in ("translational", "prismatic"):
                ax = rel["RA"] @ jt.lin_axes[0]
                qv, qd = float(rel["d"] @ ax), float(rel["v_rel"] @ ax)
            elif jk in ("rotational", "revolute"):
                ax = rel["RA"] @ jt.rot_axes[0]
                Rrel = rel["RA"].T @ rel["RB"]
                a_loc = jt.rot_axes[0]
                qv = float(np.arctan2(a_loc @ np.array([Rrel[2, 1] - Rrel[1, 2], Rrel[0, 2] - Rrel[2, 0],
                                                         Rrel[1, 0] - Rrel[0, 1]]) / 2, (np.trace(Rrel) - 1) / 2))
                qd = float(rel["w_rel"] @ ax)
            else:
                info.append((0.0, 0.0, 0.0, 0.0))
                continue
            f_int = 0.0
            if kind == "pto":
                if jk in ("translational", "prismatic"):
                    f_int = -o.stiffness * (qv - o.equilibriumPosition) - o.damping * qd
                    f_int += _hardstop_force(o.hardStops, qv, qd)
                else:
                    f_int = -o.stiffness * (qv + np.deg2rad(o.equilibriumPosition)) - o.damping * qd
                    f_int += -_hardstop_force(o.hardStops, -qv, -qd, scale=180.0 / np.pi)
            else:
                if jk in ("translational", "prismatic"):
                    f_int = _hardstop_force(o.hardStops, qv, qd)
                else:
                    f_int = -_hardstop_force(o.hardStops, -qv, -qd, scale=180.0 / np.pi)
            f_act = 0.0
            if kind == "pto" and getattr(o, "controller", None) is not None:
                f_act = float(np.atleast_1d(o.controller(t, np.array([qv]), np.array([qd])))[0])
            if jextra and ("cut", k) in jextra:
                f_act += float(np.atleast_1d(jextra[("cut", k)])[0])
            f = f_int + f_act
            pB = rel["pB"]
            if jk in ("translational", "prismatic"):
                wF, wM = f * ax, np.zeros(3)
            else:
                wF, wM = np.zeros(3), f * ax
            ib, ia = jt.child, jt.parent
            Fb[ib, :3] += wF
            Fb[ib, 3:] += wM + _cross(pB - kin.r[ib], wF)
            if ia >= 0:
                Fb[ia, :3] -= wF
                Fb[ia, 3:] -= wM + _cross(pB - kin.r[ia], wF)
            info.append((qv, qd, f_int, f_act))
        return info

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
            for k, i in enumerate(self.hydro_idx):
                m = self.bm[i]
                nv = m.cic.irkb.shape[2]
                vin = self.yaw_local(i, disp, vstack)
                vin = vin if nv == 6 * self.nh else vin[6 * k:6 * k + 6]
                if m.vh:
                    m.cic.major_update(t, vin, m.current_index(t, disp[i], vel[i]))
                else:
                    m.cic.major_update(t, vin)
        elif self.rad_mode == "fir":
            self._fir_update(vel, disp)
        ctx = Context(t, True, kin, disp, vel, self.delayed_acc(t), x)
        for p in self.plugins:
            p.major_update(self, ctx)
        for bi, off, mm in self.mooring_models:
            p = kin.r[bi] + kin.R[bi] @ off
            pose = np.concatenate([p, disp[bi, 3:]])
            vp = np.concatenate([kin.v[bi] + _cross(kin.w[bi], p - kin.r[bi]), kin.w[bi]])
            mm.major_update(t, pose, vp)

    def _fir_update(self, vel, disp=None):
        if self._fir_hist is None:
            self._fir_hist = {}
            self._fir_force = np.zeros((self.nb, 6))
        dtc = self.simu.cicDt
        for i in self.hydro_idx:
            m = self.bm[i]
            nv = m.irkb.shape[2]
            k = self.hydro_idx.index(i)
            vs = vel[self.hydro_idx].ravel()
            if disp is not None:
                vs = self.yaw_local(i, disp, vs)
            v = vs if nv == 6 * self.nh else vs[6 * k:6 * k + 6]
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
