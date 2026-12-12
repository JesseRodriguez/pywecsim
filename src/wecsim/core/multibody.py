"""Minimal-coordinate rigid multibody engine (replaces Simscape Multibody for WEC-Sim models).

Bodies form a kinematic tree rooted at the world frame. Each non-root body has exactly one
inboard joint (a WEC-Sim constraint or PTO). A joint is a chain of primitives expressed in the
joint frame fixed on the parent at the reference configuration:

* ``('P', axis)``   prismatic along ``axis`` (joint-frame unit vector)
* ``('R', axis)``   revolute about ``axis``
* ``('S',)``        spherical (3 generalized speeds = relative angular velocity in the parent
                    joint frame; orientation carried by a unit quaternion)

Primitives are applied in the order prismatics -> revolutes/spherical (Simscape's Cartesian +
rotational joint ordering), so rotations always happen about the (translated) joint origin.

Per-body velocity convention is WEC-Sim's DOF order ``[vx vy vz wx wy wz]`` at the body centre of
gravity, expressed in the world frame.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .rotations import axis_angle_to_rotmat, quat_derivative_space, quat_to_rotmat, skew


def _cross(a, b):
    """3-vector cross product without np.cross's per-call overhead (hot path)."""
    a0, a1, a2 = a[0], a[1], a[2]
    b0, b1, b2 = b[0], b[1], b[2]
    return np.array([a1 * b2 - a2 * b1, a2 * b0 - a0 * b2, a0 * b1 - a1 * b0])

# --------------------------------------------------------------------------------------------
# Joint type library (WEC-Sim constraint / PTO blocks)
# --------------------------------------------------------------------------------------------
_X, _Y, _Z = np.eye(3)

JOINT_LIBRARY: dict[str, list[tuple]] = {
    "fixed": [],
    "rigid": [],
    "translational": [("P", _Z)],
    "prismatic": [("P", _Z)],
    "rotational": [("R", _Y)],
    "revolute": [("R", _Y)],
    "floatingsurgeheavepitch": [("P", _X), ("P", _Z), ("R", _Y)],
    "floating3dof": [("P", _X), ("P", _Z), ("R", _Y)],
    "floating6dof": [("P", _X), ("P", _Y), ("P", _Z), ("S",)],
    "floating": [("P", _X), ("P", _Y), ("P", _Z), ("S",)],
    "spherical": [("S",)],
    "gimbal": [("S",)],
    "heave": [("P", _Z)],
    "pitch": [("R", _Y)],
    "cylindrical": [("P", _Z), ("R", _Z)],
    "coaxial": [("P", _Z), ("R", _Z)],
    "universal": [("R", _X), ("R", _Y)],
    "planar": [("P", _X), ("P", _Y), ("R", _Z)],
}


def joint_primitives(jtype: str):
    key = jtype.lower().replace(" ", "").replace("-", "").replace("_", "").replace("(", "").replace(")", "")
    if key not in JOINT_LIBRARY:
        raise ValueError(f"Unknown joint type {jtype!r}. Known: {sorted(JOINT_LIBRARY)}")
    return JOINT_LIBRARY[key]


@dataclass
class RigidBody:
    name: str
    mass: float
    inertia: np.ndarray  # 3x3 about CG, body frame (aligned with world at reference config)
    cg0: np.ndarray      # reference CG position (world)
    R0: np.ndarray = field(default_factory=lambda: np.eye(3))  # reference orientation


@dataclass
class Joint:
    name: str
    parent: int          # body index, -1 = world
    child: int
    location: np.ndarray  # joint origin at reference config (world)
    R_joint: np.ndarray   # joint frame axes as columns (world, reference config)
    prims: list
    # filled by MultibodySystem
    q_slice: slice = slice(0, 0)
    u_slice: slice = slice(0, 0)
    n_lin: int = 0
    rot_kind: str | None = None  # None | 'R' | 'S'
    rot_axes: list = field(default_factory=list)
    lin_axes: list = field(default_factory=list)
    quat_index: int | None = None  # start index of quaternion within q

    def __post_init__(self):
        self.location = np.asarray(self.location, float)
        self.R_joint = np.asarray(self.R_joint, float)
        self.lin_axes = [np.asarray(p[1], float) for p in self.prims if p[0] == "P"]
        rots = [p for p in self.prims if p[0] in ("R", "S")]
        if any(p[0] == "S" for p in rots):
            if len(rots) != 1:
                raise ValueError("spherical primitive cannot be combined with revolutes")
            self.rot_kind = "S"
        elif rots:
            self.rot_kind = "R"
            self.rot_axes = [np.asarray(p[1], float) for p in rots]
        # order check: prismatic before rotations
        seen_rot = False
        for p in self.prims:
            if p[0] in ("R", "S"):
                seen_rot = True
            elif seen_rot:
                raise ValueError("prismatic primitives must precede rotational ones")

    @property
    def nq(self):
        n = len(self.lin_axes)
        if self.rot_kind == "S":
            n += 4
        elif self.rot_kind == "R":
            n += len(self.rot_axes)
        return n

    @property
    def nu(self):
        n = len(self.lin_axes)
        if self.rot_kind == "S":
            n += 3
        elif self.rot_kind == "R":
            n += len(self.rot_axes)
        return n


@dataclass
class Kinematics:
    r: np.ndarray       # (N,3) CG positions
    R: np.ndarray       # (N,3,3) orientations
    v: np.ndarray       # (N,3) CG velocity
    w: np.ndarray       # (N,3) angular velocity
    J: np.ndarray       # (6N, nu) velocity Jacobian, body blocks [v; w]
    bias: np.ndarray    # (6N,) J̇ u (acceleration with udot = 0)
    joint_origin: np.ndarray  # (Nj,3) current joint (child-side) origins
    joint_R: np.ndarray       # (Nj,3,3) current child joint frames


class MultibodySystem:
    """Tree multibody system with minimal coordinates.

    State layout: ``q`` (positions, quaternions for spherical primitives) and ``u`` (speeds).
    """

    def __init__(self, bodies: list[RigidBody], joints: list[Joint]):
        self.bodies = bodies
        self.joints = joints
        self.N = len(bodies)
        inboard = {}
        for j, jt in enumerate(joints):
            if jt.child in inboard:
                raise ValueError(
                    f"body {bodies[jt.child].name!r} has more than one inboard joint "
                    "(closed kinematic loops are not supported)")
            inboard[jt.child] = j
        missing = [b.name for i, b in enumerate(bodies) if i not in inboard]
        if missing:
            raise ValueError(f"bodies without a constraint/PTO connecting them: {missing}")
        self.inboard = inboard
        # topological ordering of joints (parents first)
        order, placed = [], {-1}
        remaining = list(range(len(joints)))
        while remaining:
            progress = False
            for j in list(remaining):
                if joints[j].parent in placed:
                    order.append(j)
                    placed.add(joints[j].child)
                    remaining.remove(j)
                    progress = True
            if not progress:
                raise ValueError("joint graph is not a tree rooted at the world (loop or disconnected)")
        self.order = order
        # assign coordinate slices
        iq = iu = 0
        for j in order:
            jt = joints[j]
            jt.q_slice = slice(iq, iq + jt.nq)
            jt.u_slice = slice(iu, iu + jt.nu)
            if jt.rot_kind == "S":
                jt.quat_index = iq + len(jt.lin_axes)
            iq += jt.nq
            iu += jt.nu
        self.nq, self.nu = iq, iu
        # descendants of each body (for Jacobian columns)
        children = {i: [] for i in range(-1, self.N)}
        for jt in joints:
            children[jt.parent].append(jt.child)
        self.subtree = {}
        for b in range(self.N):
            stack, out = [b], []
            while stack:
                x = stack.pop()
                out.append(x)
                stack.extend(children[x])
            self.subtree[b] = out
        # constant offsets: child joint frame -> body CG / orientation at reference config
        self._off_r = {}
        self._off_R = {}
        for jt in joints:
            b = bodies[jt.child]
            self._off_r[jt.child] = jt.R_joint.T @ (np.asarray(b.cg0, float) - jt.location)
            self._off_R[jt.child] = jt.R_joint.T @ np.asarray(b.R0, float)
        # parent attachment (joint frame relative to parent body at reference config)
        self._att_r = {}
        self._att_R = {}
        for j, jt in enumerate(joints):
            if jt.parent >= 0:
                p = bodies[jt.parent]
                self._att_r[j] = np.asarray(p.R0).T @ (jt.location - np.asarray(p.cg0, float))
                self._att_R[j] = np.asarray(p.R0).T @ jt.R_joint
        self._mass6 = np.zeros((self.N, 3))

    # ----------------------------------------------------------------------------------------
    def initial_state(self):
        q = np.zeros(self.nq)
        for jt in self.joints:
            if jt.quat_index is not None:
                q[jt.quat_index] = 1.0
        return q, np.zeros(self.nu)

    def qdot(self, q, u):
        """Map generalized speeds to coordinate derivatives."""
        qd = np.zeros(self.nq)
        for jt in self.joints:
            qs, us = jt.q_slice, jt.u_slice
            nl = len(jt.lin_axes)
            qd[qs.start:qs.start + nl] = u[us.start:us.start + nl]
            if jt.rot_kind == "R":
                qd[qs.start + nl:qs.stop] = u[us.start + nl:us.stop]
            elif jt.rot_kind == "S":
                qi = jt.quat_index
                qd[qi:qi + 4] = quat_derivative_space(q[qi:qi + 4], u[us.start + nl:us.stop])
        return qd

    def normalize(self, q):
        for jt in self.joints:
            if jt.quat_index is not None:
                qi = jt.quat_index
                q[qi:qi + 4] /= np.linalg.norm(q[qi:qi + 4])
        return q

    # ----------------------------------------------------------------------------------------
    def kinematics(self, q, u, want_jacobian=True) -> Kinematics:
        N = self.N
        r = np.zeros((N, 3)); R = np.zeros((N, 3, 3)); v = np.zeros((N, 3)); w = np.zeros((N, 3))
        a = np.zeros((N, 3)); al = np.zeros((N, 3))  # bias accelerations (udot = 0)
        Nj = len(self.joints)
        jo = np.zeros((Nj, 3)); jR = np.zeros((Nj, 3, 3))
        # per joint, world-frame motion axes for Jacobian: list of (kind, axis, origin)
        axes_world = {}
        for j in self.order:
            jt = self.joints[j]
            qs, us = jt.q_slice, jt.u_slice
            qj, uj = q[qs], u[us]
            if jt.parent < 0:
                Rp_j = jt.R_joint
                p_att = jt.location
                vP = np.zeros(3); wP = np.zeros(3); aP = np.zeros(3); alP = np.zeros(3); rP = np.zeros(3)
            else:
                P = jt.parent
                Rp_j = R[P] @ self._att_R[j]
                p_att = r[P] + R[P] @ self._att_r[j]
                vP, wP, aP, alP, rP = v[P], w[P], a[P], al[P], r[P]
            nl = len(jt.lin_axes)
            d_world = [Rp_j @ ax for ax in jt.lin_axes]
            disp = np.zeros(3)
            ld = np.zeros(3)
            for k, dw in enumerate(d_world):
                disp += dw * qj[k]
                ld += dw * uj[k]
            o = p_att + disp
            # joint origin kinematics
            ro = o - rP
            v_o = vP + _cross(wP, ro) + ld
            a_o = aP + _cross(alP, ro) + _cross(wP, _cross(wP, ro)) + 2 * _cross(wP, ld)
            # rotation
            if jt.rot_kind == "R":
                Rrel = np.eye(3)
                rot_axes_w = []
                w_rel = np.zeros(3)
                al_rel = np.zeros(3)
                Racc = Rp_j
                # successive revolutes: each axis fixed in the frame produced by the previous ones
                w_acc = wP.copy()
                for k, ax in enumerate(jt.rot_axes):
                    u_ax = Racc @ ax
                    rot_axes_w.append(u_ax)
                    qd_k = uj[nl + k]
                    # axis rotates with the frame it's fixed in (angular velocity w_acc)
                    al_rel += _cross(w_acc, u_ax) * qd_k
                    w_acc = w_acc + u_ax * qd_k
                    Rk = axis_angle_to_rotmat(ax, qj[nl + k])
                    Racc = Racc @ Rk
                    Rrel = Rrel @ Rk
                Rc_j = Racc
                wC = w_acc
                alC = alP + al_rel
            elif jt.rot_kind == "S":
                quat = qj[nl:nl + 4]
                Rrel = quat_to_rotmat(quat)
                Rc_j = Rp_j @ Rrel
                rot_axes_w = [Rp_j[:, k] for k in range(3)]
                w_rel = Rp_j @ uj[nl:nl + 3]
                wC = wP + w_rel
                alC = alP + _cross(wP, w_rel)
            else:
                Rc_j = Rp_j
                rot_axes_w = []
                wC = wP.copy()
                alC = alP.copy()
            c = jt.child
            R[c] = Rc_j @ self._off_R[c]
            r[c] = o + Rc_j @ self._off_r[c]
            rc = r[c] - o
            w[c] = wC
            v[c] = v_o + _cross(wC, rc)
            al[c] = alC
            a[c] = a_o + _cross(alC, rc) + _cross(wC, _cross(wC, rc))
            jo[j] = o
            jR[j] = Rc_j
            axes_world[j] = (d_world, rot_axes_w, o)
        J = None
        if want_jacobian:
            J = np.zeros((6 * N, self.nu))
            for j in self.order:
                jt = self.joints[j]
                d_world, rot_axes_w, o = axes_world[j]
                col = jt.u_slice.start
                desc = self.subtree[jt.child]
                for dw in d_world:
                    for b in desc:
                        J[6 * b:6 * b + 3, col] = dw
                    col += 1
                for uax in rot_axes_w:
                    for b in desc:
                        J[6 * b:6 * b + 3, col] = _cross(uax, r[b] - o)
                        J[6 * b + 3:6 * b + 6, col] = uax
                    col += 1
        bias = np.empty(6 * N)
        bias.reshape(N, 6)[:, :3] = a
        bias.reshape(N, 6)[:, 3:] = al
        return Kinematics(r, R, v, w, J, bias, jo, jR)

    # ----------------------------------------------------------------------------------------
    def body_mass_matrix(self, kin: Kinematics):
        """Block-diagonal 6N x 6N rigid-body mass matrix (world frame, about CG)."""
        N = self.N
        M = np.zeros((6 * N, 6 * N))
        for i, b in enumerate(self.bodies):
            M[6 * i:6 * i + 3, 6 * i:6 * i + 3] = b.mass * np.eye(3)
            Rw = kin.R[i] @ np.asarray(b.R0).T  # rotation from reference config
            M[6 * i + 3:6 * i + 6, 6 * i + 3:6 * i + 6] = Rw @ b.inertia @ Rw.T
        return M

    def gyroscopic(self, kin: Kinematics, Mb):
        g = np.zeros(6 * self.N)
        for i in range(self.N):
            I = Mb[6 * i + 3:6 * i + 6, 6 * i + 3:6 * i + 6]
            g[6 * i + 3:6 * i + 6] = _cross(kin.w[i], I @ kin.w[i])
        return g

    def accelerations(self, kin: Kinematics, F_body, Q_gen=None, M_extra=None):
        """Solve for udot.

        F_body : (6N,) external force/moment on each body about its CG (world frame)
        Q_gen  : (nu,) generalized forces applied directly on joint coordinates (PTOs)
        M_extra: (6N,6N) additional mass coupling (e.g. infinite-frequency added mass)
        Returns udot, body accelerations (6N,), and the effective body mass matrix used.
        """
        Mb = self.body_mass_matrix(kin)
        if M_extra is not None:
            Mb = Mb + M_extra
        gyro = self.gyroscopic(kin, Mb)
        J = kin.J
        Mg = J.T @ Mb @ J
        rhs = J.T @ (F_body - Mb @ kin.bias - gyro)
        if Q_gen is not None:
            rhs = rhs + Q_gen
        if self.nu == 0:
            udot = np.zeros(0)
        else:
            udot = np.linalg.solve(Mg, rhs)
        acc = J @ udot + kin.bias
        return udot, acc, Mb, gyro

    def joint_reactions(self, kin: Kinematics, acc, F_body, Mb, gyro):
        """Total force/moment transmitted through each joint onto its child subtree.

        Returns (Nj, 6): [F; M] in world frame, moment about the current joint origin.
        Includes the force along free directions (i.e. equal to the PTO/actuation load there).
        """
        N = self.N
        resid = (Mb @ acc + gyro - F_body).reshape(N, 6)  # what the joint must supply per body
        out = np.zeros((len(self.joints), 6))
        for j, jt in enumerate(self.joints):
            o = kin.joint_origin[j]
            F = np.zeros(3); M = np.zeros(3)
            for b in self.subtree[jt.child]:
                F += resid[b, :3]
                M += resid[b, 3:] + _cross(kin.r[b] - o, resid[b, :3])
            out[j, :3] = F
            out[j, 3:] = M
        return out

    def joint_relative(self, q, u, j):
        """Relative joint coordinates and speeds of joint ``j`` (for PTO force laws)."""
        jt = self.joints[j]
        return q[jt.q_slice], u[jt.u_slice]
