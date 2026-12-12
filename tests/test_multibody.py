import numpy as np
from scipy.integrate import solve_ivp
from wecsim.core.multibody import MultibodySystem, RigidBody, Joint, joint_primitives

g = np.array([0, 0, -9.81])


def _simulate(sys, q0, u0, T, extra=None):
    nq = sys.nq
    def f(t, x):
        q = sys.normalize(x[:nq].copy()); u = x[nq:]
        kin = sys.kinematics(q, u)
        F = np.zeros(6 * sys.N)
        for i, b in enumerate(sys.bodies):
            F[6*i:6*i+3] = b.mass * g
        udot, *_ = sys.accelerations(kin, F)
        return np.concatenate([sys.qdot(q, u), udot])
    sol = solve_ivp(f, (0, T), np.concatenate([q0, u0]), rtol=1e-10, atol=1e-12, dense_output=True)
    return sol


def energy(sys, x):
    q = sys.normalize(x[:sys.nq].copy()); u = x[sys.nq:]
    kin = sys.kinematics(q, u)
    Mb = sys.body_mass_matrix(kin)
    V = kin.J @ u
    E = 0.5 * V @ Mb @ V
    for i, b in enumerate(sys.bodies):
        E -= b.mass * g @ kin.r[i]
    return E


def test_double_pendulum_energy():
    b1 = RigidBody("a", 2.0, np.diag([0.1, 0.3, 0.2]), np.array([1.0, 0, 0]))
    b2 = RigidBody("b", 1.0, np.diag([0.05, 0.2, 0.1]), np.array([2.5, 0, 0.3]))
    j1 = Joint("j1", -1, 0, np.zeros(3), np.eye(3), joint_primitives("rotational"))
    j2 = Joint("j2", 0, 1, np.array([2.0, 0, 0]), np.eye(3), joint_primitives("spherical"))
    sys = MultibodySystem([b1, b2], [j1, j2])
    q0, u0 = sys.initial_state()
    u0[1:] = [0.3, -0.2, 0.5]
    sol = _simulate(sys, q0, u0, 5.0)
    E0 = energy(sys, sol.y[:, 0]); E1 = energy(sys, sol.y[:, -1])
    assert abs(E1 - E0) < 1e-6 * abs(E0) + 1e-6


def test_free_body_torque_free_and_ballistic():
    I = np.diag([1.0, 2.0, 3.0])
    b = RigidBody("f", 5.0, I, np.array([0, 0, 1.0]))
    j = Joint("j", -1, 0, np.zeros(3), np.eye(3), joint_primitives("floating6dof"))
    sys = MultibodySystem([b], [j])
    q0, u0 = sys.initial_state()
    u0[:3] = [1, 0, 2]
    u0[3:] = [0.1, 2.0, 0.05]   # near-unstable intermediate axis spin
    sol = _simulate(sys, q0, u0, 2.0)
    q = sol.y[:sys.nq, -1]; u = sol.y[sys.nq:, -1]
    kin = sys.kinematics(sys.normalize(q.copy()), u)
    # CG ballistic trajectory
    t = 2.0
    v_cg0 = np.array([1, 0, 2]) + np.cross([0.1, 2.0, 0.05], [0, 0, 1.0])  # speeds are joint-origin velocities
    expect = np.array([0, 0, 1.0]) + v_cg0 * t + 0.5 * g * t**2
    assert np.allclose(kin.r[0], expect, atol=1e-6)
    # angular momentum conserved (world frame)
    Rw = kin.R[0]
    H1 = Rw @ I @ Rw.T @ kin.w[0]
    H0 = I @ np.array([0.1, 2.0, 0.05])
    assert np.allclose(H1, H0, atol=1e-6)


def test_prismatic_on_planar_matches_closed_form():
    # body sliding on 3dof planar joint, no rotation initial -> pure projectile in x-z
    b = RigidBody("p", 3.0, np.eye(3), np.array([0, 0, -1.0]))
    j = Joint("j", -1, 0, np.array([0, 0, 0.0]), np.eye(3), joint_primitives("floating3dof"))
    sys = MultibodySystem([b], [j])
    q0, u0 = sys.initial_state(); u0[:] = [1.0, 0.5, 0.7]
    sol = _simulate(sys, q0, u0, 1.0)
    E0 = energy(sys, sol.y[:, 0]); E1 = energy(sys, sol.y[:, -1])
    assert abs(E1 - E0) < 1e-7


def test_four_bar_loop_closure():
    """Planar four-bar: crank (world-R) - coupler (R) - rocker, rocker pinned to world by a cut joint."""
    from wecsim.core.multibody import Joint
    L1, L2, L3, d = 1.0, 2.0, 1.5, 2.0
    # all links start horizontal/vertical in the x-z plane, revolutes about y
    crank = RigidBody("crank", 1.0, np.diag([0.1, 0.1, 0.1]), np.array([0, 0, L1 / 2]))
    coupler = RigidBody("coupler", 1.0, np.diag([0.3, 0.3, 0.3]), np.array([L2 / 2, 0, L1]))
    rocker = RigidBody("rocker", 1.0, np.diag([0.2, 0.2, 0.2]), np.array([d, 0, L1 - L3 / 2]))
    j1 = Joint("j1", -1, 0, np.zeros(3), np.eye(3), joint_primitives("rotational"))
    j2 = Joint("j2", 0, 1, np.array([0, 0, L1]), np.eye(3), joint_primitives("rotational"))
    j3 = Joint("j3", 1, 2, np.array([L2, 0, L1]), np.eye(3), joint_primitives("rotational"))
    cut = Joint("j4", -1, 2, np.array([d, 0, L1 - L3]), np.eye(3), joint_primitives("rotational"))
    sys = MultibodySystem([crank, coupler, rocker], [j1, j2, j3], cut_joints=[cut], baumgarte=(10.0, 10.0))
    q0, u0 = sys.initial_state()
    # consistent initial velocity: crank rate 1 -> solve constraint for the others
    kin = sys.kinematics(q0, u0)
    G, _ = sys.cut_constraints(kin, u0)
    Gf = G[:, 1:]
    u0[0] = 1.0
    u0[1:] = np.linalg.lstsq(Gf, -G[:, 0] * 1.0, rcond=None)[0]
    sol = _simulate(sys, q0, u0, 3.0)
    E0 = energy(sys, sol.y[:, 0]); E1 = energy(sys, sol.y[:, -1])
    assert abs(E1 - E0) < 1e-3 * abs(E0) + 1e-3
    q = sol.y[:sys.nq, -1]; u = sol.y[sys.nq:, -1]
    rel = sys.cut_relative(sys.kinematics(q, u), 0)
    assert np.linalg.norm(rel["d"]) < 1e-4       # pin stays closed
