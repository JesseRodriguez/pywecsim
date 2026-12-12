"""Plugin continuous states + joint actuation (first-order low-pass filtered PTO force)."""
import numpy as np
from scipy.integrate import solve_ivp

from wecsim.core.solver import ForcePlugin, WecSimModel
from wecsim.objects.body import bodyClass
from wecsim.objects.connections import ptoClass
from wecsim.objects.simulation import simulationClass
from wecsim.waves import waveClass


def drag_body(mass=10.0, rho=1000.0):
    b = bodyClass(None)
    b.nonHydro = 1
    b.mass = mass
    b.inertia = [1.0, 1.0, 1.0]
    b.centerGravity = np.zeros(3)
    b.centerBuoyancy = np.zeros(3)
    b.volume = mass / rho          # neutrally buoyant -> no net restoring
    b.dragForcePre(rho)
    return b


class LowPassDamper(ForcePlugin):
    """s' = (-c qdot - s)/tau, force s applied as PTO actuation."""
    n_states = 1

    def __init__(self, pto, c, tau, s0=0.0):
        self.pto, self.c, self.tau, self.s0 = pto, c, tau, s0

    def initial_states(self, model):
        return np.array([self.s0])

    def _qdot(self, model, ctx):
        j = model._joint_index(self.pto)
        jt = model.mbs.joints[j]
        _, u = model._split(ctx.x)
        return u[jt.u_slice][0]

    def state_derivative(self, model, ctx, xs):
        return np.array([(-self.c * self._qdot(model, ctx) - xs[0]) / self.tau])

    def forces(self, model, ctx):
        return [(self.pto, "joint", ctx.plugin_states(self)[:1])]


def test_lowpass_pto_force_matches_ode():
    simu = simulationClass()
    simu.endTime, simu.dt, simu.rampTime = 5.0, 0.001, 0.0
    simu.setup()
    wv = waveClass("noWave")
    m, k, c, tau, q0 = 10.0, 400.0, 30.0, 0.05, 0.1
    b = drag_body(m)
    p = ptoClass("PTO1", "Translational PTO", base="world", follower=1)
    p.location = [0, 0, 0]
    p.stiffness = k
    p.extension = {"PositionTargetSpecify": 1, "PositionTargetValue": q0}
    plug = LowPassDamper(p, c, tau)
    model = WecSimModel(simu, [wv], [b], [], [p], [], plugins=[plug])
    logs = model.run()
    t = np.array([o["t"] for o in logs])
    q = np.array([o["q"][0] for o in logs])
    act = np.array([o["jinfo"][0][1][0] for o in logs])

    def rhs(_, y):
        x, v, s = y
        return [v, (-k * x + s) / m, (-c * v - s) / tau]

    ref = solve_ivp(rhs, (0, 5), [q0, 0, 0], t_eval=t, rtol=1e-10, atol=1e-12)
    assert np.max(np.abs(q - ref.y[0])) < 1e-5
    assert np.max(np.abs(act - ref.y[2])) < 1e-3
    assert abs(q[-1]) < 0.5 * q0  # damped


def test_plugin_state_allocation():
    simu = simulationClass(); simu.endTime, simu.dt = 1.0, 0.01; simu.setup()
    b = drag_body()
    p = ptoClass("PTO1", "Translational PTO", base="world", follower=1); p.location = [0, 0, 0]
    plug = LowPassDamper(p, 1.0, 1.0, s0=3.0)
    model = WecSimModel(simu, [waveClass("noWave")], [b], [], [p], [], plugins=[plug])
    x0 = model.initial_state()
    assert plug.state_slice.stop == model.nx and x0[plug.state_slice][0] == 3.0
