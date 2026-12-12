"""PTO controllers from WEC-Sim_Applications/Controls, as solver plugins.

Each controller drives a PTO built from the "Translational/Rotational PTO Actuation Force" block
(i.e. a passive PTO whose actuation force comes from the controller). WEC-Sim implements them as
user Simulink subsystems; the equations here are taken from those models:

* :class:`PassiveController`        Passive (P):     F = -Kp v
* :class:`ReactiveController`       Reactive (PI):   F = -Kp v - Ki x
* :class:`LatchingController`       latchingTime.m   (Memory-block state machine)
* :class:`DeclutchingController`    declutching.m
* :class:`CallableController`       any user function f(t, x, v) -> F (continuous, no state)

Simulink Memory-block timing is reproduced: the output at a major step uses the memory from the
previous major step; the memory then updates, and the RK stages of the step see the new memory.

Usage::

    pto = ptoClass('PTO1', 'Translational PTO Actuation Force', base='world', follower=1)
    ctrl = ReactiveController(pto, Kp=4.9181e4, Ki=-5.7335e5)
    output = wecSim(simu, waves, body, None, [pto], plugins=[ctrl])
    ctrl.log  # controller signals at every major step
"""
from __future__ import annotations

import numpy as np

from .core.solver import ForcePlugin


class _PTOController(ForcePlugin):
    def __init__(self, pto):
        self.pto = pto
        self.log = {"time": [], "force": []}
        self._t_major = None
        self._f_major = None

    # -- helpers -------------------------------------------------------------------------
    def setup(self, model):
        self.j = next(j for j, (_, o) in enumerate(model.joint_owner) if o is self.pto)
        self.joint = model.mbs.joints[self.j]
        if self.joint.nu != 1:
            raise ValueError("controller requires a 1-DOF (translational/rotational) PTO")
        self.dt = model.simu.dt

    def _qv(self, model, ctx):
        q, u = model._split(ctx.x)
        return float(q[self.joint.q_slice][0]), float(u[self.joint.u_slice][0])

    def law(self, t, x, v):  # continuous law (stateless controllers)
        raise NotImplementedError

    # -- plugin API ----------------------------------------------------------------------
    def forces(self, model, ctx):
        x, v = self._qv(model, ctx)
        if self._t_major is not None and abs(ctx.t - self._t_major) < 1e-12 and self._f_major is not None:
            f = self._f_major
        else:
            f = self.law(ctx.t, x, v)
        yield (self.pto, "joint", np.array([f]))

    def major_update(self, model, ctx):
        x, v = self._qv(model, ctx)
        self._t_major = ctx.t
        self._f_major = self.major_law(ctx.t, x, v)
        self.log["time"].append(ctx.t)
        self.log["force"].append(self._f_major)

    def major_law(self, t, x, v):
        return self.law(t, x, v)


class CallableController(_PTOController):
    def __init__(self, pto, fn):
        super().__init__(pto)
        self.fn = fn

    def law(self, t, x, v):
        return float(self.fn(t, x, v))


class PassiveController(_PTOController):
    def __init__(self, pto, Kp):
        super().__init__(pto)
        self.Kp = Kp

    def law(self, t, x, v):
        return -self.Kp * v


class ReactiveController(_PTOController):
    def __init__(self, pto, Kp, Ki):
        super().__init__(pto)
        self.Kp, self.Ki = Kp, Ki

    def law(self, t, x, v):
        return -self.Kp * v - self.Ki * x


class _TimedSwitchController(_PTOController):
    """Common logic of latchingTime.m / declutching.m.

    Memories: t_on (time spent in the switched state), t_normal, velPrev. A zero crossing of the
    velocity (sign change vs. the previous major step) with t_on == 0 and t_normal > 0.2 s starts
    the switched state, which lasts ``switchTime``.
    """

    def __init__(self, pto, switchTime, Kp):
        super().__init__(pto)
        self.switchTime, self.Kp = switchTime, Kp
        self.t_on = 0.0
        self.t_normal = 0.0
        self.v_prev = 0.0

    def switched_force(self, v):
        raise NotImplementedError

    def _eval(self, v, t_on, t_normal, v_prev):
        crossing = np.sign(v) != np.sign(v_prev)
        if (crossing and t_on == 0 and t_normal > 0.2) or (0 < t_on < self.switchTime):
            return self.switched_force(v), t_on + self.dt, 0.0
        return -self.Kp * v, 0.0, t_normal + self.dt

    def law(self, t, x, v):
        # minor steps: memories already updated at this major step
        f, _, _ = self._eval(v, self.t_on, self.t_normal, self.v_prev)
        return f

    def major_law(self, t, x, v):
        f, t_on, t_normal = self._eval(v, self.t_on, self.t_normal, self.v_prev)
        self.t_on, self.t_normal, self.v_prev = t_on, t_normal, v   # Memory update
        self.log.setdefault("switched", []).append(t_on > 0)        # latched / declutched state
        return f


class LatchingController(_TimedSwitchController):
    """Latching: during the latch the PTO applies a very stiff damping ``-forceCoeff*v``."""

    def __init__(self, pto, latchTime, Kp, forceCoeff):
        super().__init__(pto, latchTime, Kp)
        self.forceCoeff = forceCoeff

    def switched_force(self, v):
        return -self.forceCoeff * v


class DeclutchingController(_TimedSwitchController):
    """Declutching: during the declutch period the PTO force is zero."""

    def switched_force(self, v):
        return 0.0


def from_wecsim_controller(controller, pto):
    """Build the controller plugin from a WEC-Sim ``controller(1)`` struct (as in the Controls apps)."""
    g = (lambda o, k: o[k] if isinstance(o, dict) else getattr(o, k))
    has = (lambda o, k: (k in o) if isinstance(o, dict) else hasattr(o, k))
    if has(controller, "proportional"):
        return PassiveController(pto, g(g(controller, "proportional"), "Kp"))
    if has(controller, "proportionalIntegral"):
        c = g(controller, "proportionalIntegral")
        return ReactiveController(pto, g(c, "Kp"), g(c, "Ki"))
    if has(controller, "latching"):
        c = g(controller, "latching")
        return LatchingController(pto, g(c, "latchTime"), g(c, "Kp"), g(c, "forceCoeff"))
    if has(controller, "declutching"):
        c = g(controller, "declutching")
        return DeclutchingController(pto, g(c, "declutchTime"), g(c, "Kp"))
    raise ValueError("unrecognised controller struct")
