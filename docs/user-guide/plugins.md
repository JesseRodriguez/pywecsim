# Plugins & extending pywecsim

WEC-Sim users extend a model by dropping Simulink blocks into it: a controller subsystem, a
custom force, a filter, a lookup table. pywecsim has no block diagram. Those blocks become
**plugins**, small Python objects the solver calls at well-defined points of each time step. The
built-in advanced features (Morison elements, nonlinear hydro, passive yaw, QTFs, generalized
body modes, controllers, PTO-Sim, the MOST wind turbine) all use this same interface.

```python
output = wecSim(simu, waves, body, constraint, pto, plugins=[my_plugin, other_plugin])
```

## The `ForcePlugin` interface

Subclass `wecsim.core.solver.ForcePlugin` and override what you need:

| Method / attribute | Called | Purpose |
|---|---|---|
| `setup(model)` | once, after the model is assembled | look up bodies and joints, pre-compute data |
| `major_update(model, ctx)` | once per **major** step, before outputs | discrete states, sample-and-hold, Simulink `Memory`/`Unit Delay` semantics |
| `forces(model, ctx)` | at **every** evaluation (major outputs and every Runge–Kutta stage) | yield forces (see below) |
| `outputs(model, ctx) -> dict` | at logged major steps | extra output signals; key `body<i>_<name>` becomes `output.bodies[i-1].<name>` |
| `n_states` | – | number of continuous states the plugin owns (default 0) |
| `initial_states(model)` | once | initial values of those states, shape `(n_states,)` |
| `state_derivative(model, ctx, xs)` | every evaluation | time derivative of the plugin's states (integrated together with the multibody states) |
| `add_bodies(model, rbs)` (optional) | during assembly | add rigid bodies and joints (used by the MOST turbine) |
| `adjust_initial_state(model, x)` (optional) | once | modify the global initial state |

`forces` yields tuples:

| Tuple | Meaning |
|---|---|
| `(body_index, category, F6)` with `category` in `'exc'`, `'rad'`, `'am'`, `'rest'`, `'mv'`, `'ld'` | adds to that hydro force component of body `body_index` (0-based). Logged and in `forceTotal`, **with WEC-Sim's signs**: everything except `'exc'` is subtracted |
| `(body_index, 'ext', F6)` | external wrench at the CG in world axes; applied but not part of the logged hydro `forceTotal` (like a mooring or cable force) |
| `(joint_ref, 'joint', f_gen)` | generalized force on a PTO/constraint joint (`joint_ref` is the `ptoClass`/`constraintClass` object or a 0-based joint index). Added to the joint like an *Actuation Force* input and logged in `forceActuation` |

`ctx` (`wecsim.core.solver.Context`) carries everything a force law needs:

| Field | Content |
|---|---|
| `ctx.t` | time (s) |
| `ctx.major` | `True` at major steps, `False` at RK stages |
| `ctx.disp` | `(N, 6)` absolute CG position and Z-Y-X angles of every body (WEC-Sim's `disp`) |
| `ctx.vel` | `(N, 6)` world-frame CG velocities |
| `ctx.acc_delayed` | `(N, 6)` transport-delayed accelerations (WEC-Sim's 1e-7 s delay) |
| `ctx.x` | the full state vector |
| `ctx.kin` | multibody kinematics (rotation matrices, positions...) |
| `ctx.plugin_states(self)` | this plugin's continuous states |

The model (`wecsim.core.solver.WecSimModel`) exposes `model.simu`, `model.bodies`, `model.ptos`,
`model.constraints`, `model.waves_list`, `model.bm[i]` (per-body hydro data; for example
`model.bm[i].exc(t)` is the ramped excitation), `model.joint_owner` (list of
`(kind, object)` per tree joint) and `model.mbs` (the multibody system).

## Example 1: an extra force with an output signal

```python
import numpy as np
from wecsim.core.solver import ForcePlugin

class HeaveSpring(ForcePlugin):
    """Extra heave spring on body 1, logged as output.bodies[0].springForce."""

    def __init__(self, k):
        self.k = k

    def setup(self, model):
        self.z0 = model.bodies[0].centerGravity[2]

    def forces(self, model, ctx):
        F = np.zeros(6)
        F[2] = -self.k * (ctx.disp[0, 2] - self.z0)
        yield (0, "ext", F)

    def outputs(self, model, ctx):
        return {"body1_springForce": -self.k * (ctx.disp[0, 2] - self.z0)}

output = wecSim(simu, waves, body, constraint, pto, plugins=[HeaveSpring(1e5)])
output.bodies[0].springForce
```

## Example 2: continuous states (a Simulink `Transfer Fcn`)

```python
class LowPassPower(ForcePlugin):
    """First-order filter tau*y' + y = c*v^2 of the PTO power (one continuous state)."""
    n_states = 1

    def __init__(self, tau):
        self.tau = tau

    def state_derivative(self, model, ctx, xs):
        p = model.ptos[0].damping * ctx.vel[0, 2] ** 2
        return (p - xs) / self.tau

    def outputs(self, model, ctx):
        return {"body1_filteredPower": ctx.plugin_states(self)[0]}
```

The states are integrated by the same Runge–Kutta scheme as the bodies. For linear blocks,
`wecsim.lti` provides `tf(num, den)` (`TransferFunction.to_ss()`, `freqresp`, `lsim`) and
`LTIStates`, a ready-made state-space block, which covers MATLAB Control System Toolbox models
used in input files.

## Example 3: a PTO force law (a controller subsystem)

Wire the PTO as an *Actuation Force* block and feed it through a `'joint'` force:

```python
class Damper(ForcePlugin):
    def __init__(self, pto, c):
        self.pto, self.c = pto, c

    def setup(self, model):
        self.j = next(j for j, (_, o) in enumerate(model.joint_owner) if o is self.pto)

    def forces(self, model, ctx):
        q, u = model._split(ctx.x)                       # generalized coordinates and speeds
        v = u[model.mbs.joints[self.j].u_slice][0]
        yield (self.pto, "joint", np.array([-self.c * v]))

pto = [ptoClass("PTO1", "Translational PTO Actuation Force", base=2, follower=1)]
pto[0].location = [0, 0, 0]
output = wecSim(simu, waves, body, constraint, pto, plugins=[Damper(pto[0], 1.2e6)])
P = -(output.ptos[0].forceActuation[:, 2] * output.ptos[0].velocity[:, 2])   # absorbed power
```

For stateless laws there is an even shorter route, `pto.controller = lambda t, q, qd: -c * qd`
(see [Constraints & PTOs](constraints-ptos.md#controllers-and-actuation)). Ready-made P, PI,
latching and declutching controllers are in [Controls](controls.md).

!!! warning "Actuation forces are not `powerInternalMechanics`"
    Forces from `pto.controller` and `'joint'` plugins are logged in `forceActuation`.
    `forceInternalMechanics` and `powerInternalMechanics` contain only the PTO's own
    spring/damper and hard stops, exactly as for WEC-Sim's Actuation Force blocks. Compute
    controller power as `forceActuation * velocity`.

## Simulink timing rules

To reproduce a Simulink diagram faithfully, map its blocks onto the plugin hooks:

| Simulink block | Plugin equivalent |
|---|---|
| continuous math (Gain, Sum, MATLAB Function without state) | compute inside `forces` from `ctx` |
| `Integrator`, `Transfer Fcn`, `State-Space` | `n_states` + `state_derivative` |
| `Memory`, `Unit Delay`, discrete integrators, triggered subsystems, `Rate Transition` to a slower rate | update in `major_update` and hold the value through the RK stages: at the major step \(t_k\) the output uses the old value, then the state updates |
| sample time `Ts > dt` | in `major_update`, act only when `t` is a multiple of `Ts` |
| `From Workspace` / lookup tables | interpolate in `forces` |
| `To Workspace` | `outputs` |

`wecsim.ptosim.PTOSimDiagram` implements these rules generically as a small signal-flow engine.
Use it to wire library blocks and glue blocks (`Gain`, `Sum`, `DiscretePID`, `Relay`,
`UnitDelay`, ...) without writing a plugin by hand. See [PTO-Sim](ptosim.md).

## Built-in plugins

These are instantiated automatically from body settings by `wecsim.core.advanced.auto_plugins`:

| Plugin | Switched on by |
|---|---|
| `MorisonPlugin` | `body.morisonElement['option']` 1 or 2 |
| `NonlinearHydroPlugin` | `body.nonlinearHydro` 1 or 2 |
| `YawExcitationPlugin` | `body.yaw['option'] = 1` |
| `FullDirExcitationPlugin` | `waves.type = 'spectrumImportFullDir'` |
| `QTFPlugin` | `body.QTFs` 1 or 2 |
| `GBMPlugin` | a hydro body with `dof > 6` (generalized body modes) |

Others you pass explicitly: controllers (`wecsim.controls`), PTO-Sim diagrams
(`wecsim.ptosim.PTOSimDiagram`), the MOST `WindTurbinePlugin` (created by `wecSimMOST`), and
`wecsim.most.mooring_fast.NLStaticAccelerator`, which swaps in a numba catenary solver.

## Porting a user Simulink block: checklist

1. Open the block (or read the `.slx` XML) and write down its inputs, outputs, states and sample
   times.
2. Decide whether it produces a **body force** (`(i, category, F6)` or `'ext'`) or a **joint
   force** (`'joint'`, with the PTO set to an *Actuation Force/Torque* block).
3. Put continuous states in `state_derivative` and discrete ones in `major_update`.
4. Log the signals the original wrote with `To Workspace` through `outputs`.
5. Validate on a short run against stored MATLAB results if any. The 43
   [ported applications](../applications/index.md) are worked examples: MPC, WECCCOMP, OWC
   orifice model, load-mitigating control, desalination...
