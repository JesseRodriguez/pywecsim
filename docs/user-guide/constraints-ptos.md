# Constraints & PTOs

Constraints (`constraintClass`) and power take-offs (`ptoClass`) are the joints that connect bodies
to each other and to the world. In WEC-Sim, *which* joint it is and *what* it connects are set by
dragging a Simulink library block into the model and wiring its ports. In pywecsim these are
attributes of the object: `type`, `base` and `follower`.

## Where the Simulink wiring goes

=== "MATLAB (WEC-Sim)"
    ```matlab
    % input file
    constraint(1) = constraintClass('Constraint1');
    constraint(1).location = [0 0 0];
    pto(1) = ptoClass('PTO1');
    pto(1).stiffness = 0;
    pto(1).damping = 1200000;
    pto(1).location = [0 0 0];
    % + RM3.slx: 'Floating (3DOF)' block, B -> Global Reference Frame, F -> body(2)
    %            'Translational PTO' block, B -> body(2), F -> body(1)
    ```
=== "Python (pywecsim)"
    ```python
    from wecsim import constraintClass, ptoClass

    constraint = [constraintClass("Constraint1", "Floating (3DOF)", base="world", follower=2)]
    constraint[0].location = [0, 0, 0]

    pto = [ptoClass("PTO1", "Translational PTO", base=2, follower=1)]
    pto[0].stiffness = 0
    pto[0].damping = 1.2e6
    pto[0].location = [0, 0, 0]
    ```

Signature: `constraintClass(name, type=None, base="world", follower=None)` and the same for
`ptoClass`. When you run an unmodified case (`run_case`, `pywecsim run`), `type`, `base` and
`follower` are read from the `.slx` file automatically ([Migrating](../migrating/index.md)).

`base` and `follower` accept:

| Value | Meaning |
|---|---|
| `"world"` (also `"global"`, `"ground"`, `None` for `base`) | the Global Reference Frame |
| `1`, `2`, … | **1-based** WEC-Sim body number |
| a `bodyClass` object | that body |
| `"body(2)"` | body number 2 |
| `"pto(1)"`, `"constraint(2)"` or a constraint/PTO object | another joint's frame (joint chains, see below) |
| a `cableClass` object / `"cable(1)"` | a cable port ([Cables](cables.md)) |

The **base** is the Simulink B port, the **follower** the F port. Joint coordinates are the motion of
the follower relative to the base; reported joint forces are exerted *by the base on the follower*,
resolved in the base frame. The follower must be a body (or joint frame), never the world.

!!! warning "Translational PTO port caveat"
    In WEC-Sim's *Translational PTO* block the F port is drawn on the **left** and B on the right,
    the opposite of every other two-port block. In RM3 the PTO base is the spar (body 2) and the
    follower is the float (body 1). The `.slx` reader handles this; when writing Python by hand,
    just think "base = reference body".

## Block types

| `type` (case-insensitive) | Kind | Free DOFs (in the orientation frame) | Logged `position` entries |
|---|---|---|---|
| `'Fixed'`, `'Rigid'` | constraint | none (weld) | – |
| `'Floating (3DOF)'` | constraint | surge, heave, pitch | 1, 3, 5 |
| `'Floating (6DOF)'` | constraint | all six (3 prismatic + spherical) | 1–6 |
| `'Translational'`, `'Heave'` | constraint | translation along `orientation.z` | 3 |
| `'Rotational'`, `'Pitch'` | constraint | rotation about `orientation.y` | 5 |
| `'Spherical'` | constraint | three rotations | 4–6 |
| `'Translational PTO'` | PTO | translation along `orientation.z` | 3 |
| `'Translational PTO Actuation Force'` | PTO | same, + actuation force input | 3 |
| `'Translational PTO Actuation Motion'` | PTO | same, motion prescribed by `pto.motion` | 3 |
| `'Rotational PTO'` | PTO | rotation about `orientation.y` | 5 |
| `'Rotational PTO Actuation Torque'` | PTO | same, + actuation torque input | 5 |
| `'Rotational PTO Actuation Motion'` | PTO | same, motion prescribed by `pto.motion` | 5 |
| `'Spherical PTO'` | PTO | three rotations, isotropic spring/damper | 4–6 |
| `'Universal PTO'` | PTO | rotations about `orientation.x` then `orientation.y`, spring/damper per axis | 4–5 |

The short aliases `'floating3dof'`, `'floating6dof'`, `'translational'`, `'rotational'`,
`'spherical'` are accepted as well (`'universal'` for PTOs). Each type maps to a chain of joint
primitives in `wecsim.core.multibody.JOINT_LIBRARY` (prismatic `P`, revolute `R`, spherical `S`;
the Universal PTO is `Rx`, `Ry`); the library also contains `cylindrical`, `planar` and `gimbal`
primitives used internally, which are not selectable as constraint/PTO types.

### Actuation Motion PTOs

`'Translational PTO Actuation Motion'` and `'Rotational PTO Actuation Motion'` impose the joint
motion. Give the trajectory as `pto.motion`, a function of time returning position, velocity and
acceleration:

```python
w = 0.8
pto = [ptoClass("PTO1", "Translational PTO Actuation Motion", "world", 1)]
pto[0].motion = lambda t: (0.5 * np.sin(w * t), 0.5 * w * np.cos(w * t), -0.5 * w**2 * np.sin(w * t))
```

The values are the Simscape joint coordinate, i.e. what WEC-Sim feeds into the Simulink block:
metres for translational PTOs, and for rotational PTOs the angle (rad) about −Y, which is
**minus** WEC-Sim pitch. The motion is enforced as extra constraint rows in the KKT solve, with
Baumgarte stabilisation (gains `1/(2·dt)`), and the initial state starts on the trajectory at
`simu.startTime`. The force or torque needed to follow it is logged in
`output.ptos[i].forceActuation`. A spring/damper from `stiffness`/`damping` still acts and is
logged in `forceInternalMechanics`. If `pto.motion` is not set, `wecSim` raises a `ValueError`.
The `.slx` reader recognises the block, but not the signal wired into it, so a MATLAB case needs
`pto.motion` set in Python.

### Universal PTO

`'Universal PTO'` is two revolutes, about `orientation.x` and then `orientation.y`. As in WEC-Sim,
`stiffness` is in **N·m/deg** and `damping` in **N·m/(deg/s)**, either a scalar or one value per
axis: `F = −k·q[deg] − c·q̇[deg/s]` (no `equilibriumPosition`). The two angles are logged in
DOFs 4–5 (`position[:, 3]`, `position[:, 4]`).

## Common properties (constraints and PTOs)

| Property | Default | Units / type | Description |
|---|---|---|---|
| `name` | constructor | str | Name in outputs |
| `type` | constructor (`None`) | str | Simulink block name (table above); required |
| `base` | `"world"` | see above | B port |
| `follower` | `None` | see above | F port |
| `location` | `[999, 999, 999]` | m | Joint location (global frame); must be set (999 = unset → error) |
| `orientation` | `{"z": [0,0,1], "y": [0,1,0]}` | unit vectors | Joint frame; `x = y × z`; `y` and `z` must be orthogonal; `rotationMatrix = [x y z]` |
| `initial` | `{"displacement": [0,0,0]}` | m | Added to `location` (use `setInitDisp` for a rotation about a point) |
| `hardStops` | see below | dict | Joint limits |
| `extension` | `{"PositionTargetSpecify": 0, "PositionTargetValue": 0.0, "PositionTargetPriority": "High"}` | dict | Initial joint position |

`setInitDisp(relCoord, axisAngleList, addLinDisp)` computes `initial["displacement"] = R·relCoord −
relCoord + addLinDisp` (rows of `axisAngleList` are `[ax, ay, az, angle]`, applied in order).

## PTO properties

| Property | Default | Units | Description |
|---|---|---|---|
| `stiffness` | `0.0` | N/m or N·m/rad | Spring `k` (must be ≥ 0) |
| `damping` | `0.0` | N/(m/s) or N·m/(rad/s) | Damper `c` (must be ≥ 0) |
| `equilibriumPosition` | `0.0` | m (translational) / **deg** (rotational) | Spring centre |
| `pretension` | `0.0` | N | If `equilibriumPosition == 0`: `equilibriumPosition = −pretension/stiffness` |
| `controller` | `None` | callable | pywecsim-only: `f(t, q, qd) -> force` added as actuation |
| `motion` | `None` | callable | *Actuation Motion* PTOs: `f(t) -> (x, v, a)` of the joint coordinate (required) |

Internal mechanics of a translational PTO: `F = −k (q − q_eq) − c q̇`, acting on the follower along
`+orientation.z`. A spherical PTO applies `−k·axis·angle − c·ω`. The power
`powerInternalMechanics = forceInternalMechanics · velocity` is **negative when power is absorbed**,
so mean absorbed power is `-output.ptos[0].powerInternalMechanics[:, 2].mean()`.

!!! warning "Rotational PTO equilibrium sign (WEC-Sim quirk, reproduced)"
    For rotational PTOs `equilibriumPosition` is in **degrees** and acts with the opposite sign: the
    spring centre is at pitch θ = −`equilibriumPosition`. `pretension` → `equilibriumPosition`
    mixes N·m/rad with degrees. Both behaviours are inherited from the WEC-Sim library and kept on
    purpose ([FAQ](../faq.md)).

## Hard stops

Defaults (`wecsim._compat.default_hardstops`), for both translational/rotational constraints and PTOs:

| Field | Default | Units (translational / rotational) |
|---|---|---|
| `upperLimitSpecify` / `lowerLimitSpecify` | `'off'` | `'on'` / `'off'` |
| `upperLimitBound` / `lowerLimitBound` | `1.0` / `-1.0` | m / **deg** |
| `upperLimitStiffness` / `lowerLimitStiffness` | `1e6` | N/m / **N·m/deg** |
| `upperLimitDamping` / `lowerLimitDamping` | `1e3` | N/(m/s) / **N·m/(deg/s)** |
| `upperLimitTransitionRegionWidth` / `lowerLimitTransitionRegionWidth` | `1e-4` | m / deg |

Past a bound the limit acts as a spring-damper `−k(q − q_bound) − b q̇` whose coefficients ramp from
0 to full over the transition width.

```python
pto[0].hardStops["upperLimitSpecify"] = "on"
pto[0].hardStops["upperLimitBound"] = 0.6
pto[0].hardStops["upperLimitStiffness"] = 1e8
pto[0].hardStops["lowerLimitSpecify"] = "on"
pto[0].hardStops["lowerLimitBound"] = -0.6
pto[0].hardStops["lowerLimitStiffness"] = 1e8
```

!!! warning "Approximation"
    Simscape's exact limit-smoothing law is not documented. pywecsim ramps the coefficients with a
    smooth-step function over the transition width; with the tiny default width the difference is
    negligible. A misspelled field (e.g. `...TransitionRegion`) is silently ignored, as in WEC-Sim.
    See [End_Stops](https://github.com/JesseRodriguez/pywecsim/tree/main/examples/applications/End_Stops).

## Initial extension

```python
pto[0].extension["PositionTargetSpecify"] = 1
pto[0].extension["PositionTargetValue"] = 0.5   # m (translational) or deg (rotational)
```

The joint coordinate starts at `PositionTargetValue` instead of 0, which moves the follower body
accordingly (see [RM3_PTO_Extension](https://github.com/JesseRodriguez/pywecsim/tree/main/examples/applications/RM3_PTO_Extension)).

## Controllers and actuation

Three ways to drive a PTO actuator (the result is logged in `forceActuation` and added to the
spring/damper force):

1. **`pto.controller`** — a stateless function of the joint coordinate:
   ```python
   pto[0].controller = lambda t, q, qd: -4.9e4 * qd[0] - 5.7e5 * q[0]
   ```
   `q`, `qd` are arrays of the joint's generalized coordinates/speeds (length 1 for
   translational/rotational PTOs); return a scalar or array.
2. **Controller plugins** from `wecsim.controls` (passive, reactive, latching, declutching, with
   Simulink Memory-block timing) — see [Controls](controls.md).
3. **Any plugin** can yield `(pto, "joint", f)` from its `forces` method; this is how PTO-Sim
   diagrams and the MPC/WECCCOMP controllers drive "Actuation Force/Torque" PTOs — see
   [Plugins](plugins.md) and [PTO-Sim](ptosim.md).

## Joint chains and closed kinematic loops

* **Joint-to-joint chains.** If a `base` or `follower` is another constraint/PTO (`"pto(1)"`,
  `"constraint(2)"` or the object), pywecsim inserts a nearly massless intermediate frame
  (1e-3 kg, 1e-3 kg·m²) at the joint location that both joints share — the equivalent of wiring two
  Simulink joint blocks directly together (e.g. a PTO in series with a constraint).
* **Closed loops.** The joints are assembled as a spanning tree from the world; any joint whose
  follower is already placed becomes a *cut* (loop-closing) joint. Cut joints are enforced as
  constraints with Baumgarte stabilisation (both gains `1/(2·dt)`); a cut joint may have at most one
  revolute axis. PTO forces, hard stops and actuation on cut joints are applied as wrench pairs.
  The four-bar linkage of [WECCCOMP](https://github.com/JesseRodriguez/pywecsim/tree/main/examples/applications/WECCCOMP/WECCCOMP)
  is an example. PTO-Sim diagrams require the PTO to be a tree (not cut) joint.
* Every body must be connected to the world through some chain of joints, otherwise pywecsim raises
  "bodies not connected to the world".

## Outputs

`output.ptos[i]` holds `position`, `velocity`, `acceleration`, `forceTotal`, `forceActuation`,
`forceConstraint`, `forceInternalMechanics`, `powerInternalMechanics` (N×6 each);
`output.constraints[i]` holds `position`, `velocity`, `acceleration`, `forceConstraint`. Details in
[Outputs](outputs.md) and [Theory](../theory/simulink-mapping.md).

## Tendon PTOs (pywecsim extension)

`wecsim.pto.TendonPTOPlugin` models N tension-only tendons between a fairlead on one body and a
padeye on another, each in series with a sheave PTO on the fairlead body (the drivetrain of the
Oscilla Power Triton and of many tethered point absorbers). It is a plugin, not a constraint:
both bodies stay free and the tendon forces act at the attachment points.

T = k_t max(d − L₀ − s, 0)  and  T = F₀ + k s + F_d(ṡ) + F_f(ṡ) + F_e(s) + m s̈,

with the payout s a plugin state, any damper law F_d (`damper_pair("linear" | "carreau" |
"power", ...)`), symmetric end stops F_e, viscous + regularised Coulomb friction
F_f = c_v ṡ + F_c tanh(ṡ/v_ε) and an effective sheave/chain mass m. The inertia term is
treated in one of two ways:

* `inertia_scheme="explicit"` (default): the payout acceleration of the previous major step.
  A warning is raised if m/(c₀ dt) > 0.2 at ṡ = 0. A shear-thinning damper has a lower slope at
  high payout rates, so the condition can still fail there and the run then diverges. Two of
  the 140 jobs of the Triton ensemble (both WT16) did this.
* `inertia_scheme="implicit"`: m (ṡ − ṡ_prev)/dt, backward Euler in the payout rate (one update
  per major step); the combined law F_d + F_f + (m/dt) ṡ is inverted instead. This removes the
  m/c time-step limit of the explicit scheme, so it is the recommended choice for a heavy sheave.
  It is **not** unconditionally stable: the payout s, and with it the tendon and spring
  stiffness K = k_t + k, is still integrated explicitly by the solver. With RK4 the tendon/sheave
  relaxation needs roughly dt·K / (c + m/dt) < 2.8, where c is the slope of the dissipative law
  at the operating rate; above that limit the payout rings at the step frequency (unit test
  `test_implicit_inertia_stiffness_limit`). The massless model has the same limit with m = 0, so
  a sheave mass relaxes it.

```python
from wecsim.pto import TendonPTOPlugin, damper_pair
tendon = TendonPTOPlugin(fairlead, padeye, F0=[138.6, 156.9, 141.4], k=[1797, 1748, 1817], k_t=4e4,
                         dampers=[damper_pair("carreau", c0=1142, vc=0.034, n=0.52)] * 3,
                         endstop_k=2.04e4, endstop_x0=0.052,
                         friction=dict(Fc=[3.6, 4.4, 5.2], c_v=[0, 1.3, 6.8], v_eps=[0.002, 0.005, 0.01]),
                         inertia=[2.4, 0.7, 0.0])
out = wecSim(simu, waves, body, constraint, [], plugins=[tendon])
out.bodies[0].tendonTension, out.bodies[0].ptoPayout, out.bodies[0].frictionForce   # (nt, N)
```

`identify_friction_inertia(residual, v, a)` fits offset + m a + c_v v + F_c tanh(v/v_ε) to a
measured force balance (tendon load cell − spring − damper − end stop) by bounded least squares,
scanning v_ε. It uses no hydrodynamics, so friction and inertia identified this way are not tuned
to the motions they are later compared with ([Triton 1:30](../validation/triton.md),
[Triton 1:20](../validation/triton_wep.md)).

