# Controls

WEC-Sim implements PTO controllers as user Simulink subsystems that feed the actuation input of a
*Translational PTO Actuation Force* (or *Rotational PTO Actuation Torque*) block. pywecsim ships the
controllers of `WEC-Sim_Applications/Controls` as solver [plugins](plugins.md) in
`wecsim.controls`; more elaborate controllers (MPC, WECCCOMP, load mitigation) are ported in the
applications.

## Built-in controllers

| Class | WEC-Sim model | Control law (force on the PTO joint) |
|---|---|---|
| `PassiveController(pto, Kp)` | Passive (P) | `F = −Kp·v` |
| `ReactiveController(pto, Kp, Ki)` | Reactive (PI) | `F = −Kp·v − Ki·x` |
| `LatchingController(pto, latchTime, Kp, forceCoeff)` | `latchingTime.m` | latched: `F = −forceCoeff·v`; otherwise `−Kp·v` |
| `DeclutchingController(pto, declutchTime, Kp)` | `declutching.m` | declutched: `F = 0`; otherwise `−Kp·v` |
| `CallableController(pto, fn)` | – | `F = fn(t, x, v)` (any stateless user law) |

`x` and `v` are the PTO joint position and velocity (follower relative to base). All controllers
require a 1-DOF translational or rotational PTO. The force is applied through the joint and logged
in `output.ptos[i].forceActuation`; each controller also keeps `ctrl.log` (`time`, `force` at every
major step, plus `switched` for latching/declutching).

=== "MATLAB (WEC-Sim)"
    ```matlab
    % wecSimInputFile.m
    controller(1).proportionalIntegral.Kp = 4.9181e4;
    controller(1).proportionalIntegral.Ki = -5.7335e5;
    pto(1) = ptoClass('PTO1');   % 'Translational PTO Actuation Force' block in the .slx,
    pto(1).stiffness = 0;        % actuation input driven by the PI subsystem
    pto(1).damping = 0;
    pto(1).location = [0 0 0];
    ```
=== "Python (pywecsim)"
    ```python
    from wecsim import ptoClass, wecSim
    from wecsim.controls import ReactiveController

    pto = [ptoClass("PTO1", "Translational PTO Actuation Force", base="world", follower=1)]
    pto[0].location = [0, 0, 0]

    ctrl = ReactiveController(pto[0], Kp=4.9181e4, Ki=-5.7335e5)
    output = wecSim(simu, waves, body, constraint, pto, plugins=[ctrl])
    P = -output.ptos[0].powerInternalMechanics       # passive part (zero here)
    F = output.ptos[0].forceActuation[:, 2]          # controller force
    ```

From a translated input file, `from_wecsim_controller(controller, pto)` builds the right plugin from
WEC-Sim's `controller(1)` struct (`proportional.Kp`, `proportionalIntegral.Kp/Ki`,
`latching.latchTime/Kp/forceCoeff`, `declutching.declutchTime/Kp`):

```python
from wecsim import wecSim
from wecsim.io.matlab_input import load_wecsim_case
from wecsim.controls import from_wecsim_controller

# an unmodified WEC-Sim_Applications case folder
case = load_wecsim_case("WEC-Sim_Applications/Controls/Latching")
ctrl = from_wecsim_controller(case["namespace"]["controller"][1], case["pto"][0])
output = wecSim(case["simu"], case["waves"], case["body"], case["constraint"], case["pto"],
                plugins=[ctrl])
```

!!! note "Indexing"
    `case["pto"]` is a plain 0-based list, but variables of the translated MATLAB workspace (here
    `controller`) are 1-based `MList`s, so `controller(1)` is `controller[1]`
    ([Migrating](../migrating/index.md)).

### Simulink Memory-block timing

The latching/declutching state machines use Simulink `Memory` blocks. pywecsim reproduces their
timing: at a major step the output uses the memory of the previous major step, then the memory
updates, and the RK stages of the step see the new memory. A switch starts when the velocity changes
sign relative to the previous major step, the controller is not already switched, and more than
0.2 s have passed in the normal state; it lasts `latchTime` / `declutchTime`.

### A quick custom law

For a stateless law you do not need a plugin; set `pto.controller` instead (see
[Constraints & PTOs](constraints-ptos.md#controllers-and-actuation)):

```python
pto[0].controller = lambda t, q, qd: -2e5 * qd[0]
```

Use `CallableController` if you want the major-step `log`. For controllers with internal states,
sample-and-hold logic or optimisation, write a [plugin](plugins.md): implement `major_update`
(discrete updates at each major step), `forces` (yield `(pto, "joint", np.array([F]))`) and, for
continuous states, `n_states` / `initial_states` / `state_derivative`.

## Application controllers

These are ported as application-level plugins (they live next to the application, not in the
package):

| Application | Controller |
|---|---|
| [Controls/Passive (P)](https://github.com/JesseRodriguez/pywecsim/tree/main/examples/applications/Controls/Passive%20%28P%29), [Reactive (PI)](https://github.com/JesseRodriguez/pywecsim/tree/main/examples/applications/Controls/Reactive%20%28PI%29), [Latching](https://github.com/JesseRodriguez/pywecsim/tree/main/examples/applications/Controls/Latching), [Declutching](https://github.com/JesseRodriguez/pywecsim/tree/main/examples/applications/Controls/Declutching) | the `wecsim.controls` classes above, with optimal-gain / optimal-time calculations and MCR sweeps |
| [Controls/ReactiveWithPTO](https://github.com/JesseRodriguez/pywecsim/tree/main/examples/applications/Controls/ReactiveWithPTO) | PI control through a PTO-Sim Simple Direct Drive PTO ([PTO-Sim](ptosim.md)) |
| [Controls/MPC](https://github.com/JesseRodriguez/pywecsim/tree/main/examples/applications/Controls/MPC) | model predictive control: AR excitation prediction, 9-state plant model, QP solved every 0.5 s (`mpc_controller.py`, `MPCController` plugin) |
| [WECCCOMP](https://github.com/JesseRodriguez/pywecsim/tree/main/examples/applications/WECCCOMP/WECCCOMP), [WECCCOMP_Fault_Implementation](https://github.com/JesseRodriguez/pywecsim/tree/main/examples/applications/WECCCOMP/WECCCOMP_Fault_Implementation), [WECCCOMP_Nonlinear_Model_Predictive](https://github.com/JesseRodriguez/pywecsim/tree/main/examples/applications/WECCCOMP/WECCCOMP_Nonlinear_Model_Predictive) | WaveStar controllers of the WEC Control Competition (four-bar linkage with a closed kinematic loop) |
| [Load_Mitigating_Controls/ControlTests](https://github.com/JesseRodriguez/pywecsim/tree/main/examples/applications/Load_Mitigating_Controls/ControlTests), [CalcImpedance](https://github.com/JesseRodriguez/pywecsim/tree/main/examples/applications/Load_Mitigating_Controls/CalcImpedance) | self-tuning, load-mitigating PI control of the 3-DOF WaveBot |

### MPC timing

The MPC model (`sphereMPC.slx`) runs multitasking with automatically inserted rate transitions, and
the Simulink XML does not settle whether the direct optimiser→force-integrator link gets a unit
delay. The ported `MPCController` therefore has a `timing` option:

* `"multitasking"` (default): both slow-to-fast links delayed by one 0.5 s step,
* `"multitasking_literal"`: only the explicit D2C rate transition delayed,
* `"singletasking"`: no delay (zero-order hold).

!!! warning "Cannot be confirmed without Simulink"
    Which of these Simulink actually executes is unknown; the application README compares all
    three with the WEC-Sim documentation's MPC results.
