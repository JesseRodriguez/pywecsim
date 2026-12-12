# PTO-Sim

PTO-Sim is WEC-Sim's library of power-take-off components (generators, hydraulic cylinders, valves,
accumulators, motors, motion converters). In WEC-Sim they are Simulink blocks wired inside a user
subsystem between the `Response` bus of an *Actuation Force/Torque* PTO and its force input. In
pywecsim the same blocks are Python classes wired with a small signal-flow engine,
`PTOSimDiagram`, which runs as a solver [plugin](plugins.md).

## Overview

```mermaid
flowchart LR
    PTO["pto (Actuation Force)<br/>response bus"] -->|pto.response| G["PTO-Sim blocks"]
    G -->|"Force"| F["pto.force"]
    F --> PTO
```

1. Describe each block's parameters with a `ptoSimClass` (same fields as `ptoSimClass.m`).
2. Build a `PTOSimDiagram(pto)` and `add` the blocks, `connect` their ports.
3. Pass the diagram to `wecSim(..., plugins=[net])`; the block signals appear in `output.ptoSim`.

The PTO must be a 1-DOF *Translational PTO Actuation Force* or *Rotational PTO Actuation Torque*
joint in the kinematic tree (not a loop-closing joint).

## ptoSimClass

=== "MATLAB (WEC-Sim)"
    ```matlab
    ptoSim(1) = ptoSimClass('PTOSim1');
    ptoSim(1).type = 'ddLinearGen';
    ptoSim(1).directLinearGenerator.Bfric = 100;
    ptoSim(1).directLinearGenerator.tau_p = 0.072;
    ptoSim(1).directLinearGenerator.lambda_fd = 8;
    ptoSim(1).directLinearGenerator.lambda_sq_0 = 0;
    ptoSim(1).directLinearGenerator.lambda_sd_0 = 8;
    ptoSim(1).directLinearGenerator.Rs = 4.58;
    ptoSim(1).directLinearGenerator.Ls = 0.285;
    ptoSim(1).directLinearGenerator.theta_d_0 = 0;
    ptoSim(1).directLinearGenerator.Rload = -117.6;
    ```
=== "Python (pywecsim)"
    ```python
    from wecsim.ptosim import ptoSimClass, setup_ptosim

    ps = ptoSimClass("ddLinearGen")
    g = ps.directLinearGenerator          # MStruct: attribute or key access
    g.Bfric, g.tau_p, g.lambda_fd = 100, 0.072, 8
    g.lambda_sq_0, g.lambda_sd_0, g.theta_d_0 = 0, 8, 0
    g.Rs, g.Ls, g.Rload = 4.58, 0.285, -117.6
    ptoSim = setup_ptosim([ps])           # checkInputs + 1-based numbering
    ```

All parameter structs exist on every instance with WEC-Sim's defaults (`'NOT DEFINED'` where
WEC-Sim has none; using an undefined value raises an error). `type` selects the block and its
`typeNum`, which names the logged signals:

| `type` | `typeNum` | Parameter struct | Block class | Logged signals (`output.ptoSim[i]`) |
|---|---|---|---|---|
| `electricGen` | 1 | `electricGeneratorEC` | `ElectricGeneratorEC` | `torqueEM, shaftSpeed, current, voltage` |
| `hydraulicCyl` | 2 | `hydPistonCompressible` | `CompressibleFluidPiston` | `pressureA, forcePTO, pressureB` |
| `hydraulicAcc` | 3 | `gasHydAccumulator` | `GasChargedAccumulator` | `pressure, flowRate` |
| `rectCheckValve` | 4 | `rectifyingCheckValve` | `RectifyingCheckValve` | `flowRateA, flowRateB, flowRateC, flowRateD` |
| `hydraulicMotor` | 5 | `hydraulicMotor` | `HydraulicMotor` | `shaftSpeed, torque, deltaP, flowRate` |
| `linCrank` | 6 | `linearCrank` | `RotaryToLinearCrank` | `ptoTorque, angPosition, angVelocity` |
| `adjustableRod` | 7 | `adjustableRod` | `RotaryToLinearAdjustableRod` | `ptoTorque, angPosition, angVelocity` |
| `checkValve` | 8 | `checkValve` | `CheckValve` | `flowCheckValve, deltaPCheckValve` |
| `ddLinearGen` | 9 | `directLinearGenerator` | `DirectDriveLinearGenerator` | `absPower, force, fricForce, Ia, Ib, Ic, Va, Vb, Vc, vel, elecPower` |
| `ddRotaryGen` | 10 | `directRotaryGenerator` | `DirectDriveRotaryGenerator` | `absPower, Torque, fricTorque, Ia, Ib, Ic, Va, Vb, Vc, vel, elecPower` |
| `simpleDDPTO` | 11 | `simpleDirectDrivePTO` | `SimpleDirectDrivePTO` | `velocity, absPower, force, inertiaForce, fricForce, genForce, current, voltage, I2RLosses, elecPower` |

??? info "Parameter fields per struct"
    | Struct | Fields (defaults: `'NOT DEFINED'` unless given) |
    |---|---|
    | `adjustableRod` | `crank, offset, rodInit` |
    | `checkValve` | `k1, rho, pMax, pMin, k2, Amin, Amax, Cd` |
    | `directLinearGenerator` | `tau_p, theta_d_0, Bfric, lambda_sd_0, Rs, lambda_fd, Ls, lambda_sq_0, Rload` |
    | `directRotaryGenerator` | `radius` + the `directLinearGenerator` fields |
    | `electricGeneratorEC` | `Ra=0.1, La=0.1, Ke=0.1, Jem=0.1, bShaft=0.1, currentIni=0, wShaftIni=0` |
    | `gasHydAccumulator` | `vI0=0.1, pIprecharge=0.1` |
    | `hydPistonCompressible` | `xi_piston, Ap_A, Ap_B, bulkModulus, pistonStroke, pAi, pBi` |
    | `hydraulicMotor` | `displacement, effModel, effTableShaftSpeed, effTableDeltaP, effTableVolEff, effTableMechEff, wNominal, deltaPNominal, visNominal, densityNominal, effVolNom, torqueNoLoad, torqueVsPressure, rho, viscosity` |
    | `linearCrank` | `crank, offset, rodLength` |
    | `rectifyingCheckValve` | `Cd, Amax, Amin, pMax, pMin, rho, k1, k2` |
    | `simpleDirectDrivePTO` | `torqueConstant, gearRatio, drivetrainInertia, drivetrainFriction, windingResistance, windingInductance` |

## Block ports

| Block | Inputs | Outputs |
|---|---|---|
| `DirectDriveLinearGenerator(ps)` | `Response` | `Force` |
| `DirectDriveRotaryGenerator(ps, index=3)` | `Response` | `Torque` |
| `ElectricGeneratorEC(ps)` | `Tload`, `Rload` | `EMOutput` (bus, e.g. `shaftSpeed`) |
| `SimpleDirectDrivePTO(ps)` | `Control Force`, `Velocity` | `Force` |
| `CheckValve(ps)` | `DeltaP` | `Qcv` |
| `RectifyingCheckValve(ps)` | `PA, PB, PC, PD` | `QA, QB, QC, QD` |
| `CompressibleFluidPiston(ps, index=3)` | `QA, QB, Response` | `ForcePTO, PA, PB` |
| `GasChargedAccumulator(ps)` | `FlowRate` | `Pressure` |
| `HydraulicMotor(ps)` | `Displ, DeltaP, ShaftSpeed` | `Torque, FlowRate` |
| `RotaryToLinearCrank(ps)`, `RotaryToLinearAdjustableRod(ps)` | `AngularResponse, Force` | `LinearResponse, Torque` |

Generic Simulink glue blocks live in `wecsim.ptosim.signals`: `Constant(value)`, `Gain(k)`,
`Sum("+-")` (inputs `u1, u2, …`), `Fcn(fn, n_inputs)`, `BusSelector(field, index=None)` (1-based
element), `DiscretePID(P, I, x0=0)` (parallel form, D = 0, Forward Euler at `simu.dt`),
`Relay(on, off, on_value, off_value, initial_on)`, `UnitDelay(x0)` and `TransferFcn1(tau, x0)`
(`1/(τs + 1)`). Their ports are `u`/`u1…` → `y` (`BusSelector`: `bus` → `y`; `DiscretePID`: `e` → `y`).

## Building a diagram

```python
from wecsim import ptoClass, wecSim
from wecsim.ptosim import PTOSimDiagram, DirectDriveLinearGenerator

pto = [ptoClass("PTO1", "Translational PTO Actuation Force", base=2, follower=1)]
pto[0].location = [0, 0, 0]

net = PTOSimDiagram(pto[0])
net.add("gen", DirectDriveLinearGenerator(ptoSim[0]))
net.connect("pto.response", "gen.Response")     # the PTO's Response bus
net.connect("gen.Force", "pto.force")           # back into the actuation input
net.probe("genForce", "gen.Force")              # optional extra logging

output = wecSim(simu, waves, body, constraint, pto, plugins=[net])
output.ptoSim[0].elecPower
net.signal("genForce")                          # probe history at every major step
```

* `connect(src, dst)`: `src` is `"block.port"`, `"pto.response"` or a constant number; `dst` is
  `"block.port"` or `"pto.force"` (the actuation force/torque). Unconnected inputs, unknown ports and
  algebraic loops are reported when the run starts.
* The `Response` bus is `{position, velocity, acceleration}` 6-vectors with the joint coordinate in
  index 3 (translational) or 5 (rotational), as WEC-Sim's actuation blocks output it. The
  acceleration entry is 0 inside the diagram (no PTO-Sim block uses it).
* Continuous block states (integrators, transfer functions) are integrated by the main solver with
  the bodies; discrete states (discrete integrators, PID, delays, discrete derivatives) update once
  per `simu.dt` with Simulink major/minor-step semantics.
* The logged forces equal `output.ptos[i].forceActuation`.

### Ready-made chains

`wecsim.ptosim.chains` reproduces the diagrams of the PTO-Sim applications:

| Function | Diagram |
|---|---|
| `direct_drive_diagram(pto, ptosim, rotary_index=None)` | `Response → Direct Drive Linear/Rotary Generator → force` ([RM3_DD_PTO](https://github.com/JesseRodriguez/pywecsim/tree/main/examples/applications/PTO-Sim/RM3/RM3_DD_PTO)) |
| `hydraulic_diagram(pto, piston, rcv, acc_hp, acc_lp, motor, generator, shaft_speed_ref, P, I, conversion=None, displacement=1.0)` | piston ↔ rectifying check valve → HP/LP accumulators → hydraulic motor → generator, with a PI shaft-speed controller on `Rload`; `conversion` = a crank / adjustable-rod `ptoSimClass` for rotational PTOs ([RM3_cHydraulic_PTO](https://github.com/JesseRodriguez/pywecsim/tree/main/examples/applications/PTO-Sim/RM3/RM3_cHydraulic_PTO), [OSWEC_Hydraulic_PTO](https://github.com/JesseRodriguez/pywecsim/tree/main/examples/applications/PTO-Sim/OSWEC/OSWEC_Hydraulic_PTO), [OSWEC_Hydraulic_Crank_PTO](https://github.com/JesseRodriguez/pywecsim/tree/main/examples/applications/PTO-Sim/OSWEC/OSWEC_Hydraulic_Crank_PTO)) |
| `reactive_dd_diagram(pto, ptosim, Kp, Ki)` | reactive (PI) control force → Simple Direct Drive PTO ([Controls/ReactiveWithPTO](https://github.com/JesseRodriguez/pywecsim/tree/main/examples/applications/Controls/ReactiveWithPTO)) |

```python
from wecsim.ptosim.chains import direct_drive_diagram
net = direct_drive_diagram(pto[0], ptoSim[0])
output = wecSim(simu, waves, body, constraint, pto, plugins=[net])
```

### Testing a diagram without hydrodynamics

`run_prescribed(net, q, qd, t_end, dt, rotational=False, t0=0.0, dtOut=None)` drives a diagram with
a prescribed PTO motion (`q(t)`, `qd(t)` callables) using the same major/minor-step semantics and
returns `dict(time, force, states)`; block logs are in `net.ptosim_outputs()`.

## Writing your own block

Subclass `wecsim.ptosim.Block`: declare `inputs`, `outputs`, the number of continuous/discrete
states, and implement `output(t, xc, xd, u)` (plus `deriv` for continuous and `update` for discrete
states). See the docstrings in `wecsim/ptosim/diagram.py` and [Plugins](plugins.md).

!!! note "Library quirks kept"
    Equations are transcribed block by block from `WECSim_Lib_PTOSim.slx`, including its quirks
    (e.g. the argument order of the hydraulic-motor efficiency lookup). The direct-drive generators
    read `Response.velocity(3)` in both the linear and the rotary block, as in the library.
