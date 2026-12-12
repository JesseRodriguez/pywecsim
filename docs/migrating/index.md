# Migrating from WEC-Sim

pywecsim keeps WEC-Sim's vocabulary, so most of what you know carries over. This page lists what
changes when you move from MATLAB to Python. You can also skip migrating altogether and
[run your cases unmodified](running-cases.md).

## Cheat sheet

| Concept | WEC-Sim (MATLAB) | pywecsim (Python) |
|---|---|---|
| Import | (on the MATLAB path) | `from wecsim import simulationClass, waveClass, bodyClass, constraintClass, ptoClass, mooringClass, wecSim` |
| Run | `wecSim` (script reading `wecSimInputFile.m`) | `output = wecSim(simu, waves, body, constraint, pto, mooring)` |
| Object arrays | `body(1)`, `body(2)` (1-based) | `body = [bodyClass(...), bodyClass(...)]`, `body[0]` is `body(1)` |
| Referring to a body | `body(2)` | 1-based number `2`, the object `body[1]`, or the string `'body(2)'` |
| Struct properties | `body(1).morisonElement.cd = [1 1 0];` | `body[0].morisonElement["cd"] = [1, 1, 0]` (dicts). `waveClass` structs such as `waves.bem.option` also allow attribute access |
| Matrices | `[1 2; 3 4]`, `zeros(6)` | `np.array([[1, 2], [3, 4]])`, `np.zeros((6, 6))`; plain lists work for vectors |
| Element indexing | `body(1).linearDamping(5,5) = 1e7` | `body[0].linearDamping[4, 4] = 1e7` (0-based) |
| Strings | `'regular'` | `"regular"` |
| Constraint/PTO block | dragged from the library into the `.slx` | `type=` argument: `ptoClass("PTO1", "Translational PTO")` |
| Wiring | Simulink lines to ports B and F | `base=`, `follower=`: `'world'`, a body (number/object) or another joint (`'pto(1)'`) |
| `simu.simMechanicsFile` | the model to run | ignored for Python-built models; read by `load_wecsim_case` |
| User Simulink blocks | subsystems in the `.slx` | [plugins](../user-guide/plugins.md) passed as `wecSim(..., plugins=[...])` |
| `controller(1).proportional.Kp` | controller subsystem + struct | `wecsim.controls.PassiveController(pto, Kp)` or `from_wecsim_controller(...)` |
| Outputs | `output.bodies(1).position(:,3)` | `output.bodies[0].position[:, 2]` |
| Plotting | `output.plotResponse(1,3)` | `output.plotResponse(1, 3)` (methods keep 1-based body/DOF numbers) |
| Saving | `simu.saveStructure = 1` etc. | the same flags (`saveWorkspace` defaults to `0`), or `output.save_mat(...)`, `output.save_h5(...)`, `output.writeText()` |
| MCR | `wecSimMCR`, `wecSimPCT` | `wecsim.mcr.wecSimMCR(...)`, `wecSimPCT(...)`, `pywecsim mcr` |
| BEMIO | `readWAMIT`, `radiationIRF`, `writeBEMIOH5` ... | `wecsim.bemio.read_wamit`, ... (camelCase aliases too) |
| WAMIT | WAMIT | `wecsim.bem` (Capytaine), `pywecsim bem case.yaml` |
| ParaView | `simu.paraview.option = 1` | the same, or `wecsim.io.paraview.write_paraview(output, simu, body, waves)` |

## Side by side: the RM3 input file

=== "MATLAB: wecSimInputFile.m"

    ```matlab
    simu = simulationClass();
    simu.simMechanicsFile = 'RM3.slx';
    simu.rampTime = 100; simu.endTime = 400; simu.dt = 0.1;

    waves = waveClass('regular');
    waves.height = 2.5; waves.period = 8;

    body(1) = bodyClass('hydroData/rm3.h5');
    body(1).geometryFile = 'geometry/float.stl';
    body(1).mass = 'equilibrium';
    body(1).inertia = [20907301 21306090.66 37085481.11];
    body(2) = bodyClass('hydroData/rm3.h5');
    body(2).geometryFile = 'geometry/plate.stl';
    body(2).mass = 'equilibrium';
    body(2).inertia = [94419614.57 94407091.24 28542224.82];

    constraint(1) = constraintClass('Constraint1');   % block + wiring in RM3.slx
    constraint(1).location = [0 0 0];

    pto(1) = ptoClass('PTO1');                         % block + wiring in RM3.slx
    pto(1).stiffness = 0;
    pto(1).damping = 1200000;
    pto(1).location = [0 0 0];
    ```

=== "Python: rm3.py"

    ```python
    from wecsim import *

    simu = simulationClass()
    simu.rampTime = 100; simu.endTime = 400; simu.dt = 0.1

    waves = waveClass("regular")
    waves.height = 2.5; waves.period = 8

    body = [bodyClass("hydroData/rm3.h5"), bodyClass("hydroData/rm3.h5")]
    body[0].geometryFile = "geometry/float.stl"
    body[0].mass = "equilibrium"
    body[0].inertia = [20907301, 21306090.66, 37085481.11]
    body[1].geometryFile = "geometry/plate.stl"
    body[1].mass = "equilibrium"
    body[1].inertia = [94419614.57, 94407091.24, 28542224.82]

    constraint = [constraintClass("Constraint1", "Floating (3DOF)", base="world", follower=2)]
    constraint[0].location = [0, 0, 0]

    pto = [ptoClass("PTO1", "Translational PTO", base=2, follower=1)]
    pto[0].stiffness = 0
    pto[0].damping = 1200000
    pto[0].location = [0, 0, 0]

    output = wecSim(simu, waves, body, constraint, pto)
    ```

=== "Translated (pywecsim translate)"

    ```python
    from wecsim.io.mlab import *        # MATLAB shims (MList, MStruct, mat, colon, ...)
    from wecsim.io.classes import *     # simulationClass, bodyClass, waveClass, ...
    simu = simulationClass()
    simu.simMechanicsFile = 'RM3.slx'
    ...
    body = MList()                      # 1-based container: body[1] is body(1)
    body[1] = bodyClass('hydroData/rm3.h5')
    body[1].mass = 'equilibrium'
    ...
    ```

## Where did the Simulink model go?

The `.slx` model carries three kinds of information. In pywecsim they live here:

```mermaid
flowchart TB
    subgraph SLX["WEC-Sim Simulink model (.slx)"]
        A["Library blocks<br/>Rigid Body, Floating (3DOF), Translational PTO, MooringMatrix ..."]
        B["Lines between ports<br/>B = base, F = follower"]
        C["User blocks<br/>controllers, filters, PTO-Sim diagrams, custom forces"]
    end
    A -->|"type='Floating (3DOF)'"| P1["constraintClass / ptoClass / mooringClass .type"]
    B -->|"base='world', follower=2"| P2[".base / .follower"]
    C -->|"ForcePlugin subclasses"| P3["wecSim(..., plugins=[...])"]
```

1. **Library blocks** become the `type` string. Use the Simulink block name: `'Fixed'`,
   `'Floating (3DOF)'`, `'Floating (6DOF)'`, `'Translational'`, `'Rotational'`, `'Spherical'`,
   `'Translational PTO'`, `'Rotational PTO'`, `'Translational PTO Actuation Force'`, ... See
   [Constraints & PTOs](../user-guide/constraints-ptos.md). The motion signal wired into an
   *Actuation Motion* block becomes `pto.motion = lambda t: (x, v, a)`.
2. **Connections** become `base`/`follower`. WEC-Sim's port semantics are kept: forces and
   relative motions are follower relative to base, in the base frame. Note that WEC-Sim's
   *Translational PTO* block has F on the left and B on the right.
3. **User blocks** become [plugins](../user-guide/plugins.md). Common ones ship with pywecsim:
   [controllers](../user-guide/controls.md), [PTO-Sim diagrams](../user-guide/ptosim.md) and the
   [MOST turbine](../user-guide/most.md).

When you run a MATLAB case, `load_wecsim_case` reads 1 and 2 from the `.slx` automatically.
Only 3 needs porting.

## Things that behave differently

| Topic | Difference |
|---|---|
| Indexing | Python lists and arrays are 0-based. Fields that mirror MATLAB values (`dofStart`, body numbers in `base`/`follower`, `plotResponse(bodyNum, comp)`, `imcr`) keep WEC-Sim's 1-based values |
| Struct-like properties | most are Python dicts (`body.morisonElement["cd"]`, `pto.hardStops["upperLimitSpecify"]`); `waveClass` uses `MStruct` (dict + attribute access) |
| File output | `simu.saveWorkspace` defaults to `0` (WEC-Sim: `1`), so `wecSim()` writes nothing unless `saveWorkspace`, `saveStructure`, `saveText` or `paraview['option']` is set (see [Outputs](../user-guide/outputs.md#saving)) |
| Random phases | identical to MATLAB for `phaseSeed = 1` with ≤ 500 frequency × direction draws, otherwise reproducible but different (see [Waves](../user-guide/waves.md#random-phases)) |
| Solvers | `ode1be`/`ode14x` are implemented (backward Euler with Newton; extrapolated backward Euler), but not bit-identical to Simulink; variable-step solvers map onto scipy (see [Simulation](../user-guide/simulation.md#solver)) |
| Visualisation | no Simscape Mechanics Explorer; use Matplotlib plots or ParaView files |

Continue with [Running unmodified cases](running-cases.md) and
[Coverage & reproduced quirks](coverage.md).
