# Simulation settings — `simulationClass`

`simu = simulationClass()` holds the global settings: time span, step size, solver, radiation
method and fluid properties. Property names and defaults are identical to WEC-Sim v7
(`source/objects/simulationClass.m`). The Python-only options are marked :material-language-python:.

=== "MATLAB (WEC-Sim)"

    ```matlab
    simu = simulationClass();
    simu.simMechanicsFile = 'RM3.slx';
    simu.mode = 'normal';
    simu.explorer = 'on';
    simu.startTime = 0;
    simu.rampTime = 100;
    simu.endTime = 400;
    simu.dt = 0.1;
    simu.solver = 'ode4';
    simu.cicEndTime = 30;
    simu.stateSpace = 1;
    ```

=== "Python (pywecsim)"

    ```python
    from wecsim import simulationClass

    simu = simulationClass()
    simu.startTime = 0
    simu.rampTime = 100
    simu.endTime = 400
    simu.dt = 0.1
    simu.solver = "ode4"
    simu.cicEndTime = 30
    simu.stateSpace = 1
    simu.addedMassMethod = "wecsim"   # Python-only, see below
    ```

## Property reference

### Time

| Property | Default | Units | Description |
|---|---|---|---|
| `startTime` | `0` | s | Start time. Clock, ramp and excitation use absolute time. |
| `endTime` | **required** | s | End time (`checkInputs` raises if missing or `< startTime`). |
| `dt` | `0.1` | s | Fixed step (fixed-step solvers) or maximum step (variable step). |
| `dtOut` | `dt` | s | Output sample time (decimation of the logged signals, all solvers). Values `< dt` are raised to `dt`. |
| `rampTime` | `100` | s | Excitation ramp \(R(t)=\tfrac12\left(1-\cos\frac{\pi t}{T_r}\right)\) for \(t<T_r\). `0` switches it off. |
| `cicDt` | `dt` | s | Sample time of the radiation convolution integral (and FIR). |
| `cicEndTime` | `60` | s | Length of the convolution kernel; must not exceed the IRF length in the `.h5`. |
| `morisonDt` | `dt` | s | Sample time of Morison forces in regular/irregular waves (zero-order hold). |
| `nonlinearDt` | `dt` | s | Sample time of nonlinear buoyancy/Froude–Krylov (zero-order hold). |

`simu.setup()` (called by `wecSim`) builds `simu.time = startTime + dt·(0..N)`,
`simu.maxIt` and `simu.cicTime = 0:cicDt:cicEndTime`, as WEC-Sim does.

### Solver

| Property | Default | Values | Description |
|---|---|---|---|
| `solver` | `'ode4'` | see below | Integration scheme (Simulink solver name). |
| `stateSpace` | `0` | `0`/`1` | `1`: radiation memory from the state-space realisation in the `.h5` (`radiationIRFSS`). |
| `FIR` | `0` | `0`/`1` | `1`: radiation memory as a discrete FIR filter at `cicDt` (rectangle rule, as WEC-Sim). |
| `b2b` | `0` | `0`/`1` | Body-to-body hydrodynamic interaction (6N × 6N radiation coupling). |
| `addedMassMethod` :material-language-python: | `'wecsim'` | `'wecsim'`, `'implicit'` | How added mass enters the equations of motion; see [below](#added-mass-method). |
| `cicExtrapolation` :material-language-python: | `'pchip'` | `'pchip'`, `'zoh'` | How the discrete convolution force is evaluated between major steps; see [below](#convolution-extrapolation). |
| `restoreTranslationalAddedMass` :material-language-python: | `False` | bool | Fix WEC-Sim v7.1's `forceAddedMass` post-processing quirk (see [Outputs](outputs.md#added-mass-force-quirk)). |

**Radiation method.** Like WEC-Sim's `radiation_option` variant, the method follows from the wave
type and these flags:

| Waves | `stateSpace` | `FIR` | Radiation force |
|---|---|---|---|
| `noWave`, `regular` | – | – | constant coefficients \(B(\omega)\,v\), \(A(\omega)\) |
| any other type | `1` | – | state space \(\dot x_r = A_r x_r + B_r v,\; F = C_r x_r\) |
| any other type | `0` | `1` | FIR filter at `cicDt` |
| any other type | `0` | `0` | convolution integral at `cicDt` (default) |

**Solvers.** Fixed-step solvers reproduce Simulink's major/minor step semantics. Discrete blocks
(convolution, Morison, nonlinear hydro, PTO-Sim, controllers) update once per major step and are
held or extrapolated during the Runge–Kutta stages.

| `simu.solver` | pywecsim integrator |
|---|---|
| `ode1`, `ode2`, `ode3`, `ode4` (default), `ode5`, `ode8` | Explicit fixed-step Runge–Kutta with Simulink's Butcher tableaux (Euler, Heun, Bogacki–Shampine, RK4, Dormand–Prince 5, Dormand–Prince 8) |
| `ode1be` | Implicit backward Euler; Newton iterations with a finite-difference Jacobian frozen over the step |
| `ode14x` | Implicit extrapolation: backward-Euler solutions with 1, 2, 3 and 4 substeps combined by Aitken–Neville extrapolation (order ≈ 4) |
| `ode45` | `scipy.integrate.solve_ivp(method='RK45')`, restarted at every `dt` (max step `dt`) |
| `ode23` | `RK23` |
| `ode113` | `DOP853` (scipy has no Adams–Bashforth–Moulton) |
| `ode15s`, `daessc` | `BDF` |
| `ode23s`, `ode23t`, `ode23tb` | `Radau` |

Variable-step runs use `rtol = 1e-3` and `atol = 1e-6` (Simulink defaults), with `MaxStep = dt`
as in WEC-Sim. Discrete states update and outputs are logged at every multiple of `dt`.

**`dtOut`.** For every solver, major steps (and discrete updates) still happen every `dt`; the
logged signals are then decimated by `round(dtOut/dt)`.

!!! note "Implicit solvers"
    `ode1be` and `ode14x` follow Simulink's schemes but not its exact Newton/Jacobian strategy, so
    results agree to the order of the method rather than bit for bit. Each step costs one
    finite-difference Jacobian (one derivative call per state), so they are considerably slower than `ode4`.

!!! tip "Use `ode4`"
    WEC-Sim's reference results use `ode4`, and it is the fastest choice. pywecsim matches
    WEC-Sim most closely with fixed-step solvers. Variable-step solvers are supported, but
    scipy's step-size control is not Simulink's, so expect small differences.

### Fluid and domain

| Property | Default | Units | Description |
|---|---|---|---|
| `rho` | `1000` | kg/m³ | Water density (re-dimensionalises the BEMIO coefficients). |
| `gravity` | `9.81` | m/s² | Gravitational acceleration. |
| `domainSize` | `200` | m | Size of the free-surface grid for visualisation and nonlinear hydro STL import. |

### Output, visualisation and run control

| Property | Default | Description |
|---|---|---|
| `paraview` | `{'option': 0, 'startTime': None, 'endTime': None, 'dt': None, 'path': 'vtk'}` | ParaView export settings, used by `wecsim.io.paraview.write_paraview` (see [Outputs](outputs.md#paraview)). With `option = 1`, body geometry is imported at start-up and the VTK files are written to `path` (relative to `caseDir`) after the run. |
| `pressure` | `0` | `1`: log the panel pressures of nonlinear-hydro bodies (`cellPressures_*`). |
| `mcrMatFile`, `mcrExcelFile` | `''` | MCR case table (see [MCR](mcr.md)). |
| `saveWorkspace` | `0` | `1`: write `<model>_matlabWorkspace.mat` after the run. **WEC-Sim's default is `1`**; pywecsim's is `0`, so nothing is written unless asked. |
| `saveStructure` | `0` | `1`: write `<model>_output.mat` and `<model>_output.h5`. |
| `saveText` | `0` | `1`: write WEC-Sim's ASCII files (`output.writeText`). |
| `outputDir` | `'output'` | Directory (relative to `caseDir`) for the save flags; default for `output.writeText(...)`. |
| `caseDir` | current directory when `simu` is created | Case folder; set by `load_wecsim_case`. |
| `verbose` :material-language-python: | `1` | Print pre-processing and simulation timings. |
| `simMechanicsFile` | `'NOT DEFINED'` | Simulink model of a MATLAB case. Used by `load_wecsim_case` to read the topology; no effect on a Python-built model. |

!!! note "Accepted for compatibility, no effect"
    `mode`, `explorer`, `rateTransition`, `zeroCross` and `reloadH5Data` are stored so that
    MATLAB input files run unchanged, but `wecSim()` does not act on them.

## Added-mass method

WEC-Sim cannot put the frequency-independent added mass \(A_\infty\) into Simscape's mass matrix,
so it breaks the algebraic loop. Part of \(A\) is lumped into the body mass and inertia
(`body.adjMassFactor = 2` for translation; the rotational diagonal and products in full). The
remainder multiplies the acceleration delayed by a **1e-7 s transport delay**. With a fixed
step, that delay is a linear extrapolation from the last two major-step accelerations. See
[Theory](../theory/index.md#added-mass-and-the-algebraic-loop).

| `simu.addedMassMethod` | Behaviour | Use when |
|---|---|---|
| `'wecsim'` (default) | Reproduces WEC-Sim's splitting and transport delay exactly, including the `forceAddedMass`/`forceTotal` post-processing | you want WEC-Sim's numbers (validation, regression, comparisons) |
| `'implicit'` | Puts the full added-mass matrix in the system mass matrix (exact Cummins equation, no delay); logged `forceAddedMass` is the physical \(A\,a\) | you want the physically exact solution; the difference is of order \(\lvert A_{adj}\rvert(\omega\,dt)^2\), about 1 % at \(\omega\,dt \approx 0.08\) |

## Convolution extrapolation

WEC-Sim evaluates the convolution integral in a discrete block at `cicDt`. Between major steps
(Runge–Kutta stages) its output is **pchip-extrapolated** through the last three discrete values
(`extrapFrad.m`). pywecsim does the same by default (`simu.cicExtrapolation = 'pchip'`).
`'zoh'` holds the last discrete value over the stages instead.

## Typical configurations

=== "Regular waves (fast)"

    ```python
    simu.dt = 0.1; simu.rampTime = 100; simu.endTime = 400
    waves = waveClass("regular")         # constant A(ω), B(ω): no memory
    ```

=== "Irregular, convolution"

    ```python
    simu.dt = 0.1; simu.cicEndTime = 30   # ≤ IRF length in the .h5
    waves = waveClass("irregular")
    ```

=== "Irregular, state space"

    ```python
    simu.stateSpace = 1                  # needs radiationIRFSS data in the .h5
    waves = waveClass("irregular")
    ```

=== "Decay test"

    ```python
    waves = waveClass("noWaveCIC")       # no excitation, convolution radiation
    simu.rampTime = 0
    body[0].initial["displacement"] = [0, 0, 1.0]
    ```
