# MOST floating wind

MOST (*Matlab for Offshore Simulation Tool*, MOREnergy Lab) extends WEC-Sim with floating offshore
wind turbines. `wecsim.most` is a Python port: the wind input (`windClass`, TurbSim readers), the
turbine description (`windTurbineClass`), the `MOST_Lib.slx` *Wind turbine* block as a solver plugin,
and the `mostData/mostIO.m` pre-processing.

## Running a MOST case

The quickest route is the unmodified WEC-Sim + MOST case folder:

```python
from wecsim.most import run_most_case

def shorter(case):                      # optional: modify the loaded objects before the run
    case["simu"].endTime = 100

out = run_most_case("WEC-Sim_Applications/MOST", overrides=shorter)
wt = out.windTurbine[0]
wt.rotorSpeed, wt.turbinePower, wt.towerBaseLoad
```

`run_most_case(case_dir, input_file="wecSimInputFile.m", overrides=None, **kw)` translates the input
file, reads `wind` / `windTurbine` from it, and calls `wecSimMOST`. The pre-processed data files
(`mostData/...`) must exist; generate them with `mostIO` (below).

## Building a model in Python

=== "MATLAB (WEC-Sim + MOST)"
    ```matlab
    wind = windClass();
    wind.windDataFile = 'mostData/turbSim/WIND_8mps.mat';
    wind.constantWindFlag = 0;

    windTurbine(1) = windTurbineClass('IEA15MW');
    windTurbine(1).control = 0;                 % 0 Baseline, 1 ROSCO
    windTurbine(1).aeroLoadsType = 1;           % 0 look-up tables, 1 BEM
    windTurbine(1).turbineName = 'mostData/windTurbine/turbine_properties/Properties_IEA15MW.mat';
    windTurbine(1).bladeDataName = 'mostData/windTurbine/turbine_properties/Bladedata_IEA15MW.mat';
    windTurbine(1).controlName = 'mostData/windTurbine/control/Controller_IEA15MW.mat';
    windTurbine(1).aeroLoadsName = 'mostData/windTurbine/aeroloads/aeroloads_IEA15MW.mat';
    ```
=== "Python (pywecsim)"
    ```python
    from wecsim.most import windClass, windTurbineClass, wecSimMOST

    wind = windClass()
    wind.windDataFile = "mostData/turbSim/WIND_8mps.mat"
    wind.constantWindFlag = 0

    wt = windTurbineClass("IEA15MW")
    wt.control = 0                       # 0 Baseline, 1 ROSCO
    wt.aeroLoadsType = 1                 # 0 look-up tables, 1 BEM
    wt.turbineName = "mostData/windTurbine/turbine_properties/Properties_IEA15MW.mat"
    wt.bladeDataName = "mostData/windTurbine/turbine_properties/Bladedata_IEA15MW.mat"
    wt.controlName = "mostData/windTurbine/control/Controller_IEA15MW.mat"
    wt.aeroLoadsName = "mostData/windTurbine/aeroloads/aeroloads_IEA15MW.mat"

    out = wecSimMOST(simu, waves, body, constraint, None, mooring,
                     wind=wind, windTurbine=[wt], case_dir=".")
    ```

!!! note
    The file names above illustrate the layout of the MOST application; use the files your
    `mostIO` run produced. Relative paths are resolved against `case_dir`.

`wecSimMOST(simu, waves, body, constraint=None, pto=None, mooring=None, *, wind, windTurbine,
plugins=None, case_dir=None, fast_mooring=True, **kw)` initialises the MOST objects (as
`initializeWecSim.m` does), adds one `WindTurbinePlugin` per turbine and runs `wecSim`. With
`fast_mooring=True` the quasi-static catenary moorings (`MooringNLStatic`) are solved with a
bit-identical numba port of `fminsearch`. The result has `out.windTurbine[i]`.

## windClass

| Property | Default | Description |
|---|---|---|
| `windDataFile` | `""` | `.mat` wind table from `RunTurbsim` (turbulent wind) |
| `constantWindFlag` | `0` | 0 turbulent (TurbSim), 1 constant/uniform |
| `timeBreakpoints` | `[]` (→ `[0, simu.endTime]`) | Breakpoints of the constant-wind schedule [s] |
| `dt` | `[]` (→ `simu.dt`) | Time step of the generated constant wind [s] |
| `modules` | `[0, 0]` | Wind speed at each breakpoint [m/s] |
| `directions` | `[[1,0,0], [1,0,0]]` | Wind direction vector at each breakpoint |
| `domainSizes` | `[1e4, 1e4, 1e4]` | Extent of the constant-wind box [m] |

Constant wind is linearly interpolated between breakpoints. Turbulent wind comes from a TurbSim
`.bts` box processed by `RunTurbsim` (TurbSim itself is not run; the `.bts` must exist).

## windTurbineClass

| Property | Default | Description |
|---|---|---|
| `name` | constructor (required) | Turbine name |
| `turbineName` | `""` | Turbine properties `.mat` (tower, nacelle, hub, blade masses/geometry) |
| `bladeDataName` | `""` | Blade data `.mat` |
| `controlName` | `""` | Controller `.mat` (ROSCO / Baseline / YawControl) |
| `aeroLoadsName` | `""` | Aero look-up tables `.mat` (for `aeroLoadsType = 0`) |
| `control` | `0` | 0 Baseline, 1 ROSCO |
| `aeroLoadsType` | `0` | 0 look-up tables on the blade-averaged relative wind, 1 blade-element momentum |
| `YawControlFlag` | `0` | `1` drives the nacelle yaw joint with the library's yaw controller (PID + plant filter + 0.1 s input filter) as prescribed motion; `DeltaYaw` logs the joint angle and the required torque is in `output['yawTorque']` |
| `offset_plane` | `[0.0, 0.0]` | Tower base x/y offset on the platform [m] |
| `omega0`, `bladepitch0`, `GenTorque0` | `[]` | Initial rotor speed / blade pitch / generator torque (from the steady states) |
| `BEMdata` | `{rho_air: 1.225, bladenode_decimation_n: 1, bladenode_decimation_tau: 10, root_tol_rel: 1/40, maxit: 15, func_tol2: 1e-3, root_tol_rel2: 1/40, maxit2: 50, eps: 1e-6}` | BEM solver settings |
| `body` | `1` | pywecsim-only: 1-based number of the WEC-Sim body carrying the turbine |

## What the plugin models

`WindTurbinePlugin` adds the tower, nacelle (with yaw-bearing mass), hub and three blades as rigid
bodies to the multibody system, connected by weld, yaw and generator joints on the platform body,
and computes:

* **Aerodynamics**: per-blade root loads from blade-element momentum on the turbulent wind field
  (`aeroLoadsType = 1`), or from look-up tables (`0`). The BEM kernels use numba when available —
  install `pywecsim[fast]`; without numba they run as (slow) pure Python.
* **Control**: `BaselineController` (generator-speed filter, torque look-up with rate limit,
  gain-scheduled PI pitch control with saturation and rate limit) or `ROSCOController` (filtered
  speed/wind, set-point smoothing, TSR-tracking PI torque control, gain-scheduled PI pitch control
  with peak shaving and floating feedback on the nacelle velocity), with Simulink fixed-step semantics for Memory/Unit-Delay
  blocks, limited integrators and rate limiters.
* **Sensors**: tower-base, tower-top and blade-root loads.

## Outputs

`out.windTurbine[i]` (sampled every `simu.dtOut`) has `time` and:

| Signal | Columns | Signal | Columns |
|---|---|---|---|
| `windSpeed` | 3 | `towerTopLoad` | 6 |
| `turbinePower` | 1 | `blade1RootLoad` | 6 |
| `rotorSpeed` | 1 | `genTorque` | 1 |
| `bladePitch` | 1 | `azimuth` | 1 |
| `nacelleAcceleration` | 3 | `blade1AeroLoad`, `blade2AeroLoad`, `blade3AeroLoad` | 6 each |
| `NacXdot` | 1 | `DeltaYaw` | 1 |
| `towerBaseLoad` | 6 | | |

## Pre-processing (mostIO)

```python
from wecsim.most import mostIO
mostIO("WEC-Sim_Applications/MOST/mostData")   # turbsim=True, mooring=False, windturbine=True, aeroloads=True
```

`mostIO(mostdata_dir, turbsim=True, mooring=False, windturbine=True, aeroloads=True)` ports
`mostData/mostIO.m`: `RunTurbsim` (wind table from the `.bts` box), `WindTurbineMaker`
(`WTproperties_IEA15MW`, `BladeData`, `Steady_States`, `Controller`, `AeroLoads`) and, optionally,
`MooringLUTMaker` (6-D mooring look-up table; off by default because of its pure-Python cost and
because the MOST application uses the `MooringNLStatic` block). The same `.mat` files are written
next to the scripts.

## Validation

Against WEC-Sim's stored turbulent-wind regression run (`turbulent_org.mat`, 1000 s, IEA 15 MW on
VolturnUS, Baseline control, BEM aerodynamics), the relative RMS differences of platform motions,
rotor speed, power and tower/blade loads are about **1e-4** when the stored initial rotor speed is
used. With fully Python-generated steady states the differences are about **1e-3**: MATLAB finds the
rated point with `fmincon` (SQP), which stops slightly off the optimum, while pywecsim uses SciPy
and lands on the exact optimum (ω₀ 5.5043 vs 5.4895 rpm). Details in [Validation](../validation.md)
and the [MOST application](https://github.com/JesseRodriguez/pywecsim/tree/main/examples/applications/MOST).

## Limitations

* `YawControlFlag = 1` is implemented as in `MOST_Lib.slx` but no stored WEC-Sim run with yaw control
  exists to validate it against.
* `aeroLoadsType` must be 0 or 1; `control` 1 selects ROSCO, any other value Baseline.
* A full 1000 s MOST run at `dt = 0.01 s` takes on the order of 10 minutes (with numba).
