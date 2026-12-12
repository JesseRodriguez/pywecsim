# FAQ, differences from WEC-Sim & known limitations

## General

??? question "Is pywecsim an official WEC-Sim product?"
    No. It is an independent, unofficial re-implementation. WEC-Sim is developed by NREL and
    Sandia National Laboratories (Apache-2.0). pywecsim reuses WEC-Sim's names, algorithms and,
    for validation, its example data, with attribution (see the repository's `NOTICE`). Cite
    WEC-Sim when you publish results obtained with pywecsim.

??? question "Do I need MATLAB, Simulink, Simscape or WAMIT?"
    No. pywecsim needs Python ≥ 3.11 with NumPy, SciPy, h5py and Matplotlib. Capytaine replaces
    WAMIT (optional `bem` extra), and the `moordyn` wheel replaces the MoorDyn MEX/DLL
    (optional `mooring` extra).

??? question "How close are the results to WEC-Sim?"
    For WEC-Sim's RM3 regression cases, 0.030–0.095 % relative RMS. Passive yaw matches to
    1e-10 and MOST floating wind to ~1e-4. See [Validation](validation.md). Agreement is closest
    with fixed-step solvers (`ode4`, the WEC-Sim default) and `phaseSeed = 1` for irregular
    waves.

??? question "Can MATLAB WEC-Sim read the files pywecsim writes?"
    Yes. BEMIO `.h5` files from `write_bemio_h5` (or `pywecsim bem --h5`) follow
    `writeBEMIOH5.m`'s layout, and the `.nc` files follow `readCAPYTAINE.m`'s. Outputs saved with
    `output.save_mat` are MATLAB structs with WEC-Sim's field names.

??? question "Is it fast?"
    A 200 s RM3 simulation takes 1.3–2.2 s on an Apple M-series laptop, a 400 s one about 3 s.
    Multiple condition runs parallelise over all cores (`wecSimPCT`, `pywecsim mcr --parallel`).

## Running cases

??? question "My WEC-Sim case fails to load. What now?"
    1. Run `pywecsim translate wecSimInputFile.m` and look for `unsupported(...)` lines.
    2. `load_wecsim_case(case, strict=False)` turns untranslatable statements into warnings.
    3. If the input file relies on variables from a driver script, pass them:
       `load_wecsim_case(case, variables={"myVar": 1})`.
    4. If a `.h5` is missing, check that `hydroData/bemio.m` exists (it is run automatically)
       or generate the file with `pywecsim bemio`.

??? question "The results differ: my model has custom Simulink blocks."
    pywecsim reads WEC-Sim *library* blocks from the `.slx`. User blocks (controllers, filters,
    signal processing, custom forces) are not executed; they must be ported as
    [plugins](user-guide/plugins.md). `load_wecsim_case` reports the blocks it found in
    `case["slx"]`. The 43 [applications](applications/index.md) contain many worked ports.

??? question "My irregular-wave results don't match MATLAB exactly."
    Check `waves.phaseMatlabExact` after the run. MATLAB-identical phases are available for
    `phaseSeed = 1` with at most 500 frequency × direction draws (the default EqualEnergy
    `bem.count = 500` with one direction). For other seeds, assign MATLAB's `waves.phase`
    explicitly. See [Waves](user-guide/waves.md#random-phases).

??? question "Why is my rotational PTO's equilibrium position flipped?"
    That is WEC-Sim behaviour: the Simscape revolute joint sits after a +90° X rotation, so
    `equilibriumPosition` (in degrees) acts at θ = −eqPos. pywecsim reproduces it so that
    results match. See [Constraints & PTOs](user-guide/constraints-ptos.md).

??? question "`forceAddedMass` looks wrong in heave."
    WEC-Sim v7.1 does not add the translational lumped added mass back in post-processing.
    pywecsim reproduces this. Set `simu.restoreTranslationalAddedMass = True` for the physical
    value. See [Outputs](user-guide/outputs.md#added-mass-force-quirk).

??? question "Nothing was written to `output/` even though `simu.saveText = 1`."
    `wecSim()` never writes files. Call `output.writeText()`, `output.save_mat(...)` or
    `output.save_h5(...)`.

## Differences from WEC-Sim

| Area | WEC-Sim | pywecsim |
|---|---|---|
| Model definition | `.slx` block diagram + input file | input file (or Python) + `type`/`base`/`follower` attributes; the `.slx` is only *read* |
| User blocks | Simulink subsystems | Python [plugins](user-guide/plugins.md) |
| Multibody | Simscape Multibody | minimal-coordinate engine (`core.multibody`) |
| Solvers | all Simulink solvers | explicit fixed-step solvers identical; `ode14x`/`ode1be` → `ode4`; variable-step via SciPy |
| Random phases | MATLAB Threefry | MATLAB-identical for `phaseSeed = 1` (≤ 500 draws), else reproducible Threefry-4x64 |
| Added mass | splitting + transport delay | same by default, or `addedMassMethod = 'implicit'` |
| Output files | written by `simu.save*` flags | explicit `save_mat`/`save_h5`/`writeText`/`write_paraview` |
| Visualisation | Mechanics Explorer, ParaView | Matplotlib, ParaView |
| BEM | WAMIT (commercial) / NEMOH / Capytaine | Capytaine built in (`wecsim.bem`), all BEMIO readers |
| Python-only extras | – | `rngMode`, user `waves.phase`, `hydroForceIndexFunction`, `pto.controller`, `cicExtrapolation`, `restoreTranslationalAddedMass` |

## Known limitations

!!! warning "Not implemented or partially implemented"
    - **PTO Actuation *Motion* blocks** (`Translational/Rotational PTO Actuation Motion`) are
      recognised but behave as passive PTOs. The prescribed-motion input is not implemented.
    - **Universal PTO** blocks are recognised in `.slx` files but have no `ptoClass` type.
    - **Implicit fixed-step solvers** `ode14x`/`ode1be` fall back to `ode4`.
    - **`dtOut` with `ode45`** is not applied (outputs at every `dt`).
    - **Generalized body modes** are not available with `simu.b2b = 1` or state-space radiation.
    - **Variable hydro** requires constant or convolution radiation (as in WEC-Sim).
    - **Cut (loop-closing) joints** support at most one revolute axis. PTO-Sim diagrams must
      drive a tree joint, not a loop-closing one.
    - **MOST** `YawControlFlag = 1` (prescribed nacelle yaw) is not supported.
    - **MoorDyn** output files are not read automatically: call `output.loadMoorDyn(...)` after
      the run (see [Moorings](user-guide/moorings.md#moordyn)).
    - **Transfer-function models** in input files are supported through a minimal `tf`/`ss`
      subset (`wecsim.lti`). Full Control System Toolbox features such as `tfest` are not
      provided; applications that need them ship a least-squares replacement.
    - **Capytaine** cannot compute second-order QTFs and returns NaN for \(kh \lesssim 0.1\) in
      finite depth (see [BEM accuracy](bem/accuracy.md#limitations)).
    - **WEC-Sim bugs are reproduced, not fixed**, unless a switch is offered (see
      [Coverage & quirks](migrating/coverage.md#wec-sim-quirks-reproduced-on-purpose)).

## Getting help

Open an issue on [GitHub](https://github.com/JesseRodriguez/pywecsim/issues) with the case (or
a minimal input), the pywecsim version (`python -c "import wecsim; print(wecsim.__version__)"`),
your platform, and the full traceback.
