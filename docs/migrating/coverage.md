# Coverage & reproduced quirks

## Translation and execution coverage

Measured on the reference repositories (WEC-Sim and WEC-Sim_Applications at the
[pinned commits](../getting-started/installation.md#reference-data)):

| | Result |
|---|---|
| `wecSimInputFile*.m` files that **translate** to Python | **71 / 72** |
| Simulink `.slx` models that **parse** (topology of every constraint/PTO/mooring/cable) | **all 71** |
| input files that **execute unmodified** (`load_wecsim_case` succeeds) | **67 / 72** |
| WEC-Sim_Applications **ported** (with README, `run.py`, figures and checks) | **all 43** |

The inputs that do not execute unmodified (tracked in `tests/test_io_matlab_input.py`):

| Case | Why |
|---|---|
| `tutorials/RM3`, `tutorials/OSWEC` | tutorial *templates*: the input files contain placeholders for the user to fill in |
| `MOST` | needs the `mostIO.m` pre-processing (TurbSim wind, turbine tables) before the input file runs. `wecsim.most.run_most_case` does this |
| `Radiation_Force_Options` | the input file reads variables set by a driver script (`enable_convolution`, ...). Pass them with `load_wecsim_case(..., variables={...})` |

All of these still **run** in pywecsim; they just need the extra step noted. The ported
applications show it for each case.

## Feature coverage

| WEC-Sim feature | Status |
|---|---|
| Wave types `noWave` … `elevationImport`, PM/JS/imported spectra, EqualEnergy/Traditional, spreading, full-directional, markers, multiple wave objects | :material-check: |
| Constant / convolution / state-space / FIR radiation, B2B | :material-check: |
| Added-mass splitting with transport delay (exact), plus an `'implicit'` option | :material-check: |
| Morison elements (options 1, 2), currents, quadratic drag, linear damping | :material-check: |
| Nonlinear buoyancy and Froude–Krylov (mean / instantaneous free surface), cell pressures | :material-check: |
| Passive yaw, variable hydrodynamics, QTFs (full / Newman), mean drift, `largeXYDisplacement` | :material-check: |
| Generalized body modes (flexible bodies) | :material-check: (not with `b2b` or state-space radiation) |
| Drag (non-hydro) bodies, `mass = 'equilibrium'`, initial displacement | :material-check: |
| Constraints: Fixed, Floating (3DOF/6DOF), Translational, Rotational, Spherical (+ Simscape-style aliases) | :material-check: |
| PTOs: Translational, Rotational, Spherical, Actuation Force/Torque, hard stops, extension, pretension | :material-check: |
| PTO Actuation **Motion** (prescribed motion input) | :material-alert: block is recognised, but the prescribed-motion input is not implemented: it behaves as a passive PTO |
| Universal PTO | :material-close: recognised in `.slx` files, but there is no `ptoClass` type for it |
| Closed kinematic loops, joint-to-joint chains | :material-check: (Baumgarte-stabilised cut joints; at most one revolute axis per cut joint) |
| Moorings: matrix, lookup table, nonlinear quasi-static, MoorDyn | :material-check: |
| Cables | :material-check: |
| PTO-Sim library (electric, hydraulic, motion conversion) | :material-check: |
| MOST floating wind (Baseline/ROSCO, BEM/LUT aero) | :material-check: (`YawControlFlag = 1` not supported) |
| MCR/PCT (mat/Excel tables, `LoadFile`, `userDefinedFunctionsMCR`) | :material-check: |
| ParaView export | :material-check: |
| BEMIO (WAMIT, NEMOH, AQWA, Capytaine readers, IRF, SS, `.h5`, clean/combine) | :material-check: |
| Simscape Mechanics Explorer, Simulink accelerator modes | :material-close: (not applicable) |
| User Simulink blocks | port as [plugins](../user-guide/plugins.md) |

## WEC-Sim quirks reproduced on purpose

The goal is to reproduce WEC-Sim's **numbers**, so pywecsim deliberately keeps a number of
WEC-Sim v7.1 behaviours that look like bugs or oddities. Each is documented in the source
where it is implemented.

| Quirk | Where | Switch |
|---|---|---|
| Translational part of `forceAddedMass` is not restored in post-processing (`hf.mass` = nominal mass) | outputs | `simu.restoreTranslationalAddedMass = True` |
| Added mass enters through a 1e-7 s transport delay (linear extrapolation of past accelerations) | solver | `simu.addedMassMethod = 'implicit'` |
| Rotational PTO `equilibriumPosition` acts with the opposite sign (spring centre at θ = −eqPos), in **degrees** | PTOs | – |
| Hard-stop bounds of rotational joints are in degrees and act on the Simscape joint coordinate | PTOs/constraints | – |
| `elevationImport` excitation is ramped twice | excitation | – |
| QTF forces use a hard-coded 0.1 s time base with nearest-sample lookup; `meanDrift` is switched off when QTFs are on | QTF | – |
| Full-directional excitation omits \(d\theta\) (the elevation includes it) | excitation | – |
| Irregular-wave Morison forces use only the first direction's phase column | Morison | – |
| Nonlinear Froude–Krylov: with `nonlinearHydro = 1` in regular waves the correction is identically 0; in irregular waves the per-direction pressure accumulates as in `nonFKForce.m` | nonlinear hydro | – |
| Restoring buoyancy/gravity terms are constant (not rotated) and measured from the BEM CG, so initial displacements give restoring forces at t = 0 | restoring | – |
| EqualEnergy binning off-by-one details | waves | – |
| BEMIO: `triToFullMatrix` scales the QTF phase by ρg; `readAQWA` assigns diffraction to the body of the last FK block | BEMIO | – |
| `upper/lowerLimitTransitionRegion` (a misspelt field some inputs use) has no effect; the real field is `...TransitionRegionWidth` | hard stops | – |

!!! question "Ambiguities that could not be settled without Simulink"
    A few Simulink behaviours are not visible in the library XML. pywecsim's choice is documented
    in each case:

    - Simscape's exact joint-limit (hard-stop) smoothing law: a smooth-step ramp of stiffness
      and damping over the transition width is used.
    - Rate Transition semantics when `cicDt > dt` (single- vs multitasking).
    - The MPC application's Rate Transition timing (three `timing` options are provided).
    - Transport-delay start-up during the first two steps (suppressed by the ramp).

    See [Theory → Simulink mapping](../theory/simulink-mapping.md#ambiguities).
