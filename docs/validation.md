# Validation

pywecsim is validated against **WEC-Sim's own stored results** (the `*_org.mat` regression files
in WEC-Sim and WEC-Sim_Applications) and, for the BEM step, against **WAMIT**. All numbers are
reproducible with the test suite and the scripts in `scripts/` and `examples/bem/validation/`.

## Summary

| Case | Reference | Agreement |
|---|---|---|
| RM3 `regular`, `regularCIC`, `regularSS`, `irregularCIC`, `irregularSS` | WEC-Sim `tests/RegressionTests/*_org.mat` | **0.030–0.095 %** relative RMS (float and spar heave) |
| OSWEC directional-spread irregular | WEC-Sim `irregularSpread_OSWEC` | response RMS within **0.3 %** (exact phases not available, see below) |
| Passive yaw | WEC-Sim_Applications `IrrYaw_org.mat` | **1e-10** relative |
| MOST floating wind turbine, turbulent wind | WEC-Sim_Applications `turbulent_org.mat` | **~1e-4** relative RMS on platform motions, rotor speed, power and loads (~1e-3 with Python-generated steady states) |
| BEMIO | WEC-Sim's `rm3.h5`, `oswec.h5` | **~1e-15** (state space equivalent up to state sign) |
| Capytaine vs WAMIT, RM3 float | WAMIT `.out` | \(A_{33}\)/\(B_{33}\) median **0.1 % / 0.0 %**, excitation **≤ 1.1 %** |
| Capytaine vs WAMIT, OSWEC flap | WAMIT `.out` | **≤ 1.2 %** |
| STL → Capytaine → pywecsim, RM3 absorbed power | WAMIT `rm3.h5` + pywecsim | **0.8 %** (regular), **0.3 %** (irregular) |

## RM3 regression cases

The five RM3 regression cases shipped with WEC-Sim are the core check. They store
`output.bodies(1..2).position` (2001 samples, dt = 0.1 s, 200 s, H = 2.5 m, T = 8 s, PTO damping
1.2 MN·s/m). pywecsim builds the same model in Python and compares the full time histories.

![pywecsim vs WEC-Sim regression outputs for RM3](assets/validation_rm3.png)

| Case | Radiation | Float rel. RMS | Spar/plate rel. RMS | pywecsim run time |
|---|---|---|---|---|
| `regular` | constant coefficients | 0.040 % | 0.095 % | 1.27 s |
| `regularCIC` | convolution | 0.035 % | 0.089 % | 1.87 s |
| `regularSS` | state space | 0.030 % | 0.086 % | 1.53 s |
| `irregularCIC` | convolution | 0.056 % | 0.064 % | 2.16 s |
| `irregularSS` | state space | 0.055 % | 0.064 % | 1.80 s |

Metric: RMS of the heave-displacement difference after the ramp (t ≥ 100 s), divided by the
standard deviation of WEC-Sim's heave signal. Values come from `docs/assets/validation_rm3.json`,
which `python scripts/make_validation_figures.py` regenerates. Run times are for the 200 s
simulation (`wecSim` call) on an Apple M-series laptop.

The irregular cases use `phaseSeed = 1`, for which pywecsim reproduces MATLAB's Threefry random
phases exactly (see [Waves](user-guide/waves.md#random-phases)). The agreement in irregular
waves is therefore as tight as in regular waves.

### What makes 0.1 % possible

Reaching this level required reproducing Simulink/Simscape numerics, not just the physics:

- the added-mass splitting and the **1e-7 s transport delay**, which with `ode4` is a linear
  extrapolation of the last two major-step accelerations;
- the **pchip extrapolation** of the discrete convolution integral during Runge–Kutta stages;
- MATLAB's `interp1(..., 'spline')` (not-a-knot) and `colon` semantics;
- Simulink's major/minor step semantics for every discrete block;
- WEC-Sim's post-processing of `forceAddedMass`/`forceTotal`.

See [Theory](theory/index.md) for the details.

## OSWEC with directional spreading

`irregularSpread_OSWEC` uses several wave directions. It needs more random draws than the 500
MATLAB Threefry values that are known exactly (only the first 500 draws of the stream could be
recovered), so the phases cannot be reproduced bit-for-bit. The comparison is statistical: the
RMS of the response agrees within **0.3 %**.

## Passive yaw

`Passive_Yaw/PassiveYawRegression/IrrYaw_org.mat` stores the complete WEC-Sim `waves` object of
an irregular EqualEnergy run (500 frequencies, `phaseSeed = 1`) and the body response with
passive yaw (threshold logic, coefficient re-interpolation, yaw-frame transforms). pywecsim
matches it to **1e-10 relative**. The same file is also the ground truth for the Threefry
phases.

## MOST floating offshore wind

The WEC-Sim_Applications MOST case (VolturnUS semi-submersible plus IEA 15 MW turbine, turbulent
TurbSim wind, ROSCO control, quasi-static catenary moorings) stores its `output` as a MATLAB
object in `turbulent_org.mat`, decoded with `wecsim.io.mcos`. Platform motions, rotor speed,
generator power and tower/blade loads match to **~1e-4 relative RMS** when the steady-state
tables shipped with the application are used. With steady states regenerated in Python
(`wecsim.most.preprocess.Steady_States`) the agreement is **~1e-3**, because MATLAB's `fmincon`
and SciPy's optimiser converge to slightly different operating points.

## BEM

- **BEMIO** regenerates WEC-Sim's shipped `rm3.h5` and `oswec.h5` from the WAMIT output to
  **~1e-15**. State-space realisations are equivalent up to the sign of individual states.
- **Capytaine vs WAMIT** (same panels): RM3 float \(A_{33}\)/\(B_{33}\) median **0.1 % / 0.0 %**,
  excitation **≤ 1.1 %**; OSWEC flap **≤ 1.2 %**. The RM3 spar pitch radiation differs because
  WAMIT's overlapping float/spar panels are removed.
- **End to end:** STL → Capytaine → BEMIO → pywecsim gives an RM3 absorbed power within
  **0.8 %** (regular) and **0.3 %** (irregular) of the WAMIT-based run.

Details and figures: [BEM accuracy](bem/accuracy.md).

## Applications

Each of the 43 ported [applications](applications/index.md) has its own validation section:
against stored MATLAB results where WEC-Sim_Applications provides them, otherwise physics and
consistency checks such as energy balance, published values, or alternative formulations.
`main()` in every `run.py` asserts those checks.

## Performance

| Case | Run time (Apple M-series) |
|---|---|
| RM3, 200 s, dt = 0.1 s (`ode4`) | ≈ 1.3–2.2 s depending on the radiation model (table above) |
| RM3, 400 s, regular (`pywecsim run` on the WEC-Sim example) | ≈ 3 s |
| RM3 BEM, 260 frequencies, WAMIT GDF (≈ 5200 + 1200 lid panels) | ≈ 1.5 min |

The solver is pure NumPy. Only the MOST blade-element momentum and catenary routines use numba
(`fast` extra).

## The test suite

```bash
pytest -m "not slow"        # ≈ 290 fast tests (a few minutes)
pytest                      # everything, including slow MoorDyn/MOST/application runs
```

About **290 fast tests** (287 at the time of writing; 295 in total) cover:

| Area | Tests |
|---|---|
| WEC-Sim regression (RM3, OSWEC, passive yaw, MOST) | `test_regression_wecsim.py`, `test_advanced_yaw.py`, `test_most_regression.py` |
| Waves, spectra, MATLAB RNG | `test_waves*.py` |
| Multibody, loops, joint chains | `test_multibody.py` |
| Advanced hydro (Morison, nonlinear, QTF, GBM, variable hydro, plugin states, cables) | `test_advanced_*.py` |
| Moorings (matrix, lookup, NL static, MoorDyn) | `test_mooring*.py` |
| PTO-Sim, MOST, MCR | `test_ptosim.py`, `test_most.py`, `test_mcr.py` |
| BEMIO readers and `.h5` round trips; BEM vs WAMIT | `test_bemio_*.py`, `test_io_bemio.py`, `test_bem*.py` |
| Input-file translation of every reference input; `.slx` parsing; outputs | `test_io_matlab_input.py`, `test_io_slx.py`, `test_io_response.py` |
| Short runs of every ported application | `test_applications.py` |

Tests that need the [reference data](getting-started/installation.md#reference-data) are skipped
when it is missing. CI runs the fast suite on Ubuntu and macOS 14 (arm64) with Python 3.11 and
3.12.
