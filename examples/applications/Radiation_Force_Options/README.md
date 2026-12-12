# Radiation_Force_Options (RM3)

Port of `compare_runs.m` / `TestRadiationForceOptions.m`. The RM3 two-body point absorber
(Floating 3-DOF spar, translational PTO, C = 1.2e6 N s/m) in regular waves H = 2.5 m, T = 12 s is
run four times from the **unmodified** `wecSimInputFile.m`, with the driver variables passed via
`load_case(..., variables=dict(enable_convolution=..., enable_FIR=..., enable_ss=...))`:

| run | input-file branch | radiation force |
|---|---|---|
| baseline | `regular`, `simu.FIR = 0` | constant A(w), B(w) at the wave frequency |
| FIR | `regularCIC`, `simu.FIR = 1` | FIR-filter convolution |
| state_space | `regularCIC`, `simu.stateSpace = 1` | BEMIO state-space realisation |
| convolution | `regularCIC` | convolution integral (IRF) |

`run.py` prints the run times normalised by the baseline and the per-DOF position RMSE vs the
baseline (as `compare_runs.m`) and saves `figures/heave_position_comparison.png`.

## Simulink -> Python
| Simulink block | Python |
|---|---|
| Rigid Body x2, Floating (3DOF), Translational PTO (WEC-Sim library) | built-in `wecSim` (no user blocks) |

## Validation (full run, 500 s)
* Float steady heave amplitude 1.248 m (wave amplitude 1.25 m, T = 12 s -> RAO ~ 1); all four
  methods agree within 3 % in amplitude.
* Heave RMSE vs baseline: convolution 0.003 m, FIR 0.007 m, state space 0.016 m (MATLAB prints the
  same table; no stored MATLAB numbers exist in the app).
* FIR and convolution heave within 1 % of the amplitude everywhere; state space within 3 %.

## Known gaps / notes
* Surge (free in the Floating 3-DOF joint, no restoring) drifts with the state-space model
  (RMSE 0.71 m vs 0.08 m for convolution): the 2-state BEMIO realisation of the surge kernel in
  `rm3.h5` has a negative DC gain (negative low-frequency damping), a property of the stored
  SS fit, not of the solver (the WEC-Sim regularSS regression only constrains heave).
* Run-time ratios are pywecsim's, not Simulink's.
