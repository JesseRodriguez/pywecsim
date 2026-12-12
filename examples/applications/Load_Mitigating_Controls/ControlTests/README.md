# Load_Mitigating_Controls / ControlTests

Self-tuning, load-mitigating PI feedback controller of the 3-DOF WaveBot (surge/heave/pitch,
one actuator per DOF) in irregular waves (PM, H = 0.254 m, T = 3.5 s, 100 s). Every 8 s the
wave excitation spectrum is estimated from the measured velocity and actuator force with the
identified impedance `Z_included.mat` (output of `../CalcImpedance`). An optimizer then picks
the PI gains that minimize `W1*P_elec + W2*sum|F_PTO| + W3*Df` (electrical power, PTO load,
spectral fatigue damage; documentation.pdf Eq. 7). Weights can also be adapted to load
thresholds (Eq. 8, `WeightAdapt = 1`).

`python run.py` (default case + the 51-case `wecSimMCR` weight study in parallel, ~1.7 min) /
`python run.py --short` (default case, 40 s).

## Simulink -> Python mapping (`../_lmc.py`)

| WaveBot3Dof_Control.slx block | Python |
|---|---|
| `Floating (3DOF)` (modified, `Actuation` inport -> planar-joint Px/Py/Rz inputs; `Response` = [pos; vel]) | Floating (3DOF) joint + plugin joint force `[u1, u2, -u3]` (`_lmc.ConstraintActuation`) |
| `Floating (3DOF)1` (commented out) | ignored |
| `Subsystem`: Selector [7 9 11], Memory, Sum, FB/FF enable gains, From Workspace multisine, To Workspace `F_actuation` | `_lmc.LoadMitigatingController` |
| `Subsystem/Fpto`: Discrete-Time Integrator + MATLAB Function `PI_D_Controller` | forward-Euler integrator (Ts = 0.01 s), `Fdes = Kp.*V + Ki.*pos` evaluated at every solver stage |
| `Autotuner/Spectral Estimation`: rate transitions (0.25 s, 8 s), 6 Tapped Delays (1024), Hamming window, FFT (normalized), Submatrix, MATLAB Function `Fexc = 2*(Z*V - F)`; `Complex to Magnitude-Angle` commented through | `LoadMitigatingController.major` (numpy FFT on the 1024-sample buffers) |
| `Autotuner/MATLAB Function1` `gainOptimizer` (fminsearch, WaveBot_power/H/SP) | `_lmc.GainOptimizer` (frequency-vectorized) + `_lmc.fminsearch` (port of MATLAB fminsearch.m) |
| `Autotuner/MATLAB Function2` `weightTransition`, PTO/DF weight integrator logic (triggered latches), Integrator, Memory1, Switch(`WeightAdapt`), Saturation (commented through), Memory(`nextInit`) | `_lmc.weight_transition` + state in `LoadMitigatingController` |
| `wecSimMCR` + `mcrWeights.mat` (header `WeightCase`) | `wecsim.mcr.wecSimMCR(_lmc.control_tests_model, parallel=True, ...)` |
| `userDefinedFunctions.m` (F_PTO, F_TOT, gains) | `_lmc.control_tests_udf` (plus time-domain power / rms metrics) |
| `interp_impedance.m` | translated automatically by the input-file translator (`Zi_frf_AT`) |

The variable-step model is single-tasking, so the rate transitions are zero-order holds: new gains
apply at the same 8 s hit at which they are computed.

## Validation

There are no stored WEC-Sim results for this case, so the run checks the behaviour that
documentation.pdf describes:
* Default case (power only): at t = 0 the excitation estimate is zero and the optimizer returns
  its initial guesses (as MATLAB's fminsearch does on an all-NaN cost). Gains then converge to
  damping plus a reactive term (final `Kp/Ki`: surge -2048/3033, heave -2686/2503, pitch -156/143).
  The predicted loads grow while the 256 s window fills. Mean absorbed mechanical power over
  the second half is 5.9 W in surge, 26.0 W in heave and -1.3 W in pitch.
* Weight study, PTO load weight W2: heave F_PTO, rms actuation, |Kp| and power fall
  monotonically until the controller switches off at W2 >= 0.237. At W2 = 0.178, F_PTO is
  0.12x and power is 0.014x the power-only values. Surge and pitch switch off already at
  W2 = 0.01.
* Weight study, fatigue weight W3 (cases 27-45): surge and heave Df fall monotonically, to
  0.34x and 0.11x at W3 = 0.1. Heave power stays at 0.82x or more.
* Case 1 of the MCR reproduces the stand-alone run exactly.

## Known gaps / notes

* Pitch: the actuation torque acts about the planar joint's `Rz` = global `-y`, but the
  controller, estimator and optimizer treat `u3` as a +pitch moment. So the pitch loop feeds
  energy into the device (negative pitch power). `WaveBot_power` also flips the sign of the
  pitch Df weight. Its surge/pitch cost is therefore unbounded below. For pitch W3 >= 1.47
  (cases 46-51) fminsearch runs into a closed-loop pole (predicted Df ~1e50), and the last two
  cases destabilize the device. This comes from the original model; the port reproduces it.
* The irregular-wave phases (`phaseSeed = 124`) cannot be bit-identical to MATLAB's RNG, so
  the time series are statistically, not sample-by-sample, comparable to WEC-Sim.
* `WeightAdapt = 1` / `objCase` 2-4 are implemented but not exercised by the default inputs.
