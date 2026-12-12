# Controls/MPC: sphere with a model predictive controller

A heaving sphere (10 m diameter) is controlled by a model predictive controller (So et al. 2017,
WEC-Sim v5.0 example). The sea state is irregular JONSWAP waves with Hs = 2.5 m, Tp = 8 s and a 100 s ramp. The run lasts 400 s with dt = 0.01 s.
Every `dt_mpc = 0.5 s` the controller does three things:

* It predicts the heave excitation force over the next 15 s (`HpInk = 30` steps). The prediction is an AR(4) least-squares fit on the past 201 samples (`fexcPrediction.m`).
* It propagates its own 9-state linear plant model. The model holds the radiation force as a 4th-order transfer function from `coeff.mat`, plus the PTO force as a state.
* It solves a QP for the PTO force-rate sequence `dF`. The QP minimises `sum F*v*dt`, which means maximising absorbed power, plus `rScale*|dF|^2`. The constraints are |v| <= 3 m/s, |z| <= 4 m, |F| <= 2 MN and |dF| <= 1.5 MN/s.

The PTO force is the integral of the first `dF`. The controller starts after the excitation buffer is full, at `t = (Ho+order+1)*dt = 102.5 s`.

```
python run.py            # full 400 s run + timing variants + plotFreqDep fit (~100 s)
python run.py --short    # 125 s (MPC active from 102.5 s), ~12 s
```

## Simulink / MATLAB -> Python mapping

| sphereMPC.slx block / MATLAB file | Python (`mpc_controller.py`) |
|---|---|
| `wecSimInputFile.m`, `controller(1).modelPredictiveControl` | the unmodified case is loaded by `load_case`. The parameters come from the interpreted struct (`run.mpc_params`). |
| `setupMPC.m` | `setup_mpc`. Sx, Su, Sv, Q, R and H match the interpreter's evaluation of `setupMPC.m` to 1e-14. |
| `makePlantModel.m` (incl. the delta-formulation augmentation) | `make_plant_model` |
| `makePredictiveModel.m`, `c2d(...,'zoh')` | `make_predictive_model`, `c2d_zoh` (matrix exponential) |
| `coeff.mat` | `load_coeff` |
| `plotFreqDep.m` (`tfest`, np=4, nz=3, stable) | `freq_dep`, `tf_fit` (SK iteration + LM refinement, stable) |
| `fexcPrediction.m` (`regress`) | `fexc_prediction` (`lstsq`) |
| `mpcFcn.m` (`quadprog` interior-point-convex) | `mpc_fcn`, plus `quadprog`: a dense primal active-set QP solver with a Chebyshev-centre LP phase 1 (HiGHS). Infeasible problems give `dF = 0` and `infeasibleCount += 1`, as in MATLAB. |
| `Subsystem` variant `controller.MPC == 1` -> `Model Predictive Controller` | `MPCController` solver plugin. It drives `pto(1)` through a `'joint'` force. |
| `From b1_f_excitation` -> `Selector(3)` | `model.bm[0].exc(t)[2]` (with ramp), evaluated at every stage |
| `Plant Model` (Gain A/Bu/Bv, Sum, Integrator) | 9 continuous plugin states, integrated by RK4 with the body |
| `C2D1`, `C2D2` (Rate Transition -> 0.5 s) | x(t_k) and F_e(t_k) sampled in `major_update` at t = k*0.5 |
| `Tapped Delay` (Ho+order delays, oldest first, current included, IC 0) | `self.tapped` |
| `Memory`, `Memory1` (currentIteration, infeasibleCount) | `mem_iter`, `mem_inf` (the update is seen at the next 0.5 s hit) |
| `Clock` -> `Rate Transition` -> `time` | `ctx.t` at the sample hit |
| `D2C` (Rate Transition 0.5 s -> simu.dt) and the direct Optimizer -> `Integrator` link | `timing` option, see below |
| `Integrator` (force), `Product` (power), `To Workspace controller1_out` | 10th plugin state. `log['force']`, `log['power'] = F*v_PTO`. |
| `Rate Transition1/2` | commented through, so they are pass-throughs |
| `Proportional Integral Controller` variant (`MPC == 0`) | not ported. It is `wecsim.controls.ReactiveController`. |

**Timing.** The model has `EnableMultiTasking = on` and `AutoInsertRateTranBlk = on`. In multitasking mode, a deterministic slow-to-fast Rate Transition is a unit delay at 0.5 s. The XML alone does not settle whether the direct Optimizer -> force-Integrator link also gets one. The `timing` argument offers three interpretations:

* `multitasking` (default): both links are delayed, so `dF_k` acts on [t_{k+1}, t_{k+2}).
* `multitasking_literal`: only the explicit D2C block is delayed.
* `singletasking`: no delay on either link (zero-order hold).

The plant model is open loop with respect to the WEC-Sim body, so the two multitasking variants produce the same `dF` sequence; only the applied force is shifted by 0.5 s.

## Validation (`main()` asserts all of these)

* **QP.** On the 6 solves with the largest active sets, plus the first solve, the objective agrees with an independent scipy SLSQP solve to < 1e-14 relative, and `dF_0` agrees to < 5e-8 of `maxPTOForceChange`. The KKT stationarity residual is < 1e-15. Across all 596 QPs of the full run, the worst constraint violation is 3e-16 relative, and |dF| <= 1.5 MN/s holds exactly. No QP was infeasible.
* **Plant model.** The MPC plant model tracks the WEC-Sim body to within 0.054 m/s in heave velocity. This also confirms the PTO force sign convention.
* **plotFreqDep.** The fit `tf_fit` reproduces `coeff.mat`: poles -2.18±14.24j and -0.67±1.01j, against -2.06±14.16j and -0.67±1.01j. Its relative fit error is 0.10548, the same as `coeff.mat`'s 0.10548.
* **Comparison with the WEC-Sim docs** (`docs/user/advanced_features.rst`, MPC table). Mean power is over the last 10 wave periods.

| | constraint | docs (MATLAB) | `multitasking` | `multitasking_literal` | `singletasking` |
|---|---|---|---|---|---|
| max heave position (m) | 4 | 4.02 | 3.44 | 4.10 | 3.97 |
| max heave velocity (m/s) | 3 | 2.95 | 2.89 | 3.42 | 3.00 |
| max PTO force (kN) | 2000 | 2180 | 2285 | 2285 | 2000.0 |
| max PTO force change (kN/s) | 1500 | 1500 | 1500 | 1500 | 1500 |
| avg mechanical power (kW) | – | 300 | 190 | 205 | 205 |

Power is negative (absorbed) and of the expected size: the docs' reactive controller gives 241 kW. The force limit is exceeded by up to `dt*maxPTOForceChange` in both multitasking variants, and the docs show a similar 2180 kN. The cause is that the MPC's model ignores the in-flight delayed `dF`. In single-tasking, every constraint holds to within the plant-model error, and the force limit holds exactly.

## Known gaps

* The docs' time histories come from a different wave realisation. Their passive response before 100 s visibly differs from the pywecsim run with `phaseSeed = 1`, so only statistics are compared. The 300 kW in the docs and the 190-205 kW here are not like-for-like.
* MATLAB's interior-point `quadprog` occasionally fails ("a few isolated timesteps"). The exact active-set solver here never did, so `infeasibleCount = 0`.
* The Rate Transition interpretation (`timing`) cannot be confirmed without Simulink.
* `tfest` is replaced by an equivalent least-squares fit. The run uses `coeff.mat`, as WEC-Sim does.
