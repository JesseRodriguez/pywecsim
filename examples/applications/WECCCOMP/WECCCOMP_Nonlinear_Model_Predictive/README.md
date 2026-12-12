# WECCCOMP / WECCCOMP_Nonlinear_Model_Predictive — RTI-NMPC of the WaveStar

**Physics / control.** WaveStar mechanism of `WECCCOMP/WECCCOMP` in sea state 6 (JONSWAP
Hm0 = 0.1042 m, Tp = 1.836 s, gamma = 3.3, 225 s, `dt = 0.05 s`, ode8). The controller
(Guerrero-Fernandez, Tom & Rossiter, OMAE2022-80972) runs at `dt`:

1. lin2rot: arm angle Theta and moment arm K from the motor stroke; arm velocity from the
   HP-differentiator + LP filter;
2. Kalman filter (`observer_kf.m`) on the identified 1-DOF arm model (J + Jinf, Khs, bv, 2-state
   radiation model) augmented with the excitation moment (random walk);
3. AR(18) predictor of the excitation moment (`predictor.m`: `ar` forward-backward LS on the last
   180 estimates, re-identified every whole second, `forecast` Np = 40 steps);
4. RTI-NMPC (`NMPC.m`, `simulate_and_linearise.m`): maximises the *electrical* power with a
   tanh-smoothed generator/motor efficiency (0.7 / 1/0.7), box constraint |ptoM| <= 12 N m,
   one QP per step; resistive control `ptoM = -prop_gain * dtheta` from 10 s to 15 s;
5. rot2lin: `cmd_force = sat(H_meas(z) ptoM, +-McSat) / K` (Gain = +1 in this model).

`run.py` mirrors `userDefinedFunctions.m` (elevation, spectrum, float pitch response/forces,
energy curve, control input + instantaneous power, mean power, EC) for the NMPC and, in the full
run, also for the resistive controller (`controllerType = 1`), plus a figure of excitation-moment
estimation/prediction.

## Simulink -> Python mapping

| WaveStar.slx block / file | pywecsim |
|---|---|
| Linear Motor, float_accel, lin2rot, velocity filters, H_meas | `../_wavestar.py` (see WECCCOMP README) |
| `controller_init.m` (Ad, Bd via `ss`/`c2d`, Qkf, Rkf, R_ctrl, ...) | executed by `load_wecsim_case` (namespace) — `Ad`,`Bd` checked identical to an independent ZOH discretisation |
| `Estimation Excitation Moment` / `observer_kf.m` | `ObserverKF` (persistent `x_est`, `p_est`; measurement noise term is `0*randn`) |
| `Prediction from Autoregressive Model` / `predictor.m` | `ARPredictor`, `ar_fb`, `ar_forecast` |
| `Control strategy` variant (`controllerType == 1/2`): `resistive`, `RTI_NMPC` | `NMPCController.control` |
| `NMPC.m`, `simulate_and_linearise.m` | `RTINMPC`, `simulate_and_linearise`; `quadprog(E, f, [I; -I], gamma)` -> exact box QP (`box_qp`, BVLS on the Cholesky factor) |
| `Previous cmd_tor` (Delay 1), Goto/From `previous_cmd_tor`, `vel` | `NMPCController.prev_cmd` |
| `Compute extracted Energy-Power` / `extractedPower.m` | `ExtractedPower` |
| `Transform excitation forces in excitation Moment around A` (ToWorkspace `excM_wecSim`) | `exc_moment_about_A` (post-processing) |
| ToWorkspace `cmd_ptoM`, `Output_power`, `Output_energy`, `estimated_states`, `AR_excM_pred`, `motor_displacement` | `ctrl.signals()[...]` |

## Validation (full run, 225 s)
* NMPC: mean electrical power 0.606 W (129.8 J), EC 0.188; resistive: 0.339 W (72.2 J),
  EC 0.127 -> RTI-NMPC extracts ~80 % more energy than resistive control, the paper's claim.
* Excitation moment about A vs the stored WEC-Sim series `waveData/SS6_excM_stored.mat`:
  std 4.73 vs 4.89 N m, spectral mean frequency 0.598 vs 0.588 Hz (the stored series comes from
  WEC-Sim v5's own random-phase realisation, so it is compared statistically).
* Kalman excitation-moment estimate vs the true excitation moment: correlation 0.96; KF arm angle
  error 0.8 mrad rms; AR 1-step prediction vs next estimate: correlation 0.998; identified 1-DOF
  model driven by excitation + PTO moment vs the multibody arm angle: correlation 0.97.
* |ptoM| <= Umax, zero control before 10 s, linkage kinematics to 1e-14 m.

## Notes / gaps
* The NMPC is light enough (Np = 40, one QP per 0.05 s step): the full run takes ~40 s; the
  short test run stops at 20 s (5 s of NMPC).
* pywecsim's `ode8` previously fell back to ode5, which is unstable here (lightly-damped
  82 rad/s radiation state-space poles at dt = 0.05 s); the real Dormand–Prince RK8(7)13M tableau
  was added to `wecsim/core/integrators.py`.
* Simulink evaluates the controller MATLAB Functions at the inherited rate; they are treated
  as discrete at `simu.dt` (major steps), which is what their persistent states require.
