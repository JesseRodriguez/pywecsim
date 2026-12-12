# WECCCOMP / WECCCOMP_Fault_Implementation — WaveStar with sensor and hinge faults

**Physics.** Same WaveStar mechanism and sea state as `WECCCOMP/WECCCOMP` (see that README),
with the fault models of Lindbeck & Tom (2019, `report/Lindbeck_SULI_2019.pdf`):

* **Jammed hinges**: the revolute joints A, B, C are WEC-Sim *Rotational PTO Actuation Torque*
  blocks (`pto(4)`, `pto(3)`, `pto(2)`, zero damping) whose input torque is a Stribeck friction
  `T = f w + sqrt(2e)(Tbrk - Tc) exp(-(w/wSt)^2) w/wSt + Tc tanh(w/wCoul)`, `w = -vel(5)`
  (mask parameters Tbrk = 0.25, wbrk = 0.1, Tc = 0.2, f = 0.001). The hinge A fault is only
  active for 55 s < t < 115 s.
* **Sensor faults** (`addfault` MATLAB Function, Rotary controller): every controller input
  (3 wave gauges, accelerometer, motor position) gets white noise and random drop-outs to 0
  (drop probabilities 0.20/0.18/0.15/0.08/0.03).
* **Controller**: damping on the filtered arm velocity, `cc = 10` (controller_init.m).
* Irregular waves without `phaseSeed` (WEC-Sim: `rng('shuffle')`), so every run is a new
  realisation, as in WEC-Sim.

`run.py` mirrors `userDefinedFunctions.m` (elevation + gauges, spectrum, float pitch response and
forces, power `-forceActuation(:,3).*velocity(:,3)` with 70 % efficiency, EC) and adds a figure
of the faulted vs. true signals, the commanded force and the hinge friction torques.

## Simulink -> Python mapping

| WaveStar.slx block | pywecsim |
|---|---|
| Linear Motor, Wave Gauges, float_accel, lin2rot/rot2lin, WECCCOMP Controller (Rotary) | shared `../_wavestar.py` (see WECCCOMP README) |
| `A/B/C_Revolute` -> `Rotational PTO Actuation Torque1` (library block, -90 deg X rigid transforms) | `pto(2..4)` as loaded (`Rotational PTO Actuation Torque`, base/follower from the .slx) |
| `A/B/C_Revolute/MATLAB Function` `friction(time, vel, ...)` fed back into `Torque` | `JointFriction` plugin (`'joint'` torque, evaluated at every stage: inherited continuous rate); C is the solver's loop-closing joint, handled by `joint_state` |
| `A_Revolute/Ramp` -> `Rate Transition1` (simu.dt) -> `time` | last major-step time (`JointFriction.t_major`) |
| root `Rate Transition` / `Rate Transition2` (simu.dt) | sampling in `major_update` |
| `Rotary/MATLAB Function` `addfault` (+ Ramp/Rate Transition time) | `AddFault` (seeded numpy RNG) |

## Results (full 141.2 s run, one random realisation)
Mean electrical power 0.103 W, EC = 0.041, |f|98 = 32 N (force spikes from position drop-outs
through the differentiator), |z|98 = 13 mm, position drop-out rate 2.99 %; mean friction
dissipation C 0.020 W, A 0.009 W (fault window only), B 0.0005 W.

## Validation (`main()` asserts)
* Linkage kinematics (stroke vs pitch) to < 1e-6 m; logged actuation force = held controller
  output.
* Damping controller absorbs power on average (`mean_power > 0`).
* Friction torques are dissipative in all three hinges (`T*w <= 0`) and zero on A outside
  55–115 s; position drop-out rate ~3 %.
* Reduced 1-DOF model (NMPC controller_init) driven by excitation + applied PTO moment reproduces
  the simulated arm angle (corr 0.97 full run, 0.99 short run).

## Known gaps
* MATLAB's `rand`/`randn` streams (and the shuffled wave phases) cannot be reproduced bit-for-bit:
  results are statistically, not sample-wise, equivalent.
* No stored WEC-Sim results ship with the app.
