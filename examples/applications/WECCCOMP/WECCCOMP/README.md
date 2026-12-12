# WECCCOMP / WECCCOMP — WaveStar arm (WEC Control Competition)

**Physics.** One leg of a 1:20 WaveStar: a hemispherical float (body 1, BEM) is rigidly fixed to an
arm (body 2) pivoting about A on a fixed frame (body 3). The arm drives a linear motor through a
four-bar linkage: rod BC (body 4) is hinged on the arm at C, the motor housing (body 5) is hinged
on the frame at B, and the motor's prismatic joint between them closes the kinematic loop
(1 DOF). JONSWAP sea state 2 (Hm0 = 0.0625 m, Tp = 1.412 s, gamma = 1), `dt = 1 ms`, ode4,
state-space radiation, 141.2 s. The reference controller has all gains zero and
`pto(1).damping = 0`, so the reference case is the **uncontrolled** device (zero PTO power).

`run.py` reproduces `wecSim` + `userDefinedFunctions.m` (wave elevation incl. the 3 wave gauges,
spectrum, float pitch response and forces, power / power with 70 % efficiency, evaluation
criterion EC) and `wecSimMCR` over `WECCCOMP_ss.mat` + `userDefinedFunctionsMCR.m` (power matrix,
EC bars; in the full run each MCR case is capped at 40 s).

## Simulink -> Python mapping (shared code in `../_wavestar.py`)

| WaveStar.slx block | pywecsim |
|---|---|
| Float/Arm/Frame/BC/Motor, Fixed, A/B/C_Revolute (library) | loaded unchanged by `load_wecsim_case` |
| `Linear Motor` (user copy of *Translational PTO Actuation Force*: Rigid Transform (Position) `pto.location` + Rigid Transform (Orientation) `pto.orientation.rotationMatrix` on both sides of a Simscape Prismatic Joint, base B port = Motor, follower F port = BC) | `setup_linear_motor`: `pto(1).type = 'Translational PTO Actuation Force'`, `base = 5`, `follower = 4`. The rigid transforms are exactly the PTO joint frame built from `location`/`orientation` (z = C->B direction). The joint closes the loop -> solver cut joint, actuated through the plugin `'joint'` force. |
| `Linear Motor/InternalMechanics` (`Power = pto.damping * v^2`, old library convention, absorbed > 0) | `fix_linear_motor_power` |
| `Wave Gauge 1..3` (FromWorkspace `waves.waveAmpTimeViz`, Ts = dt) | `WaveGauges` (terminated in the controller) |
| `float_accel` (From `acc1` -> Selector [5] -> Delay 1) | `WaveStarController.float_accel` (previous major-step pitch acceleration, IC 0) |
| `Controller` variant subsystem, active choice `VSS_Rotary` | `RotaryController` (Linear variant: inactive, constant 0) |
| `Rotary/lin2rot conversion` + `Linear2Angular Conversion` (4 MATLAB Functions) | `linear_to_angular` (Theta, moment arm K) |
| `WECCCOMP Controller`: `mc*float_accel + cc*LP(HPdiff(Theta)) + kc*Theta` | `RotaryController.step`, `DiscreteTF` (Simulink Discrete Transfer Fcn), `velocity_filters` |
| `rot2lin conversion`: H_meas(z) -> Saturation(+-McSat) -> Gain -1 -> / K | `RotaryController.step` |
| discrete blocks with inherited Ts (= `xPcTs` = `simu.dt`) | evaluated once per major step in `major_update`, output held (ZOH) over the step |

## Validation (`main()` asserts)
* Linkage kinematics: motor stroke equals `|BC|0 - |BC|(float pitch)` from the joint geometry
  to ~1e-15 m (`linkage_err`); Theta ~ stroke / K.
* Zero controller gains / zero damping -> zero actuation force and zero power (as in WEC-Sim;
  EC is then 0/0 = NaN, exactly as `userDefinedFunctions.m` gives).
* Independent cross-check of the 5-body Simscape-equivalent dynamics: the authors' identified
  1-DOF arm model (`WECCCOMP_Nonlinear_Model_Predictive/controller_init.m`: J, Jinf, Khs, bv,
  radiation SS around A), driven by the excitation moment about A computed from this run's float
  excitation force, reproduces the simulated arm angle: correlation 0.996, std ratio 0.95
  (40 s run; asserted > 0.9 and within 0.6-1.6).
* Power sign/size (full run): with the Rotary gains `cc = 6`, `kc = -30` (sea-state-2 optimum of
  Lindbeck & Tom 2019, `../WECCCOMP_Fault_Implementation/report`, Table 2: EC = 0.0563) the
  device absorbs 0.185 W mean electrical power with EC = 0.075 (asserted within a factor 2 of
  the report; the report adds position noise/drop-outs and uses another wave realisation).

## Known gaps
* WEC-Sim's MCR scripts rely on users editing the damping; with the shipped `damping = 0` the
  MCR power matrix is identically zero (reproduced). MCR cases are shortened to 40 s.
* No stored WEC-Sim time series exist for this app, so validation is physical/cross-model.
