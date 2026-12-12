# Controls / Declutching

10 m sphere in heave, regular wave T = 9.6664 s. The declutching controller sets the PTO force to
zero for `declutchTime` seconds after every velocity zero crossing, otherwise `-Kp v`.

| Simulink (`declutch.slx`) | Python |
|---|---|
| `Declutching Controller`: MATLAB Function `declutching.m` + Memory blocks (tDeclutch, tNormal, velPrev) | `wecsim.controls.DeclutchingController` (same Memory timing as latching) |
| `controller1_out` | `_controls_common.controller_out`; state in `ctl.log['switched']` |
| `optimalTimeCalc.m` | `optimal_time()` (`optDeclutchTime = (T_res - T)/2`) |
| `mcrBuildTimes.m` + `userDefinedFunctionsMCR.m` | `mcr_build_times()` (0 ... 1.2 s), `run_mcr` |

**Validation.** Declutch periods last exactly declutchTime with zero force. With
declutchTime = 0 the controller is a passive damper: MCR case 1 gives -71 504.8 W vs linear
theory -71 505.8 W. For this sphere the resonance period (4.36 s) is *shorter* than the wave
period, so `optimalTimeCalc` returns a negative time (-2.65 s) and declutching can only reduce
power: the sweep decreases monotonically from 0 s (declutching is the strategy for devices whose
resonance period is longer than the wave period). Results are physically consistent; there is no
stored WEC-Sim result to compare with.
