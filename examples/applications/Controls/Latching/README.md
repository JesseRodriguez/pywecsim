# Controls / Latching

10 m sphere in heave (natural period 4.36 s) in a regular wave T = 9.6664 s. The latching
controller holds the body still (stiff damping `-forceCoeff v`) for `latchTime` seconds after
every velocity zero crossing, so that the velocity comes back in phase with the excitation force;
otherwise it applies `-Kp v`.

| Simulink (`latchTime.slx`) | Python |
|---|---|
| `Latching Controller`: MATLAB Function `latchingTime.m` with Memory blocks on tLatch, tNormal, velPrev; inputs velocity(3), latchTime, simu.dt, Kp, forceCoeff | `wecsim.controls.LatchingController`: the MATLAB function evaluated at every solver stage; Memory outputs hold the previous major-step value (Simulink Memory-block timing: the major-step output uses the old memory, RK stages after the update see the new one) |
| `controller1_out` | `_controls_common.controller_out`; latch state in `ctl.log['switched']` |
| `optimalTimeCalc.m` | `optimal_time()` (`optLatchTime = (T - T_res)/2`) |
| `mcrBuildTimes.m` + `userDefinedFunctionsMCR.m` | `mcr_build_times()` (25 latch times 2.0666-2.9666 s), `run_mcr` |

**Validation.** Every latch lasts exactly latchTime (+1 dt), |v| during latches < 2 % of the
free amplitude. Mean power -948 kW (vs -16.5 kW for the bare `Kp` damper, P_max = -1.34 MW).
The MCR sweep has a sharp optimum at 2.40 s (the value chosen in the input file); the
`optimalTimeCalc` estimate is 2.65 s (MATLAB line 2.6666 s) -- this simple estimate ignores the
transient after release, so the offset is expected.
