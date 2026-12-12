# Controls / Reactive (PI)

10 m sphere in heave, regular wave H = 2.5 m, T = 9.6664 s, with a reactive (PI) controller
`F = -Kp v - Ki x` (complex-conjugate control when Kp = B(w), Ki = w^2 (m + A(w)) - K).

| Simulink (`reactive.slx`) | Python |
|---|---|
| `Proportional Integral Controller1`: BusSelector `velocity, position` -> Selector(3) -> Gains `-Kp`, `-Ki` -> Sum -> `Force` | `wecsim.controls.ReactiveController` (`'joint'` actuation force on pto(1)) |
| `controller1_out` To Workspace | `_controls_common.controller_out` |
| `optimalGainCalc.m` | `optimal_gains()` |
| `mcrBuildGains.m` (9x9 Kp/Ki grid) + `userDefinedFunctionsMCR.m` surface plot | `mcr_build_gains()`, `run_mcr`, `figures/mcr_mean_power_surface.png` |

**Validation.** Input gains are the optimal ones; mean power -1.3400 MW vs the theoretical
maximum P_max = -1.3428 MW (0.2 %, endTime = 200 s with a lightly damped resonant transient).
All 81 MCR cases agree with linear theory within 1.15 %; the best case is the input gain pair.
