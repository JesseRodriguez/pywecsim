# Controls / Passive (P)

Semi-submerged 10 m sphere (heave only, `Translational PTO Actuation Force` to the world) in a
regular wave H = 2.5 m, T = 9.6664 s, with a passive (proportional / damping) controller
`F = -Kp v`.

| Simulink (`passive.slx`) | Python |
|---|---|
| `Proportional Controller1`: BusSelector `velocity` -> Selector(3) -> Gain `-controller(1).proportional.Kp` -> `Force` | `wecsim.controls.PassiveController` (via `from_wecsim_controller(controller(1), pto(1))`), applied as a `'joint'` actuation force |
| `To Workspace controller1_out` (force, power = force*velocity, index 3) | `_controls_common.controller_out` (PTO `forceActuation`, `velocity`) |
| `optimalGainCalc.m` | `optimal_gain()` / `_controls_common.sphere_impedance(added_mass='inf')` (the script overwrites A(w) with A(inf), ported as is) |
| `mcrBuildGains.m` + `wecSimMCR` + `userDefinedFunctionsMCR.m` | `mcr_build_gains()` + `wecsim.mcr.wecSimMCR` (parallel) + `_controls_common.mcr_summary` |

Run: `python run.py [--short]`. Figures in `figures/`.

**Validation.** Mean controller power over the last 10 periods: -141 588 W vs frequency-domain
linear theory (same Kp, A(w) and B(w) at the wave frequency) -141 576 W (0.01 %). The 9-case MCR
gain sweep matches linear theory to < 0.5 % for every gain and peaks at Kp = 8.8345e5, the
"Theoretical Optimal" line of `userDefinedFunctionsMCR.m` (= KpOpt computed with A(w); the
script's own A(inf) variant gives 9.31e5).
