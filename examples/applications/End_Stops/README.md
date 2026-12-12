# End_Stops (RM3)

RM3 in regular waves (H = 2.5 m, T = 8 s, `ode45`) with **PTO end stops** at +-0.6 m stroke:
`pto(1).hardStops` upper/lower limit 'on', stiffness 1e8 N/m, damping 0. `run.py` runs the
unmodified case and a second run with the end stops switched off. Figure `figures/end_stops.png`:
PTO stroke, end-stop force -k (|x| - 0.6) and PTO power.

## Simulink -> Python
| Simulink block | Python |
|---|---|
| Translational PTO with Simscape prismatic joint limits | `wecsim.core.solver._hardstop_force` (spring-damper past the bound, coefficients ramped over `...TransitionRegionWidth`) |
| Rigid Body x2, Floating (3DOF) | built-in `wecSim` |

## Validation (full run, 400 s)
* Free stroke amplitude 0.866 m; with end stops max |stroke| 0.679 m (penetration 0.079 m ->
  peak stop force 7.9 MN, consistent with the float/spar momentum at impact).
* Both stops are hit; mean absorbed power drops from 276 kW to 173 kW.
* No stored MATLAB results in the app.

## Notes / gaps
* The input file sets `upper/lowerLimitTransitionRegion = 0.5`, a field name ptoClass does not
  use (`...TransitionRegionWidth`, default 1e-4 m): exactly as in WEC-Sim it has no effect.
* Simscape's exact limit smoothing law is not documented; a smooth-step ramp of the
  coefficients over the (tiny) transition width is used.
