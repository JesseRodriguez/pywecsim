# RM3_PTO_Extension (pywecsim port)

RM3 in still water (`noWaveCIC`, 30 s) with an initial PTO extension of 5 m
(`pto.extension.PositionTargetSpecify = 1`, `PositionTargetValue = 5`, k = c = 0). One `run.py`
runs both sub-cases.

* `float/`: the Translational PTO joint starts at q = +5 m: float 5 m above equilibrium, free decay.
* `spar/`: RM3.slx is edited *inside* the Floating (3DOF) library block: the follower-side
  `Rigid Transform (Position)` offset is `[0 0 pto.extension.PositionTargetValue]` instead of
  `constraint.initial.displacement+constraint.location` (diff of `spar/RM3.slx` vs
  `float/RM3.slx`, `system_827.xml`). The spar port frame therefore starts 5 m low while the PTO
  target keeps the float at its nominal position.

## Simulink -> Python

| RM3.slx block | pywecsim |
|---|---|
| Rigid Body body(1) float, body(2) spar | `bodyClass` |
| Floating (3DOF) constraint(1) | `constraintClass`; spar case: follower frame offset reproduced by `apply_spar_extension` (both bodies' reference poses shifted by `-PositionTargetValue` via `body.initial.displacement`, so constraint q = 0 puts the spar 5 m low and the PTO target q = +5 m puts the float back at nominal) |
| Translational PTO(1) with extension target | `ptoClass.extension` (initial joint coordinate, `core/solver.py`) |

`read_slx(...).summary()` does not see the edited library-block parameter (no user blocks); it
was found by diffing the two models' XML.

## Validation

* Initial offsets: float case float +5 m / spar 0; spar case float 0 / spar -5 m; PTO q0 = 5 m in
  both; logged PTO position = z_float - z_spar relative to nominal throughout.
* The non-moving body stays at rest in heave (k = c = 0, b2b off).
* Free decay: first extremum after half the linear natural period
  `T_n = 2 pi sqrt((m + A33(w_n)) / K33)`: float 2.60 s vs 2.49 s, spar 18.8 s vs 18.77 s,
  with amplitude decreasing (radiation damping; the spar's is very small at T = 37.5 s).

Figures: heave of both bodies for both cases + the `userDefinedFunctions.m` heave
responses/forces (prefixed `float_` / `spar_`).
