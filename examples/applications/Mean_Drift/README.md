# Mean_Drift (pywecsim port)

Unmoored floating hemisphere (r = 1 m, Floating 3DOF) in regularCIC waves (H = 0.1 m, T = 2 s)
with `body(1).meanDrift = 1`: the WAMIT control-surface mean drift coefficients
(`hydro_coeffs/mean_drift/control_surface` in `hydroData/sphere.h5`) add a steady `md * A^2`
term to the excitation.

## Simulink -> Python

| sphere.slx block | pywecsim |
|---|---|
| Rigid Body body(1) | `bodyClass` (meanDrift read by `read_bemio_h5(..., meanDrift)`) |
| Floating (3DOF) constraint(1) | `constraintClass` |

No user blocks.

## Validation

* `userDefinedFunctions.m`: mean surge excitation after `rampTime + 5T` vs theory `md(1) A^2`:
  12.2467 N over whole periods (exact), 12.26 N with the MATLAB script's averaging window.
* The coefficient itself vs WAMIT's numeric output `hydroData/sphere.7` (control surface),
  spline-interpolated at w = pi: 12.2465 N (2e-5).
* The sphere drifts down-wave (+x): 16.4 m after 100 s.

Figures: the two `userDefinedFunctions.m` plots and the `bemio.m` comparison of the three WAMIT
mean drift methods (`.7` control surface, `.8` momentum, `.9` pressure) vs kr.
