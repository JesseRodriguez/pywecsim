# Nonhydro_Body (pywecsim port)

OSWEC in regular waves (H = 2.5 m, T = 8 s) with the base modelled as a non-hydrodynamic body
(`nonHydro = 1`, user mass/inertia/CG, no BEM data) and the flap as a BEM body. The PTO has no
damping (k = c = 0), so the flap swings ~21 deg.

## Simulink -> Python

| OSWEC.slx block | pywecsim |
|---|---|
| Rigid Body body(1) flap, body(2) base | `bodyClass` |
| Fixed constraint(1) world -> base | `constraintClass` |
| Rotational PTO(1) base -> flap | `ptoClass` |

No user blocks.

## Validation

* The same model with the base as BEM body 2 of `oswec.h5` (standard OSWEC) gives an identical
  flap response (max diff 2e-15): with `b2b = 0` and a fixed base its hydrodynamics cannot matter.
* The non-hydro base receives exactly zero hydro forces and does not move.
* Linear hinge RAO `theta = J'F / (-w^2 J'(M+A)J + i w J'BJ + J'KJ + L F_nb)`,
  `J = [L 0 0 0 1 0]`: H = 0.25 m: 0.03582 vs 0.03559 rad (+0.6 %, -> 0.004 % at dt = 0.02 s,
  i.e. ode4 / delayed added-mass time-step error); H = 2.5 m: +3.2 % (geometric nonlinearity
  at 21 deg).

Figures mirror `userDefinedFunctions.m` (flap pitch forces/response, base surge forces).
