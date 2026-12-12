# Generalized_Body_Modes (pywecsim port)

Flexible barge (WAMIT generalized modes: 6 rigid + 4 beam-bending modes, `dof = 10`) in regular
waves (H = 2 m, T = 8 s), Floating (3DOF) constraint, `ode45`.

## Simulink -> Python

| GBM.slx block | pywecsim |
|---|---|
| Flex Body body(1) | `bodyClass` + `wecsim.core.advanced.GBMPlugin` (added automatically when `dof > 6`): modal states `x = [q; qdot]`, `M_ff qddot = F_gbm - K q - C qdot` |
| Floating (3DOF) constraint(1) | `constraintClass` |

No user blocks. The modal states are logged as `output.bodies(1).positionGBM / velocityGBM /
accelerationGBM / forceGBM_*` (WEC-Sim logs them only in the Flex Body's `Flex_out` To-Workspace
block). To expose them, `responseClass` now passes extra plugin per-body signals through
(`src/wecsim/io/response.py`).

## Validation

Regular waves + constant coefficients = linear system, so the steady response must equal the
frequency-domain solution `(-w^2 (M + A) + i w B + K) X = F_exc` over surge, heave, pitch and the
4 modes (structural modal mass/stiffness/damping from the .h5). Full run, last 100 s:
all 7 amplitudes within 0.7 % (heave 0.3 %, pitch 0.01 %, mode 7 0.003 %).

Figures mirror `userDefinedFunctions.m` (elevation, surge/heave response, heave forces) plus the
modal amplitudes.
