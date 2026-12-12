# Free_Decay (IEA OES Task 10 sphere)

Heave free decay of the floating sphere (R = 5 m, `noWaveCIC`, dt = 0.01 s, 40 s), port of
`runFreeDecay.m` + `plotFreeDecay.m`. One `run.py` loops over the five case folders like
`runFreeDecay.m`: `0m`, `1m`, `1m-ME`, `3m`, `5m` (initial heave displacement z0; `1m-ME` adds a
Morison element, option 1, with cd/ca only in x). Figure `figures/free_decay.png`
(displacement `position(:,3) - centerGravity(3)` of all cases).

## Simulink -> Python
| Simulink block | Python |
|---|---|
| sphere.slx: Rigid Body, Floating (3DOF) | built-in `wecSim` (no user blocks) |

## Validation
* z0 = 0 stays exactly at equilibrium; 1/3/5 m responses are identical after scaling by z0
  (linear hydrodynamics).
* Decay period 4.35 s vs undamped natural period 2 pi sqrt((m + A33(wn))/C33) = 4.36 s from
  sphere.h5; first trough -0.867 m for z0 = 1 m; amplitude after 40 s 2.4 mm.
* `1m-ME` == `1m` to machine precision: the x-only Morison drag/inertia produces no force for a
  pure heave motion (WEC-Sim option-1 Morison is component-wise).
* No stored MATLAB results in the app.
