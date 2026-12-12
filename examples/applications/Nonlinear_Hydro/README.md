# Nonlinear_Hydro (pywecsim port)

Heaving ellipsoid (PTO damping 1.2 MN s/m on a Fixed reference) in a steep regular wave
(H = 4 m, T = 6 s) with nonlinear hydrostatics + Froude-Krylov (`nonlinearHydro = 2`, pressure
integrated over the instantaneous wetted panels of `geometry/elipsoid.stl`). One `run.py` runs
the four sub-cases `ode4|ode45 / Regular|RegularCIC` (as `runNL.m`) and draws `plotNL.m`.

## Simulink -> Python

| ellipsoid.slx block | pywecsim |
|---|---|
| Rigid Body body(1) | `bodyClass` + nonlinear buoyancy/FK plugin (`wecsim.core.advanced`) |
| Fixed constraint(1) world -> PTO | `constraintClass` (joint-to-joint frame) |
| Translational PTO(1) constraint -> body | `ptoClass` |

No user blocks. `ode45` uses `scipy.integrate.solve_ivp` (RK45) with output on the dt grid.

## Validation

* ode4 / ode45 / Regular / RegularCIC: heave amplitudes 0.4942-0.4949 m (spread 0.13 %);
  ode4 vs ode45 time series differ by < 1e-7 m.
* Small wave (H = 0.4 m): nonlinear 0.0618 m vs linear BEM model 0.0615 m (0.4 %), mean offset
  -1.5 mm -> the nonlinear hydrostatics/FK are consistent with the BEM hydrostatics.
* App wave (H = 4 m): nonlinear amplitude 0.494 m vs linear 0.607 m and a 0.17 m mean set-down,
  the qualitative nonlinear effect reported for this tutorial (Lawson et al., OMAE 2014).

No stored WEC-Sim results exist for this app.
