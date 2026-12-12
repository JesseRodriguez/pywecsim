# Passive_Yaw (pywecsim port)

OSWEC flap re-oriented to rotate about the vertical axis (rotational PTO with
`orientation.z = [0 1 0]`, `orientation.y = [0 0 1]`, damping 120 kN m s/rad), waves from 10 deg.
One `run.py` for the app (top-level `Passive_Yaw`, not `Variable_Hydro/Passive_Yaw`):

* `PassiveYawOFF` / `PassiveYawON` (regular H = 2.5 m, T = 8 s, 600 s, threshold 0.01 deg):
  `runYawCases.m` + `plotYawCases.m`;
* `PassiveYawRegression` (irregular PM, phaseSeed 1, threshold 1 deg, 250 s):
  `runLoadPassiveYawIrr.m` / `TestPassiveYawRegression.m` against the stored `IrrYaw_org.mat`.

## Simulink -> Python

| OSWEC.slx block | pywecsim |
|---|---|
| Rigid Body body(1) flap, body(2) base | `bodyClass` with `yaw.option = 1` |
| Fixed constraint(1), Rotational PTO(1) | `constraintClass`, `ptoClass` |
| Excitation (passive yaw variants `regnLYaw.m`/`irregnLYaw.m` + Memory blocks) | `wecsim.core.advanced.YawExcitationPlugin` |
| Yaw kinematic / force transforms | `WecSimModel.yaw_local / yaw_global` |

No user blocks (the `Rotational` block commented out in the ON/OFF models is ignored, as in
Simulink).

## Validation

* `IrrYaw_org.mat` (WEC-Sim regression, MATLAB tolerances 1e-10 rad / 1e-4 N m): max yaw
  position difference 1.7e-11 rad, max total yaw torque difference 9.6e-6 N m, wave elevation
  9e-14 m, over all 25001 samples. This needs `simu.cicExtrapolation = 'zoh'`: the .mat was
  produced with a WEC-Sim library whose radiation convolution output is held over the RK4 stages
  (current WEC-Sim extrapolates it with pchip, `extrapFrad.m`; with pchip the runs agree to
  ~1e-4 relative until t ~ 80 s and then diverge because the 1 deg re-interpolation threshold is
  crossed at different steps).
* ON vs OFF (600 s): with passive yaw off the flap oscillates about 0 deg (mean of last 100 s
  0.0004 deg, max 1.5 deg); with passive yaw on the excitation is re-evaluated at the relative
  heading and the hydro forces rotate with the flap, which turns into the waves: mean yaw over the
  last 100 s 9.88 deg for a 10 deg wave direction (asserted within 1.5 deg).
