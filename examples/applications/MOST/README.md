# MOST — floating offshore wind turbine (VolturnUS + IEA 15 MW)

Python port of `WEC-Sim_Applications/MOST` (WEC-Sim + MOST, MOREnergy Lab): VolturnUS
semi-submersible (`hydroData/VolturnUS.h5`), IEA 15 MW reference turbine, TurbSim turbulent wind
(8 m/s), JONSWAP waves (Hs = 4 m, Tp = 8 s), 3-line quasi-static catenary mooring
(`MooringNLStatic`), Baseline controller, BEM aerodynamics, 1000 s at dt = 0.01 s (ode4).

```
python run.py            # full 1000 s run (~10 min) + comparison + figures
python run.py --short    # first 100 s
```

## What runs

| MATLAB / Simulink | pywecsim |
|---|---|
| `mostData/mostIO.m` (RunTurbsim, WindTurbineMaker: WTproperties, BladeData, Steady_States, Controller, AeroLoads; MooringLUTMaker) | `wecsim.most.preprocess.mostIO` (writes the same `.mat` files next to the scripts) |
| `readfile_BTS.m`, `readTurbSimOutput.m`, `windClass.m` | `wecsim.most.wind` |
| `windTurbineClass.m` | `wecsim.most.windTurbineClass` |
| `MOST_Lib.slx / Wind turbine` (tower, nacelle, yaw bearing, hub, 3 blades, weld/yaw/generator joints, BEM & LUT aero, Baseline & ROSCO control, load sensors, `windTurbine1_out`) | `wecsim.most.model.WindTurbinePlugin` (+ `bem.py`, `control.py`) |
| `wecSimInputFile.m` + `SModel_VolturnUS.slx` | translated unmodified (`wecsim.most.run_most_case`) |

The stored WEC-Sim run `tests/turbulent/turbulent_org.mat` holds a MATLAB `responseClass` object;
it is read with `wecsim.io.mcos.load_response_mat` (MCOS subsystem decoder).

## Result vs `turbulent_org.mat` (1000 s, 10001 samples)

Relative RMS difference = rms(py − org) / std(org); TestMOST = the `runLoadTurbulent.m` metric
max|(py − py₀) − (org − org₀)|.

| signal | rel. RMS | TestMOST |
|---|---|---|
| surge | 4.2e-5 | 4.2e-4 m |
| heave | 4.1e-4 | 3.1e-4 m |
| pitch | 5.2e-5 | 1.5e-4 deg |
| yaw | 1.2e-4 | 3.6e-4 deg |
| hub wind speed | 6e-16 | 3e-15 m/s |
| rotor speed | 3.7e-5 | 7.1e-5 rpm |
| blade pitch | (0 in both: below rated) | 0 |
| power | 3.2e-5 | 2.9e-4 MW |
| generator torque | 3.2e-5 | 2.8e-4 MN·m |
| tower-base Fx | 2.7e-5 | 2.6e-4 MN |
| tower-base My | 2.3e-5 | 2.9e-2 MN·m |
| tower-top My | 2.8e-4 | 3.7e-2 MN·m |
| blade-1 root My | 1.7e-4 | 4.1e-2 MN·m |

At t = 0 the BEM blade loads and hub wind match to all printed digits (1e-7), the tower/blade
joint loads to < 3e-4.

**Initial rotor speed.** `omega0` is interpolated from the ROSCO steady states, whose rated point
MATLAB finds with `fmincon` (SQP) on a non-smooth objective; it stops slightly off the optimum
(ω₀ = 5.4895 rpm vs. 5.5043 rpm from the exact optimum used here). The table above uses the stored
ω₀ (`omega0_from_org=True`, default). With the fully Python-generated ω₀ the differences are
~1e-3 (platform motions, rotor speed, power, tower-base loads; blade/tower-top loads ~2e-2 because
the azimuth phase drifts). The Baseline torque law generated in Python reproduces the stored
initial generator torque to 1.4e-7.

## Figures (`figures/`)

* `most_platform_motions.png` – surge, heave, pitch, yaw
* `most_rotor.png` – hub wind, rotor speed, blade pitch, power, generator torque
* `most_loads.png` – tower-base Fx/My, tower-top My, blade-root My, mooring Fx
* `most_first100s.png` – start-up transient
* `most_metrics.json` – the numbers above

## Notes / gaps

* `YawControlFlag = 1` is supported: Yaw Control PID (parallel, filtered D, N = 100, ±maxYawRate,
  clamping) → 1/(τs+1) → integrator → Simulink-PS 2nd-order filter (τ = 0.1 s) drives the yaw joint
  as prescribed motion (plugin `prescribed` hook); the joint torque is in `plugin.output['yawTorque']`
  (not logged by MOST_Lib). Not validated against a WEC-Sim run (none stored). With flag 0 the yaw
  joint is locked exactly as in Simulink (deltaYaw = 0).
* Only `IEA15MW` turbine-property data are ported (`WTproperties_IEA15MW`); NREL 5 MW / 10 MW
  property scripts are not.
* `fmincon` → SciPy (see above); `MooringLUTMaker` is ported but slow in pure Python (off by default
  in `mostIO`, the app uses MooringNLStatic).
* The MooringNLStatic catenary solve runs through a bit-identical numba port of the exact
  `fminsearch` port (`wecsim.most.mooring_fast`), ~40× faster.
