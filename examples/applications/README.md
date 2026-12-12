# WEC-Sim Applications, ported to pywecsim

Every case from [WEC-Sim_Applications](https://github.com/WEC-Sim/WEC-Sim_Applications) — 43 in total — runs here without MATLAB. Each folder has a `run.py` that loads the **unmodified** WEC-Sim input file (via `wecsim.io.matlab_input.load_wecsim_case`), adds Python ports of any user-built Simulink blocks (controllers, PTO drivetrains, orifice models…), runs it, and writes the figures shown in its README.

```bash
scripts/fetch_reference_data.sh          # once: pinned WEC-Sim + WEC-Sim_Applications checkouts
export PYWECSIM_REF=../ref               # where the fetch script put them
python examples/applications/Controls/Latching/run.py
```

Missing `.h5` files are regenerated automatically by running the case's own `hydroData/bemio.m` through pywecsim's BEMIO.

## Body-to-Body Interactions

| Case | Description | Preview |
|---|---|---|
| [Body-to-Body_Interactions](Body-to-Body_Interactions) | RM3 two-body point absorber in regular waves (H = 2.5 m, T = 8 s), PTO damping 1.2 MN s/m, with body-to-body (B2B) hydrodynamic interactions off/on, for three radiation formulations. | <img src="Body-to-Body_Interactions/figures/plotB2B.png" width="220"> |

## Controls

| Case | Description | Preview |
|---|---|---|
| [Controls / Declutching](Controls/Declutching) | 10 m sphere in heave, regular wave T = 9.6664 s. The declutching controller sets the PTO force to zero for `declutchTime` seconds after every velocity zero crossing, otherwise `-Kp v`. | <img src="Controls/Declutching/figures/body1_heave_forces.png" width="220"> |
| [Controls / Latching](Controls/Latching) | 10 m sphere in heave (natural period 4.36 s) in a regular wave T = 9.6664 s. The latching controller holds the body still (stiff damping `-forceCoeff v`) for `latchTime` seconds after every velocity zero crossing, so that the… | <img src="Controls/Latching/figures/body1_heave_forces.png" width="220"> |
| [Controls/MPC: sphere with a model predictive controller](Controls/MPC) | A heaving sphere (10 m diameter) is controlled by a model predictive controller (So et al. | <img src="Controls/MPC/figures/body1_heave_forces.png" width="220"> |
| [Controls / Passive (P)](Controls/Passive%20%28P%29) | Semi-submerged 10 m sphere (heave only, `Translational PTO Actuation Force` to the world) in a regular wave H = 2.5 m, T = 9.6664 s, with a passive (proportional / damping) controller `F = -Kp v`. | <img src="Controls/Passive%20%28P%29/figures/body1_heave_forces.png" width="220"> |
| [Controls / Reactive (PI)](Controls/Reactive%20%28PI%29) | 10 m sphere in heave, regular wave H = 2.5 m, T = 9.6664 s, with a reactive (PI) controller `F = -Kp v - Ki x` (complex-conjugate control when Kp = B(w), Ki = w^2 (m + A(w)) - K). | <img src="Controls/Reactive%20%28PI%29/figures/body1_heave_forces.png" width="220"> |
| [Controls / ReactiveWithPTO](Controls/ReactiveWithPTO) | 10 m sphere in heave, regular wave H = 2.5 m, T = 9.6664 s, `ode45`. A reactive (PI) controller `F_ctrl = −Kp v − Ki x` (Kp = 3.8e5, Ki = −1.52e5) commands a PTO-Sim **Simple Direct Drive PTO** (gear ratio 100, Kt = 7.186 N… | <img src="Controls/ReactiveWithPTO/figures/capture_width.png" width="220"> |

## Desalination

| Case | Description | Preview |
|---|---|---|
| [Desalination (OSWEC-driven reverse osmosis)](Desalination) | OSWEC flap (with Morison elements) in an irregular PM sea (Hs = 2.64 m, Tp = 9.86 s, equal-energy 250 frequencies), ode4, dt = 0.01 s. | <img src="Desalination/figures/energy_bookkeeping.png" width="220"> |

## End Stops

| Case | Description | Preview |
|---|---|---|
| [End_Stops (RM3)](End_Stops) | RM3 in regular waves (H = 2.5 m, T = 8 s, `ode45`) with **PTO end stops** at +-0.6 m stroke: `pto(1).hardStops` upper/lower limit 'on', stiffness 1e8 N/m, damping 0. | <img src="End_Stops/figures/end_stops.png" width="220"> |

## Free Decay

| Case | Description | Preview |
|---|---|---|
| [Free_Decay (IEA OES Task 10 sphere)](Free_Decay) | Heave free decay of the floating sphere (R = 5 m, `noWaveCIC`, dt = 0.01 s, 40 s), port of `runFreeDecay.m` + `plotFreeDecay.m`. | <img src="Free_Decay/figures/free_decay.png" width="220"> |

## Full Directional Waves

| Case | Description | Preview |
|---|---|---|
| [Full_Directional_Waves](Full_Directional_Waves) | OSWEC (PTO damping 12 kN m s/rad) in a frequency-dependent directional sea imported with `waveClass('spectrumImportFullDir')` from `fullDirSpectrum.mat` (47 frequencies x 180 bins, 0:2:358 deg, Hs = 1.29 m). | <img src="Full_Directional_Waves/figures/body1_forces_pitch.png" width="220"> |

## Generalized Body Modes

| Case | Description | Preview |
|---|---|---|
| [Generalized_Body_Modes](Generalized_Body_Modes) | Flexible barge (WAMIT generalized modes: 6 rigid + 4 beam-bending modes, `dof = 10`) in regular waves (H = 2 m, T = 8 s), Floating (3DOF) constraint, `ode45`. | <img src="Generalized_Body_Modes/figures/body1_forces_heave.png" width="220"> |

## Load Mitigating Controls

| Case | Description | Preview |
|---|---|---|
| [Load_Mitigating_Controls / CalcImpedance](Load_Mitigating_Controls/CalcImpedance) | System identification of the intrinsic impedance `Z_i(w) = F(w)/v(w)` (3x3, surge/heave/pitch) of the WaveBot (1:9 scale point absorber, Floating (3DOF) constraint, surge/heave/pitch mooring matrix) by driving all three… | <img src="Load_Mitigating_Controls/CalcImpedance/figures/Z_diag_vs_BEM.png" width="220"> |
| [Load_Mitigating_Controls / ControlTests](Load_Mitigating_Controls/ControlTests) | Self-tuning, load-mitigating PI feedback controller of the 3-DOF WaveBot (surge/heave/pitch, one actuator per DOF) in irregular waves (PM, H = 0.254 m, T = 3.5 s, 100 s). | <img src="Load_Mitigating_Controls/ControlTests/figures/F_PTO_F_TOT.png" width="220"> |

## MOST

| Case | Description | Preview |
|---|---|---|
| [MOST — floating offshore wind turbine (VolturnUS + IEA 15 MW)](MOST) | Python port of `WEC-Sim_Applications/MOST` (WEC-Sim + MOST, MOREnergy Lab): VolturnUS semi-submersible (`hydroData/VolturnUS.h5`), IEA 15 MW reference turbine, TurbSim turbulent wind (8 m/s), JONSWAP waves (Hs = 4 m, Tp = 8… | <img src="MOST/figures/most_first100s.png" width="220"> |

## Mean Drift

| Case | Description | Preview |
|---|---|---|
| [Mean_Drift](Mean_Drift) | Unmoored floating hemisphere (r = 1 m, Floating 3DOF) in regularCIC waves (H = 0.1 m, T = 2 s) with `body(1).meanDrift = 1`: the WAMIT control-surface mean drift coefficients (`hydro_coeffs/mean_drift/control_surface` in… | <img src="Mean_Drift/figures/bemio_mean_drift_coefficients.png" width="220"> |

## Mooring

| Case | Description | Preview |
|---|---|---|
| [Mooring/MoorDyn](Mooring/MoorDyn) | See ../README.md (physics, Simulink -> Python mapping, validation and gaps of both mooring sub-cases). | <img src="Mooring/MoorDyn/figures/elevation.png" width="220"> |
| [Mooring/MooringMatrix](Mooring/MooringMatrix) | See ../README.md (physics, Simulink -> Python mapping, validation and gaps of both mooring sub-cases). | <img src="Mooring/MooringMatrix/figures/elevation.png" width="220"> |

## Morison Element

| Case | Description | Preview |
|---|---|---|
| [Morison_Element](Morison_Element) | Offshore-wind monopile (D = 10 m, 30 m water depth) + tower, welded to the sea bed, in an irregular PM sea (Hs = 2 m, Tp = 5 s). | <img src="Morison_Element/figures/comparison_heave.png" width="220"> |

## Multiple Condition Runs

| Case | Description | Preview |
|---|---|---|
| [Multiple_Condition_Runs/RM3_MCROPT1](Multiple_Condition_Runs/RM3_MCROPT1) |  | <img src="Multiple_Condition_Runs/RM3_MCROPT1/figures/power_matrix_C1.png" width="220"> |
| [Multiple_Condition_Runs/RM3_MCROPT2](Multiple_Condition_Runs/RM3_MCROPT2) |  | <img src="Multiple_Condition_Runs/RM3_MCROPT2/figures/power_matrix_C1.png" width="220"> |
| [Multiple_Condition_Runs/RM3_MCROPT3](Multiple_Condition_Runs/RM3_MCROPT3) |  | <img src="Multiple_Condition_Runs/RM3_MCROPT3/figures/power_matrix_C1.png" width="220"> |
| [Multiple_Condition_Runs/RM3_MCROPT3_SeaState](Multiple_Condition_Runs/RM3_MCROPT3_SeaState) |  | <img src="Multiple_Condition_Runs/RM3_MCROPT3_SeaState/figures/sea_states.png" width="220"> |

## Multiple Wave Spectra

| Case | Description | Preview |
|---|---|---|
| [Multiple_Wave_Spectra (OSWEC)](Multiple_Wave_Spectra) | OSWEC flap (Rotational PTO, C = 1.2e5 N m s/rad, base Fixed) in **two superposed irregular PM sea states**: `waves(1)` Hs = 2 m, Tp = 3 s, 0 deg and `waves(2)` Hs = 1 m, Tp = 3 s, 90 deg (each with wave markers;… | <img src="Multiple_Wave_Spectra/figures/multiple_wave_spectra.png" width="220"> |

## Nonhydro Body

| Case | Description | Preview |
|---|---|---|
| [Nonhydro_Body](Nonhydro_Body) | OSWEC in regular waves (H = 2.5 m, T = 8 s) with the base modelled as a non-hydrodynamic body (`nonHydro = 1`, user mass/inertia/CG, no BEM data) and the flap as a BEM body. | <img src="Nonhydro_Body/figures/body1_forces_pitch.png" width="220"> |

## Nonlinear Hydro

| Case | Description | Preview |
|---|---|---|
| [Nonlinear_Hydro](Nonlinear_Hydro) | Heaving ellipsoid (PTO damping 1.2 MN s/m on a Fixed reference) in a steep regular wave (H = 4 m, T = 6 s) with nonlinear hydrostatics + Froude-Krylov (`nonlinearHydro = 2`, pressure integrated over the instantaneous wetted… | <img src="Nonlinear_Hydro/figures/plotNL.png" width="220"> |

## OWC

| Case | Description | Preview |
|---|---|---|
| [OWC / FloatingOWC — floating spar-buoy OWC, rigid-body approach](OWC/FloatingOWC) | Port of `WEC-Sim_Applications/OWC/FloatingOWC` (Shabara, Grasberger, Leon-Quiroga; CCTA 2025). | <img src="OWC/FloatingOWC/figures/mooring_layout.png" width="220"> |
| [OWC / OrificeModel](OWC/OrificeModel) | Moon-pool OWC (WAMIT test17a, cylinder with a moon-pool, 1 generalized body mode = moon-pool "piston") in irregular PM waves (Hs = 1 m, Tp = 4 s), Floating (3DOF) constraint. | <img src="OWC/OrificeModel/figures/orifice_3s_period.png" width="220"> |

## PTO-Sim

| Case | Description | Preview |
|---|---|---|
| [PTO-Sim / OSWEC / OSWEC_Hydraulic_Crank_PTO](PTO-Sim/OSWEC/OSWEC_Hydraulic_Crank_PTO) | Same OSWEC hydraulic PTO as OSWEC_Hydraulic_PTO, but the flap drives the cylinder through a **slider crank** (`ptoSim(1) = ptoSimClass('linCrank')`: crank 3 m, offset 1.3 m, rod 5 m), the generator inertia is 2 kg m² and the… | <img src="PTO-Sim/OSWEC/OSWEC_Hydraulic_Crank_PTO/figures/energy_bookkeeping.png" width="220"> |
| [PTO-Sim / OSWEC / OSWEC_Hydraulic_PTO](PTO-Sim/OSWEC/OSWEC_Hydraulic_PTO) | OSWEC flap hinged on a fixed base, irregular PM sea (Hs = 2.5 m, Tp = 8 s), dt = 0.01 s. The flap rotation drives a hydraulic cylinder through an **adjustable rod** (crank 3 m, offset 1.3 m, initial rod length 5 m); the… | <img src="PTO-Sim/OSWEC/OSWEC_Hydraulic_PTO/figures/energy_bookkeeping.png" width="220"> |
| [PTO-Sim / RM3 / RM3_DD_PTO](PTO-Sim/RM3/RM3_DD_PTO) | RM3 two-body point absorber (float + spar on a heave-only constraint), regular wave H = 2.5 m, T = 8 s, dt = 0.5 ms (the generator's electrical time constant `Ls/(Rs - Rload)` is 2.3 ms). | <img src="PTO-Sim/RM3/RM3_DD_PTO/figures/current.png" width="220"> |
| [PTO-Sim / RM3 / RM3_cHydraulic_PTO](PTO-Sim/RM3/RM3_cHydraulic_PTO) | RM3 with a **compressible hydraulic PTO**: a double-acting piston between spar and float pumps oil through a four-valve rectifier into a high-pressure (HP) gas accumulator; a hydraulic motor between the HP and low-pressure… | <img src="PTO-Sim/RM3/RM3_cHydraulic_PTO/figures/accumulator_pressure.png" width="220"> |

## Paraview Visualization

| Case | Description | Preview |
|---|---|---|
| [Paraview_Visualization/OSWEC_NonLinear_Viz](Paraview_Visualization/OSWEC_NonLinear_Viz) | See ../README.md (physics, Simulink -> Python mapping, validation and gaps of both sub-cases). | <img src="Paraview_Visualization/OSWEC_NonLinear_Viz/figures/forces_body1_pitch.png" width="220"> |
| [Paraview_Visualization/RM3_MoorDyn_Viz](Paraview_Visualization/RM3_MoorDyn_Viz) | See ../README.md (physics, Simulink -> Python mapping, validation and gaps of both sub-cases). | <img src="Paraview_Visualization/RM3_MoorDyn_Viz/figures/elevation.png" width="220"> |

## Passive Yaw

| Case | Description | Preview |
|---|---|---|
| [Passive_Yaw](Passive_Yaw) | OSWEC flap re-oriented to rotate about the vertical axis (rotational PTO with `orientation.z = [0 1 0]`, `orientation.y = [0 0 1]`, damping 120 kN m s/rad), waves from 10 deg. | <img src="Passive_Yaw/figures/figYawIrr.png" width="220"> |

## RM3 PTO Extension

| Case | Description | Preview |
|---|---|---|
| [RM3_PTO_Extension](RM3_PTO_Extension) | RM3 in still water (`noWaveCIC`, 30 s) with an initial PTO extension of 5 m (`pto.extension.PositionTargetSpecify = 1`, `PositionTargetValue = 5`, k = c = 0). | <img src="RM3_PTO_Extension/figures/float_body1_forces_heave.png" width="220"> |

## Radiation Force Options

| Case | Description | Preview |
|---|---|---|
| [Radiation_Force_Options (RM3)](Radiation_Force_Options) | Port of `compare_runs.m` / `TestRadiationForceOptions.m`. The RM3 two-body point absorber (Floating 3-DOF spar, translational PTO, C = 1.2e6 N s/m) in regular waves H = 2.5 m, T = 12 s is run four times from the **unmodified**… | <img src="Radiation_Force_Options/figures/heave_position_comparison.png" width="220"> |

## Variable Hydro

| Case | Description | Preview |
|---|---|---|
| [Variable_Hydro / Passive_Yaw](Variable_Hydro/Passive_Yaw) | OSWEC flap on a rotational PTO re-oriented so that the flap *yaws* (regular wave H = 2.5 m, T = 8 s, direction 10 deg). | <img src="Variable_Hydro/Passive_Yaw/figures/computational_time.png" width="220"> |
| [Variable_Hydro / Variable_Mass](Variable_Hydro/Variable_Mass) | A 10 m sphere (heave PTO to the world, damping 2e5) in a regular wave H = 1 m, T = 8 s. Every 100 s the hydrodynamic dataset switches to a deeper draft (1 ... | <img src="Variable_Hydro/Variable_Mass/figures/body1_heave_forces.png" width="220"> |

## WECCCOMP

| Case | Description | Preview |
|---|---|---|
| [WECCCOMP / WECCCOMP — WaveStar arm (WEC Control Competition)](WECCCOMP/WECCCOMP) |  | <img src="WECCCOMP/WECCCOMP/figures/float_pitch_forces.png" width="220"> |
| [WECCCOMP / WECCCOMP_Fault_Implementation — WaveStar with sensor and hinge faults](WECCCOMP/WECCCOMP_Fault_Implementation) |  | <img src="WECCCOMP/WECCCOMP_Fault_Implementation/figures/faults_and_friction.png" width="220"> |
| [WECCCOMP / WECCCOMP_Nonlinear_Model_Predictive — RTI-NMPC of the WaveStar](WECCCOMP/WECCCOMP_Nonlinear_Model_Predictive) | 1. lin2rot: arm angle Theta and moment arm K from the motor stroke; arm velocity from the HP-differentiator + LP filter; 2. | <img src="WECCCOMP/WECCCOMP_Nonlinear_Model_Predictive/figures/control_input_and_power_NMPC.png" width="220"> |

## Wave Markers

| Case | Description | Preview |
|---|---|---|
| [Wave_Markers (RM3 and OSWEC)](Wave_Markers) | Wave-elevation markers (`waves.marker.location` = 5x5 grid, -20:10:20 m; style/size/colour) for the RM3 (sphere markers) and OSWEC (cube markers) in regular waves H = 2.5 m, T = 8 s. | <img src="Wave_Markers/figures/OSWEC_elevation.png" width="220"> |
