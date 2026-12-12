# PTO-Sim / RM3 / RM3_cHydraulic_PTO

RM3 with a **compressible hydraulic PTO**: a double-acting piston between spar and float pumps
oil through a four-valve rectifier into a high-pressure (HP) gas accumulator; a hydraulic motor
between the HP and low-pressure (LP) accumulators drives an electric generator whose load
resistance is set by a PI controller holding the shaft at 1000 rpm. Irregular PM sea state
(Hs = 2.5 m, Tp = 8 s), dt = 0.01 s.

| Simulink (`RM3_cHydraulic_PTO.slx`, 'PTO-Sim' subsystem) | Python (`wecsim.ptosim.chains.hydraulic_diagram`) |
|---|---|
| Compressible Fluid Piston `ptoSim(1)` (Response → ForcePTO, PA, PB) | `CompressibleFluidPiston` (Forward-Euler chamber pressures) |
| Rectifying Check Valve `ptoSim(2)` (PA, PB, PC, PD → QA..QD) | `RectifyingCheckValve` |
| Add `QC − Q_motor` → HP accumulator `ptoSim(3)`; Add1 `Q_motor + QD` → LP accumulator `ptoSim(4)` | `Sum` blocks → `GasChargedAccumulator` ×2 |
| Add2 `p_HP − p_LP`, Constant 1 → Hydraulic Motor `ptoSim(5)` (tabulated efficiency, effModel 2) | `HydraulicMotor` |
| Gain −1 (motor torque → Tload) → Electric Generator Equivalent Circuit `ptoSim(6)` | `Gain`, `ElectricGeneratorEC` |
| ControlAlgorithm: discrete PID (P = I = 0.001, Forward Euler) on `1000 − shaftSpeed` → Rload | `Sum`, `DiscretePID` |
| ForcePTO → Translational PTO Actuation Force | `pto.force` |
| `userDefinedFunctions.m` | `figures/accumulator_pressure.png`, `pto_force.png`, `shaft_speed.png`, `motor.png` |

All PTO-Sim integrators are `Discrete-Time Integrator` blocks with inherited sample time; they run
at `simu.dt` with Simulink's Forward-Euler timing. The valve/chamber loop is stiff for that step
(`λ·dt > 1` when a valve is wide open), so the chamber flows chatter at period `2·dt` exactly as
the discrete library model does (`figures/rectification.png`).

**Validation** (`_hydraulic_common.check_hydraulic_run`, `figures/energy_bookkeeping.png`):
work done on the piston = valve losses + chamber storage + HP/LP gas energy + motor hydraulic
input (residual ≈ 1–2 %, the O(dt) error of Forward Euler); motor shaft energy = shaft KE +
friction + inductance + `Ra I²` + load (residual < 0.02 %); chamber A discharges when compressed
and refills when expanding (check-valve rectification); mean shaft speed = 1000 rpm.

`python run.py` (400 s, ~1.5 min) or `--short` (40 s, ramp 10 s).
