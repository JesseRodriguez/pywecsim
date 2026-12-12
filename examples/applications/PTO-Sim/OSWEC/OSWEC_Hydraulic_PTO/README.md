# PTO-Sim / OSWEC / OSWEC_Hydraulic_PTO

OSWEC flap hinged on a fixed base, irregular PM sea (Hs = 2.5 m, Tp = 8 s), dt = 0.01 s. The flap
rotation drives a hydraulic cylinder through an **adjustable rod** (crank 3 m, offset 1.3 m,
initial rod length 5 m); the hydraulic circuit (rectifying valves, HP/LP accumulators, motor with
constant tabulated efficiencies, generator with PI speed control at `PTOControl.ShaftSpeedRef` =
1500 rpm) is the same as in RM3_cHydraulic_PTO.

| Simulink (`OSWEC_Hydraulic_PTO.slx`) | Python |
|---|---|
| Rotational PTO Actuation Torque `pto(1)` (base → flap), Response bus (joint q in index 5) | `PTOSimDiagram` node `pto.response` |
| Rotary to Linear Adjustable Rod `ptoSim(1)`: AngularResponse + piston force → LinearResponse + Torque | `RotaryToLinearAdjustableRod` |
| Compressible Fluid Piston `ptoSim(2)` … Generator EC `ptoSim(7)`, PID on `PTOControl` | `hydraulic_diagram(..., conversion=ptoSim(1))` (see `../_oswec_common.py`) |
| rod `Torque` → PTO actuation torque | `pto.force` (joint torque) |
| `userDefinedFunctions.m` | `figures/piston_pressure.png`, `pto_force.png`, `shaft_speed.png` (+ `flap_pitch.png`) |

Rod kinematics (from the block XML): `h = sqrt(R0² − (c − o)²)`,
`l = sqrt((c cos q − o)² + (h − c sin q)²)`, piston stroke `l − R0`, torque `T = F·dl/dq` — power
conserving: the work of the actuation torque equals the work done on the piston (checked).

**Validation**: same energy bookkeeping / rectification / speed-control checks as
RM3_cHydraulic_PTO (`figures/energy_bookkeeping.png`, `figures/rectification.png`).

`python run.py` (400 s) or `--short` (40 s, ramp 10 s).
