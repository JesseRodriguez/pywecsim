# PTO-Sim / OSWEC / OSWEC_Hydraulic_Crank_PTO

Same OSWEC hydraulic PTO as OSWEC_Hydraulic_PTO, but the flap drives the cylinder through a
**slider crank** (`ptoSim(1) = ptoSimClass('linCrank')`: crank 3 m, offset 1.3 m, rod 5 m), the
generator inertia is 2 kg m² and the speed reference is 3000 rpm.

| Simulink (`OSWEC_Hydraulic_Crank_PTO.slx`) | Python |
|---|---|
| Rotary to Linear Crank `ptoSim(1)` | `RotaryToLinearCrank` |
| everything else as OSWEC_Hydraulic_PTO | `hydraulic_diagram(..., conversion=ptoSim(1))` (`../_oswec_common.py`) |

Crank kinematics (from the block XML): `x = c sin q + sqrt(L² − (c cos q − o)²) − sqrt(L² − (c − o)²)`,
`s = (c cos q − o)/L`, `cos γ = −sqrt(1 − s²)`, `sin γ = s`,
`T = F/|cos γ| (cos γ c cos q − sin γ c sin q)`.

**Library finding.** This torque equals `−F·dx/dq`, the *opposite* sign of the adjustable rod
(`+F·dl/dq`), i.e. the WEC-Sim crank block is not power-conserving: the actuation torque does work
`−W_piston` on the flap while the piston absorbs `+W_piston`, so the PTO pushes energy into the
flap instead of extracting it. The port keeps the library behaviour (asserted in `run.py`); 
`RotaryToLinearCrank(ptoSim, power_conserving=True)` gives a physical crank.

`python run.py` (400 s) or `--short` (40 s, ramp 10 s).
