# Desalination (OSWEC-driven reverse osmosis)

OSWEC flap (with Morison elements) in an irregular PM sea (Hs = 2.64 m, Tp = 9.86 s,
equal-energy 250 frequencies), ode4, dt = 0.01 s. A linkage (world –Rotational– *Translational PTO
Actuation Force* –Rotational– flap) converts the flap pitch into the stroke of a double-acting
sea-water cylinder; a Simscape Fluids circuit ('Piston & RO') pumps through four valves into an
HP accumulator feeding a reverse-osmosis membrane, with a 56 bar relief valve.

| Simulink (`OSWEC_RO.slx`) | Python |
|---|---|
| Fixed `constraint(1)`, Rotational `constraint(2..4)`, PTO `pto(1)` between `constraint(3)` and `constraint(4)` frames | `load_wecsim_case` topology; the solver's joint-to-joint frames carry 1e-3 kg (= the Simscape *Inertia* block `inertiaBlock`) |
| 'Piston & RO' user subsystem (Simscape Fluids network) | `desal_network.PistonAndRO` (one `Block` in a `PTOSimDiagram`) |
| Relay(v) → Simulink-PS (2nd-order filter, τ = 0.01) → valves 2, 4 (−S → valves 1, 3) | 2nd-order filter states, linear valve area `5e-2·clip(S)` + 1e-8 leak |
| velocity → Simulink-PS (1st-order, τ = 0.01) → Ideal Velocity Source → cylinder rod (A = 0.26 m²) | incompressible chamber flows `±A v_c`, orifice law with laminar transition |
| Gas-Charged Accumulator (4 m³, 30 bar preload), Pressure Relief Valve (56 bar, τ = 0.1 s), RO = 'Osmotic Pressure' relief valve (30 bar) + linear resistance 0.6023e8 | accumulator volume / relief-area states, algebraic RO flow |
| Pressure Exchanger | no flow: its motor inlet is the RO 'Brine' port, which is unconnected inside 'RO Membrane' |
| Ideal Force Sensor → Delay(1) → Force Out → PTO | `UnitDelay` semantics (discrete state) |
| `simout` (velocity, force, power), `simout1` (flows, pressure, accumulator flow) | `PistonAndRO.simout`, `.simout1`; `figures/*.png` |

Differences: Simscape integrates the network with its local backward-Euler solver at dt; here
the network states are integrated with the WEC-Sim RK4 states. Default Simscape hydraulic fluid
(ρ = 850 kg/m³, ν = 1.8e-5 m²/s) since the model has no fluid block. When the wave torque is
below the cylinder's pressure threshold the flap "sticks" and the one-step-delayed bang-bang
force chatters at period 2·dt (as in the Simulink model, where the same relay + Delay structure
is used).

**Validation**: HP-node continuity (relief flow ≥ 0), pressure ≤ relief setting, no permeate
below the 30 bar osmotic pressure, and energy bookkeeping PTO work = valve losses + accumulator
gas energy + relief + RO energy (`figures/energy_bookkeeping.png`, residual < 1 %).

`python run.py` (300 s) or `--short` (40 s, ramp 10 s).
