# PTO-Sim / RM3 / RM3_DD_PTO

RM3 two-body point absorber (float + spar on a heave-only constraint), regular wave H = 2.5 m,
T = 8 s, dt = 0.5 ms (the generator's electrical time constant `Ls/(Rs - Rload)` is 2.3 ms).
The PTO is a **direct-drive permanent-magnet linear generator** modelled in the synchronous
d-q frame and loaded by a three-phase resistor `Rload` (given as a negative number in the input
file; the electrical power `-Rload·Σ I²` is then positive).

Physics (library block 'Direct Drive Linear Generator', `wecsim.ptosim.DirectDriveLinearGenerator`):
`ω_syn = (π/τ_p)·v`, flux linkages `λ_sd, λ_sq` integrate
`dλ_sd/dt = ω λ_sq − Rs i_sd + v_sd`, `dλ_sq/dt = −ω λ_sd − Rs i_sq + v_sq` with
`i_sd = (λ_sd − λ_fd)/Ls`, `i_sq = λ_sq/Ls`, `v_dq = Park(Rload · invPark(i_dq))`; the
electromagnetic force is `(π/τ_p) λ_fd i_sq`, plus friction `Bfric·v`.

| Simulink (`RM3_DD_PTO.slx`) | Python (`run.py`) |
|---|---|
| Translational PTO Actuation Force `pto(1)` (spar → float), `Response` bus | `PTOSimDiagram` node `pto.response` (joint q, q̇ in index 3) |
| PTO-Sim subsystem → library *Direct Drive Linear Generator* (`ptoSim(1)`) | `wecsim.ptosim.chains.direct_drive_diagram` |
| generator `Force` → PTO actuation input | `pto.force` → `'joint'` actuation force |
| `ptoSim1_out` To Workspace | `output.ptoSim[0]` (absPower, force, fricForce, Ia..Ic, Va..Vc, vel, elecPower) |
| `userDefinedFunctions.m` (currents, voltages, power) | `figures/current.png`, `voltage.png`, `electric_power.png` |

**Validation** (no WEC-Sim output is stored for this app):

* *Energy bookkeeping* of the coupled run (`figures/energy_bookkeeping.png`): mechanical power
  absorbed = electrical power + `Rs I²` + friction + d(magnetic energy); residual ~1e-12.
* *Linear-damper limit*: for `kvLs ≪ R` the machine is a damper
  `c = (π/τ_p)² λ_fd²/(Rs − Rload) − Bfric` = 1097 N s/m. A second run with the PTO-Sim chain
  replaced by `pto.damping = c` gives the same float heave (`figures/damper_limit.png`).
  Note that this generator is a very light damper for the RM3 (optimal ~1 MN s/m), so the
  converted power is small (mean 0.35 kW; heave matches the damper run to 1e-6 of its range).

`python run.py` (full 400 s, ≈ 2 × 11 min) or `python run.py --short` (16 s, dt = 1 ms, ramp 4 s).
