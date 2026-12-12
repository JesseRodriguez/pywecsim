# Variable_Hydro / Variable_Mass

A 10 m sphere (heave PTO to the world, damping 2e5) in a regular wave H = 1 m, T = 8 s. Every
100 s the hydrodynamic dataset switches to a deeper draft (1 ... 9 m, `hydroData/draft<k>.h5`)
and the body mass jumps to the displaced mass of that draft, so the sphere sinks to the new
equilibrium.

| Simulink (`sphereVarMass.slx`) | Python (`run.py`) |
|---|---|
| `Clock` -> MATLAB Function `calcIndex(time)` -> Goto `body1_hydroForceIndex` | `calcIndex()`; `body(1).variableHydro['hydroForceIndexFunction']` (multiport switch over `hf1..hf9` in the solver) |
| de-linked Float/Hydrodynamic Body/Structure: File Solid commented out, *General Variable Mass* fed with `adjustedMass`, `diag(adjustedInertia)` + products of the selected `body1_hydroForce` bus | `VariableMassPlugin`: sets the multibody mass/inertia of body 1 to the active set's `adjustedMass`/`adjustedInertia` at every evaluation (gravity and buoyancy follow `hf<k>.mass`) |
| userDefinedFunctions.m plots | `figures/`: heave response/forces, hydroForceIndex, mass, PTO power |

**Validation.** Index schedule exactly `min(floor(t/100)+1, 9)`; masses equal the input file's
`massVals`; the logged Simscape mass equals `hf<k>.adjustedMass`; in every stage the mean heave
position settles to the CG of the active dataset (+2, +1, 0, ... -6 m, errors < 0.04 m), i.e.
each mass is in hydrostatic equilibrium at its draft. Mean PTO power grows from 10 to 16 kW
up to draft 7, then drops at draft 9 (natural frequency 0.099 Hz, far from the 0.125 Hz wave).
No stored WEC-Sim results exist for this app.
