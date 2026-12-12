# Body-to-Body_Interactions (pywecsim port)

RM3 two-body point absorber in regular waves (H = 2.5 m, T = 8 s), PTO damping 1.2 MN s/m, with
body-to-body (B2B) hydrodynamic interactions off/on, for three radiation formulations.
`run.py` runs all six sub-cases (as `runB2B.m`) and draws `plotB2B.m` (`figures/plotB2B.png`).

| case | waves | `simu.b2b` | radiation |
|---|---|---|---|
| B2B_Case1 | regular | 0 | constant A(w), B(w) |
| B2B_Case2 | regular | 1 | constant, full 12x12 |
| B2B_Case3 | regularCIC | 0 | convolution integral |
| B2B_Case4 | regularCIC | 1 | convolution integral, coupled IRFs |
| B2B_Case5 | regularCIC | 0 | state space |
| B2B_Case6 | regularCIC | 1 | state space, coupled |

## Simulink -> Python

| RM3.slx block | pywecsim |
|---|---|
| Rigid Body body(1), body(2) | `bodyClass` (from `load_wecsim_case`) |
| Floating (3DOF) constraint(1) world -> spar | `constraintClass` (planar joint) |
| Translational PTO spar -> float | `ptoClass` |

No user blocks (`read_slx(...).summary()` for all six models).

## Validation (full run)

* B2B-off cases 1/3/5 vs WEC-Sim's stored RM3 regression outputs
  (`WEC-Sim/tests/RegressionTests/RegularWaves/{regular,regularCIC,regularSS}_org.mat`, same model
  but heave-only constraint, t <= 200 s): float heave rel. rms difference ~2e-3 (spar ~2e-2, from its
  extra surge/pitch freedom).
* B2B multiplies the spar's heave radiation force by ~17 (1.2e4 -> 2.0e5 N) and changes the float's
  by < 4 %; the three radiation formulations agree within 2-4 % (state space is the known outlier,
  as in WEC-Sim's regularSS regression).

## Notes / gaps

`B2B_Case2/wecSimInputFile_simulinkCustomParameters.m` is not a runnable case: it is the input
file WEC-Sim's mask button "write input file from custom parameters" generates from the
block-mask defaults (`bodyClass('hydroData/*.h5')`, mass 0, inertia 0; listed in WEC-Sim's
.gitignore). It fails in WEC-Sim too (no such .h5), so the failure is not a translator bug and
it is not run.
