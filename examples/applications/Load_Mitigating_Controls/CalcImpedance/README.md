# Load_Mitigating_Controls / CalcImpedance

System identification of the intrinsic impedance `Z_i(w) = F(w)/v(w)` (3x3, surge/heave/pitch)
of the WaveBot (1:9 scale point absorber, Floating (3DOF) constraint, surge/heave/pitch mooring
matrix) by driving all three actuators with uncorrelated periodic multisines (300 s period) in
calm water (`noWaveCIC`). Six tests (`multisine3DOFA..F`, cyclic permutations of the signals
among the DOFs) make the per-frequency least-squares problem `Z * VEL = FORCE` over-determined.

`python run.py` (full: 6 x 600 s runs in parallel, ~1.5 min) / `python run.py --short`
(6 x 20 s, plumbing checks only).

## Simulink -> Python mapping

| WaveBot3Dof_ID.slx block | Python |
|---|---|
| Rigid Body, MooringMatrix, Global Reference Frame | standard pywecsim (from `wecSimInputFile.m`) |
| `Floating (3DOF)` (modified library copy with an `Actuation` inport -> Planar Joint force inputs Px, Py, Rz) | pywecsim Floating (3DOF) joint `[P_x, P_z, R_y]` + plugin joint force `[u1, u2, -u3]` (the planar joint is rotated +90 deg about X, so `Rz` = global `-y`); `_lmc.ConstraintActuation` |
| `Subsystem`: From Workspace(`multisine`) -> Gain(`OpenLoopGains`) -> Gain(`FFEnable`) -> PTO Force, To Workspace `F_actuation` | `_lmc.MultisineActuation` (linear interpolation, evaluated at every solver stage) |
| `wecSimMCR` + `mcrImpedanceRuns.mat` (header `LoadFile`) | `wecsim.mcr.wecSimMCR(_lmc.calc_impedance_model, parallel=True, ...)` (`LoadFile` loads each multisine file, incl. the v7.3 ones) |
| `userDefinedFunctions.m` (logs body velocity [1 3 5] and `[F1, F2, -F3]`) | `_lmc.calc_impedance_udf` (passed as `userDefinedFunctionsMCR`) |
| `userDefinedFunctionsMCR.m` (intentionally blank) | not needed |
| `Identify_Impedance.m`, `ampSpectraForZcalc.m` | `_lmc.identify_impedance`, `_lmc.amp_spectra_for_zcalc` (MATLAB `mrdivide` -> `lstsq`), `_lmc.bem_impedance` (Z_BEM of the script) |

## Validation

Identified `Z` (447 frequencies, 0.0133-1.5 Hz, same `f_vec` as `f_vec.mat`) vs the stored
WEC-Sim result `Z_included.mat`:

| | median rel. error (0.08-1.5 Hz) | max dB / phase error (0.2-1 Hz, controller band) |
|---|---|---|
| Z11 surge | 1.5 % | 0.19 dB / 1.7 deg |
| Z22 heave | 1.0 % | 0.44 dB / 2.7 deg |
| Z33 pitch | 1.0 % | 0.75 dB / 2.6 deg |
| Z13, Z31 (surge-pitch coupling, ~40 dB below diagonal) | 4.1 %, 4.3 % | |
| Z21 | 0.6 % | |

`||Z - Z_included||_F / ||Z_included||_F`: median 1.2 %, max 4.6 % in 0.2-1 Hz. Even the noisy
features of the stored model are reproduced (figure `Z_vs_Z_included.png`). The correct
pitch phase confirms the `-u3` mapping of the planar-joint torque.

Note: `body(1).linearDamping(1:2:5) = [1000 1000 100]` is MATLAB *linear* indexing of the 6x6
matrix, i.e. elements (1,1), (3,1), (5,1): surge damping plus surge-velocity -> heave/pitch
couplings. The translator reproduces this, and the identified `Z21 ~ 1000 N s/m` matches
`Z_included.mat` (WEC-Sim has the same coupling).

Figures: `Z_diag_vs_BEM`, `Z_offdiag_vs_BEM`, `Z_real_imag` (the three plots of
Identify_Impedance.m) and `Z_vs_Z_included` (validation).

## Known gaps

* The short mode cannot identify (the multisine period is 300 s); it only checks the actuation
  plumbing.
* `Z_BEM` (as in the script) omits heave/pitch mooring and linear damping; it is only a visual
  reference. The time-domain model includes quadratic drag, so the identified Z is an
  equivalent linearization (like WEC-Sim's).
