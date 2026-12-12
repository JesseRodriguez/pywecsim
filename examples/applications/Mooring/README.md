# Mooring (RM3 with MoorDyn / Mooring Matrix)

RM3 in an imported wave elevation record (`elevationImport`, `etaData.mat`, ramp 40 s,
dt = 0.01 s, 400 s), spar initially 0.21 m down. Two sub-cases, each with its own `run.py`
(shared helpers in `_mooring_common.py`):

* **MooringMatrix** - Mooring Matrix block on the spar: F = -K (x - x0), K11 = 1e5 N/m only.
* **MoorDyn** - `mooring(1).moorDyn = 1`: MoorDyn v2 (`moordyn` Python package) with
  `Mooring/lines.txt` (3 chains to the seabed, 3 free buoys, 3 upper lines; 70 m depth).
  MoorDyn writes `*.out` next to its input file, so `lines.txt` is copied to a temporary
  directory first (the reference folder is never written); `output.loadMoorDyn` then reads the
  fairlead tensions as postProcessWecSim.m does.

Figures: userDefinedFunctions.m plots (`elevation`, `response_body1/2_heave`,
`forces_body1_heave`, `forces_body2_pitch`), plus `fairlead_tensions.png` (MoorDyn) and
`mooring_force.png` (matrix).

## Simulink -> Python
| Simulink block | Python |
|---|---|
| MooringMatrix | `wecsim.mooring.matrix.MooringMatrixModel` |
| MoorDynConnection + MoorDynCaller | `wecsim.mooring.moordyn_coupling` (MoorDyn v2 via `moordyn`) |
| Rigid Body x2, Floating (3DOF), Translational PTO | built-in `wecSim` |

## Validation (full runs)
* Simulated elevation == ramped `etaData` record (exact after the ramp).
* Matrix: mooring force == -K (x - x0) exactly; mooring point follows the spar rigidly
  (x_m = x_cg + r sin(pitch)); only surge force.
* MoorDyn: FairTen5 == FairTen6 exactly (mooring symmetric about x, head seas), FairTen4 differs;
  mean fairlead tensions 169 kN, peak 380 kN; spar surge < 0.34 m; no sway force.
* Cross-check: float heave std 0.33255 m (MoorDyn) vs 0.33248 m (matrix) - the mooring barely
  affects heave, as expected.
* No stored MATLAB/MoorDyn reference results ship with the app (see note below).

## Notes / gaps
* `ref/.../Mooring/MoorDyn/Mooring/*.out` and `lines.log` are **not** reference data: they are
  dated Dec 12 (after the reference checkout) and were written by an earlier local MoorDyn run (MoorDyn writes next to its input
  file); this run.py never writes there.
* Source fix: `core/postprocess.py` - `mooring.outputs()` (last-step values) overwrote the logged
  mooring time series in `output.mooring`; now only adds new keys.
* `simu.mode` (accelerator / rapid-accelerator) is irrelevant in Python.
