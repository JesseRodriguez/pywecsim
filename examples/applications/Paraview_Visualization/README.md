# Paraview_Visualization

Two sub-cases, one `run.py` each. ParaView files are written by
`wecsim.io.paraview.write_paraview` to `<outdir or sub-case>/figures/vtk/<sub-case>/`
(`<sub-case>.pvd` collection + `.vtp` files, every 2 s to keep the repository small - WEC-Sim
writes every output step). The `.pvsm` ParaView state files of the reference are not used.

* **OSWEC_NonLinear_Viz** - OSWEC flap with `nonlinearHydro = 2` (nonlinear buoyancy and
  Froude-Krylov on the instantaneous wetted STL), non-hydro base, `simu.pressure = 1`, regular
  waves H = 2.5 m, T = 8 s, PTO damping 0. Body `.vtp` files carry per-cell
  `hydrostatic_pressure`, `linear_wave_pressure`, `nonlinear_wave_pressure`. The five pressure
  patch plots of userDefinedFunctions.m (max hydrostatic / linear / nonlinear / totals) and
  `plotForces(1,5)`, `plotResponse(1,5)`, `plotForces(2,1)` are saved as PNG.
* **RM3_MoorDyn_Viz** - RM3 + 3 catenary MoorDyn lines (20 segments), irregular JONSWAP
  Hs = 2 m, Tp = 8 s, `ode45`, 80 s, `domainSize = 300`. `.vtp` output: bodies, wave surface and
  mooring-line polylines with segment tensions. MoorDyn runs on a temporary copy of
  `Mooring/lines.txt` (nothing is written to the reference folder).

## Simulink -> Python
| Simulink block | Python |
|---|---|
| Rigid Body (nonlinearHydro = 2), Nonlinear Wave Elevation | `wecsim.core.advanced` nonlinear buoyancy / FK plugin |
| Rigid Body (nonHydro), Fixed, Rotational PTO, Floating (3DOF), Translational PTO | built-in `wecSim` |
| MoorDynConnection + MoorDynCaller | `wecsim.mooring.moordyn_coupling` |
| writeParaview*.m (`simu.paraview.option = 1`) | `wecsim.io.paraview.write_paraview` |

## Validation
* OSWEC: hydrostatic cell pressures at rest integrate to 2.85 MN vs rho g V = 2.92 MN (STL vs
  BEM volume); the logged restoring force equals that buoyancy minus the weight; max nonlinear
  wave pressure 12.2 kPa ~ rho g a = 12.6 kPa; flap pitch amplitude 23.2 deg (nonlinear) vs
  21.4 deg (same case with linear hydro).
* RM3 MoorDyn: FairTen2 == FairTen3 exactly (lines mirrored about x, head seas); the fairlead
  node of every line follows the spar pose to 2 mm (coupling kinematics); peak fairlead tension
  268 kN.
* No stored MATLAB results in the app.

## Source changes (src/wecsim/io/paraview.py)
* Per-cell body pressures (`cellPressures_*`) written as cell data when logged.
* MoorDyn lines (`output.moorDyn[i].Line<k>.Node<j>p[xyz]`, segment tensions `Seg<j>Te`, v1 and
  v2 numbering) written as polyline `.vtp` files (writeParaviewMooring.m).

## Known gaps
* `ref/.../RM3_MoorDyn_Viz/Mooring/*.out`, `lines.log` were written by an earlier local MoorDyn run
  (Dec 12), they are not reference data.
* With `ode45`, pywecsim logs every `dt` rather than every `simu.dtOut` (run.py decimation only
  applies to fixed-step solvers).
* WEC-Sim's ParaView macro/state files (`WEC-Sim.py`, `.pvsm`) are not ported.
