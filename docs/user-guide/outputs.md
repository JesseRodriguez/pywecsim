# Outputs & visualisation — `responseClass`

`wecSim(...)` returns a `responseClass` (`wecsim.io.response`), a port of WEC-Sim's
`responseClass.m`. The groups, field names, array layouts and sign conventions are WEC-Sim's,
so post-processing scripts translate directly.

=== "MATLAB (WEC-Sim)"

    ```matlab
    output.bodies(1).position(:,3)
    output.ptos(1).powerInternalMechanics(:,3)
    output.plotResponse(1,3)
    output.plotForces(1,3)
    ```

=== "Python (pywecsim)"

    ```python
    output.bodies[0].position[:, 2]          # 0-based Python lists and arrays
    output.ptos[0].powerInternalMechanics[:, 2]
    output.plotResponse(1, 3)                # plotting methods keep WEC-Sim's 1-based numbers
    output.plotForces(1, 3)
    ```

Each entry of `output.bodies`, `output.ptos`, ... is an `MStruct`: a dict that also allows
attribute access, so `b.position` and `b["position"]` both work. Time series are `[Nt × 6]` NumPy
arrays (DOF order surge, sway, heave, roll, pitch, yaw), sampled every `simu.dtOut`.

## Contents

| Group | Fields | Notes |
|---|---|---|
| `output.wave` | `type`, `time`, `elevation` | elevation at the origin from `waves.waveAmpTime` |
| `output.bodies[i]` | `name`, `time`, `centerGravity`, `position`, `velocity`, `acceleration`, `forceTotal`, `forceExcitation`, `forceRadiationDamping`, `forceAddedMass`, `forceRestoring`, `forceMorisonAndViscous`, `forceLinearDamping` (+ `hydroForceIndex`, `positionLocal`, `cellPressures_*`, GBM and plugin outputs when used) | `position` is the **absolute** CG position (m) and Z-Y-X Tait–Bryan angles (rad); velocity and acceleration are world-frame |
| `output.ptos[i]` | `position`, `velocity`, `acceleration`, `forceTotal`, `forceActuation`, `forceConstraint`, `forceInternalMechanics`, `powerInternalMechanics` | relative joint motion; forces are base on follower, in the base frame |
| `output.constraints[i]` | `position`, `velocity`, `acceleration`, `forceConstraint` | |
| `output.mooring[i]` | `position`, `velocity`, `forceMooring` | |
| `output.moorDyn[i]` | MoorDyn line/fairlead time series | read from MoorDyn's `.out` files |
| `output.cables[i]` | `position`, `velocity`, `acceleration`, `forceTotal`, `forceActuation`, `forceConstraint` | |
| `output.ptoSim[i]` | block-specific signals, e.g. `elecPower`, `pressureA`, `flowRate` | see [PTO-Sim](ptosim.md) |
| `output.windTurbine[i]` | `windSpeed`, `turbinePower`, `rotorSpeed`, `bladePitch`, `towerBaseLoad`, ... | see [MOST](most.md) |

`output.model` holds the assembled `WecSimModel`. It is useful for debugging and for plugin
state (for example `controller.log`).

### Sign conventions

These follow WEC-Sim exactly:

- \(F_{total} = F_{exc} - F_{rad} - F_{am} - F_{rest} - F_{MV} - F_{LD}\). Every logged hydro
  component except excitation is a *reaction* (positive opposes motion). PTO, constraint,
  mooring and cable forces are **not** part of `forceTotal`.
- `forceRestoring` includes the constant net buoyancy \(mg - \rho g V\) and its moment.
- `powerInternalMechanics = forceInternalMechanics * velocity` is **negative when the PTO
  absorbs power**. The usual metric is `-powerInternalMechanics[:, 2]` (translational) or
  `[:, 4]` (rotational).

### Added-mass force quirk

WEC-Sim v7.1 post-processes `forceAddedMass` and `forceTotal` to undo its added-mass splitting
(see [Theory](../theory/index.md#added-mass-and-the-algebraic-loop)). Because `hf.mass` is set to
the nominal mass, the translational lumped part is **not** added back, so the reported
translational `forceAddedMass` is the reduced applied force \(A_{adj}\hat a\). pywecsim reproduces
this, so outputs compare with WEC-Sim. Set `simu.restoreTranslationalAddedMass = True` to get the
physically complete value, or use `simu.addedMassMethod = 'implicit'` (logged force is \(A\,a\)).

## Plotting

| Method / function | Plots |
|---|---|
| `output.plotResponse(bodyNum, comp)` | position (relative to the CG for translations), velocity and acceleration of body `bodyNum` (1-based), DOF `comp` (1–6) |
| `output.plotForces(bodyNum, comp)` | all hydrodynamic force components, signs as in `forceTotal` |
| `waves.plotElevation()`, `waves.plotSpectrum()` | wave elevation and spectrum; `wecsim.waves.plotElevation([w1, w2])` for several wave objects |
| `wecsim.bemio.plot_bemio(hydro)` | added mass, damping, IRFs and excitation (`plotBEMIO.m`) |

The methods return Matplotlib figures and accept `ax=` to draw into your own axes.

## Saving

As in WEC-Sim, `wecSim()` writes files after the run when the save flags are set. The files go to
`<simu.caseDir>/<simu.outputDir>` (default `output/` in the current directory), and `<model>` is
the name of `simu.simMechanicsFile` (`wecsim` if it is not set):

| Flag | Files |
|---|---|
| `simu.saveWorkspace = 1` | `<model>_matlabWorkspace.mat` (the `output` struct) |
| `simu.saveStructure = 1` | `<model>_output.mat` and `<model>_output.h5` |
| `simu.saveText = 1` | WEC-Sim's ASCII files (`output.writeText`) |
| `simu.paraview['option'] = 1` | VTK files in `simu.paraview['path']` (see [ParaView](#paraview)) |

!!! note "`saveWorkspace` defaults to 0"
    WEC-Sim's default is `simu.saveWorkspace = 1`. pywecsim's is `0`, so a run writes nothing
    unless a flag is set. Files are written only when `wecSim` returns a `responseClass`
    (the default `response=True`).

You can also save explicitly:

```python
output.save_mat("output.mat")                 # MATLAB struct `output` (1×N struct arrays)
output.save_mat("small.mat", fields=["time", "position"], groups=["bodies"])  # *_org.mat layout
output.save_h5("output.h5")                   # /output/bodies/body1/position, ...
output.writeText("output")                    # WEC-Sim's ASCII files: wave.txt, body1_float.txt, ...
d = output.to_dict()                          # plain nested dicts of arrays

from wecsim.io import responseClass
ref = responseClass.load_mat("regular_org.mat")   # read a WEC-Sim output struct back
```

`responseClass.load_mat` reads `output` structs saved as plain MATLAB structs. WEC-Sim_Applications
regression files that store `output` as a MATLAB *object* (MCOS) are read with
`wecsim.io.mcos.load_response_mat(path)`.

## ParaView

pywecsim writes the same kind of VTK output as WEC-Sim's `writeParaview*.m`: body STLs moved to
their instantaneous pose, the free surface from `waveElevationGrid`, MoorDyn line nodes, and a
`.pvd` collection that ParaView opens as one time-dependent dataset.

```python
from wecsim.io.paraview import write_paraview

simu.paraview = {"option": 1, "startTime": 100, "endTime": 200, "dt": 0.5, "path": "vtk"}
body[0].geometryFile = "geometry/float.stl"      # needed for each body you want to see
body[1].geometryFile = "geometry/plate.stl"
output = wecSim(simu, waves, body, constraint, pto)
pvd = write_paraview(output, simu, body, waves, path="vtk", case_name="rm3")
```

From the command line: `pywecsim run CASE --paraview` (writes to `CASE/vtk`). Body files go to
`vtk/bodies/body<i>_<name>/`, waves to `vtk/waves/`, moorings to `vtk/mooring/`. Set the body
colour/opacity with `body.viz` and the wave grid resolution with `waves.viz`. See the
[Paraview_Visualization applications](https://github.com/JesseRodriguez/pywecsim/tree/main/examples/applications/Paraview_Visualization).

!!! note
    `simu.paraview['option'] = 1` makes `wecSim` import the body geometry and, after the run,
    call `write_paraview` with `path = simu.paraview['path']` (relative to `simu.caseDir`). Call
    `write_paraview` yourself to write to another place or for an existing `output`.

## Raw output

`wecSim(..., response=False)` returns a dict `{bodies, ptos, constraints, mooring, wave, cables,
model}` of plain dicts of arrays, the input `responseClass` is built from. It is the cheapest
form for batch runs.
