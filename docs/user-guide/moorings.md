# Moorings

`mooringClass` attaches a mooring force model to a body. The four blocks of WEC-Sim's
`WECSim_Lib_Moorings.slx` are available: a linear **MooringMatrix**, a 6-D **lookup table**, a
**nonlinear quasi-static catenary** (`MooringNLStatic`) and dynamic lines through **MoorDyn**.

## Creating a mooring

=== "MATLAB (WEC-Sim)"
    ```matlab
    mooring(1) = mooringClass('mooring');
    mooring(1).location = [0 0 -21.29];
    mooring(1).matrix.stiffness(1,1) = 1e5;
    mooring(1).matrix.stiffness(2,2) = 1e5;
    % + a 'MooringMatrix' block wired to body(2) in the .slx
    ```
=== "Python (pywecsim)"
    ```python
    import numpy as np
    from wecsim import mooringClass, wecSim

    mooring = [mooringClass("mooring", "MooringMatrix", follower=2)]
    mooring[0].location = [0, 0, -21.29]
    mooring[0].matrix["stiffness"][0, 0] = 1e5
    mooring[0].matrix["stiffness"][1, 1] = 1e5

    output = wecSim(simu, waves, body, constraint, pto, mooring)
    ```

Signature: `mooringClass(name, type=None, follower=None)`. The `follower` is the body the mooring
is attached to (1-based body number, body object or `"body(2)"`); the base is always the world.
If `type` is `None`, the block is chosen like WEC-Sim's flags do:

| Condition | Block (`mooring.blockType()`) |
|---|---|
| `type` set | that type |
| `moorDyn == 1` | `'MoorDyn'` |
| `lookupTableFlag == 1` | `'Mooring Lookup Table'` |
| `nonlinearStaticData["flag"] == 1` | `'Nonlinear Static Mooring'` |
| otherwise | `'MooringMatrix'` |

## Property reference

| Property | Default | Units / type | Description |
|---|---|---|---|
| `name` | constructor | str | Name in outputs |
| `type` | `None` | str | Block type (see above) |
| `follower` | `None` | body ref | Body the mooring point is fixed to |
| `location` | `[0, 0, 0]` | m | Mooring reference point (global frame at t = 0) |
| `initial` | `{"displacement": [0,0,0], "axis": [0,1,0], "angle": 0}` | dict | Initial offset (`setInitDisp(relCoord, axisAngleList, addLinDisp)` available) |
| `matrix` | `{"stiffness": zeros((6,6)), "damping": zeros((6,6)), "preTension": zeros(6)}` | dict | MooringMatrix coefficients |
| `lookupTableFlag` | `0` | 0/1 | Use the lookup-table block |
| `lookupTableFile` | `""` | path | `.mat` file with the table |
| `nonlinearStaticData` | see below | dict | Quasi-static catenary data |
| `moorDyn` | `0` | 0/1 | Use MoorDyn |
| `moorDynLines` | `0` | int | Number of MoorDyn lines (for reading outputs) |
| `moorDynNodes` | `[]` | list | Accepted for compatibility |
| `moorDynInputFile` | `"Mooring/lines.txt"` | path | MoorDyn input file (relative to the case directory) |

All mooring forces act at the body-fixed point that starts at `location + initial["displacement"]`,
in world axes.

## MooringMatrix

`F = −K (x_m − [location, 0, 0, 0]) − C v_m + preTension`, where `x_m` is the absolute world pose of
the mooring point (position and Z-Y-X angles) and `v_m` its velocity. Note that a nonzero
`initial["displacement"]` is *not* subtracted, so it produces an initial spring force (WEC-Sim
behaviour). See [Mooring/MooringMatrix](https://github.com/JesseRodriguez/pywecsim/tree/main/examples/applications/Mooring/MooringMatrix).

## Lookup table

```python
m = mooringClass("mooring", follower=1)
m.lookupTableFlag = 1
m.lookupTableFile = "mooring/lookup.mat"
```

The `.mat` file holds one struct with breakpoints `X, Y, Z, RX, RY, RZ` and force tables
`FX, FY, FZ, MX, MY, MZ` (missing fields raise an error). The six 6-D tables are interpolated
linearly (linear extrapolation outside the grid) at `x_m − [location, 0, 0, 0]`; the angles are fed
in **radians**, exactly as WEC-Sim's block does. The table value *is* the force (no sign change).
Singleton breakpoint axes are dropped.

## Nonlinear static (catenary) mooring

A port of `nonLinearStaticMooring.m`: at every evaluation the elastic catenary equations (with
seabed contact and friction) are solved for each line's fairlead tension `[H, V]` with an **exact
port of MATLAB's `fminsearch`**, warm-started from the previous major step (Simulink Memory block).

| `nonlinearStaticData` field | Default | Units | Meaning |
|---|---|---|---|
| `flag` | `0` | 0/1 | Select this block |
| `nLines` | `0` | – | Number of lines, equally spaced in azimuth (360°/nLines) |
| `nodes` | `zeros((3, 2))` | m | Column 1: fairlead (relative to the mooring point, body frame); column 2: anchor (global). An anchor z of `-inf` means the sea bed (`−waterDepth`) |
| `L` | `0.0` | m | Unstretched line length |
| `d` | `0.0` | m | Line diameter (buoyancy of the line) |
| `linearMassAir` | `0.0` | kg/m | Mass per unit length in air |
| `EA` | `0.0` | N | Axial stiffness |
| `CB` | `0.0` | – | Seabed friction coefficient |
| `MaxIter`, `TolFun`, `TolX` | `0`, `1e-7`, `1e-7` | – | `fminsearch` options |
| `HV0_try` | `zeros((3, 2))` | N | Initial guess for `[H, V]` per line |

Lines 2…n are copies of the first line rotated about z. The submerged weight is
`w = (linearMassAir − π d²/4 ρ) g`. The water depth comes from `waves.waterDepth`. The default
optimizer is the bit-identical `fminsearch` port; `wecsim.mooring.NonlinearStaticMooringModel(...,
optimizer="scipy")` uses SciPy's Nelder–Mead instead. For MOST, a numba-compiled version is
used automatically ([MOST](most.md)).

## MoorDyn

Requires the `moordyn` Python package: `pip install "pywecsim[mooring]"`.

=== "MATLAB (WEC-Sim)"
    ```matlab
    mooring(1) = mooringClass('mooring');
    mooring(1).moorDyn = 1;
    mooring(1).moorDynLines = 6;
    mooring(1).moorDynNodes(1:3) = 16;
    mooring(1).moorDynInputFile = 'mooring/lines.txt';
    ```
=== "Python (pywecsim)"
    ```python
    m = mooringClass("mooring", follower=2)
    m.moorDyn = 1
    m.moorDynLines = 6
    m.moorDynInputFile = "mooring/lines.txt"
    output = wecSim(simu, waves, body, constraint, pto, [m])   # also reads the MoorDyn line files
    output.moorDyn[0].Lines   # dict of columns; output.moorDyn[0].Line1 ...
    ```

Coupling semantics (as `MoorDynCaller` in WEC-Sim):

* **One** MoorDyn instance serves all moorings with `moorDyn == 1`, in mooring-number order, created
  from `mooring(1).moorDynInputFile` and initialised (including MoorDyn's initial-condition solve) at
  the initial pose with zero velocity.
* MoorDyn is stepped once per `simu.dt` (the triggered subsystem of the library) from the
  end-of-interval kinematics; the force is held between calls and is zero on the first step.
* MoorDyn writes its `.out` files next to the input file. After the run `wecSim` reads them into
  `output.moorDyn` (as `postProcessWecSim` does). To read them again, call
  `output.loadMoorDyn(linesNum, inputFile, iMoor=1, previousLineCount=0)` or
  `wecsim.mooring.read_moordyn_output(input_file, nLines, lineOffset)`.

See [Mooring/MoorDyn](https://github.com/JesseRodriguez/pywecsim/tree/main/examples/applications/Mooring/MoorDyn)
and [Paraview_Visualization/RM3_MoorDyn_Viz](https://github.com/JesseRodriguez/pywecsim/tree/main/examples/applications/Paraview_Visualization/RM3_MoorDyn_Viz).

## Linearising a mooring

```python
from wecsim.mooring import make_mooring_model, linearize_mooring_model, moordyn_linear_stiffness

model = make_mooring_model(m, simu, waves)          # MooringMatrix / lookup / nonlinear static
K, F0 = linearize_mooring_model(model, pose0=np.r_[m.location, 0, 0, 0])

# MoorDyn: 6N x 6N stiffness by central differences of static equilibria
K, F0 = moordyn_linear_stiffness("mooring/lines.txt", x0)
```

`linearize_mooring_model` returns `K = −dF/dx` by central differences (steps 1e-3 m / 1e-4 rad by
default) for static models. `moordyn_linear_stiffness` re-initialises a fresh MoorDyn instance at
each perturbed state (in a scratch copy of the input file); add `1 ICgenDynamic` to the MoorDyn
solver options for converged dynamic-relaxation equilibria.

## Outputs

`output.mooring[i]` holds `position`, `velocity` (pose and velocity of the mooring point) and
`forceMooring`. See [Outputs](outputs.md).
