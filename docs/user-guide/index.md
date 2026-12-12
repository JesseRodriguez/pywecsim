# User guide

The user guide documents every object of a pywecsim model. Property names, defaults and units
are **WEC-Sim's**, so the WEC-Sim documentation stays a valid second reference. Where pywecsim
differs (Python-only options, Simulink wiring that becomes object attributes, unsupported
features), the page says so in an admonition.

```mermaid
flowchart LR
    I["simu · waves · body<br/>constraint · pto · mooring · cable<br/>(wecSimInputFile.m or Python)"]
    X["plugins<br/>controllers · PTO-Sim · MOST · user blocks"]
    I --> R["wecSim(...)"]
    X --> R
    R --> O["output<br/>(responseClass)"]
    O --> F["plots · .mat · .h5 · .txt · ParaView"]
```

## The objects

| Object | WEC-Sim class | Page |
|---|---|---|
| `simu` | `simulationClass` | [Simulation settings](simulation.md) |
| `waves` | `waveClass` (one, or a list for superposed sea states) | [Waves](waves.md) |
| `body` | `bodyClass` (list; `body[0]` is `body(1)`) | [Bodies](bodies.md) |
| `constraint`, `pto` | `constraintClass`, `ptoClass` | [Constraints & PTOs](constraints-ptos.md) |
| `mooring` | `mooringClass` | [Moorings](moorings.md) |
| `cable` | `cableClass` | [Cables](cables.md) |
| `ptoSim` | `ptoSimClass` and the PTO-Sim block library | [PTO-Sim](ptosim.md) |
| controllers | Simulink controller subsystems of WEC-Sim_Applications | [Controls](controls.md) |
| `wind`, `windTurbine` | `windClass`, `windTurbineClass` (MOST) | [MOST floating wind](most.md) |
| `output` | `responseClass` | [Outputs & visualisation](outputs.md) |
| `mcr` | `wecSimMCR` / `wecSimPCT` | [MCR & parallel runs](mcr.md) |
| user Simulink blocks | – | [Plugins & extending](plugins.md) |

## The driver: `wecSim`

```python
from wecsim import wecSim

output = wecSim(simu, waves, body, constraint=None, pto=None, mooring=None,
                plugins=None, response=True, verbose=None, cable=None)
```

`wecSim` combines `initializeWecSim.m`, the Simulink run and `postProcessWecSim.m`:

1. **Pre-processing** (`wecsim.run.initialize`): `checkInputs` of every object. It numbers the
   bodies (hydro bodies first, then drag bodies), reads the BEMIO `.h5` of each body (or uses
   `hydroStruct`), and calls `simu.setup()` and `waves.setup(...)` with the BEM frequencies and
   depth of body 1. It then runs `body.hydroForcePre` (it builds `body.hydroForce.hf1`, ...) and
   imports STL geometry where needed.
2. **Model assembly** (`wecsim.core.solver.WecSimModel`): radiation model, added-mass split,
   multibody tree, mooring models and plugins (including the ones switched on by body settings,
   such as Morison, nonlinear hydro, yaw, QTFs and GBM).
3. **Integration** with the solver selected by `simu.solver`, followed by post-processing into
   a `responseClass` (or a plain dict with `response=False`).

Arguments may be single objects, Python lists, or the 1-based `MList` containers produced by
the MATLAB translator. `None` entries are dropped.

!!! tip "Where did the Simulink model go?"
    In WEC-Sim the `.slx` file decides *which* block a constraint or PTO is and *what it
    connects*. In pywecsim these are the attributes `type`, `base` and `follower`:

    ```python
    ptoClass("PTO1", "Translational PTO", base=2, follower=1)
    ```

    When you run a MATLAB case, they are read from the `.slx` for you. See
    [Constraints & PTOs](constraints-ptos.md) and [Migrating](../migrating/index.md).
