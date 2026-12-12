# Running unmodified WEC-Sim cases

pywecsim can run a WEC-Sim case folder as is: `wecSimInputFile.m`, the Simulink `.slx`, plus
`hydroData/`, `geometry/` and any data files. Nothing is installed in MATLAB and nothing in the
folder is modified.

```bash
pywecsim run path/to/case                      # simulate and print a summary
pywecsim run path/to/case --save output.mat    # ... and save WEC-Sim's output struct
```

```python
from wecsim import run_case
output = run_case("path/to/case")
```

## What happens

```mermaid
sequenceDiagram
    participant U as You
    participant L as load_wecsim_case
    participant G as generate_hydro_data
    participant T as MATLAB translator
    participant S as read_slx
    participant W as wecSim
    U->>L: case_dir
    L->>G: missing *.h5? run hydroData/bemio*.m (translated)
    L->>T: translate wecSimInputFile.m -> Python
    T-->>L: code + issues (unsupported statements are explicit)
    L->>L: exec in case_dir (relative paths resolve)
    L->>S: parse simu.simMechanicsFile (.slx = zip of XML)
    S-->>L: blocks, ports -> type / base / follower
    L-->>U: {simu, waves, body, constraint, pto, mooring, cable, ptoSim, slx, issues, ...}
    U->>W: wecSim(simu, waves, body, constraint, pto, mooring)
```

### `load_wecsim_case`

```python
from wecsim.io import load_wecsim_case

case = load_wecsim_case(case_dir, input_file="wecSimInputFile.m", slx=None, *,
                        strict=True, apply_topology=True, variables=None, generate_h5=True)
```

| Argument | Meaning |
|---|---|
| `slx` | override the Simulink model (default: `simu.simMechanicsFile`) |
| `strict` | `True`: untranslatable statements raise `UnsupportedMatlab` when executed. `False`: they only warn |
| `apply_topology` | set `.type/.base/.follower` of constraints, PTOs, moorings and cables from the `.slx` |
| `variables` | workspace variables a driver script would define first, e.g. `{"enable_convolution": 0, "enable_ss": 1}` for Radiation_Force_Options |
| `generate_h5` | run `bemio*.m` scripts for referenced but missing `.h5` files |

It returns a dict with `simu`, `waves`, `body`, `constraint`, `pto`, `mooring`, `cable`, `ptoSim`,
`mcr` (plain 0-based Python lists; `case["body"][0]` is MATLAB's `body(1)`) and the diagnostics
`slx`, `warnings`, `namespace`, `code`, `issues`. Change anything before calling `wecSim`.

## The MATLAB translator

`wecsim.io.matlab_input` is a MATLAB parser and code generator for the subset used by WEC-Sim
input files, BEMIO scripts and driver scripts:

- assignments to variables, struct fields and object properties, including indexed ones
  (`body(2).linearDamping(5,5) = 1e7`) and multiple assignment (`[X,Y] = meshgrid(...)`);
- numbers, strings, matrices, cell arrays, ranges (`a:b:c`, via MathWorks' `colonop` algorithm),
  `end` in indices, transposes, element-wise and matrix operators, anonymous functions;
- `if/elseif/else`, `for`, `while`, `switch`, `try/catch`, `break/continue`; local functions;
  helper `.m` files next to the input file are inlined;
- command syntax (`close all`, `clear x`, `load file`), comments, `...` continuations;
- ~140 MATLAB built-ins in `wecsim.io.mlab` (`zeros`, `linspace`, `interp1`, `meshgrid`, `load`,
  `sprintf`, `rng`/`rand`, `tf`/`ss`/`c2d` from the Control System Toolbox, ...).

WEC-Sim object arrays become `MList` (1-based, auto-growing), MATLAB structs become `MStruct`
(dict with attribute access), and numeric indices are converted to 0-based NumPy indexing.
Classes that pywecsim does not implement become placeholder objects that store what the input
assigns and warn once, so the file still loads.

!!! tip "See what was translated"
    `pywecsim translate wecSimInputFile.m` prints the generated Python. `case["issues"]` lists
    every statement that could not be translated. Such statements are emitted as
    `unsupported("<matlab source>", "<reason>")` with a `# TODO` comment, never dropped
    silently.

## The Simulink reader

`wecsim.io.read_slx` opens the `.slx` (an OPC zip of XML, both the R2019+ `system_*.xml` layout
and the older single `blockdiagram.xml`) and identifies every WEC-Sim library block by its
`SourceBlock`. It reads the mask parameter that names the object (`body(1)`, `pto(1)`, ...) and
follows the physical (Simscape) connection lines, including branched lines and lines through
user subsystems (bridged at their connection ports), to find each block's base (B) and follower
(F). Which side is B or F is defined per library block by a port table generated from WEC-Sim's
library `.slx` files. WEC-Sim's port-side quirk is handled: the
*Translational PTO* has F on the left and B on the right, while every other two-port block has
B on the left.

```python
from wecsim.io import read_slx, slx_connections
model = read_slx("RM3.slx")
print(model.summary())
for c in slx_connections("RM3.slx"):
    print(c["object"], c["type"], c["base"], c["follower"])
```

## When a case needs more than the input file

| Situation | What to do |
|---|---|
| the `.slx` contains **user blocks** (controllers, filters, custom forces) | port them as [plugins](../user-guide/plugins.md); the 43 [applications](../applications/index.md) are worked examples |
| PTO-Sim diagrams | wire them with `PTOSimDiagram` or a ready-made chain from `wecsim.ptosim.chains` ([PTO-Sim](../user-guide/ptosim.md)) |
| a **driver script** sets variables before `wecSim` | pass them with `variables={...}` |
| MOST (floating wind) | `wecsim.most.run_most_case(case_dir)` runs `mostIO` pre-processing and the turbine plugin ([MOST](../user-guide/most.md)) |
| cables | `wecSim(..., cable=case["cable"])` |
| MCR | `pywecsim mcr case_dir` or `wecsim.mcr.wecSimMCR(case_dir)` ([MCR](../user-guide/mcr.md)) |

See [Coverage](coverage.md) for which reference cases run unmodified.
