# Multiple condition runs & parallel runs

`wecsim.mcr` ports WEC-Sim's `wecSimMCR.m` (multiple condition runs) and `wecSimPCT.m` (the
same on a pool of workers). It builds the same **case table** as WEC-Sim, loads a *fresh* model
for each row, applies the row's values, runs it and collects a summary.

=== "MATLAB (WEC-Sim)"

    ```matlab
    % wecSimInputFile.m
    waves.height = 1:0.5:3;
    waves.period = 6:2:12;
    pto(1).damping = [1e6 2e6];
    % then, in the case folder:
    wecSimMCR          % or wecSimPCT for parallel
    ```

=== "Python (pywecsim)"

    ```python
    from wecsim.mcr import wecSimMCR, wecSimPCT

    results = wecSimMCR("path/to/case")                       # serial
    results = wecSimPCT("path/to/case", n_jobs=8)             # parallel
    for r in results:
        print(r["imcr"], r["case"], r["summary"])
    ```

=== "Command line"

    ```bash
    pywecsim mcr path/to/case --parallel --jobs 8 --csv results.csv
    ```

## The case table

`build_mcr(model)` reproduces `wecSimMCR`'s logic:

| Source | Header | Rows |
|---|---|---|
| `simu.mcrMatFile` | `mcr.header` from the `.mat` | `mcr.cases` from the `.mat` (any property paths, plus `LoadFile`) |
| `simu.mcrExcelFile` | `waves.height`, `waves.period` | every non-zero cell of the sea-state occurrence table (row = Hs, column = Tp) |
| otherwise | `waves.height`, `waves.period` | every (H, T) combination of the vector-valued `waves.height` and `waves.period` |
| vector `waves.phaseSeed` | `+ waves.phaseSeed` | table repeated for every seed |
| vector `pto(n).damping` / `pto(n).stiffness` | `+ pto(n).damping`, ... | table repeated for every value |

Header entries are property paths such as `'waves.height'`, `'pto(1).damping'` or
`'body(2).quadDrag.cd'`. `set_path(model, path, value)` assigns them with WEC-Sim's 1-based
object indices. Excel tables are read with a small `xlsread` equivalent (`openpyxl`, part of
the `all` extra).

## API

```python
wecSimMCR(factory, mcr=None, parallel=False, n_jobs=None, keep_output=False,
          summary=default_summary, overrides=None, userDefinedFunctionsMCR=None)
wecSimPCT(factory, mcr=None, n_jobs=None, **kw)      # == wecSimMCR(..., parallel=True)
```

| Argument | Meaning |
|---|---|
| `factory` | where a fresh model comes from: a **case directory** (`wecSimInputFile.m` + `.slx`), a `.m` input file, a **Python input file** defining `simu, waves, body, constraint, pto, mooring`, or a **picklable callable** (top-level function) returning that dict |
| `mcr` | explicit `{'header': [...], 'cases': [[...], ...]}`; default: built from the model as above |
| `parallel`, `n_jobs` | process pool (`concurrent.futures.ProcessPoolExecutor`), default all cores |
| `keep_output` | also return each run's raw output dict (memory heavy) |
| `summary` | `f(output_dict) -> dict` stored per case; default: mean absorbed power of every PTO over the second half of the run |
| `overrides` | `{'simu.endTime': 150, ...}` applied to every fresh model *before* the case values (handy for quick checks) |
| `userDefinedFunctionsMCR` | `f(imcr=, mcr=, output=, model=)` called after every case, like `userDefinedFunctionsMCR.m`; its return value is stored under `'user'` |

Returns a list of dicts `{imcr, case, summary[, user][, output]}` in case order. `imcr` is
1-based, as in WEC-Sim. Each case runs inside the case directory, so relative `spectrumFile`,
`LoadFile` and `.h5` paths work.

## A power matrix in a few lines

```python title="power_matrix.py"
import numpy as np
from wecsim import (simulationClass, waveClass, bodyClass,
                    constraintClass, ptoClass)
from wecsim.mcr import wecSimPCT

H5 = "/path/to/ref/WEC-Sim/examples/RM3/hydroData/rm3.h5"

def rm3():                                   # top-level => picklable for the process pool
    simu = simulationClass(); simu.endTime = 300; simu.rampTime = 50; simu.dt = 0.1
    simu.verbose = 0
    waves = waveClass("regular")
    waves.height = [1.0, 2.0, 3.0]           # vector-valued => MCR table
    waves.period = [6.0, 8.0, 10.0, 12.0]
    body = [bodyClass(H5), bodyClass(H5)]
    body[0].mass = "equilibrium"; body[0].inertia = [20907301, 21306090.66, 37085481.11]
    body[1].mass = "equilibrium"; body[1].inertia = [94419614.57, 94407091.24, 28542224.82]
    c = constraintClass("Constraint1", "Floating (3DOF)", "world", 2); c.location = [0, 0, 0]
    p = ptoClass("PTO1", "Translational PTO", 2, 1); p.location = [0, 0, 0]; p.damping = 1.2e6
    return dict(simu=simu, waves=waves, body=body, constraint=[c], pto=[p])

if __name__ == "__main__":                   # required for process pools on macOS/Windows
    res = wecSimPCT(rm3)
    P = {(r["case"]["waves.height"], r["case"]["waves.period"]): r["summary"] for r in res}
    print(P)
```

!!! warning "Picklable factories"
    Parallel runs send the factory to worker processes. Lambdas and nested functions cannot be
    pickled (pywecsim raises a clear error). Use a top-level function or a path, and guard the
    script with `if __name__ == "__main__":`.

See the [Multiple_Condition_Runs applications](https://github.com/JesseRodriguez/pywecsim/tree/main/examples/applications/Multiple_Condition_Runs)
(the four `RM3_MCROPT*` variants, including `LoadFile` and Excel sea-state tables) and the
power-matrix tutorial.

## Uncertainty ensembles (pywecsim extension)

`wecsim.ensemble` runs a Latin-hypercube ensemble over uncertain inputs and reports percentile
bands and whether measurements fall inside them:

```python
from wecsim.ensemble import Param, Ensemble, coverage, save

def member(s):                      # top-level function (pickled for the process pool)
    out = run_my_model(cd_scale=s["cd_scale"], inertia_scale=s["inertia"], law=s["law"])
    return {"heave_std": out.heave_std, "power": out.power}

ens = Ensemble([Param("cd_scale", 0.7, 1.4, "loguniform"), Param("inertia", 0.85, 1.15),
                Param("law", dist="choice", values=("lower", "median", "upper"))], n=24, seed=1)
results = ens.run(member, jobs=8)                   # failed members -> None
cov = coverage({"heave_std": 0.031, "power": 3.5}, results, q=(5, 95))
# cov["power"] -> {"lo", "hi", "median", "measured", "inside", "excess"}
save("ensemble.json", ens, extra={"coverage": cov})
```

`latin_hypercube(n, d, seed)` gives one point per stratum in every dimension; `Param` supports
`uniform`, `loguniform` and `choice` marginals. The Triton driver
`examples/validation/triton_ensemble.py` is a complete example (1:30 floating and submerged runs,
1:20 runs, results in [Triton 1:30 → uncertainty ensemble](../validation/triton.md#uncertainty-ensemble)).

