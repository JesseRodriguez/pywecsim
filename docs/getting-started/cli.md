# Command-line interface

Installing pywecsim provides the `pywecsim` command (also `python -m wecsim.cli`). It covers the
whole WEC-Sim workflow without writing Python.

```text
pywecsim {run,mcr,bemio,bem,translate,slx} ...
```

| Command | WEC-Sim equivalent | What it does |
|---|---|---|
| [`run`](#run) | `wecSim` in a case folder | Translate `wecSimInputFile.m`, read the `.slx` topology, simulate |
| [`mcr`](#mcr) | `wecSimMCR` / `wecSimPCT` | Multiple condition runs, optionally in parallel |
| [`bemio`](#bemio) | running `bemio.m` | Turn WAMIT/NEMOH/AQWA/Capytaine output into BEMIO `.h5` files |
| [`bem`](#bem) | WAMIT | Open-source BEM solve with Capytaine from a YAML/JSON case file |
| [`translate`](#translate) | – | Convert a `wecSimInputFile.m` into a Python script |
| [`slx`](#slx) | opening the model in Simulink | Print the bodies, constraints, PTOs and moorings wired in a `.slx` |

## `run`

```bash
pywecsim run CASE_DIR [--input wecSimInputFile.m] [--save out.mat] [--h5 out.h5] [--plot] [--paraview]
```

Runs an **unmodified** WEC-Sim case directory. The input file is translated to Python and
executed inside `CASE_DIR`, so relative paths such as `hydroData/rm3.h5` resolve. The Simulink
model named in `simu.simMechanicsFile` is parsed to find each constraint's and PTO's block type,
base and follower. Missing BEMIO `.h5` files are generated from the case's `bemio*.m` scripts.

| Option | Effect |
|---|---|
| `--input FILE` | input file name inside `CASE_DIR` (default `wecSimInputFile.m`) |
| `--save out.mat` | save `output` with `responseClass.save_mat` (MATLAB struct, WEC-Sim field names) |
| `--h5 out.h5` | save with `responseClass.save_h5` |
| `--plot` | show `output.plotResponse(1, 3)` (heave of body 1) |
| `--paraview` | write VTK files and a `.pvd` collection to `CASE_DIR/vtk` (see [Outputs](../user-guide/outputs.md#paraview)) |

The command prints the maximum displacement of every body and the mean absorbed power of every
PTO over the second half of the run:

```text
$ pywecsim run ref/WEC-Sim/examples/RM3
pywecsim pre-processing: 0.01 s
pywecsim simulation: 3.04 s (4001 steps)
body(1) float: max |disp| = [1.0376 0.     0.9824 0.     0.0272 0.    ]
body(2) spar: max |disp| = [0.5073 0.     0.1266 0.     0.0272 0.    ]
PTO1: mean absorbed power (2nd half) = 276289 W
```

!!! note
    `pywecsim run` builds the model from `simu`, `waves`, `body`, `constraint`, `pto` and
    `mooring`. Cases that also need cables, PTO-Sim diagrams, MOST turbines or user Simulink
    blocks should be run from Python (`load_wecsim_case`, then `wecSim(..., cable=..., plugins=...)`,
    or `wecsim.most.run_most_case`). The [ported applications](../applications/index.md)
    show how.

## `mcr`

```bash
pywecsim mcr CASE_DIR [--parallel] [--jobs N] [--csv results.csv]
```

Multiple condition runs. The case table comes from `simu.mcrMatFile`, `simu.mcrExcelFile`, or
the vector-valued wave/PTO properties in the input file, exactly as `wecSimMCR` builds it.
`--parallel` is `wecSimPCT`: a process pool over all cores, or `--jobs N` processes. Every row
(case values plus the mean absorbed power of each PTO) is printed and can be written to CSV. See
[MCR & parallel runs](../user-guide/mcr.md).

## `bemio`

```bash
pywecsim bemio path/to/hydroData/bemio.m     # run one BEMIO script
pywecsim bemio path/to/case_or_tree          # find and run every bemio*.m a case needs
```

Translates and executes WEC-Sim BEMIO scripts (`readWAMIT`, `readNEMOH`, `readCAPYTAINE`,
`readAQWA`, `radiationIRF`, `radiationIRFSS`, `excitationIRF`, `combineBEM`, `writeBEMIOH5`, ...).
The `.h5` files are written where MATLAB would write them, and `plotBEMIO` calls are skipped. See
[BEMIO](../bem/bemio.md).

## `bem`

```bash
pywecsim bem CONFIG.yaml [--h5 [NAME.h5]] [--irf-tend 60]
```

Solves the radiation/diffraction problem with Capytaine from a WAMIT-like YAML/JSON description
(see [BEM configuration](../bem/index.md#yaml-json-case-files)) and writes
`<output_dir>/<name>.nc`, the Capytaine NetCDF read by WEC-Sim's `readCAPYTAINE.m`.

| Option | Effect |
|---|---|
| `--h5` | also post-process with BEMIO: `read_capytaine` → `radiation_irf` → `radiation_irf_ss` → `excitation_irf` → `write_bemio_h5`. With no file name the `.h5` is named after the case |
| `--irf-tend T` | IRF length in seconds for `radiation_irf`/`excitation_irf` (default 60) |

Needs the `bem` extra. `python -m wecsim.bem.wamit_like CONFIG.yaml -v` runs the same solve with
verbose logging and also accepts `-o/--output-dir` and `-j/--n-jobs`.

## `translate`

```bash
pywecsim translate wecSimInputFile.m [-o input.py]
```

Prints (or writes) a Python translation of a MATLAB input file. WEC-Sim object arrays become
1-based `MList` containers, so `body(2).mass` reads `body[2].mass`. Numeric arrays become NumPy
arrays with 0-based indices. The script starts with `from wecsim.io.mlab import *`, which
supplies MATLAB built-ins such as `zeros`, `linspace` and `interp1`. Anything the translator
cannot handle is emitted as an `unsupported("...")` call with a `# TODO` comment, never dropped
silently. See [Running unmodified cases](../migrating/running-cases.md).

## `slx`

```bash
pywecsim slx path/to/RM3.slx
```

Reads the Simulink model (a zip of XML) without MATLAB and prints the WEC-Sim library blocks it
contains, with their base (B) and follower (F) connections:

```text
$ pywecsim slx ref/WEC-Sim/examples/RM3/RM3.slx
Simulink model ref/WEC-Sim/examples/RM3/RM3.slx
  Rigid Body: body(1)
  Rigid Body: body(2)
  Floating (3DOF): constraint(1)  base=world  follower=body(2)
  Translational PTO: pto(1)  base=body(2)  follower=body(1)
```

From Python, `wecsim.io.read_slx(path)` returns an `SlxModel`, and
`wecsim.io.slx_connections(path)` returns a list of `{object, type, kind, base, follower, ...}`
dicts.
