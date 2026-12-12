# Installation

pywecsim is a pure-Python package (import name `wecsim`, distribution name `pywecsim`). It needs
**Python ≥ 3.11** and only NumPy, SciPy, h5py and Matplotlib at its core. Optional extras add the
BEM solver, MoorDyn and numba acceleration.

## Choose your extras

| Extra | Installs | You need it for |
|---|---|---|
| *(none)* | `numpy`, `scipy`, `h5py`, `matplotlib` | time-domain simulations, BEMIO, input-file translation, `.slx` reading, outputs |
| `bem` | `capytaine>=2.2`, `xarray`, `netcdf4`, `meshio`, `joblib`, `threadpoolctl`, `pyyaml` | the WAMIT replacement (`wecsim.bem`, `pywecsim bem`) |
| `mooring` | `moordyn>=2.3` | MoorDyn mooring lines |
| `fast` | `numba` | MOST floating wind (blade-element momentum and catenary solvers are JIT-compiled) |
| `all` | `bem` + `mooring` + `fast` + `pandas`, `openpyxl` | everything, including MCR Excel sea-state tables |
| `test` | `pytest` | running the test suite |

## Install

=== "uv (recommended)"

    ```bash
    git clone https://github.com/JesseRodriguez/pywecsim.git
    cd pywecsim
    uv venv --python 3.12
    source .venv/bin/activate          # Windows: .venv\Scripts\activate
    uv pip install -e ".[all,test]"
    ```

=== "pip"

    ```bash
    git clone https://github.com/JesseRodriguez/pywecsim.git
    cd pywecsim
    python -m venv .venv && source .venv/bin/activate
    pip install -e ".[all]"
    # or straight from GitHub (needs read access to the repository):
    pip install "pywecsim[all] @ git+https://github.com/JesseRodriguez/pywecsim.git"
    ```

=== "conda / mamba"

    ```bash
    mamba create -n pywecsim python=3.12 numpy scipy h5py matplotlib
    mamba activate pywecsim
    # Capytaine is also on conda-forge if you prefer: mamba install -c conda-forge capytaine
    git clone https://github.com/JesseRodriguez/pywecsim.git
    pip install -e "./pywecsim[all]"
    ```

Check the installation:

```bash
python -c "import wecsim; print(wecsim.__version__)"
pywecsim --help
```

!!! tip "Editable installs"
    `-e` (editable) lets you modify the source, for example to add a plugin or debug a case.
    The documented examples assume the repository layout (`examples/`, `scripts/`).

## Platform notes

### Apple Silicon (M1–M4)

pywecsim was developed and benchmarked on Apple M-series machines, and every dependency ships
native `arm64` wheels. Do **not** run Python under Rosetta: check that
`python -c "import platform; print(platform.machine())"` prints `arm64`.

- The BEM driver uses **performance cores** by default.
  `wecsim.bem.default_n_jobs()` reads `sysctl hw.perflevel0.physicalcpu`. On Linux and Windows
  it falls back to `os.cpu_count()`. Override with `solver: {n_jobs: N}` in a BEM YAML file or
  `run_bem(..., n_jobs=N)`.
- A 200 s RM3 run takes ≈1.3–2.2 s, depending on the radiation method (see
  [Validation](../validation.md#performance)).

### Linux and Windows

No special steps. CI tests Ubuntu (x86-64) and macOS 14 (arm64) on Python 3.11 and 3.12.
Windows is expected to work (pure Python plus standard wheels) but is not tested in CI.

### MoorDyn

The `moordyn` wheel bundles the MoorDyn v2 C library. pywecsim couples to it through the Python
API, so you do not need to compile `libmoordyn` or a MEX file as you would for WEC-Sim.

## Reference data

Some parts of pywecsim need the **official WEC-Sim repositories**: the validation tests, the 43
ported applications under `examples/applications/`, and a few examples. They supply the hydro
data (`*.h5`, WAMIT `.out`), geometry, input files and the stored regression outputs that
pywecsim is compared against. These repositories are *not* redistributed with pywecsim. Fetch
them, pinned to the commits pywecsim was validated against, with:

```bash
scripts/fetch_reference_data.sh            # clones into ../ref (next to the repository)
scripts/fetch_reference_data.sh /data/ref  # or anywhere you like
export PYWECSIM_REF=/data/ref              # tell tests and examples where it is
```

| Repository | Pinned commit | Used for |
|---|---|---|
| `WEC-Sim/WEC-Sim` | `6a3ed0e3b5` | examples (RM3, OSWEC…), regression `*_org.mat`, BEMIO inputs, Simulink library |
| `WEC-Sim/WEC-Sim_Applications` | `d53d4d4c9e` | the 43 applications and their stored results |
| `FloatingArrayDesign/MoorDyn` | `bfc8a99` | MoorDyn reference inputs |

!!! note "Default location"
    Without `PYWECSIM_REF`, the tests and the application scripts look for `../ref` relative to
    the repository (that is, `<parent of pywecsim>/ref`), which is where the fetch script puts
    it by default.

Missing `.h5` files are generated on the fly. Many WEC-Sim_Applications cases ship only raw BEM
output plus a `hydroData/bemio.m` script. `load_wecsim_case` (and `pywecsim run`) run those
scripts through the MATLAB translator before the case starts
(see [BEMIO](../bem/bemio.md#running-wec-sims-bemiom-scripts)).

## Building these docs

```bash
uv pip install -r docs/requirements.txt     # mkdocs-material, mkdocstrings[python], mkdocs-jupyter
mkdocs serve                                # live preview at http://127.0.0.1:8000
mkdocs build --strict                       # what CI runs
```
