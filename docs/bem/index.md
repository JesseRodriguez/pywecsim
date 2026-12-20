# BEM without WAMIT

WEC-Sim takes its hydrodynamic coefficients from a frequency-domain boundary-element (BEM)
solver: added mass \(A(\omega)\), radiation damping \(B(\omega)\), excitation \(X(\omega)\),
hydrostatics, and optionally mean drift. Most WEC-Sim examples use **WAMIT** (commercial).
pywecsim replaces that step with **[Capytaine](https://github.com/capytaine/capytaine)**
(open source, GPL-3.0) behind a WAMIT-like interface. The output is a WEC-Sim BEMIO `.h5`, which
pywecsim and MATLAB WEC-Sim both read.

```mermaid
flowchart TB
    G["Geometry<br/>STL · GDF · OBJ · VTK · Nemoh .dat"] --> M["wecsim.bem.mesh<br/>clip · refine · lid · symmetry · quality"]
    M --> S["wecsim.bem.run_bem<br/>Capytaine, multibody, all cores"]
    S --> NC["rm3.nc<br/>(readCAPYTAINE layout)<br/>+ Hydrostatics*.dat, KH*.dat"]
    NC --> B["wecsim.bemio<br/>read_capytaine → radiation_irf → radiation_irf_ss → excitation_irf"]
    B --> H5["rm3.h5<br/>(BEMIO format)"]
    H5 --> PY[pywecsim]
    H5 --> ML[MATLAB WEC-Sim]
    W["WAMIT / NEMOH / AQWA output"] --> B
```

Install the extra first: `pip install "pywecsim[bem]"` (Capytaine ≥ 2.2, xarray, netCDF4,
meshio, joblib, PyYAML).

## Three ways to run a BEM case

=== "YAML + CLI"

    ```bash
    pywecsim bem examples/bem/rm3.yaml --h5          # -> hydroData/rm3.nc and rm3.h5
    ```

=== "YAML + Python"

    ```python
    from wecsim.bem import run_case
    ds, outputs = run_case("examples/bem/rm3.yaml")   # xarray.Dataset, {'nc': Path}
    ```

=== "Pure Python"

    ```python
    import numpy as np
    from wecsim.bem import BodySpec, mesh, run_bem, save_wecsim_nc
    from wecsim import bemio

    sphere = mesh.sphere(radius=5.0, center=(0, 0, 0), faces_max_radius=0.6)
    ds = run_bem([BodySpec(mesh=sphere, name="sphere", cg=(0, 0, -2.0), symmetry="auto")],
                 omega=np.linspace(0.1, 3.0, 30), wave_directions=[0.0],
                 water_depth=np.inf, infinite_frequency=True)
    nc = save_wecsim_nc(ds, "hydroData/sphere.nc")

    hydro = bemio.read_capytaine(str(nc))
    hydro = bemio.radiation_irf(hydro, 60)       # IRF length 60 s
    hydro = bemio.radiation_irf_ss(hydro)        # state-space realisation
    hydro = bemio.excitation_irf(hydro, 60)
    bemio.write_bemio_h5(hydro, "hydroData/sphere.h5")
    ```

The `.h5` then goes into `bodyClass("hydroData/sphere.h5")` as usual.

## YAML / JSON case files

The case file plays the role of WAMIT's `.pot`/`.cfg`/`.frc` files. Every key with its default:

```yaml title="examples/bem/rm3.yaml"
name: rm3                      # output file stem
output_dir: hydroData          # relative to the YAML file
rho: 1000.0
g: 9.81
water_depth: infinite          # 'infinite' | 'inf' | 'deep' | depth in m
frequencies: {start: 0.02, stop: 5.2, num: 260}   # rad/s
#   alternatives: {start, stop, step} | omega: [...] | periods: [...]
wave_directions: [0.0]         # degrees, WEC-Sim convention
irregular_frequency_lid: true  # true | false | auto  (WAMIT IRR=1)
lid_z: 0.0
infinite_frequency: true       # also store Capytaine's A(inf) in the .nc (not used by BEMIO, see below)
mean_drift: false              # false | near_field | far_field
solver: {n_jobs: -1, method: direct}   # n_jobs -1 = all performance cores; method direct|indirect
progress_bar: false
outputs: {nc: true, hydrostatics_dat: true, wamit: false}
bodies:
  - name: float
    mesh: ../../../ref/WEC-Sim/examples/RM3/geometry/float.stl
    mesh_origin: cg            # WEC-Sim geometry STLs are relative to the CG
    cg: [0.0, 0.0, -0.72]
    max_panel_size: 0.7        # refine until no panel edge is longer (m)
    symmetry: auto             # false | auto | [xOz, yOz]
  - name: spar
    mesh: ../../../ref/WEC-Sim/examples/RM3/geometry/plate.stl
    mesh_origin: cg
    cg: [0.0, 0.0, -21.29]
    max_panel_size: 1.2
    symmetry: auto
```

Per-body keys (`BodySpec`):

| Key | Default | Meaning |
|---|---|---|
| `mesh` | – | mesh file (STL, GDF, Nemoh `.dat`, OBJ, VTK, MSH, ...) |
| `name` | file stem | body name (DOFs are named `<name>__Heave`, ...) |
| `cg` | `[0, 0, 0]` | centre of gravity, global frame (m) |
| `mesh_origin` | `global` | `global`: mesh in earth coordinates; `cg`: relative to `cg` (WEC-Sim STLs, GDF used with `XBODY = cg`) |
| `translation` | `[0, 0, 0]` | extra translation after `mesh_origin` |
| `dofs` | `rigid6` | or a subset of `Surge`, `Sway`, `Heave`, `Roll`, `Pitch`, `Yaw` |
| `generalized_modes` | – | extra (GBM) modes: Capytaine `CustomDof`, callable `f(xyz) -> (dx, dy, dz)`, or per-face array (Python API) |
| `rotation_center` | `cg` | centre of rotation of the rigid DOFs (WAMIT `XBODY`) |
| `mass`, `inertia` | displaced mass, Capytaine estimate | used for hydrostatics and mean-drift RAOs |
| `lid` | run setting | per-body lid: `true`/`false`/`auto` or a lid mesh |
| `lid_faces_max_radius` | auto | panel size of the generated lid |
| `max_panel_size` | – | refinement target (m) |
| `symmetry` | `false` | exploit symmetry planes (`auto` detects them) |

Multi-body cases are solved **together** (full \(6N_b \times 6N_b\) interaction), which `simu.b2b = 1`
requires.

## `run_bem` options worth knowing

| Option | Notes |
|---|---|
| `method="direct"` (default) | potential formulation, as in WAMIT; markedly closer to WAMIT for **thin structures** such as the RM3 heave plate |
| `method="indirect"` | Capytaine's default source formulation; required for (and selected automatically by) `mean_drift` |
| `irregular_frequency_lid=True` | interior free-surface lid that removes irregular frequencies (WAMIT `IRR=1`). The lid panels shipped in WAMIT GDF files are reused |
| `infinite_frequency=True` | solves the \(\omega=\infty\) radiation problem and stores `added_mass_inf` in the `.nc`, for reference only. The simulation does not use it: `read_capytaine` ignores the variable, and `radiation_irf` (as WEC-Sim's `radiationIRF.m`) sets \(A_\infty\) for every non-WAMIT code to BEMIO's estimate, the frequency average of \(A(\omega) + \frac{1}{\omega}\int_0^{t_\mathrm{end}} K(t)\sin\omega t\,dt\) (Ogilvie) |
| `mean_drift="near_field"`/`"far_field"` | mean drift force from the RAO of the freely floating bodies (no PTO/mooring) |
| `coincident="remove"` | drops coincident panels between two bodies (zero gaps, e.g. the RM3 float inner wall and spar column in WAMIT's GDFs). They bound no fluid but make the BEM matrices singular |
| `n_jobs`, `n_threads` | parallel frequency solves with joblib. `-1` uses all performance cores; each worker gets `cores // n_jobs` BLAS threads |
| `check_wavelength=True` | warns when panels are too coarse for the highest frequency |
| `output=path` | also calls `save_wecsim_nc` |

`save_wecsim_nc` writes the Capytaine NetCDF exactly as WEC-Sim's
`examples/BEMIO/CAPYTAINE/*/main.py` scripts do, plus Nemoh-style `Hydrostatics*.dat`/`KH*.dat`.
MATLAB's `readCAPYTAINE.m` reads the result directly. `export_wamit(ds, prefix)` writes
WAMIT-style `.1`/`.3`/`.hst` files through Capytaine for tools that expect WAMIT output.

## Performance

The RM3 two-body case (direct method, 260 frequencies, ≈5200 hull + ≈1200 lid panels from the
WAMIT GDFs) solves in about 1.5 minutes on an Apple M-series laptop using all performance
cores. Coarsen `max_panel_size` or reduce the frequency count while iterating on a design.

## Next

- [Meshing](meshing.md): getting a good panel mesh.
- [BEMIO](bemio.md): readers, IRFs, state space, `.h5`, running WEC-Sim's `bemio.m` scripts.
- [Accuracy & limitations](accuracy.md): agreement with WAMIT and when to be careful.
- Tutorial *03 — BEM without WAMIT* in the [tutorials](../tutorials/index.md).
