# BEMIO

`wecsim.bemio` is a function-by-function port of WEC-Sim's BEMIO (`source/functions/BEMIO`). It
reads the output of a BEM code into the `hydro` structure, computes impulse-response functions
and state-space realisations, and writes or reads the BEMIO `.h5` format. Field names, dimension
orders and normalisations are MATLAB's. The `.h5` files pywecsim writes have the same
layout as `writeBEMIOH5.m`'s (MATLAB WEC-Sim reads them), and WEC-Sim's own `rm3.h5`/`oswec.h5` are regenerated to ~1e-15
(see [Accuracy](accuracy.md#bemio-reproduces-wec-sims-h5-files)).

=== "MATLAB (WEC-Sim)"

    ```matlab
    hydro = struct();
    hydro = readWAMIT(hydro, 'rm3.out', []);
    hydro = radiationIRF(hydro, 60, [], [], [], []);
    hydro = radiationIRFSS(hydro, [], []);
    hydro = excitationIRF(hydro, 157, [], [], [], []);
    writeBEMIOH5(hydro);
    plotBEMIO(hydro);
    ```

=== "Python (pywecsim)"

    ```python
    from wecsim import bemio

    hydro = bemio.read_wamit("rm3.out")
    hydro = bemio.radiation_irf(hydro, 60)
    hydro = bemio.radiation_irf_ss(hydro)
    hydro = bemio.excitation_irf(hydro, 157)
    bemio.write_bemio_h5(hydro)                 # -> rm3.h5
    bemio.plot_bemio(hydro)
    ```

MATLAB-style aliases exist for every function (`bemio.readWAMIT`, `bemio.radiationIRF`, ...).
Unlike MATLAB, the Python readers **return a new** `HydroData` instead of appending to a struct
array. Combine several with `combine_bem([h1, h2])`.

## Functions

| Python | MATLAB | Purpose |
|---|---|---|
| `read_wamit(filename, exCoeff=None)` | `readWAMIT` | WAMIT `.out` (+ `.3sc`, `.3fk`, `.cfg`, `.mmx`, `.hst`, QTF files) |
| `read_nemoh(filedir)` | `readNEMOH` | NEMOH v2/v3 working folder |
| `read_capytaine(filename, hydrostatics_sub_dir=None)` | `readCAPYTAINE` | Capytaine NetCDF (`.nc`) + `Hydrostatics*.dat`/`KH*.dat` |
| `read_aqwa(ah1Filename, lisFilename)` | `readAQWA` | ANSYS AQWA `.AH1` + `.LIS` |
| `normalize_bem(hydro)` | `normalizeBEM` | non-dimensionalise as WEC-Sim stores coefficients |
| `combine_bem(hydros)` | `combineBEM` | combine single-body runs into one multibody `hydro` |
| `clean_bem(hydro, despike=None)` | `cleanBEM` | remove irregular-frequency spikes, negative damping, low-pass filter (exact `findpeaks`/`filtfilt` emulations) |
| `radiation_irf(hydro, tEnd, nDt, nDw, wMin, wMax)` | `radiationIRF` | radiation IRF \(K(t)\) and \(A_\infty\) handling |
| `radiation_irf_ss(hydro, Omax=None, R2t=None)` | `radiationIRFSS` | state-space realisation (Hankel SVD, Kung's method, bilinear transform) |
| `excitation_irf(hydro, tEnd, nDt, nDw, wMin, wMax)` | `excitationIRF` | excitation IRF (needed for `elevationImport` waves) |
| `write_bemio_h5(hydro, filename=None)` | `writeBEMIOH5` | write the `.h5` |
| `read_bemio_h5(filename, number, meanDrift=0)` | `readBEMIOH5` | per-body `hydroData` used by `bodyClass` (`number` is 1-based) |
| `read_h5_to_struct(filename)` | `readH5ToStruct` | whole `.h5` back into a `HydroData` |
| `rebuild_hydro_struct(hydro, iBod, meanDrift=0)` | `rebuildHydroStruct` | per-body `hydroData` straight from `hydro` (no file round trip) |
| `calc_wave_number(omega, h, g, deep_water)` | `calcWaveNumber` | dispersion relation (WEC-Sim's 100-step fixed point) |
| `plot_bemio(*hydros, save=False)` | `plotBEMIO` | the six standard figures (Matplotlib) |

The second-order helpers `bemio.qtf.assign_ids`, `tri_to_full_matrix` and `build_qtfs` port the
QTF reading at the end of `readWAMIT.m`/`readNEMOH.m`, including their quirks.

## The `hydro` structure

`HydroData` keeps MATLAB's field names and dimension orders. This is also what h5py sees in a
BEMIO `.h5`, because MATLAB writes permuted arrays.

| Field | Shape | Meaning |
|---|---|---|
| `Nb`, `Nf`, `Nh` | int | number of bodies, frequencies, headings |
| `w`, `T`, `theta` | `(Nf,)`, `(Nf,)`, `(Nh,)` | frequencies (rad/s), periods, headings (deg) |
| `h`, `rho`, `g` | float | depth (`inf` = deep), density, gravity |
| `Vo`, `cg`, `cb`, `dof` | `(Nb,)`, `(3, Nb)`, `(3, Nb)`, `(Nb,)` | volumes, centres, DOFs per body (6 + GBM) |
| `Khs` | `(6, 6, Nb)` | hydrostatic stiffness / (ρg) |
| `A`, `B`, `Ainf` | `(ndof, ndof, Nf)`, `(ndof, ndof)` | added mass / ρ, damping / (ρω), \(A_\infty\)/ρ |
| `ex_re/im/ma/ph`, `sc_*`, `fk_*` | `(ndof, Nh, Nf)` | excitation, scattering, Froude–Krylov / (ρg) |
| `md_mc`, `md_cs`, `md_pi` | `(ndof, Nh, Nf)` | mean drift (momentum, control surface, pressure integration) |
| `ra_K`, `ra_t`, `ra_w` | `(ndof, ndof, Nt)` | radiation IRF / ρ and its time/frequency vectors |
| `ss_A`, `ss_B`, `ss_C`, `ss_D`, `ss_K`, `ss_conv`, `ss_R2`, `ss_O` | | state-space realisation and its fit quality |
| `ex_K`, `ex_t`, `ex_w` | `(ndof, Nh, Nt)` | excitation IRF / (ρg) |
| `gbm` | `(ndof, ndof, 4)` | generalized-mode mass, damping, stiffness, hydrostatic stiffness |
| `QTFs` | list per body | second-order QTFs |

Coefficients are stored **non-dimensionalised exactly as WEC-Sim stores them**
(`normalizeBEM.m`). `bodyClass` re-dimensionalises them with `simu.rho` and `simu.gravity`.

## Running WEC-Sim's `bemio.m` scripts

Many WEC-Sim cases (in particular most of WEC-Sim_Applications) ship raw BEM output plus a
`hydroData/bemio.m` script, not the `.h5`. pywecsim runs those scripts **unmodified** through
its MATLAB translator (`wecsim.io.bemio_compat` supplies the MATLAB-signature BEMIO functions):

```bash
pywecsim bemio path/to/hydroData/bemio.m       # one script
pywecsim bemio path/to/WEC-Sim_Applications    # every bemio*.m a tree of cases needs
```

```python
from wecsim.io import generate_hydro_data, run_matlab_script

runs = generate_hydro_data("path/to/case")          # skips scripts whose .h5 already exist
for r in runs:
    print(r)                                        # BemioRun(script, status, written files ...)
run_matlab_script("hydroData/bemio.m")              # run one script explicitly
```

`load_wecsim_case` and `pywecsim run` call `generate_hydro_data` automatically
(`generate_h5=True`). `plotBEMIO` calls are skipped unless `plot=True`. Use `h5_dir=` to write
the generated files elsewhere, for example to compare them with shipped ones.

## Inspecting a `.h5`

```python
from wecsim import bemio
hydro = bemio.read_h5_to_struct("hydroData/rm3.h5")
print(hydro.Nb, hydro.body, hydro.w.shape, hydro.A.shape)
bemio.plot_bemio(hydro)                       # added mass, damping, IRFs, excitation

hd = bemio.read_bemio_h5("hydroData/rm3.h5", 1)   # what bodyClass sees for body(1)
hd.hydro_coeffs.added_mass.all.shape              # (6, 12, 260) with B2B columns
```

!!! info "State-space sign ambiguity"
    A state-space realisation is only unique up to a similarity transform. pywecsim's
    `radiation_irf_ss` reproduces WEC-Sim's matrices up to the **sign of individual states**
    (the SVD sign convention of LAPACK builds differs), so `ss_A`/`ss_B`/`ss_C` may differ in
    sign while `ss_K`, the reproduced IRF, and every simulation result are identical.
