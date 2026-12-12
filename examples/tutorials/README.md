# pywecsim tutorials

Seven executed Jupyter notebooks that take you from "I know WEC-Sim" to "I can do my study in
Python". Each one shows the MATLAB line next to its Python equivalent, explains the physics, and
runs in a minute or so. The outputs are saved in the notebooks, so you can read them on GitHub
without running anything.

| | Notebook | What you will learn |
|---|---|---|
| <img src="../../docs/assets/gallery/rm3_force_breakdown.png" width="260"> | **[01 · Quick start: RM3](01_quickstart_rm3.ipynb)** | Build the RM3 two-body point absorber with `simulationClass`/`waveClass`/`bodyClass`/`constraintClass`/`ptoClass`, run regular and irregular waves, break down the Cummins-equation forces, compute PTO power and capture width, explore `output`, save to `.mat`/`.h5`. |
| <img src="../../docs/assets/gallery/rm3_vs_wecsim_regression.png" width="260"> | **[02 · Run existing WEC-Sim cases](02_run_existing_wecsim_cases.ipynb)** | Run an unmodified WEC-Sim folder (`run_case`), translate `wecSimInputFile.m` to Python, read `.slx` topology, regenerate `.h5` from `bemio.m`, and match WEC-Sim's own regression results. |
| <img src="../../docs/assets/gallery/bem_sphere_capytaine_vs_wamit.png" width="260"> | **[03 · BEM without WAMIT](03_bem_without_wamit.ipynb)** | Mesh a body, solve with Capytaine, run BEMIO in Python (IRFs, state space, `write_bemio_h5`), check against WAMIT and the Haskind relation, then do RM3 from STL files with a YAML case file. |
| <img src="../../docs/assets/gallery/rm3_power_matrix.png" width="260"> | **[04 · Power matrix](04_power_matrix.ipynb)** | Parallel `wecSimPCT` sweeps over Hs × Tp and PTO damping, power matrix and capture-width ratio, annual energy with an (illustrative) scatter diagram. |
| <img src="../../docs/assets/gallery/sphere_control_comparison.png" width="260"> | **[05 · Control strategies](05_control_strategies.ipynb)** | Passive, reactive (PI), latching and declutching control of the heaving sphere vs linear theory (intrinsic impedance, complex-conjugate limit), gain and latch-time tuning by MCR. |
| <img src="../../docs/assets/gallery/rm3_moordyn.gif" width="260"> | **[06 · Moorings & visualisation](06_moorings_and_visualization.ipynb)** | Mooring matrix and MoorDyn catenary lines on RM3, fairlead tensions, ParaView export (`write_paraview`), a 3-D matplotlib animation. |
| <img src="../../docs/assets/gallery/rm3_custom_end_stop.png" width="260"> | **[07 · Extending pywecsim](07_extending_pywecsim.ipynb)** | Write your own `ForcePlugin`: a validated viscous-drag force, a nonlinear PTO end stop, custom controllers (`CallableController`), and a controller with continuous states. |

## Running them

```bash
pip install -e ".[all]"            # pywecsim + Capytaine (BEM) + MoorDyn + pandas
pip install jupyter                # or: pip install -e ".[notebooks]"
scripts/fetch_reference_data.sh    # WEC-Sim / WEC-Sim_Applications at pinned commits -> ../ref
jupyter lab examples/tutorials
```

The notebooks find the reference repositories through `$PYWECSIM_REF` (default: `../ref` next to
the pywecsim checkout). To re-execute all of them in place:

```bash
cd examples/tutorials
for nb in 0*.ipynb; do jupyter nbconvert --to notebook --execute --inplace "$nb"; done
```

Notebook 03 needs the `bem` extra (Capytaine); notebook 06 needs the `mooring` extra (MoorDyn).
Notebooks 04 and 05 use all CPU cores for their parameter sweeps.

## Files

* `_style.py` — the shared matplotlib style (palette, `apply()`, `gallery()`, `quiet()`) and the `REF` path.
* `_models.py` — picklable model factories (RM3, sphere, controlled sphere) used by the parallel sweeps.
* `make_gallery_extras.py` — the slower gallery figures (OSWEC flap, MOST floating wind turbine), ≈ 1.5 min.

The figures in [`docs/assets/gallery`](../../docs/assets/gallery) are written by the notebooks
(`gallery(fig, name)`) and by `make_gallery_extras.py`.
