<div align="center">

# pywecsim

**WEC-Sim, in pure Python. No MATLAB, no Simulink, no WAMIT license.**

Simulate wave energy converters on any machine — Apple Silicon, Linux, Windows — with results that
match WEC-Sim's own regression outputs to better than 0.1 %.

[Quickstart](#quickstart) · [Tutorials](examples/tutorials) · [Documentation](https://jesserodriguez.github.io/pywecsim/) ·
[Validation](#validation) · [Applications](examples/applications) · [Migrating from WEC-Sim](docs/migrating/index.md)

<img src="docs/assets/hero_rm3_irregular.png" width="860" alt="RM3 float heave: pywecsim vs WEC-Sim">

</div>

---

> **Independent, unofficial, and AI-built.** pywecsim is a Python re-implementation of
> [WEC-Sim](https://github.com/WEC-Sim/WEC-Sim) (NREL & Sandia National Laboratories), written with
> [Claude Code](https://claude.com/claude-code) and validated against WEC-Sim's own stored outputs
> (see [Validation](#validation)). It is not affiliated with or endorsed by the WEC-Sim team. Please
> cite WEC-Sim alongside pywecsim — see [Citing](#citing).

## Why

WEC-Sim is the community-standard time-domain simulator for wave energy converters, but it needs
MATLAB + Simulink + Simscape, and its usual hydrodynamic front end (WAMIT) is commercial and ships
Windows/Linux binaries. pywecsim keeps the **WEC-Sim workflow, vocabulary and numbers**, and removes
the licences:

| WEC-Sim workflow step | WEC-Sim | pywecsim |
|---|---|---|
| Hydrodynamic coefficients | WAMIT / NEMOH / AQWA (+ MATLAB BEMIO) | **Capytaine** (open source, native arm64) + Python BEMIO — and still reads WAMIT/NEMOH/AQWA output |
| Model definition | `wecSimInputFile.m` + Simulink `.slx` | the **same files, unmodified**, or a Python script with identical property names |
| Time-domain solver | Simulink + Simscape Multibody | NumPy/SciPy minimal-coordinate multibody engine reproducing the Simulink library |
| Post-processing | `responseClass`, ParaView | `responseClass` (same fields), `.mat`/`.h5` export, ParaView, matplotlib |

## Highlights

- **Bit-faithful where it matters.** Reproduces WEC-Sim's numerical quirks deliberately — the
  added-mass splitting with its 1e-7 s transport delay, pchip-extrapolated radiation convolution,
  MATLAB-exact Threefry random wave phases — so you get *WEC-Sim's* answers, not just *an* answer.
- **Runs your existing cases.** `pywecsim run path/to/case` translates `wecSimInputFile.m`, reads the
  topology from the `.slx`, regenerates missing `.h5` files by running the case's `bemio.m`, and
  simulates. All **43 WEC-Sim Applications** are ported, including their user-built Simulink
  controllers.
- **Complete feature set.** Regular/irregular/spectrum/elevation-import/directional waves; constant,
  convolution, state-space and FIR radiation; B2B interactions; generalized body modes; Morison
  elements; nonlinear Froude–Krylov & buoyancy; passive yaw; variable hydro; QTF second-order forces;
  every constraint & PTO block with hard stops; closed kinematic loops; moorings (matrix, lookup,
  quasi-static catenary, **MoorDyn**); cables; **PTO-Sim** hydraulic/electric drivetrains;
  P/PI/latching/declutching/**MPC** controllers; **MOST** floating offshore wind; multi-condition and
  parallel runs; ParaView export.
- **WEC arrays in a disturbed sea.** `wecsim.array` couples pywecsim to mainline SWAN, row by
  row, following Zou et al. (2024), with an energy-conserving obstacle treatment. A Capytaine
  multi-body linear model of the full array serves as the reference.
  [Docs and case study](https://jesserodriguez.github.io/pywecsim/user-guide/arrays/).
- **Fast.** A 200 s two-body RM3 run takes **~1.5 s** on an M-series laptop; parameter sweeps run in
  parallel across all cores.
- **Hackable.** Plain Python: add a custom force, controller or drivetrain as a small plugin class
  with its own continuous states.

## Gallery

<table>
<tr>
<td width="50%"><img src="docs/assets/gallery/rm3_moordyn.gif" alt="RM3 with MoorDyn mooring in irregular waves"><br><sub><b>RM3 + MoorDyn</b> in irregular waves — <a href="examples/tutorials/06_moorings_and_visualization.ipynb">tutorial 06</a></sub></td>
<td width="50%"><img src="docs/assets/gallery/most_floating_wind.png" alt="MOST floating wind turbine vs WEC-Sim"><br><sub><b>MOST floating offshore wind</b> (IEA 15 MW on VolturnUS-S) overlaid on WEC-Sim's stored run — <a href="examples/applications/MOST">application</a></sub></td>
</tr>
<tr>
<td><img src="docs/assets/gallery/rm3_power_matrix.png" alt="RM3 power matrix"><br><sub><b>Power matrix</b> from 70 sea states run in parallel — <a href="examples/tutorials/04_power_matrix.ipynb">tutorial 04</a></sub></td>
<td><img src="docs/assets/gallery/sphere_control_comparison.png" alt="Control strategies"><br><sub><b>Passive, reactive, latching & declutching control</b>; reactive reaches the theoretical optimum — <a href="examples/tutorials/05_control_strategies.ipynb">tutorial 05</a></sub></td>
</tr>
<tr>
<td><img src="docs/assets/gallery/bem_sphere_capytaine_vs_wamit.png" alt="Capytaine vs WAMIT"><br><sub><b>BEM without WAMIT</b>: Capytaine vs WAMIT hydrodynamic coefficients — <a href="examples/tutorials/03_bem_without_wamit.ipynb">tutorial 03</a></sub></td>
<td><img src="docs/assets/gallery/rm3_force_breakdown.png" alt="RM3 force breakdown"><br><sub><b>Force breakdown</b> of the RM3 float (excitation, radiation, restoring, PTO) — <a href="examples/tutorials/01_quickstart_rm3.ipynb">tutorial 01</a></sub></td>
</tr>
<tr>
<td><img src="docs/assets/gallery/oswec_flap.png" alt="OSWEC flap"><br><sub><b>OSWEC</b> bottom-hinged flap in directional seas — <a href="examples/applications">applications</a></sub></td>
<td><img src="docs/assets/gallery/rm3_custom_end_stop.png" alt="Custom plugin"><br><sub><b>Extend it in Python</b>: a custom nonlinear end-stop plugin — <a href="examples/tutorials/07_extending_pywecsim.ipynb">tutorial 07</a></sub></td>
</tr>
</table>

## Quickstart

```bash
git clone https://github.com/JesseRodriguez/pywecsim && cd pywecsim
pip install -e ".[all]"          # or: uv pip install -e ".[all]"
```

### Define a device in Python

The API mirrors a `wecSimInputFile.m` line for line (the RM3 point absorber from WEC-Sim's examples):

```python
from wecsim import *

simu = simulationClass()
simu.rampTime, simu.endTime, simu.dt = 100, 400, 0.1

waves = waveClass('irregular')
waves.height, waves.period, waves.spectrumType = 2.5, 8, 'JS'

body = [bodyClass('hydroData/rm3.h5'), bodyClass('hydroData/rm3.h5')]
body[0].mass, body[0].inertia = 'equilibrium', [20907301, 21306090.66, 37085481.11]   # float
body[1].mass, body[1].inertia = 'equilibrium', [94419614.57, 94407091.24, 28542224.82]  # spar/plate

# The Simulink wiring becomes two keyword arguments: base (B port) and follower (F port)
constraint = [constraintClass('Constraint1', 'Floating (3DOF)', base='world', follower=2)]
pto = [ptoClass('PTO1', 'Translational PTO', base=2, follower=1)]
constraint[0].location = pto[0].location = [0, 0, 0]
pto[0].damping = 1.2e6

output = wecSim(simu, waves, body, constraint, pto)
output.plotResponse(1, 3)                                   # float heave, as in WEC-Sim
power = -output.ptos[0].powerInternalMechanics[:, 2]       # absorbed power [W]
output.save_mat('rm3_output.mat')                          # loadable in MATLAB as `output`
```

### …or run an unmodified WEC-Sim case

```bash
pywecsim run path/to/WEC-Sim/examples/RM3          # wecSimInputFile.m + RM3.slx, untouched
pywecsim mcr path/to/case --parallel --csv out.csv  # wecSimMCR / wecSimPCT
pywecsim translate wecSimInputFile.m -o model.py    # see the Python equivalent
```

### Get hydrodynamic coefficients without WAMIT

```bash
pywecsim bem examples/bem/rm3.yaml --h5 rm3.h5      # STL meshes -> Capytaine -> BEMIO -> WEC-Sim .h5
```

```python
from wecsim import bemio                 # or reuse existing WAMIT/NEMOH/AQWA results
hydro = bemio.read_wamit('rm3.out')
hydro = bemio.radiation_irf(hydro, 60); hydro = bemio.radiation_irf_ss(hydro)
hydro = bemio.excitation_irf(hydro, 157); bemio.write_bemio_h5(hydro)   # readable by MATLAB WEC-Sim too
```

## Validation

pywecsim is validated against **WEC-Sim's own stored outputs** — the `*_org.mat` regression files
shipped in the WEC-Sim repositories — using identical inputs and hydrodynamic data:

| Case | Reference | Agreement |
|---|---|---|
| RM3, regular waves (constant coeff., convolution, state space) | WEC-Sim regression tests | **0.03 – 0.10 %** relative RMS |
| RM3, irregular waves (convolution, state space) | WEC-Sim regression tests | **0.06 %** relative RMS |
| OSWEC, directional spreading | WEC-Sim regression tests | response RMS within 0.3 % ¹ |
| Passive yaw, irregular waves | `IrrYaw_org.mat` | **1e-10** relative |
| MOST floating wind turbine, turbulent wind (1000 s) | `turbulent_org.mat` | **~1e-4** relative (motions, rotor speed, power, loads) |
| BEMIO: WAMIT `.out` → `.h5` | WEC-Sim's `rm3.h5`, `oswec.h5` | **~1e-15** |
| Capytaine vs WAMIT, RM3 float / OSWEC flap | WAMIT results shipped with WEC-Sim | median 0.1 %, max ≈ 1 % (A, B, F<sub>exc</sub>) |
| End to end: STL → Capytaine → pywecsim vs WAMIT → pywecsim | RM3 absorbed power | 0.8 % (regular), 0.3 % (irregular) |

¹ exact phases unavailable: MATLAB's Threefry sequence is reproduced bit-for-bit for the first 500
draws only.

<p align="center"><img src="docs/assets/validation_rm3.png" width="860" alt="pywecsim vs WEC-Sim, RM3 regression cases"></p>

Reproduce with `python scripts/make_validation_figures.py` and `pytest` (≈290 fast tests; fetch the
pinned reference data first with `scripts/fetch_reference_data.sh`).

## Learn more

- **[Tutorials](examples/tutorials)** — executed notebooks: quickstart, running existing WEC-Sim
  cases, BEM without WAMIT, power matrices, control strategies, moorings & visualization, writing
  plugins.
- **[Applications](examples/applications)** — every WEC-Sim Application, ported, each with a README
  explaining the physics and how its Simulink diagram maps to Python.
- **[Documentation](https://jesserodriguez.github.io/pywecsim/)** — user guide, BEM guide, MATLAB → Python migration cheat-sheet, theory &
  architecture, API reference. Build locally with `pip install -e ".[docs]" && mkdocs serve`.

## Citing

If pywecsim helps your research, please cite both pywecsim ([`CITATION.cff`](CITATION.cff)) and
WEC-Sim, whose models, conventions and validation data this project builds on:

> WEC-Sim (Wave Energy Converter SIMulator), National Renewable Energy Laboratory and Sandia
> National Laboratories. https://github.com/WEC-Sim/WEC-Sim

and, when using the BEM front end, Capytaine (Ancellin & Dias, *JOSS* 4(36):1341, 2019).

## License

Apache-2.0, like WEC-Sim. See [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE) for attribution of the
WEC-Sim-derived parts. Capytaine (GPL-3.0) and MoorDyn (BSD-3-Clause) are optional dependencies and
are not distributed with this package.
