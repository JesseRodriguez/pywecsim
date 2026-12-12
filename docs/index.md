---
hide:
  - navigation
---

<div class="pyw-hero" markdown>
<div markdown>

# pywecsim

<p class="lead">A pure-Python, platform-agnostic re-implementation of
<a href="https://wec-sim.github.io/WEC-Sim/">WEC-Sim</a>, the NREL/Sandia wave energy converter
simulator, together with an open-source replacement for the WAMIT boundary-element step built on
<a href="https://github.com/capytaine/capytaine">Capytaine</a>.</p>

No MATLAB, no Simulink, no Simscape and no WAMIT licence. It runs natively on Linux, macOS
(including Apple Silicon) and Windows, and it reproduces WEC-Sim's stored regression results to
better than 0.1 %.

[Get started :material-rocket-launch:](getting-started/installation.md){ .md-button .md-button--primary }
[5-minute quick start](getting-started/quickstart.md){ .md-button }
[Coming from WEC-Sim?](migrating/index.md){ .md-button }

</div>

![RM3 point absorber in irregular waves simulated with pywecsim](assets/hero_rm3_irregular.png)

</div>

<div class="pyw-stats" markdown>
<div><b>0.03–0.1 %</b><span>relative RMS vs. WEC-Sim's stored RM3 regression outputs</span></div>
<div><b>43</b><span>WEC-Sim applications ported, each with a README</span></div>
<div><b>67 / 72</b><span>WEC-Sim input files run unmodified (<code>.m</code> + <code>.slx</code>)</span></div>
<div><b>≈ 1.3–2.2 s</b><span>200 s RM3 run on an Apple M-series laptop</span></div>
<div><b>≈ 290</b><span>fast tests, run in CI on Linux and macOS arm64</span></div>
</div>

## Why pywecsim?

WEC-Sim is the reference open-source tool for wave energy converter (WEC) dynamics. It depends on
a proprietary toolchain: MATLAB, Simulink and Simscape Multibody for the time-domain solver, and
usually WAMIT for the hydrodynamic coefficients. pywecsim removes that dependency and keeps
WEC-Sim's user model:

- **Same names, same numbers.** `simulationClass`, `waveClass`, `bodyClass`, `ptoClass`,
  `constraintClass` and `mooringClass` use WEC-Sim's exact property names and defaults, so
  `simu.rampTime`, `waves.phaseSeed` and `pto(1).damping` work as you expect. Outputs use
  `responseClass` with the same field names, and the force sign conventions and post-processing
  are WEC-Sim's.
- **Runs your existing cases.** `pywecsim run path/to/case` translates the `wecSimInputFile.m`
  and reads the topology from the Simulink `.slx` model without MATLAB.
- **Replaces the BEM step.** `pywecsim bem rm3.yaml` meshes STL or GDF geometry, solves with
  Capytaine and writes a BEMIO `.h5` that pywecsim and MATLAB WEC-Sim both read.
- **Readable and extensible.** A ~20 k-line Python package. The Simulink library becomes a
  documented time-domain model, and user Simulink blocks become small
  [plugins](user-guide/plugins.md).

## Highlights

<div class="grid cards" markdown>

-   :material-waves:{ .lg .middle } **Complete wave model**

    ---

    Every WEC-Sim wave type (`noWave` to `elevationImport`), PM/JONSWAP/imported spectra,
    EqualEnergy/Traditional binning, directional spreading, full directional spectra, markers,
    and **MATLAB-identical random phases** for the common `phaseSeed = 1` case.

    [:octicons-arrow-right-24: Waves](user-guide/waves.md)

-   :material-axis-arrow:{ .lg .middle } **Multibody without Simscape**

    ---

    A minimal-coordinate rigid multibody engine. It covers all constraint and PTO blocks, hard
    stops, initial extension, closed kinematic loops (Baumgarte-stabilised) and joint-to-joint
    chains.

    [:octicons-arrow-right-24: Constraints & PTOs](user-guide/constraints-ptos.md)

-   :material-water:{ .lg .middle } **All the hydrodynamics**

    ---

    Convolution (with WEC-Sim's pchip extrapolation), state-space and FIR radiation, B2B,
    Morison elements, nonlinear Froude–Krylov and buoyancy, passive yaw, variable hydro,
    QTFs, mean drift, and generalized body modes.

    [:octicons-arrow-right-24: Bodies](user-guide/bodies.md)

-   :material-anchor:{ .lg .middle } **Moorings, cables, PTO-Sim, MOST**

    ---

    Mooring matrix, lookup table, quasi-static catenary and MoorDyn coupling. Cables. The
    PTO-Sim hydraulic and electric library. MOST floating offshore wind turbines.

    [:octicons-arrow-right-24: Moorings](user-guide/moorings.md)

-   :material-cube-scan:{ .lg .middle } **BEM without WAMIT**

    ---

    Meshing, irregular-frequency lids, symmetry detection and multi-core Capytaine solves. The
    BEMIO port regenerates WEC-Sim's `.h5` files to ~1e-15.

    [:octicons-arrow-right-24: BEM guide](bem/index.md)

-   :material-check-decagram:{ .lg .middle } **Validated**

    ---

    Regression against WEC-Sim's stored outputs (RM3, OSWEC, passive yaw, MOST), BEM against
    WAMIT, and STL → Capytaine → pywecsim end to end.

    [:octicons-arrow-right-24: Validation](validation.md)

</div>

## Validation at a glance

![pywecsim vs WEC-Sim regression outputs for the RM3 two-body point absorber](assets/validation_rm3.png)

The five RM3 regression cases shipped with WEC-Sim (`regular`, `regularCIC`, `regularSS`,
`irregularCIC`, `irregularSS`) agree with WEC-Sim's stored `*_org.mat` outputs to
**0.030–0.095 % relative RMS**. More cases and the BEM comparison are on the
[validation page](validation.md).

## Thirty seconds of pywecsim

=== "Python"

    ```python
    from wecsim import (simulationClass, waveClass, bodyClass,
                        constraintClass, ptoClass, wecSim)

    simu = simulationClass(); simu.endTime = 200; simu.rampTime = 100; simu.dt = 0.1
    waves = waveClass("regular"); waves.height = 2.5; waves.period = 8

    body = [bodyClass("hydroData/rm3.h5"), bodyClass("hydroData/rm3.h5")]
    body[0].mass = "equilibrium"; body[0].inertia = [20907301, 21306090.66, 37085481.11]
    body[1].mass = "equilibrium"; body[1].inertia = [94419614.57, 94407091.24, 28542224.82]

    constraint = [constraintClass("Constraint1", "Floating (3DOF)", base="world", follower=2)]
    pto = [ptoClass("PTO1", "Translational PTO", base=2, follower=1)]
    constraint[0].location = [0, 0, 0]; pto[0].location = [0, 0, 0]; pto[0].damping = 1.2e6

    output = wecSim(simu, waves, body, constraint, pto)
    output.plotResponse(1, 3)            # body 1, heave (WEC-Sim numbering)
    ```

=== "Existing WEC-Sim case"

    ```bash
    pip install "pywecsim[all]"
    pywecsim run path/to/WEC-Sim/examples/RM3 --plot --save output.mat
    ```

=== "MATLAB (WEC-Sim)"

    ```matlab
    simu = simulationClass(); simu.endTime = 200; simu.rampTime = 100; simu.dt = 0.1;
    waves = waveClass('regular'); waves.height = 2.5; waves.period = 8;
    body(1) = bodyClass('hydroData/rm3.h5'); ...
    pto(1) = ptoClass('PTO1'); pto(1).damping = 1.2e6;   % type/wiring set in RM3.slx
    wecSim
    ```

## Where to next

| I want to… | Go to |
|---|---|
| install pywecsim and fetch the reference data | [Installation](getting-started/installation.md) |
| run my first simulation | [Quick start](getting-started/quickstart.md) and the [tutorials](tutorials/index.md) |
| run an existing WEC-Sim case without MATLAB | [Running unmodified cases](migrating/running-cases.md) |
| compute hydrodynamic coefficients without WAMIT | [BEM guide](bem/index.md) |
| look up a property (`simu.cicDt`, `body.quadDrag`…) | [User guide](user-guide/index.md) |
| understand how the Simulink library was re-implemented | [Theory](theory/index.md) |
| browse the 43 ported applications | [Applications](applications/index.md) |

!!! info "Independent project"
    pywecsim is an independent, unofficial re-implementation. It is not endorsed by the WEC-Sim
    team, NREL or Sandia. The WEC-Sim names, algorithms and example data belong to their
    authors (Apache-2.0). Please cite WEC-Sim alongside pywecsim; see the repository's `NOTICE`
    and `CITATION.cff`.
