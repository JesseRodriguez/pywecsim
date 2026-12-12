# Architecture

## Package layout

```text
src/wecsim/
├── __init__.py        public API (classes, wecSim, run_case)
├── objects/           simulation, body, constraint/pto, mooring, cable
├── waves.py           waveClass
├── matlab_rng.py      MATLAB-compatible random streams
├── run.py             wecSim() driver
├── core/
│   ├── solver.py      WecSimModel, ForcePlugin, Context
│   ├── hydro.py       excitation, convolution, state space
│   ├── advanced.py    Morison, nonlinear, yaw, QTF, GBM ...
│   ├── multibody.py   multibody engine (replaces Simscape)
│   ├── integrators.py Simulink-equivalent solvers
│   ├── qtf.py         second-order excitation
│   ├── rotations.py   rotation conventions
│   └── postprocess.py logs -> output structure
├── bemio/             BEMIO port
├── bem/               WAMIT replacement (Capytaine)
├── io/                translator, .slx reader, responseClass,
│                      ParaView, MCOS, hydro-data generation
├── mooring/           matrix, lookup, NL static, MoorDyn
├── ptosim/            PTO-Sim library + diagram engine
├── controls.py        P / PI / latching / declutching
├── most/              MOST floating wind
├── lti.py             tf / ss helpers
├── mcr.py             wecSimMCR / wecSimPCT
└── cli.py             the pywecsim command
```

## Data flow

```mermaid
flowchart TB
    subgraph In[Inputs]
        M[wecSimInputFile.m + .slx]
        PY[Python input]
        G[geometry STL/GDF]
        BEMOUT[WAMIT / NEMOH / AQWA output]
    end
    G --> BEM[wecsim.bem<br/>Capytaine] --> NC[.nc]
    NC --> BEMIO[wecsim.bemio]
    BEMOUT --> BEMIO
    BEMIO --> H5[(BEMIO .h5)]
    M --> TR[io.matlab_input<br/>translator] --> OBJ
    M --> SLX[io.slx<br/>topology] --> OBJ
    PY --> OBJ[simu · waves · body · constraint · pto · mooring · cable]
    H5 --> INIT
    OBJ --> INIT[run.initialize<br/>checkInputs · setup · hydroForcePre]
    INIT --> MOD[core.solver.WecSimModel<br/>+ plugins]
    MOD --> INT[core.integrators]
    INT --> POST[core.postprocess]
    POST --> OUT[io.response.responseClass]
    OUT --> FILES[.mat · .h5 · .txt · ParaView]
```

## The time-domain model

`WecSimModel` is the equivalent of the Simulink model plus Simscape. It is assembled once:

1. per-body hydro data (`BodyModel`): excitation coefficients, the radiation model
   (constant/convolution/state space/FIR), restoring, drag and damping;
2. the added-mass split (`'wecsim'`) or the full added-mass matrix (`'implicit'`);
3. the multibody system: WEC-Sim bodies, cable drag bodies, plugin bodies (MOST), virtual
   frames for joint-to-joint chains. The spanning tree is built from the world along
   base → follower, and the remaining joints become loop-closing cut joints;
4. mooring models (one shared MoorDyn instance for all MoorDyn moorings);
5. plugins: those passed by the user plus those switched on by body settings, with state slices
   allocated for plugins that own continuous states.

It exposes `deriv(t, x)` (continuous dynamics), `major_update(t, x)` (discrete updates, called
once per major step) and `output_hook` (logging). The integrators in `core.integrators` call
them with Simulink's major/minor step semantics.

## Plugin architecture

```mermaid
flowchart TB
    FP["ForcePlugin<br/>setup · major_update · forces · outputs<br/>n_states · initial_states · state_derivative"]
    FP --> AUTO["switched on by body settings<br/>(core.advanced.auto_plugins)"]
    FP --> EXP["passed explicitly<br/>wecSim(..., plugins=[...])"]
    FP --> YOURS["your plugin<br/>(ported Simulink block)"]
    AUTO --> A1["MorisonPlugin · NonlinearHydroPlugin<br/>YawExcitationPlugin · FullDirExcitationPlugin<br/>QTFPlugin · GBMPlugin"]
    EXP --> E1["Passive / Reactive / Latching /<br/>DeclutchingController"]
    EXP --> E2["PTOSimDiagram"]
    EXP --> E3["WindTurbinePlugin ·<br/>NLStaticAccelerator (MOST)"]
```

Everything beyond the linear-hydro core is a plugin. A plugin contributes forces in one of
WEC-Sim's hydro categories, an external body wrench, or a generalized joint force. It can own
continuous states and discrete (held) states, and it adds output signals. The same mechanism
ports user Simulink blocks. See [Plugins & extending](../user-guide/plugins.md).

## Conventions

- **WEC-Sim names.** User-facing classes and attributes use WEC-Sim's exact camelCase names so
  that input files translate line by line. Internal helpers use snake_case.
- **Indexing.** Internally 0-based. Fields that mirror MATLAB values (`dofStart`, body numbers in
  `base`/`follower`, `imcr`) store WEC-Sim's 1-based values and are converted where used.
- **Array dimension order** follows what h5py returns for a WEC-Sim BEMIO `.h5`, i.e. the MATLAB
  struct's order (`added_mass.all` is `(6, 6·Nb, Nw)`, excitation `(6, Ndir, Nw)`, IRF `K`
  `(6, 6·Nb, Nt)`).
- **Units.** SI. Angles are in degrees where WEC-Sim uses degrees (wave direction, rotational
  PTO equilibrium position and limits) and radians elsewhere. Hydro coefficients are stored
  non-dimensionalised as in `normalizeBEM.m`.
- **MATLAB numerics.** `interp1(...,'spline')` is a not-a-knot `CubicSpline`, `interp1` default
  is linear, `trapz`/`cumtrapz` follow MATLAB, `a:d:b` uses MathWorks' `colonop` algorithm,
  `fminsearch` is ported exactly.
- **No compiled code** beyond what pip wheels provide. numba is optional (MOST).
- **Docstrings** cite the WEC-Sim source file each function mirrors.
