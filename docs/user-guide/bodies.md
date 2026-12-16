# Bodies

`bodyClass` describes one rigid (or flexible) body: its hydrodynamic data, mass properties and the
optional force models (viscous drag, Morison elements, nonlinear hydrostatics, passive yaw, QTFs, …).
Property names and defaults are those of WEC-Sim's `bodyClass.m`, so an input file translates
almost line by line.

## Creating bodies

=== "MATLAB (WEC-Sim)"
    ```matlab
    body(1) = bodyClass('hydroData/rm3.h5');
    body(1).geometryFile = 'geometry/float.stl';
    body(1).mass = 'equilibrium';
    body(1).inertia = [20907301 21306090.66 37085481.11];

    body(2) = bodyClass('hydroData/rm3.h5');
    body(2).geometryFile = 'geometry/plate.stl';
    body(2).mass = 'equilibrium';
    body(2).inertia = [94419614.57 94407091.24 28542224.82];
    ```
=== "Python (pywecsim)"
    ```python
    from wecsim import bodyClass

    float_ = bodyClass("hydroData/rm3.h5")
    float_.geometryFile = "geometry/float.stl"
    float_.mass = "equilibrium"
    float_.inertia = [20907301, 21306090.66, 37085481.11]

    spar = bodyClass("hydroData/rm3.h5")
    spar.geometryFile = "geometry/plate.stl"
    spar.mass = "equilibrium"
    spar.inertia = [94419614.57, 94407091.24, 28542224.82]

    body = [float_, spar]          # body[0] is MATLAB body(1)
    ```

The constructor argument selects the body kind:

| Argument | Result |
|---|---|
| `"file.h5"` (str / path) | hydrodynamic body; `h5File = ["file.h5"]` |
| list of `.h5` paths | hydrodynamic body with several hydro data sets (variable hydro, see below) |
| a `hydroData` struct (or list of them) | hydrodynamic body from in-memory data (`useH5 = False`), e.g. from `wecsim.bemio.rebuild_hydro_struct` |
| `None` / no argument | non-hydrodynamic (drag) body, `nonHydro = 1` |

!!! note "Body numbering"
    Python lists are 0-based, but everything that *refers* to a body by number (constraint/PTO
    `base`/`follower`, `mooring.follower`, `readBEMIOH5(file, number)`, `output.plotResponse(bodyNum, …)`)
    uses WEC-Sim's **1-based** body number. `body[0]` is body number 1. Hydro bodies must come before
    drag bodies in the list (as in WEC-Sim).

The body number and the h5 body index are the same thing: body *i* reads body *i* of its `.h5`
file. `name`, `centerGravity`, `centerBuoyancy`, `volume` and `dof` are filled from the h5 file.

## Property reference

| Property | Default | Units / type | Description |
|---|---|---|---|
| `h5File` | from constructor | str list | BEMIO `.h5` file(s) |
| `name` | `""` (h5 body name) | str | Body name used in outputs |
| `mass` | `None` (required) | kg or `'equilibrium'` | `'equilibrium'` = ρ·V (displaced mass, or from the STL panels with nonlinear hydro) |
| `inertia` | `None` (required) | kg·m², 1×3 | Moments of inertia about the CG |
| `inertiaProducts` | `[0, 0, 0]` | kg·m² | `[Ixy Ixz Iyz]` |
| `centerGravity` | from h5 | m, 1×3 | CG in the global frame (BEM CG) |
| `centerBuoyancy` | from h5 | m | CB (drag bodies: defaults to the CG) |
| `volume` | from h5 | m³ | Displaced volume (drag bodies: `mass/ρ` if unset) |
| `dof` | from h5 (6) | int | > 6 means generalized body modes |
| `nonHydro` | `0` | 0/1/2 | `> 0`: non-hydrodynamic / drag body |
| `geometryFile` | `"NONE"` | path | STL, needed for nonlinear hydro, Morison visualisation and ParaView |
| `quadDrag` | `{"drag": zeros(6,6), "cd": zeros(6), "area": zeros(6)}` | dict | Quadratic viscous drag (see below) |
| `linearDamping` | `zeros((6, 6))` | N/(m/s), N·m/(rad/s) | Linear damping matrix |
| `hydroStiffness` | `zeros((6, 6))` | N/m, N·m/rad | If any entry ≠ 0 it **replaces** the BEM hydrostatic stiffness |
| `adjMassFactor` | `2.0` | – | Weight of the added-mass lumping (see [theory](../theory/index.md)) |
| `initial` | `{"displacement": [0,0,0], "axis": [0,1,0], "angle": 0}` | dict | Initial pose offset (m, axis, rad) |
| `morisonElement` | `{"option": 0, "cd": zeros((1,3)), "ca": zeros((1,3)), "area": zeros((1,3)), "VME": 0, "rgME": zeros((1,3)), "z": [[0,0,1]]}` | dict | Morison elements |
| `nonlinearHydro` | `0` | 0/1/2 | Nonlinear buoyancy and Froude–Krylov |
| `panelDrag` | `None` | dict | Panel-wise Morison drag on the STL mesh (pywecsim extension, see below) |
| `seabedContact` | `None` | dict | Rigid-body seabed contact and friction (pywecsim extension, see below) |
| `yaw` | `{"option": 0, "threshold": 1.0}` | dict, deg | Passive yaw |
| `variableHydro` | `{"option": 0, "hydroForceIndexInitial": 1, "radiationIrfSurface": None, "mass": None, "inertia": None, "inertiaProducts": None}` | dict | Variable hydrodynamics |
| `QTFs` | `0` | 0/1/2 | Second-order excitation (1 full QTF, 2 Newman) |
| `meanDrift` | `0` | 0/1/2/3 | Mean drift from the h5 (1 control surface, 2 momentum, 3 pressure integration) |
| `largeXYDisplacement` | `{"option": 0}` | dict | Excitation phase follows large surge/sway motion |
| `excitationIRF` | `None` | – | Accepted for compatibility |
| `flex` | `0` | – | Accepted for compatibility (flexibility is driven by `dof > 6`) |
| `paraview` | `1` | 0/1 | Include in ParaView export |
| `viz` | `{"color": [1,1,0], "opacity": 1}` | dict | Visualisation only |

Python-only: `variableHydro["hydroForceIndexFunction"]` (see [Variable hydrodynamics](#variable-hydrodynamics)).

## Mass properties

* `mass = 'equilibrium'` sets the mass to ρ·V of the hydro data (with `nonlinearHydro > 0`, the
  displaced mass is integrated over the STL panels at the CG pose; for drag bodies ρ·`volume`).
* Gravity and buoyancy are applied as constant net forces `mg − ρgV` and the buoyancy moment about
  the CG, exactly as WEC-Sim does (they are not rotated with the body).
* Before the simulation, part of the added mass is moved into the rigid-body inertia
  (`adjMassFactor`). This is an internal device that removes an algebraic loop; it does not change the
  physics but it does change the reported `forceAddedMass` (see [Outputs](outputs.md) and
  [Theory](../theory/index.md)). Set `simu.addedMassMethod = 'implicit'` to put the full added mass
  in the system mass matrix instead ([Simulation settings](simulation.md)).

## Viscous drag and linear damping

```python
body[0].quadDrag["cd"] = [0, 0, 1.0, 0, 0, 0]
body[0].quadDrag["area"] = [0, 0, 100.0, 0, 0, 0]
# or directly a 6x6 drag matrix (takes precedence when any entry is non-zero):
body[0].quadDrag["drag"] = np.diag([0, 0, 5e4, 0, 0, 0])
body[0].linearDamping[2, 2] = 1e5      # MATLAB body(1).linearDamping(3,3) = 1e5
```

`F_viscous = D · (v ∘ |v|)` with `D = quadDrag.drag`, or `diag(½ ρ cd · area)` when `drag` is all
zero. `F_linear = linearDamping · v`. Both use the world-frame body velocity.

## Non-hydrodynamic and drag bodies

A body with `nonHydro > 0` has no BEM data: no excitation, radiation or added mass, and no
hydrostatic stiffness. It still receives the constant gravity/buoyancy force from `mass`, `volume`
(default `mass/ρ`, i.e. neutrally buoyant), `centerBuoyancy` (default: the CG), plus quadratic drag,
linear damping and Morison elements. You must set `name`, `mass`, `inertia` and `centerGravity`.

```python
from wecsim import bodyClass

base = bodyClass()                 # nonHydro = 1
base.name = "base"
base.mass = 999.0
base.inertia = [999.0, 999.0, 999.0]
base.centerGravity = [0.0, 0.0, -10.0]
base.volume = 0.999
```

!!! note
    WEC-Sim distinguishes `nonHydro = 1` (non-hydro body) and `nonHydro = 2` (drag body). In
    pywecsim both take the same code path (the drag-body force model of the Simulink library).
    See the [Nonhydro_Body application](https://github.com/JesseRodriguez/pywecsim/tree/main/examples/applications/Nonhydro_Body).

## Morison elements

Set `morisonElement["option"]` to 1 or 2. Each row of the arrays is one element.

| Field | Shape | Option 1 | Option 2 |
|---|---|---|---|
| `rgME` | (n, 3) | element position relative to the CG [m] | same |
| `cd` | (n, 3) | drag coefficients in x, y, z | `[normal, tangential, (unused)]` |
| `ca` | (n, 3) | added-mass coefficients in x, y, z | `[normal, tangential, (unused)]` |
| `area` | (n, 3) | characteristic areas in x, y, z [m²] | `[normal, tangential, (unused)]` |
| `VME` | (n,) | element volume [m³] | same |
| `z` | (n, 3) | – | element axis (unit vector) |

```python
import numpy as np
b = body[0]
b.morisonElement["option"] = 1
b.morisonElement["rgME"] = np.array([[0.0, 0.0, -5.0]])
b.morisonElement["cd"] = np.array([[1.0, 1.0, 0.0]])
b.morisonElement["ca"] = np.array([[1.0, 1.0, 0.0]])
b.morisonElement["area"] = np.array([[10.0, 10.0, 0.0]])
b.morisonElement["VME"] = 15.0
simu.morisonDt = 0.1      # sample time of the Morison block (>= simu.dt)
```

* Fluid kinematics are evaluated for `noWave`, `regular` and `irregular` waves (no Morison variant
  exists for `spectrumImportFullDir`/`elevationImport`; pywecsim raises an error, as WEC-Sim has no
  block for them). For irregular waves only the first direction's phase column is used (a WEC-Sim
  quirk, reproduced).
* The regular/irregular variants are sampled every `simu.morisonDt` and held in between; the
  no-wave variant is continuous.
* Currents come from `waves.current` (`option` 0 uniform, 1 1/7-power law, 2 linear, 3 none;
  `speed`, `direction` [deg], `depth`), see [Waves](waves.md).
* The Morison force is reported (with a minus sign) inside `forceMorisonAndViscous`.

## Panel-wise Morison drag (pywecsim extension)

`body.panelDrag` applies quadratic viscous drag panel by panel on the body's STL mesh, using the
velocity of each panel *relative to the undisturbed fluid* (incident waves + current), as in
ProteusDS and Zou et al. (2024, *Renewable Energy* 229:120719, Eq. 12). It is not a WEC-Sim
feature and is off by default.

For every wetted panel *i* with centroid **r**ᵢ (relative to the CG), area *A*ᵢ and unit normal
**n**ᵢ — all in the body frame — the projected areas are *A*ᵢ,ₖ = |*n*ᵢ,ₖ| *A*ᵢ (k = x, y, z) and

$$
F_{i,k} = \tfrac12 \rho\, C_{d,k}\, A_{i,k}\, (u_k - v_{p,k})\, \lVert \mathbf u - \mathbf v_p \rVert ,
\qquad \mathbf v_p = \mathbf v_b + \boldsymbol\omega_b \times \mathbf r_i
$$

(`formulation='relative'`, default). `formulation='paper'` reproduces Eq. 12 literally, with
separate translational and rotational terms:

$$
F_{i,k} = \tfrac12 \rho\, C_{d,k} A_{i,k} \big[ (u_k - v_{b,k}) \lVert \mathbf u - \mathbf v_b \rVert
 - (\boldsymbol\omega_b \times \mathbf r_i)_k \lVert \boldsymbol\omega_b \times \mathbf r_i \rVert \big]
$$

The two coincide for pure translation. **u** is the linear-theory fluid velocity at the panel
centroid (`noWave`, `regular`, `irregular`, all directions and `waves.current`; kinematics are
held constant above z = 0). Components are taken in the body frame and rotated to World axes; the
body receives **F** = Σ **F**ᵢ and **M** = Σ **r**ᵢ × **F**ᵢ about the CG.

```python
body[0].geometryFile = "geometry/float.stl"     # STL defined about the CG (WEC-Sim convention)
body[0].panelDrag = {
    "cd": [1.0, 1.0, 2.0],          # body-frame Cd_x, Cd_y, Cd_z (scalar = same for all)
    "formulation": "relative",      # or 'paper' (Zou et al. Eq. 12)
    "mesh": None,                   # STL path; None = body.geometryFile
    "wetted": "instantaneous",      # panel centroid below the incident free surface; 'mean': below z = 0
    "max_panels": None,             # merge panels on a voxel grid to at most this many
    "side": "both",                 # 'upstream': only panels moving into the fluid
    "update": "step",               # 'continuous': re-evaluate wave kinematics at every force call
}
```

| Output (`output.bodies[i].…`) | Shape | Meaning |
|---|---|---|
| `forcePanelDrag` | (nt, 6) | drag wrench applied to the body (World axes, about the CG, + = applied) |
| `powerPanelDrag` | (nt,) | **F** · (**v**_cg − **u**_cg) (Zou et al. Eq. 16); ≤ 0 means dissipated |
| `powerPanelDragBody` | (nt,) | **F** · **v**_b + **M** · **ω**_b (power done on the body) |
| `fluidVelocityPanelDragCG` | (nt, 3) | **u** at the CG (z clipped to 0) |
| `wettedPanelsPanelDrag` | (nt,) | number of wetted panels |

The drag is also included (with WEC-Sim's minus sign) in `forceMorisonAndViscous`, so
`forceMorisonAndViscous = quadDrag term − forcePanelDrag`.

* With `side='both'` (Eq. 12 as published) a closed body counts its projected area on both the
  upstream and the downstream face, i.e. twice the frontal area: use roughly half a classical
  Cd, or `side='upstream'` to recover ½ ρ Cd A_frontal v|v|.
* `update='step'` evaluates the wave kinematics and the wetted set once per time step and
  extrapolates **u** inside the step with the local fluid acceleration; the body velocity is
  always current. This keeps the cost at one (panels × frequencies) evaluation per step.
* Panels are wetted when their centroid is below the free surface; there is no waterline
  clipping, so use a mesh fine enough near the waterline (or `wetted='mean'`).

## Wind loads on the hull (pywecsim extension)

Quadratic wind drag on the **dry** (above-water) panels of the body mesh, as ProteusDS'
mesh-feature `$WindLoading`. The wind field (mean profile + optional turbulence) is a
`windFieldClass`:

```python
from wecsim.windfield import windFieldClass
wind = windFieldClass(speed=15.0,            # U_ref [m/s] at refHeight (default 10 m)
                      direction=30.0,        # deg, direction the wind blows TOWARDS (as waves.direction)
                      profile='log', z0=1e-3,          # 'uniform' | 'log' | 'power' (alpha) | 'npd'
                      spectrum='kaimal', turbulenceIntensity=0.12,   # None | 'kaimal' | 'api' | 'ochi-shin' | 'froya' | callable
                      nFreq=2000, fMin=1e-3, fMax=1.0, seed=1, rho=1.225)
body.windLoad = {'wind': wind, 'cd': [1.2, 1.2, 1.0]}
```

Each dry panel (centroid above the instantaneous incident-wave surface; `dry='mean'`: above
\(z = 0\)) gets \(F_k = \tfrac12\rho_{air} C_{d,k} |n_k| A\,(u_w - v_p)_k |u_w - v_p|\) (body-frame
coefficients, panel velocity \(v_p = v + \omega\times r\)), the same formula and machinery as
[panel drag](#panel-wise-morison-drag-pywecsim-extension) with air instead of water. With
`side='upstream'` (default) only panels facing the relative wind are loaded, so a closed body gives
\(\tfrac12\rho C_d A_{frontal} U^2\) with a classical drag coefficient; `'both'` loads every dry panel.
Turbulence is a single-point longitudinal gust at `refHeight` scaled by the profile shape,
\(U(z,t) = [U_{ref} + u'(t)]\,U(z)/U_{ref}\) (ProteusDS convention), synthesised from the spectrum with
random phases. The wind is ramped with `simu.rampTime` (`ramp=False` to disable).

| `windLoad` key | default | meaning |
|---|---|---|
| `wind` | – | `windFieldClass` (required) |
| `cd` | – | `[cdx, cdy, cdz]` body-frame drag coefficients (required) |
| `rho` | `wind.rho` | air density |
| `mesh` | `geometryFile` | STL of the hull (or `body.geometry` arrays) |
| `dry` | `'instantaneous'` | `'instantaneous'` or `'mean'` wet/dry split |
| `side` | `'upstream'` | `'upstream'` or `'both'` |
| `relative` | True | use the wind velocity relative to the panel velocity |
| `max_panels` | None | cluster panels (`merge_panels`) for speed |

The wrench is applied as an external force (not part of the hydrodynamic force totals) and logged
as `output.bodies[i].forceWind` (nt×6) with `dryPanelsWind`. Validation:
[wind parity note](../validation/parity/wind.md).

## Re, KC and seabed-proximity coefficient laws (pywecsim extension)

By default Morison elements and panel drag use constant coefficients (bit-identical to the
behaviour without this feature). Adding a `coefficients` dict to `body.morisonElement` or
`body.panelDrag` makes Cd (and, for Morison elements, Ca) a function of the Reynolds number, the
Keulegan–Carpenter number and the gap to the seabed, like ProteusDS's `FluidCoefficientReynolds`,
`FluidCoefficientKC` and `FluidCoefficientSeabedProximity` features.

```python
b.morisonElement["coefficients"] = {
    "D": 0.5,                          # characteristic diameter/width [m], scalar or one per element
    "nu": 1.0e-6,                      # kinematic viscosity [m^2/s]
    "cd": {"kc": "kc1958_cylinder",    # built-in law (absolute Cd(KC))
           "re": [[1e4, 1.0], [3e5, 1.0], [5e5, 0.4]]},   # table = scaling factors (ProteusDS style)
    "ca": {"kc": "kc1958_cylinder",    # absolute Cm(KC) -> Ca = Cm - 1
           "seabed": {"table": [[0.0, 2.3], [0.5, 1.3], [2.0, 1.0]], "mode": "factor"}},
    "kc": {"method": "running", "window": None},   # or "sea_state", or {"method": "fixed", "value": 12}
    "seabed_z": None,                  # default: -waves.waterDepth
    "axes": None,                      # option 1 / panel drag: body axes the laws act on, e.g. [1, 1, 0]
}
body[0].panelDrag = {"cd": [1.0, 1.0, 1.0],
                     "coefficients": {"D": 10.0, "cd": {"re": "proteusds_cylinder_re"}}}
```

**Laws.** Each entry is a built-in name, an `(n, 2)` table `[[x, y], ...]` (scaling factors on the
base coefficient, linear interpolation, clamped at the ends — the ProteusDS convention) or a dict
`{"table": ..., "mode": "factor" | "absolute", "interp": "linear" | "log", "quantity": "cm"}`. An
`absolute` law replaces the base coefficient (at most one per coefficient); the other laws
multiply it. `quantity="cm"` marks an inertia-coefficient table (Ca = Cm − 1).

| Built-in | Variable | Meaning |
|---|---|---|
| `kc1958_cylinder` | KC | Keulegan & Carpenter (1958) cylinders: absolute Cd(KC) for `cd`, Cm(KC) for `ca`. Gaussian-kernel smoothing in ln KC (bandwidth 0.15) of their Table 3 (57 runs), KC = 2.7–120 |
| `kc1958_plate` | KC | the same for flat plates (Table 4, 36 runs, KC = 1.7–118) |
| `proteusds_cylinder_re` | Re | ProteusDS 2015 default `$CDcRe` cylinder curve (scaling factor, log-Re interpolation), Re = 0.1–10⁷ |
| `heave_plate:<dataset>` | KC | published heave-plate Cd(KC) / Ca(KC), see [heave-plate laws](#heave-plate-laws) below |

**Dimensionless numbers.**

* **Re** = |u_rel,⊥| D/ν, instantaneous, from the relative velocity in the plane of the law (option 2:
  normal to the element axis; option 1 and panel drag: the `axes` components, body frame).
* **KC** = U_m T/D. With `method="running"` (default) pywecsim keeps, per element/panel,
  exponentially weighted running means (time constant `window`, default 3 wave periods, 20 s
  without waves) of |u_rel,⊥|² and |du_rel,⊥/dt|² (finite differences between time steps), and uses
  U_m = √2 σ_u, T = 2π σ_u/σ_a. For a sinusoidal relative flow this is exactly the amplitude and
  period; for irregular seas it is the significant velocity amplitude and the mean zero-crossing
  period of the relative velocity. The running means start from the `sea_state` estimate — the same
  formula with the spectral moments of the undisturbed incident-wave velocity at the element (body
  fixed) plus the current — which `method="sea_state"` keeps for the whole run. A steady flow gives
  KC = ∞ (last table value). The relative velocity includes the body motion, so a body oscillating
  in still water gets the right KC.
* **KC, `method="instantaneous"`**: the running moments give only the frequency ω = σ_a/σ_u; the KC
  of the current cycle is 2π U/(ω D) with the velocity envelope U = √(|u|² + |du/dt|²/ω²). For a
  narrow-band relative flow this is 2π a/D with the instantaneous amplitude a, so a heave plate
  sees a large Cd in the small-amplitude groups and a small one in the large groups. Recommended
  for heave plates in irregular seas.
* **gap/D**: Morison elements (z_element − D/2 − seabed_z)/D, i.e. the clearance under the cylinder;
  panels (z_panel − seabed_z)/D.

Option 2 elements apply the laws to the normal coefficients only; option 1 elements to the `axes`
columns (default all). With laws active, option-1 Ca keeps its sign (Cm < 1 occurs near KC ≈ 15)
— WEC-Sim's `|Ca·RotMax|` is replaced by the diagonal of R diag(Ca) Rᵀ. Extra outputs:
`kcMorison`, `reynoldsMorison`, `gapRatioMorison` (nt, n_el), `cdMorison`, `caMorison`
(nt, n_el, 3); for panel drag `cdPanelDragMean` and `reynoldsPanelDragMean` / `kcPanelDragMean`
(wetted-area weighted means). Validation:
[coefficient laws and panel inertia](../validation/parity/coefficients.md).

### Heave-plate laws

`wecsim.core.heave_plate` holds digitised heave-plate coefficients, each with its geometry,
thickness ratio, KC definition (always KC = 2π a/D), frequency parameter β = D² f/ν and the
figure it was read from (`HEAVE_PLATE_DATA[name]["source"]`). The built-in law
`"heave_plate:<name>"` is the absolute Cd(KC) (or Ca(KC) for `ca`), log-KC interpolation, a
power-law extrapolation through the first two points over at most a factor 3 below the smallest
measured KC (and not below KC = 0.05), constant beyond the data.

| Dataset | Geometry | KC range | Source (how read) |
|---|---|---|---|
| `triton_d5_heave` (`_lower`, `_upper`) | Triton reaction ring: open-cell annulus, ID/OD 0.82, h/OD 0.18; Re 10³–2·10⁴ | 0.52–6.3 | Oscilla/NREL D5 report Fig. 6 (median, lowest and highest point per KC column; raster read by eye); the lowest points coincide with the full-scale CFD |
| `triton_d5_surge` | the same ring moving in its own plane | 0.79–6.3 | D5 Fig. 8 (median per column) |
| `brown2018_flat_open`, `brown2018_flat_closed` | 30.5 cm disc with / without a 10.2 cm hole; β 2.3·10⁴–3.7·10⁵ | 0.12–7.7 | Brown, Thomson & Rusch (2018), IEEE JOE 43:983, Fig. 9 (raster) |
| `brown2018_miniwec` | 1.5 m flat plates on the miniWEC (field) | ≈ 0.4–0.5 | Brown et al. (2018) Table IV |
| `li2013_plate1` | 0.4 m square plate, t/L = 1/80, rectangular edge; β 2.9·10⁴–1.6·10⁵ | 0.2–1.2 | Li et al. (2013), Ocean Eng. 66:82, Fig. 7 (marker centres extracted from the vector PDF, mean of 6 frequencies) |
| `tao2003_t0104`, `tao2003_t0417`, `tao2003_t1` | disc on a cylinder, t/D = 0.0104, 0.0417, 0.1 (numerical); β = 158 463 | 0.08–0.75 | Tao & Thiagarajan (2003b), Appl. Ocean Res. 25:53, Fig. 3 (raster) |
| `graham1980`, `tao2003_thin` | closed forms Cd = 11.8 KC^−1/3 and 4.0 KC^−1/4 | – | Graham (1980); Tao & Thiagarajan (2003b) Eq. 12–14 |

Cd is referenced to the plate area projected on the motion in every source; the Ca reference
masses differ between datasets (`ca_reference`). Choose the dataset by geometry, not by fitting.
`heave_plate_coefficients(D, cd=..., ca=None, axes=(0, 0, 1), kc_method="instantaneous",
cd_scale=1, elements=None)` returns a ready `coefficients` dict.

**Coefficient groups.** `morisonElement["coefficients"]` may also be a *list* of such dicts, each
with an `elements` list of element indices, so that different element subsets use different laws
or axes (e.g. a heave law on the plan-area elements and a surge law on the side-area elements of
the same ring). **`morisonElement["froudeKrylov"] = 0`** drops the ρV du/dt term of option-1
elements; with `VME > 0` and `ca` this adds only a Ca correction to a body whose excitation comes
from the BEM. Example (the Triton 1:30 ring, `examples/validation/triton/model.py`):

```python
from wecsim.core.heave_plate import heave_plate_coefficients
ring.morisonElement = {
    "option": 1, "cd": cd, "ca": ca, "area": area, "VME": vme, "rgME": rg, "z": z, "froudeKrylov": 0,
    "coefficients": [heave_plate_coefficients(1.21, "triton_d5_heave", axes=(0, 0, 1), elements=range(12)),
                     heave_plate_coefficients(1.21, "triton_d5_surge", axes=(1, 1, 0), elements=range(12, 24))]}
```

## Panel-wise Morison inertia (pywecsim extension)

`body.panelInertia` gives a body **without BEM data** (`bodyClass()` with no h5, `nonHydro`) the
wave inertia loads of the ProteusDS mesh model (manual §6.3.3 and §6.3.5):

* **Froude–Krylov**: the linear incident-wave dynamic pressure integrated over the wetted panels,
  F = −Σ p(c_j) A_j n_j (`froude_krylov="pressure"`, default), or ρ V_j du/dt at the tetrahedron
  centroids (`"volume"`). Hydrostatics stay with the body's constant buoyancy (`volume`).
* **added mass**: each panel and an apex form a tetrahedron (volume V_j, centroid C_j). The fluid
  acceleration part Σ ρ V_j diag(Ca) du/dt(C_j) is applied as excitation; the body-acceleration
  part is a constant body-frame 6×6 matrix — ρ V diag(Ca) in translation, first moments
  Σ ρ V_j C_j in the coupling blocks and the integral of −ρ [r]× diag(Ca) [r]× over the
  tetrahedra (exact tetrahedron second moments) in rotation — rotated with the body and added to
  the body mass by the solver (implicit, no transport delay).

```python
sphere = bodyClass()                         # no BEM data
sphere.mass = 4.3e3; sphere.volume = 4.29; sphere.inertia = [1.7e3] * 3
sphere.centerGravity = [0, 0, -10]
sphere.geometryFile = "geometry/sphere.stl"  # closed mesh, outward normals, about the CG
sphere.panelInertia = {
    "ca": 0.5,                    # body-frame Ca (scalar or [Cax, Cay, Caz])
    "froude_krylov": "pressure",  # 'volume' | 'none'
    "rotation": "full",           # rigid lever arm; 'normal': CI = |C x n|/|C| scaling (ProteusDS Eq. 6.38); 'none'
    "wetted": "instantaneous",    # FK panels below the incident free surface; 'mean': below z = 0
    "apex": "auto",               # CG if fully submerged, else the mean-waterplane point above/below the CG
    "mesh": None,                 # STL path; None = body.geometryFile / body.geometry
}
```

Outputs: `forcePanelInertia` (FK + added-mass excitation, World axes, + = applied; also in
`forceExcitation`) and `forcePanelAddedMass` (−M a; also in `forceAddedMass`).

* `rotation="full"` (default) treats the added mass as rigidly attached fluid: with an
  anisotropic Ca (e.g. `[0, 1, 1]` for a cylinder along x) the pitch added inertia equals strip
  theory, but a body of revolution spinning about its own axis gets a spurious added inertia
  (Ca ρ ∫(x² + y²) dV). `rotation="normal"` scales each tetrahedron's lever arm by
  CI = |C × n|/|C| (ProteusDS Eq. 6.38): the sphere spin inertia vanishes (DSA validation test
  AT063), but the end caps of elongated bodies lose most of their contribution (pitch of a
  L/D = 5 cylinder drops to ~46 % of strip theory, see the validation page). Use `"normal"` for
  near-spherical bodies, `"full"` otherwise. ProteusDS lumps each tetrahedron at its centroid
  (Eq. 6.35, 9/16 instead of 3/5 of the second moment); pywecsim uses the exact moments.
  ProteusDS's normal-projected force variant (Eq. 6.36) is *not* implemented: for a closed convex
  body it gives only one third of ρ V Ca in translation.
* The tetrahedra are built once from the panels wetted at the initial position, so the added mass
  does not follow large draft changes. Surface-piercing bodies get no free-surface (radiation)
  damping or frequency dependence — this is a Morison (small-body, long-wave) model; use BEM data
  when diffraction matters (see the excitation comparison in the validation page).

## Seabed contact (pywecsim extension)

`body.seabedContact` keeps a rigid body from passing through the seabed. It uses penalty normal
contact with Coulomb friction, following the ProteusDS seabed model (ProteusDS 2015 manual
§3.6). It is not a WEC-Sim feature and is off by default. Use it for gravity-based foundations,
bottom-standing WECs, a buoy grounding in a storm, or anchors and clump weights modelled as
bodies.

Every contact point *i* is tested against the seabed surface *z* = *z*_b(*x*, *y*). A contact
point is a mesh panel centroid with its panel area, or a point you supply. Let *d*ᵢ be the
penetration measured along the local upward normal **n**, and *v*ₙ = **v**ᵢ·**n** the normal
velocity of the point. The forces on point *i* are then

$$
\sigma_i = K d_i - (C_1 + C_2 d_i)\, v_n ,\qquad
\mathbf F_{n,i} = A_i \max(\sigma_i, 0)\, \mathbf n ,\qquad
\mathbf F_{t,i} = -\mu \lVert\mathbf F_{n,i}\rVert\, g(\lVert\mathbf v_t\rVert)\, \hat{\mathbf v}_t
$$

with *g* = min(|*v*ₜ|/*v*_dz, 1). This is the Karnopp-style dead-zone law of ProteusDS Eq. 3.26;
`friction='tanh'` gives *g* = tanh(|*v*ₜ|/*v*_dz) instead. The point velocity is
**v**ᵢ = **v**_cg + **ω** × **r**ᵢ. The body receives Σ **F**ᵢ and Σ **r**ᵢ × **F**ᵢ about the CG
as an applied (`'ext'`) force, which is not included in `forceTotal`.

```python
from wecsim.core.seabed import FlatSeabed, PlaneSeabed, GridSeabed

body[0].seabedContact = {
    "stiffness": 2e6,          # K [Pa/m] (per unit contact area); required
    "damping": 5e4,            # C1 [Pa s/m]
    "damping_depth": 0.0,      # C2 [Pa s/m^2] (Hunt-Crossley-like)
    "mu": 0.5,                 # Coulomb friction coefficient
    "vdz": 0.01,               # dead-zone / regularisation velocity [m/s]
    "friction": "deadzone",    # or 'tanh'
    "points": None,            # None: STL panels (body.geometry / geometryFile / 'mesh');
                               # (N,3) body-frame points relative to the CG
    "areas": None,             # areas of the user points (default 1 m^2: K, C1 become N/m, N s/m)
    "max_panels": None,        # merge panels on a voxel grid (total area kept)
    "seabed": None,            # None: flat at -waves.waterDepth; a number z; FlatSeabed(z);
                               # PlaneSeabed.from_angle(z0, slope_deg, direction_deg);
                               # GridSeabed(x, y, z) or a MoorDyn seafloor file path
}
```

| Output (`output.bodies[i].…`) | Shape | Meaning |
|---|---|---|
| `forceSeabedContact` | (nt, 6) | contact wrench on the body (World axes, about the CG) |
| `contactPointsSeabed` | (nt,) | number of points in contact |
| `penetrationSeabed` | (nt,) | largest penetration depth [m] |

* **Bathymetry.** `GridSeabed` interpolates bilinearly on a rectangular grid, and its normal comes
  from the local bilinear patch. Outside the grid it uses the value at the nearest edge. Its file
  format is the MoorDyn-C `SeafloorFile` (`GridSeabed.from_moordyn` / `.to_moordyn`), so a body
  and its MoorDyn lines can share one bathymetry file.
* **Choosing K and the step.** The static penetration is *m g* / (*K A*_contact). The normal
  frequency √(*K A*/*m*) must be resolved by `simu.dt`, i.e. ω dt ≲ 0.5. While sticking, the
  dead-zone friction behaves like a damper with time constant ≈ *v*_dz/(μ g). Fixed-step RK4 is
  unstable for dt > 2.8 *v*_dz/(μ g), and the plugin warns past 2.5. Keep *v*_dz ≥ μ g dt / 2.
* **No true stiction.** Below the slip threshold a body creeps at *v* = *v*_dz *F*/(μ*N*), exactly
  as in ProteusDS ("sticking and viscous friction is neglected"). Make *v*_dz small compared with
  the velocities you care about.
* For the restitution coefficient of a single contact, use
  `wecsim.core.seabed.spring_dashpot_impact(v0, k, c, m, g)`, which is exact and includes the
  no-adhesion clip. `damping_for_restitution(e, k, m)` gives the classical *c* for a target *e*.

Validation is in
[docs/validation/parity/seabed_cables.md](../validation/parity/seabed_cables.md): a sliding and
sticking block on a slope, the stick–slip threshold under a horizontal force, and drop/bounce
restitution.

## Nonlinear hydrodynamics

`nonlinearHydro = 1` (mean free surface) or `2` (instantaneous free surface) replaces the linear
hydrostatic restoring force with pressure integration over the STL panels of `geometryFile` and adds
a nonlinear Froude–Krylov correction to the excitation. Both are sampled every `simu.nonlinearDt`
(default `dt`). With `simu.pressure = 1` the panel pressures are logged in the body output.

!!! warning "WEC-Sim quirk reproduced"
    With `nonlinearHydro = 1` and *regular* waves the Froude–Krylov correction is identically zero
    (the pressure is proportional to a free-surface input that is the constant 0). Use
    `nonlinearHydro = 2` for nonlinear FK in regular waves. Nonlinear hydro is only defined for
    `noWave`, `regular` and `irregular` waves.

## Passive yaw

```python
body[0].yaw["option"] = 1
body[0].yaw["threshold"] = 1.0    # deg
```

The excitation coefficients are re-interpolated (linearly, on the BEM direction grid) at the
relative heading `waves.direction − ψ` whenever the yaw moves by more than `threshold` from the
last interpolation and is not within `threshold` of a BEM direction; otherwise the held coefficients
are reused. Hydrodynamic forces are computed in the yaw-rotated frame and rotated back. The BEM data
must cover the range of relative headings. Validated against `IrrYaw_org.mat` to 1e-10 relative
([Validation](../validation.md)).

## Variable hydrodynamics

Pass several `.h5` files and enable `variableHydro`:

=== "MATLAB (WEC-Sim)"
    ```matlab
    body(1) = bodyClass({'hydroData/d1.h5', 'hydroData/d2.h5', 'hydroData/d3.h5'});
    body(1).variableHydro.option = 1;
    body(1).variableHydro.hydroForceIndexInitial = 2;
    % ...plus a user Simulink block writing Goto 'body1_hydroForceIndex'
    ```
=== "Python (pywecsim)"
    ```python
    b = bodyClass(["hydroData/d1.h5", "hydroData/d2.h5", "hydroData/d3.h5"])
    b.variableHydro["option"] = 1
    b.variableHydro["hydroForceIndexInitial"] = 2
    # replaces the Simulink logic feeding Goto body1_hydroForceIndex:
    b.variableHydro["hydroForceIndexFunction"] = (
        lambda t, disp, vel, prev: 1 if t < 100 else 3)   # 1-based index
    ```

* `hydroForceIndexFunction(t, disp, vel, prevIndex) -> int` gets the body's 6-vector displacement
  and velocity and the index of the last major step; it is evaluated at every solver stage and the
  result is clipped to the number of data sets. Without it the initial index is kept.
* `variableHydro["mass"]`, `["inertia"]` (and `["inertiaProducts"]`) give per-data-set mass
  properties (as in the *Variable_Mass* application). The integrated (Simscape) mass stays that of
  the initial set, as in WEC-Sim.
* With a single h5 file the option is switched off with a warning. Variable hydro works with
  constant-coefficient and convolution radiation only (not state space or FIR).

See [Variable_Hydro/Passive_Yaw](https://github.com/JesseRodriguez/pywecsim/tree/main/examples/applications/Variable_Hydro/Passive_Yaw)
and [Variable_Hydro/Variable_Mass](https://github.com/JesseRodriguez/pywecsim/tree/main/examples/applications/Variable_Hydro/Variable_Mass).

## Second-order excitation (QTFs) and mean drift

* `meanDrift = 1|2|3` adds the mean-drift force stored in the h5 file (control surface, momentum
  conservation, pressure integration).
* `QTFs = 1` uses the full difference-frequency QTF, `QTFs = 2` Newman's approximation; sum-frequency
  QTFs are added in both cases. The QTF must be in the h5 file (WAMIT/NEMOH via BEMIO; Capytaine does
  not produce QTFs, see [BEM](../bem/index.md)). When QTFs are on, `meanDrift` is switched off
  automatically (the slow-drift force already contains it).
* As in WEC-Sim, the QTF forces are pre-computed on a **hard-coded 0.1 s time grid** regardless of
  `simu.dt` and looked up by nearest sample at run time, then rotated with the body and ramped.

See the [Mean_Drift application](https://github.com/JesseRodriguez/pywecsim/tree/main/examples/applications/Mean_Drift).

## Body-to-body interactions

`simu.b2b = 1` uses the full 6N×6N added-mass, damping and IRF matrices of a multi-body h5 file,
so the radiation force on each body depends on the motion of all hydro bodies (the added-mass
lumping still only touches the body's own diagonal block). See
[Body-to-Body_Interactions](https://github.com/JesseRodriguez/pywecsim/tree/main/examples/applications/Body-to-Body_Interactions).

## Large horizontal displacements

`largeXYDisplacement["option"] = 1` adds the phase `−k (x cos β + y sin β)` to the excitation, where
`(x, y)` is the CG displacement from the BEM CG, so the incident wave seen by a drifting body is
shifted correctly.

## Initial displacement

`body.initial` offsets the starting pose: the CG starts at `centerGravity + initial["displacement"]`
with orientation `axisAngle(initial["axis"], initial["angle"])` (angle in radians).

```python
body[0].initial["displacement"] = [0.0, 0.0, -0.5]   # start 0.5 m low (free decay)
```

The hydrostatic restoring force is measured from the BEM CG, so an initial displacement produces a
restoring force from t = 0 (that is how the *Free_Decay* application works). Constraints and PTOs
attached to a displaced body usually need the same `initial["displacement"]` (WEC-Sim's
`setInitDisp`).

For a rotation about a point other than the CG, use `setInitDisp(relCoord, axisAngleList,
addLinDisp)` as in WEC-Sim's `bodyClass.m`. `relCoord` is the CG relative to the rotation point,
and the rows of `axisAngleList` are `[ax, ay, az, angle]` (angle in radians), applied in order.
It sets `initial["displacement"] = R·relCoord − relCoord + addLinDisp` and the net
`initial["axis"]`/`initial["angle"]` of `R`:

```python
# pitch the body 10 deg about a hinge 2 m below the CG
body[0].setInitDisp([0, 0, 2.0], [[0, 1, 0, np.deg2rad(10)]], [0, 0, 0])
```

`constraintClass`, `ptoClass` and `mooringClass` have the same method.

## Flexible bodies (generalized body modes)

If the h5 file has `dof > 6` for a body (WEC-Sim "Flex Body"), the extra modes become continuous
states `q` with `M_ff q̈ = F_gbm − K q − C q̇`, where `M_ff = A_gbm,gbm + gbm.mass` and `K`, `C` come
from the h5 `gbm` group. The rigid 6 DOF couple to the modes through radiation, added mass,
restoring and drag. `linearDamping` and `quadDrag` are padded to `dof × dof`. Restrictions: no
`simu.b2b` and no state-space radiation. See
[Generalized_Body_Modes](https://github.com/JesseRodriguez/pywecsim/tree/main/examples/applications/Generalized_Body_Modes).

## Related

* [Constraints & PTOs](constraints-ptos.md) — how bodies are connected
* [Outputs](outputs.md) — `output.bodies[i]` signals and the sign convention of logged forces
* [Theory](../theory/index.md) — equations of motion
