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
