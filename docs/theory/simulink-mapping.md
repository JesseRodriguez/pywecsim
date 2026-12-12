# How pywecsim maps WEC-Sim's Simulink library

WEC-Sim's physics lives in Simulink libraries (`source/lib/WEC-Sim/*.slx`): block diagrams,
MATLAB Function blocks and Simscape Multibody joints. To re-implement them, every library was
unzipped and its XML read block by block, covering parameters, port connections, sample times,
MATLAB Function bodies and variant conditions. This page summarises that specification and
names the pywecsim code that implements each part. The full working notes are in the
repository's engineering docs.

## The non-obvious mechanics (read this first)

1. **Gravity is not applied by Simscape** (`GravityVector = [0 0 0]`). WEC-Sim adds gravity and
   buoyancy itself, inside the restoring force.
2. **Force-bus sign convention:** `F_total = F_exc − F_rad − F_am − F_rest − F_MV − F_LD` (Sum
   block `"+-----"`). Every logged component except excitation is a reaction. PTO, constraint,
   mooring and cable forces are applied by other blocks.
3. **Added-mass algebraic loop:** part of \(A\) is lumped into the body inertia
   (`adjMassFactor = 2`), and the rest multiplies the acceleration through a **1e-7 s Transport
   Delay** ([Theory](index.md#added-mass-and-the-algebraic-loop)).
4. **Ramp** \(R(t) = \tfrac12(1-\cos\pi t/T_r)\) multiplies linear excitation, nonlinear FK and
   second-order forces. Radiation, restoring and drag are not ramped. Morison and current forces
   carry their own copy of the ramp.
5. **Convolution integral** runs in a discrete block at `cicDt` and is **pchip-extrapolated**
   between major steps.
6. **Sub-rates:** Morison forces (wave variants) at `morisonDt`, and nonlinear hydro at
   `nonlinearDt`, are held as zero-order holds over Runge–Kutta stages.
7. **Body states:** `position(4:6)` are **Z-Y-X Tait–Bryan angles** of \(R = R_z(\psi)R_y(\theta)R_x(\phi)\)
   (despite the "XYZ" name of `quaternion2EulXYZ`). Velocities and accelerations are world-frame
   quantities at the CG.
8. **Constraint/PTO frames** use `location + initial.displacement` and
   `orientation.rotationMatrix`. Rotational joints add a +90° rotation about X, so the joint axis
   is −Y of the orientation frame. The output is sign-flipped back into WEC-Sim "pitch". As a
   consequence the **Rotational PTO's `equilibriumPosition` acts with the opposite sign, in
   degrees**.
9. **PTO power** `powerInternalMechanics = F_internal · v_joint` is **negative when power is
   absorbed**.

## Block → module map

| WEC-Sim library / file | pywecsim |
|---|---|
| Global Reference Frame (Clock, world, no gravity) | `core.solver.WecSimModel`, `core.integrators` |
| Rigid Body (Hydrodynamic / Drag / Flex body variants) | `core.hydro` (excitation, radiation), `core.solver.BodyModel` |
| Morison, nonlinear hydro, yaw, full-directional, QTF, Flex Body subsystems | `core.advanced` plugins, `core.qtf` |
| Constraints and PTOs libraries (Simscape joints) | `core.multibody.MultibodySystem` (tree + cut joints), `objects.connections` |
| Moorings library | `mooring` (`MooringMatrixModel`, `MooringLookupTableModel`, `NonlinearStaticMooringModel`, `MoorDynModel`) |
| Cables library | `objects.cable` + drag bodies in the solver |
| PTO-Sim library | `ptosim` blocks + `PTOSimDiagram` |
| MOST_Lib (wind turbine) | `most.model.WindTurbinePlugin` |
| To Workspace + `postProcessWecSim.m` + `responseClass.m` | `core.postprocess`, `io.response.responseClass` |
| `initializeWecSim.m` | `run.initialize` |

## Variant selection

`initializeWecSim.m` sets variant variables that select subsystems inside the body block. In
pywecsim these are branches in `BodyModel`/`WecSimModel` or automatically created plugins:

| Simulink variant | Condition | pywecsim |
|---|---|---|
| Hydrodynamic Body / Drag Body | `body.nonHydro == 0 / > 0` | `BodyModel.hydro` |
| `radiation_option` 1 / 2 / 3 / 4 | noWave/regular → 1; else `stateSpace` → 3; `FIR` → 4; else 2 | `WecSimModel.rad_mode` = `constant` / `convolution` / `statespace` / `fir` |
| no wave / regular / irregular / full-dir / user-defined excitation | `waves.typeNum` ranges 0–9 / 10–19 / 20–29 / 35–39 / ≥ 40 | `core.hydro.Excitation`, `FullDirExcitationPlugin` |
| `…Yaw` excitation variants | `body.yaw.option == 1` | `YawExcitationPlugin` + yaw transforms in the solver |
| linear / nonlinear hydro, mean / instantaneous FS | `nonlinearHydro` 0 / 1 / 2 | `NonlinearHydroPlugin` |
| Morison on/off | `morisonElement.option` ∈ {1, 2} | `MorisonPlugin` |
| second-order excitation | `QTFs > 0` | `QTFPlugin` (+ `core.qtf` pre-processing) |
| B2B | `simu.b2b` | 6N×6N added mass/damping/IRF in `WecSimModel` |
| variable hydro | `variableHydro.option` | `BodyModel.select`, `ConvolutionSurface`, `hydroForceIndexFunction` |
| Flex Body | `dof > 6` | `GBMPlugin` |

## Sample times inside the body block

| Subsystem | Simulink sample time | pywecsim |
|---|---|---|
| excitation, constant/state-space radiation, linear restoring, drag, damping, yaw transforms | continuous | evaluated at every RK stage |
| convolution integral (`convolutionIntegralInterp`) | `cicDt`, output extrapolated by `extrapFrad` | discrete update in `major_update`, pchip in between (`simu.cicExtrapolation`) |
| FIR filter | `cicDt` with Rate Transitions | discrete, held |
| Morison (regular/irregular variants) | `morisonDt` | `MorisonPlugin`, ZOH |
| Morison (no-wave variant) | continuous | continuous |
| nonlinear elevation, restoring, FK | `nonlinearDt` | `NonlinearHydroPlugin`, ZOH |
| To Workspace | `dtOut` | logging decimation |

## Constraints

Both sides of a joint are built from the same offset, `T(location + initial.displacement)`
followed by `R(rotationMatrix)` (plus `Rx(+90°)` for revolute/planar joints), so every joint
coordinate is 0 at t = 0. Reported wrenches are **base on follower, resolved in the base frame**.

| Block | Simscape joint | Free DOFs | pywecsim primitives |
|---|---|---|---|
| Fixed | Weld | – | `[]` |
| Floating (3DOF) | Planar after +90° X | surge, heave, pitch | `P(x) P(z) R(y)` |
| Floating (6DOF) | Bushing | all | `P(x) P(y) P(z) S` |
| Translational | Prismatic along `orientation.z` | heave | `P(z)` |
| Rotational | Revolute after +90° X | pitch about `orientation.y` | `R(y)` |
| Spherical | Spherical | 3 rotations | `S` |

## PTOs

| Block | Law (Simscape joint internal mechanics) |
|---|---|
| Translational PTO | \(F = -k(q - q_{eq}) - c\dot q\); `pretension` sets \(q_{eq} = -\text{pretension}/k\) |
| Rotational PTO | \(\tau = -k(\theta + q_{eq,\mathrm{rad}}) - c\,\omega\) in WEC-Sim's pitch sign; `equilibriumPosition` and limits in **degrees** |
| Spherical PTO | isotropic rotational spring/damper about the axis-angle of the relative rotation |
| … Actuation Force / Torque | the Simulink input force is added on top (pywecsim: `pto.controller` or a plugin `'joint'` force) |
| … Actuation Motion | joint position/velocity/acceleration prescribed (pywecsim: `pto.motion`); enforced as extra constraint rows with Baumgarte stabilisation, the required force is logged as `forceActuation` |
| Universal PTO | revolutes about `x` then `y`; per-axis spring/damper in N·m/deg and N·m/(deg/s) |
| hard stops | joint limits with stiffness, damping and transition width; pywecsim ramps the coefficients with a smooth step |

Logged PTO signals: `forceInternalMechanics = forceTotal − forceConstraint − forceActuation`,
`powerInternalMechanics = forceInternalMechanics .* velocity`.

!!! note "Port-side quirk"
    In the *Translational PTO* library block, port F (follower) is on the left and B (base) on
    the right. Every other two-port block has B on the left. The `.slx` reader handles this with
    a per-block port table.

## Moorings and cables

| Block | Model | pywecsim |
|---|---|---|
| MooringMatrix | \(F = -K(x_m - [\text{loc}, 0,0,0]) - C v_m + \text{preTension}\) at the body-fixed mooring point | `mooring.matrix.MooringMatrixModel` |
| MooringLookupTable | 6-D `Lookup_n-D` (linear) of the six force components | `MooringLookupTableModel` |
| MooringNLStatic | catenary per line, `fminsearch` on fairlead \([H, V]\) warm-started from a Memory block | `mooring.nlstatic` (exact `fminsearch` port; numba version for MOST) |
| MoorDynConnection + Caller | one MoorDyn instance, called once per `dt` in a triggered subsystem, forces held | `mooring.moordyn_coupling.MoorDynCoupler` |
| Cable | Translational PTO Actuation Force between two neutrally buoyant drag bodies, slack when shorter than `cableLength` | `objects.cable` + solver |

## Outputs and post-processing

`To Workspace` blocks sample major-step values at `dtOut`. `postProcessWecSim.m` splits the
signal matrices into `responseClass` fields and corrects `forceAddedMass`/`forceTotal` for the
lumped added mass (with the translational quirk described in
[Outputs](../user-guide/outputs.md#added-mass-force-quirk)). The wave elevation is not a Simulink
signal: `waveClass` computes it analytically. pywecsim's `core.postprocess.build_output` follows
the same rules.

## Solver and initial conditions

`simu.loadSimMechModel` sets `Solver = simu.solver`, `FixedStep = MaxStep = dt`,
`ZeroCrossControl = DisableAll`. The reference is **ode4**. All joint states start at zero
unless an extension target is set. Bodies start at rest at
`centerGravity + initial.displacement`. Radiation histories, state-space states, FIR taps and
transport-delay outputs start at zero.

## Ambiguities

These behaviours cannot be determined from the library XML alone. pywecsim's choice is noted for
each:

| # | Ambiguity | pywecsim |
|---|---|---|
| 1 | Transport-delay start-up during the first two steps | buffer seeded with zeros; the ramp suppresses the difference |
| 2 | Rate Transition semantics when `cicDt` or `morisonDt` ≠ `dt` (single- vs multitasking) | sample-and-hold at the slower rate |
| 3 | Simscape `ProductsOfInertia` order `[Iyz Izx Ixy]` vs WEC-Sim's `[Ixy Ixz Iyz]` | irrelevant for the validated (symmetric) bodies |
| 4 | Simscape hard-stop smoothing law and damper sign | smooth-step ramp of stiffness and damping over the transition width |
| 5 | Mixed Euler conventions (Z-Y-X for outputs, `Rx·Ry·Rz` for yaw/QTF transforms, transposed for Morison, fixed-axis rotation for nonlinear hydro) | each reproduced where WEC-Sim uses it; they agree to first order |
| 6 | `startTime > 0`: the convolution's initial time history is not shifted | reproduced (harmless for `startTime = 0`) |
| 7 | MATLAB Threefry seeding | exact for the recorded draws only (see [Waves](../user-guide/waves.md#random-phases)) |
