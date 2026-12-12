# Cables

`cableClass` models WEC-Sim's cable block (`WECSim_Lib_Cables.slx`): a tension-only elastic line
between two joint frames. Internally it is a *Translational PTO Actuation Force* joint between two
small, neutrally buoyant "drag bodies", one rigidly attached to each end.

## Creating a cable

The cable's two ends are the frames of two constraints (or PTOs). The cable connects to them like a
body: the constraint at one end has the cable as its follower, the one at the other end has it as
its base.

=== "MATLAB (WEC-Sim)"
    ```matlab
    constraint(2) = constraintClass('Mooring');           % at the anchor
    constraint(2).location = [0 0 -20];
    constraint(3) = constraintClass('Body');              % at the body
    constraint(3).location = [0 0 -10];
    cable(1) = cableClass('Cable', 'constraint(2)', 'constraint(3)');
    cable(1).stiffness = 1e5;
    cable(1).damping = 2e4;
    % + .slx wiring: World -> constraint(2) -> Cable -> constraint(3) -> body(1)
    ```
=== "Python (pywecsim)"
    ```python
    import numpy as np
    from wecsim import constraintClass, wecSim
    from wecsim.objects.cable import cableClass

    bottom = constraintClass("Cable_Bottom", "Spherical", base="world"); bottom.location = [0, 0, -20]
    top = constraintClass("Cable_Top", "Spherical", follower=1);         top.location = [0, 0, -10]

    cab = cableClass("Cable", bottom, top)      # base end, follower end
    cab.stiffness, cab.damping = 1e5, 2e4
    cab.quadDrag["cd"] = np.array([1.0, 1, 1, 0, 0, 0])
    cab.quadDrag["area"] = np.array([0.1, 0.1, 0.1, 0, 0, 0])

    bottom.follower = cab      # world -> bottom -> cable (B port, base drag body)
    top.base = cab             # cable (F port, follower drag body) -> top -> body 1

    output = wecSim(simu, waves, body, [bottom, top], pto, cable=[cab])
    output.cables[0].forceActuation[:, 2]       # cable tension (<= 0: pulls)
    ```

`cableClass(name, base, follower)` takes the constraint/PTO **objects** (or dicts with a
`location`) whose frames the cable's B and F ports connect to; their `location` sets the two end
points. A constraint whose `follower` is the cable attaches to the base drag body (cable B port); one
whose `base` is the cable attaches to the follower drag body (F port). The string form
`"cable(1)"` is also accepted as `base`/`follower`. Pass all cables with `wecSim(..., cable=[...])`.
When you run an unmodified case the `.slx` wiring is applied automatically.

## Property reference

| Property | Default | Units | Description |
|---|---|---|---|
| `stiffness` | `0.0` | N/m | Line stiffness `k` |
| `damping` | `0.0` | N/(m/s) | Line damping `c` |
| `cableLength` | `0.0` (→ computed) | m | Unstretched length |
| `preTension` | `0.0` | N | Alternative to `cableLength` |
| `mass` | `1.0` | kg | Mass of *each* drag body |
| `inertia` | `[1, 1, 1]` | kg·m² | Drag-body inertia |
| `inertiaProducts` | `[0, 0, 0]` | kg·m² | Drag-body products of inertia |
| `quadDrag` | `{"area": zeros(6), "drag": zeros((6,6)), "cd": zeros(6)}` | – | Drag-body quadratic drag (`drag`, or `diag(½ ρ cd·area)`) |
| `linearDamping` | `zeros(6)` | – | Drag-body linear damping (vector → diagonal matrix) |
| `location` | `[999, 999, 999]` (→ midpoint) | m | Joint location; unset = halfway between the end points |
| `orientation` | `{"z": [0,0,1], "y": [0,1,0]}` | – | Joint axis (`z`) |
| `initial` | `{"displacement": [0,0,0], "axis": [0,1,0], "angle": 0}` | – | Initial offset of the drag bodies |
| `paraview`, `viz` | `1`, `{"color": [1,0,0.5], "opacity": 1}` | – | Visualisation only |

## Pre-processing (as `initializeWecSim.m`)

* The drag bodies sit at the base / follower `location` (`centerGravity = centerBuoyancy`), with
  `volume = mass / ρ` (neutrally buoyant).
* Initial length `L0 = |base.location − follower.location|`.
* Length/pretension: if neither is given, `cableLength = L0`; if only `preTension`,
  `cableLength = L0 − preTension/stiffness`; if only `cableLength`,
  `preTension = stiffness·(L0 − cableLength)` (0 if negative). Giving both raises
  "System overdefined".

## Tension law (`calcCableTens.m`)

With `q` the joint coordinate (follower relative to base along `orientation.z`) and
`s = |q + L0|`:

```
T = 0                                   if s <= cableLength      (slack)
T = −stiffness·(s − cableLength) − damping·q̇   otherwise
```

`T` is the actuation force on the follower drag body. Because the line only pulls, a slack cable
never pushes.

## Outputs

`output.cables[i]` holds `position`, `velocity`, `acceleration`, `forceTotal`, `forceActuation`,
`forceConstraint` (N×6, joint layout as for PTOs, see [Outputs](outputs.md)).

!!! note
    WEC-Sim's cable block has no dynamics of its own beyond the two drag bodies; for line dynamics,
    use [MoorDyn](moorings.md#moordyn).
