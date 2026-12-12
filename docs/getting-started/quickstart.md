# 5-minute quick start

This page simulates WEC-Sim's flagship example, the **RM3 two-body point absorber**: a float
sliding on a spar with a linear damper PTO between them. It then looks at the results and runs
the same case straight from WEC-Sim's MATLAB files.

!!! abstract "Prerequisites"
    Install pywecsim and fetch the reference data, which provides `rm3.h5` (see
    [Installation](installation.md#reference-data)). The snippets below run from
    `$PYWECSIM_REF/WEC-Sim/examples/RM3`, so relative paths such as `hydroData/rm3.h5`
    resolve.

## 1. Write the input in Python

A pywecsim input script reads like a `wecSimInputFile.m`. The one structural difference is that
the Simulink wiring (which block, connected to which bodies) becomes attributes of the
constraint/PTO objects: `type`, `base` and `follower`.

```python title="rm3_regular.py"
from wecsim import (simulationClass, waveClass, bodyClass,
                    constraintClass, ptoClass, wecSim)

# Simulation settings (simulationClass)
simu = simulationClass()
simu.endTime = 200        # s
simu.rampTime = 100       # s, excitation ramp
simu.dt = 0.1             # s, fixed step (ode4 by default)

# Waves (waveClass)
waves = waveClass("regular")
waves.height = 2.5        # m
waves.period = 8          # s

# Bodies (bodyClass): body[0] is WEC-Sim's body(1)
body = [bodyClass("hydroData/rm3.h5"), bodyClass("hydroData/rm3.h5")]
body[0].mass = "equilibrium"                       # float
body[0].inertia = [20907301, 21306090.66, 37085481.11]
body[1].mass = "equilibrium"                       # spar / plate
body[1].inertia = [94419614.57, 94407091.24, 28542224.82]

# Constraint and PTO: type = Simulink block, base/follower = ports B/F
# (1-based body numbers, as in WEC-Sim, or the body objects themselves)
constraint = [constraintClass("Constraint1", "Floating (3DOF)", base="world", follower=2)]
constraint[0].location = [0, 0, 0]
pto = [ptoClass("PTO1", "Translational PTO", base=2, follower=1)]
pto[0].location = [0, 0, 0]
pto[0].damping = 1.2e6    # N/(m/s)
pto[0].stiffness = 0

output = wecSim(simu, waves, body, constraint, pto)
```

```text
pywecsim pre-processing: 0.01 s
pywecsim simulation: 1.52 s (2001 steps)
```

## 2. Look at the results

`output` is a [`responseClass`](../user-guide/outputs.md) with WEC-Sim's field names. Each
body, PTO and constraint is a dict-like struct of `[Nt × 6]` arrays.

```python
import numpy as np

flt = output.bodies[0]                 # WEC-Sim: output.bodies(1)
print(flt.name, flt.position.shape)    # 'float' (2001, 6)
heave = flt.position[:, 2] - flt.position[0, 2]

p = output.ptos[0]
half = len(p.time) // 2
# powerInternalMechanics is negative when power is absorbed (WEC-Sim convention)
print("mean absorbed power: %.1f kW" % (-p.powerInternalMechanics[half:, 2].mean() / 1e3))
# -> mean absorbed power: 276.1 kW

output.plotResponse(1, 3)              # body 1, DOF 3 (heave): 1-based, like WEC-Sim
output.plotForces(1, 3)
```

Save the results for MATLAB, HDF5 or text tools:

```python
output.save_mat("rm3_output.mat")      # struct `output`, same layout as WEC-Sim's *_org.mat
output.save_h5("rm3_output.h5")
output.writeText("output")             # WEC-Sim's ASCII files (body1_float.txt, ...)
```

## 3. Irregular waves, state space, a different solver

Everything is a property, exactly as in WEC-Sim:

```python
waves = waveClass("irregular")
waves.height = 2.5; waves.period = 8
waves.spectrumType = "JS"; waves.gamma = 3.3
waves.phaseSeed = 1            # MATLAB-identical phases (see the Waves guide)

simu.stateSpace = 1            # radiation by state-space realisation instead of convolution
simu.cicEndTime = 20           # length of the convolution kernel when stateSpace = 0
simu.solver = "ode45"          # variable step (scipy RK45), output every simu.dtOut
output = wecSim(simu, waves, body, constraint, pto)
```

## 4. Run an unmodified WEC-Sim case

With no Python input at all, point pywecsim at a WEC-Sim case folder (`wecSimInputFile.m` plus
the Simulink `.slx`):

=== "Command line"

    ```bash
    pywecsim run $PYWECSIM_REF/WEC-Sim/examples/RM3 --plot --save rm3.mat
    ```

=== "Python"

    ```python
    from wecsim import run_case
    output = run_case("path/to/WEC-Sim/examples/RM3")      # translate .m, read .slx, run
    ```

=== "Python (inspect first)"

    ```python
    from wecsim.io import load_wecsim_case
    from wecsim import wecSim

    case = load_wecsim_case("path/to/WEC-Sim/examples/RM3")
    print(case["pto"][0].type, case["pto"][0].base, case["pto"][0].follower)
    # Translational PTO  2  1     <- read from RM3.slx
    case["simu"].endTime = 100     # tweak anything before running
    output = wecSim(case["simu"], case["waves"], case["body"],
                    case["constraint"], case["pto"], case["mooring"])
    ```

`pywecsim translate wecSimInputFile.m -o rm3.py` converts the MATLAB input into an equivalent
Python script that you can edit (see [CLI](cli.md)).

## 5. No `.h5` file? Make one without WAMIT

```bash
pip install "pywecsim[bem]"
pywecsim bem examples/bem/rm3.yaml --h5     # STL -> Capytaine -> BEMIO -> rm3.h5
```

See the [BEM guide](../bem/index.md).

## Next steps

- Work through the [tutorials](../tutorials/index.md): executed notebooks from quick start to plugins.
- Look up every property in the [user guide](../user-guide/index.md).
- Coming from MATLAB? Read [Migrating from WEC-Sim](../migrating/index.md).
