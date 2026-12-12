# Controls / ReactiveWithPTO

10 m sphere in heave, regular wave H = 2.5 m, T = 9.6664 s, `ode45`. A reactive (PI) controller
`F_ctrl = −Kp v − Ki x` (Kp = 3.8e5, Ki = −1.52e5) commands a PTO-Sim **Simple Direct Drive PTO**
(gear ratio 100, Kt = 7.186 N m/A, J = 2 kg m², b = 1 N m s, R = 0.483 Ω, L = 5.223 mH). The
example shows that the gains maximising *mechanical* power circulate a large reactive power
through the winding resistance, so the electrical power is much smaller than the ideal
controller power.

Simple DD PTO (library XML): `velocity = N v`, `genForce = 1/(L/R s + 1)[F_ctrl/N]`,
`inertiaForce = −J d(velocity)/dt` (Simulink Derivative block), `fricForce = −b·velocity`,
`Force = N (inertia + fric + gen)`, `current = genForce/Kt`, `voltage = Kt·velocity`,
`elecPower = voltage·current + R·current²`.

| Simulink (`reactiveWithPTO.slx`, 'PI Controller + DD PTO') | Python (`wecsim.ptosim.chains.reactive_dd_diagram`) |
|---|---|
| 'controller': BusSelector velocity/position → Selector(3) → Gains `−Kp`, `−Ki` → Sum | `BusSelector`, `Fcn` |
| `controller1_out` (force, power = F_ctrl·v) | probes `controlForce`, `controlPower` |
| Simple Direct Drive PTO `ptoSim(1)` (Control Force, Velocity → Force) | `SimpleDirectDrivePTO` |
| Force → Translational PTO Actuation Force | `pto.force` |
| `userDefinedFunctions.m`: velocity, torque, current, voltage, I²R, electrical power, mean-power and capture-width bar charts | `figures/*.png`, printed `mean*Power` values |

**Validation**: identities `absPower = (inertia + friction + gen)·velocity` and
`elecPower = genForce·velocity + I²R` at every step; actuation force = `N·force`; the mean
mechanical (drivetrain) power agrees with the ideal controller power within a few % (the
winding lag L/R = 11 ms ≪ T), and the mean electrical power is less negative than the mechanical
power by the mean I²R losses.

`python run.py` (200 s) or `--short` (40 s, ramp 10 s).
