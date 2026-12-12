# OWC / FloatingOWC — floating spar-buoy OWC, rigid-body approach

Port of `WEC-Sim_Applications/OWC/FloatingOWC` (Shabara, Grasberger, Leon-Quiroga; CCTA 2025).

## Physics
* `body(1)`: spar floater, Floating (6DOF), moored by MoorDyn (`Mooring/lines.txt`: 3 anchor
  chains, 3 clump weights, 3 buoys, 9 lines, 80 m depth).
* `body(2)`: the water column inside the spar, modelled as a rigid piston (4.49e6 kg), connected
  to the floater by `pto(1)` = *Translational PTO Actuation Force* (base body 1, follower body 2,
  stiffness = damping = 0). Its only load is the air-chamber pressure force `-Ae*deltaP`.
* User `PTO` subsystem: adiabatic air chamber (states `deltaP`), Wells turbine with dimensionless
  performance curves (`fittingFunctions.m`: psi -> phi, Pi, eta; `fitCurves.m`), turbine inertia
  (state `vTurb`, IC 150 rad/s), "optimal" generator torque law `u = min(a*w^(b-1), TurbMax)`
  (a = 2e-4, b = 3) and an overspeed safe mode (turbine curves zeroed above `omegaMax` = 350 rad/s).
* Regular waves H = 4.5 m, T = 11.2 s, ramp 50 s, end 500 s, `ode45` (variable step).

## Simulink -> Python mapping (`owc_pto.py`, block SIDs of OWC_rigid.slx)

| Simulink block | Python |
|---|---|
| From `disp2`/`vel2` + Selector(3) [954, 955], `Add '-+'` with `body(2).centerGravity(3)` [834] | `xOWC = ctx.disp[1,2] - cg2`, `vOWC = ctx.vel[1,2]` |
| From `disp1`/`vel1`, `Add1`/`Add2` [835, 836] -> Terminators | not used (as in the model) |
| `Integrator3` [847] (IC 150) | continuous plugin state `vTurb` |
| MATLAB Function `uCalc` [848] | `u = min(control(1)*vTurb^(control(2)-1), TurbMax)` |
| Subsystem [861] air chamber, `Integrator1` [881] (IC 0) | continuous plugin state `deltaP`, `dp/dt = -(p0+dp)*gamma/(Vo-Ae*xOWC) * (-Ae*vOWC + dp*Dr/(kappa*vTurb)/rho_ch)` |
| Subsystem2 [890] Wells turbine (Max, Products, Squares) | `rhoM = max(rho_air, rho_c)`, `psi = dp/(rhoM w^2 Dr^2)`, `tTurb = Dr^5 rhoM Pi w^2`, `wTurb = phi rhoM w Dr^3`, `dw/dt = (tTurb-u)/iTurb` |
| MATLAB Function1 `fitCurves` [912] | `fit_curves` (clip + linear `interp1`), safe mode, `phi*sign(psi)` |
| To Workspace `P_pneumatic` [926], `P_turb` [927], `eta_turb`, `x`, `u` | `plugin.log` (`P_pneumatic = dp*wTurb/rho_c`, `P_turb = u*vTurb`, ...) |
| Product `-Ae*deltaP` [845] -> Rate Transition4 [850] -> `pto(1)` actuation | `forces()` yields `(pto, 'joint', [-Ae*deltaP])` (logged in `output.ptos(1).forceActuation`) |
| Rate Transition1 [956], Rate Transition4 [850] | pass-through: both have `OutPortSampleTimeOpt = 'Inherit'` (the `controlTimestep` field is inactive) and continuous input/output, so there is no 5 s hold |
| `genPower.m` (userDefinedFunctions.m) | `gen_power` (its `PgenRated` argument is unused, as in MATLAB) |
| MoorDyn library block | built-in MoorDyn coupling (`moordyn` package), input copied to a temp dir |

## Validation (`main()` asserts)
* Port consistency: logged `forceActuation` == `-Ae*deltaP`; `xOWC` == body-2 heave; early
  turbine spin-down matches the closed form `w = 1/(1/150 + a t/I)` (dp ~ 0); an independent
  re-integration of the two PTO ODEs (tight-tolerance solve_ivp, driven by the logged water-column
  motion) agrees to 5e-6 (deltaP) and 3e-6 (vTurb) relative.
* Physics: turbine flow has the sign of `deltaP`; `P_pneumatic >= 0`; `deltaP` is in phase with
  the column velocity (corr 0.98, chamber acts as a damper); `0 < vTurb <= omegaMax`
  (120–280 rad/s); `u <= TurbMax`; Wells torque >= 0; shaft power <= pneumatic power at every
  step; mean powers (after the ramp, 500 s run) P_pneumatic 7.64 kW >= turbine shaft 4.06 kW,
  P_turb (= u w) 3.91 kW >= P_gen 2.92 kW; P_gen max 3.2 kW < rated 30 kW.
* Reference: no MATLAB result is stored with the app (`Mooring/*.out` are git-ignored files
  written by pywecsim runs, not MATLAB outputs). The Scope axis limits saved in the .slx are
  consistent: turbine speed scope 111–291 rad/s (here 120–280), Pi scope max 0.0036 (here
  0.0032), x/vOWC scope ±1 (here ±0.75 m / ±0.4 m/s), PTO force scope ±117 kN (here ±87 kN).

## Known gaps / notes
* The chamber outflow uses `Dr/(kappa*vTurb)` while the turbine flow uses `phi ~ kappa*psi`
  (i.e. `kappa*Dr/vTurb`); the two differ by `1/kappa^2 = 1.66`, so the compression power
  `Ae*dp*vOWC` (12.7 kW) exceeds `P_pneumatic` (7.6 kW) by that factor. This is in the original
  model and is ported as is. The chamber also uses the *absolute* water-column heave, not the
  heave relative to the floater.
* The MoorDyn initial-condition solve of `lines.txt` does not converge (MoorDyn log: remaining
  error 2.1 m/s^2; chains EA = 1.5e6 N with 36 t clumps), so the clumps settle during the first
  seconds (line 1-3 tensions peak at ~1.5 MN at t = 4.3 s, then ~185 kN). This is a property of
  the input file (not of the port), so the same transient is expected with MATLAB+MoorDyn.
* `short=True` runs 60 s (~16 s wall); the full 500 s run takes ~2 min.
