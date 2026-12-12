# OWC / OrificeModel

Moon-pool OWC (WAMIT test17a, cylinder with a moon-pool, 1 generalized body mode = moon-pool
"piston") in irregular PM waves (Hs = 1 m, Tp = 4 s), Floating (3DOF) constraint. The air
chamber is vented through an orifice; the orifice pressure drop acts on the hull.

| Simulink (`OWC_GBM.slx`) | Python |
|---|---|
| de-linked `Flex Body`/FlexibleBody: MATLAB Function `dPOrifice(A1, A2, resp=v_gbm, C, rhoAir, thresh)` -> `[F_ext, Comp, dP, q, Pow]` -> To Workspace `orificeData` | `orifice.dPOrifice`, `orifice.OrificePlugin` (logs `output.bodies(1).orificeData`) |
| `Piston Force = gStiffness*x + gDamping*v - F_ext` -> Structure: added to the hull's Fz (External Force, World), not in forceTotal | plugin force category `'ext'` on body 1 (z) |
| Add `--++` -> `acceleration = mass_ff_inv*(Exc - gK x - gC v + F_ext)` (Response_Flex.acc, logged and fed back through the 1e-7 s transport delay into the added-mass force); GBM state-space input is `mass_ff_inv*Exc` only | `GBMPlugin.extra_acc_force` (new hook in core/advanced.py, used only by this app) |
| `lpf50 = tf(...)`, `LPF50` (input file, not used by the model) | `wecsim.lti` (`tf`, transfer matrices) + translator support |
| `mcrOrifice.mat` (A2 x waves.period, 16 cases) + userDefinedFunctions.m medians / per-period dP & Q plots / normalized power contour | `run.py` (parallel, divergent cases caught and reported) |

**Status / validation.** The ported block reproduces the MATLAB function exactly (sign of dP
and q always agree; Comp flag from Mach number). With the two larger orifices (r = 3-4 cm)
the runs are stable (7 of 16 MCR cases). **Gap:** with the small orifices (r = 1-2 cm, incl.
the input-file default A2 = pi*0.01^2) the model diverges in pywecsim: the piston force
(~1.2e5 N/(m/s)^2 * v_gbm^2) on the 589 kg hull is fed back to the moon-pool mode only through
the hydrodynamic coupling and the transport-delayed added-mass loop, which becomes unstable;
the divergence time grows as dt shrinks (5 s at dt=2 ms, 14 s at 0.5 ms), so it is numerical
stiffness that WEC-Sim's implicit `ode23t` handles, while pywecsim's ode23t (scipy Radau over
major-step-buffered delays) fails, so `ode4` at simu.dt is used. There are no stored WEC-Sim
results for this app, so the stable cases are only checked for physical consistency.
