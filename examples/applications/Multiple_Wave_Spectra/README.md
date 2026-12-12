# Multiple_Wave_Spectra (OSWEC)

OSWEC flap (Rotational PTO, C = 1.2e5 N m s/rad, base Fixed) in **two superposed irregular PM
sea states**: `waves(1)` Hs = 2 m, Tp = 3 s, 0 deg and `waves(2)` Hs = 1 m, Tp = 3 s, 90 deg
(each with wave markers; `body.yaw.option = 1` passive yaw, inactive for the pitch-only flap).
The unmodified case is run with `wecSim` (a list of waveClass objects: excitation of every
spectrum is summed). Figure `figures/multiple_wave_spectra.png`: elevation of each spectrum,
flap pitch (unmodified case and superposition check) and sway excitation / PTO power.

## Simulink -> Python
| Simulink block | Python |
|---|---|
| OSWEC.slx: Rigid Body x2, Fixed, Rotational PTO | built-in `wecSim` (no user blocks) |

## Validation
* Linear superposition with fixed seeds (1, 2): pitch(both) = pitch(waves1) + pitch(waves2)
  to 6e-4 relative; sway excitation adds exactly.
* The 90 deg spectrum gives zero flap pitch (symmetry, excitation |X_5(90 deg)| ~ 0 in oswec.h5)
  but a sway excitation force.
* Hs of the simulated elevations 2.14 / 1.06 m (targets 2 / 1 m, finite 100 s record).
* No stored MATLAB results in the app (TestMultipleWaveSpectra.m only runs wecSim).

## Known gaps / notes
* Like WEC-Sim (`waveOutput.waveAmpTime = waves.waveAmpTime` takes `waves(1)`), `output.wave`
  holds only the first spectrum's elevation.
* `phaseSeed = 0` -> random phases, so the unmodified run differs between executions.
* Marker visualisation (Mechanics Explorer) is not reproduced (see Wave_Markers).
