# Wave_Markers (RM3 and OSWEC)

Wave-elevation markers (`waves.marker.location` = 5x5 grid, -20:10:20 m; style/size/colour) for
the RM3 (sphere markers) and OSWEC (cube markers) in regular waves H = 2.5 m, T = 8 s. One
`run.py` runs both case folders (`RM3/`, `OSWEC/`). WEC-Sim draws the markers in Mechanics
Explorer; here `waves.waveAmpTimeViz` (marker elevations) is checked and drawn as a 2-D snapshot
+ time series (`figures/<case>_markers.png`), and the plots of each `userDefinedFunctions.m` are
reproduced (`plotElevation`, `plotResponse`, `plotForces`).

## Simulink -> Python
| Simulink block | Python |
|---|---|
| RM3.slx / OSWEC.slx: Rigid Body, Floating (3DOF) / Fixed, Translational / Rotational PTO | built-in `wecSim` |
| Mechanics Explorer marker graphics | `waves.waveAmpTimeViz` + matplotlib snapshot |

## Validation
* Every marker elevation equals the ramped regular wave a cos(w t - k (x cos b + y sin b)) to
  machine precision; the wavenumber satisfies the finite-depth dispersion relation; the marker
  at (0, 0) equals `waves.waveAmpTime`.
* RM3 float heave amplitude 0.98 m (a = 1.25 m, T = 8 s); OSWEC flap pitch amplitude 21 deg.
* No stored MATLAB results in the app.

## Known gaps
* Marker *rendering* (style/size/colour in Mechanics Explorer) and `output.plotWaves` videos are
  not reproduced.
