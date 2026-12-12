# Variable_Hydro / Passive_Yaw

OSWEC flap on a rotational PTO re-oriented so that the flap *yaws* (regular wave H = 2.5 m,
T = 8 s, direction 10 deg). Instead of WEC-Sim's passive-yaw option, the BEM dataset is switched
during the run (variable hydrodynamics) to the one computed for the wave direction closest to
the instantaneous relative angle `waves.direction - yaw`. `runCases.m` repeats this for
directional resolutions 2 ... 0.05 deg and `plotCases.m` compares with the stored WEC-Sim
passive-yaw solution `reg_passiveYaw.mat`.

| Simulink (`OSWEC.slx`) | Python (`run.py`) |
|---|---|
| From `disp1` -> Selector `[6]` -> MATLAB Function `calcIndex(Rz, waves.direction, bemDirections, previousIndex)` -> Goto `body1_hydroForceIndex` | `calcIndex()` via `body(1).variableHydro['hydroForceIndexFunction']`, evaluated at every solver stage |
| Memory on previousIndex (commented out), Constant2 = 0 | `previousIndex = 0` (unused by the active branch of calcIndex.m) |
| `runCases.m` (`waveFlag`, `bemDirections` workspace variables) | `run_one()` -> `load_wecsim_case(variables=...)`, the 6 resolutions in parallel |
| `plotCases.m` | 4 figures in `figures/` |

**Validation vs WEC-Sim passive yaw (`reg_passiveYaw.mat`, 600 s), rel. rms difference**

| dTheta (deg) | 2 | 1 | 0.5 | 0.25 | 0.1 | 0.05 |
|---|---|---|---|---|---|---|
| yaw position | 36.7 % | 11.4 % | 5.0 % | 3.3 % | 0.36 % | 0.30 % |
| yaw excitation | 185 % | 59 % | 28 % | 17 % | 2.4 % | 1.6 % |

The variable-hydro result converges to WEC-Sim's passive-yaw response as the BEM resolution
is refined (max yaw 15.76 deg), which is what the app demonstrates. Fix made for this app:
`hydroForceIndexInitial = find(bemDirections==10)` is a 1x1 array -> coerced to int in
`wecsim.run.initialize`. The irregular-wave variant (`waveFlag='irregular'`) runs with
`run_one('irregular', dTheta)` but is not compared (MATLAB random phases).
