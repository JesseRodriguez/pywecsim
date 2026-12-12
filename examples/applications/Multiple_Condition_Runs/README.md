# Multiple_Condition_Runs (RM3 MCR)

Four sub-cases, each with its own `run.py` (one per reference case folder; they share
`_mcr_common.py`). Each is `cd <case>; wecSimMCR` + `userDefinedFunctionsMCR.m`, using
`wecsim.mcr.wecSimMCR(case_dir, userDefinedFunctionsMCR=...)`. The unmodified
`wecSimInputFile.m` is reloaded for every case and the case table is built exactly as
`wecSimMCR.m` does.

| sub-case | case definition | cases |
|---|---|---|
| RM3_MCROPT1 | `waves.height = 1.5:1:2.5`, `waves.period = 6:2:8`, `pto(1).damping = 1.2e6:1.2e6:2.4e6` | 8 |
| RM3_MCROPT2 | `simu.mcrExcelFile = 'waveStatistic.xlsx'` (cells > 0 of the H x T table) x damping array | 8 |
| RM3_MCROPT3 | `simu.mcrMatFile = 'mcrExample.mat'` (header/cases table) | 8 |
| RM3_MCROPT3_SeaState | `mcrExample.mat`: `waves.spectrumFile` = spectrumData{1,2,3}.mat, `simu.solver` | 3 |

`userDefinedFunctionsMCR.m` -> `_mcr_common.user_defined_functions_mcr`:
`mcr.Avgpower(imcr) = mean(output.ptos.powerInternalMechanics(2000:end,3))` (WEC-Sim sign:
negative = absorbed), `mcr.CPTO(imcr) = pto(1).damping`; figures `power_matrix_C1/C2.png`
(the MATLAB script swaps the x/y axis labels - here labelled correctly: x = height, y = period)
and `sea_states.png` (elevation + float heave of the 3 sea states).

## Simulink -> Python
| Simulink block | Python |
|---|---|
| RM3.slx: Rigid Body x2, Floating (3DOF), Translational PTO | built-in `wecSim` (no user blocks) |

## Validation (full runs, 400 s)
* OPT1, OPT2 and OPT3 build identical case tables and give identical power matrices (bitwise).
  Avgpower [kW]: C = 1.2e6: -91.9 / -99.7 / -255.2 / -276.9; C = 2.4e6: -76.0 / -121.8 / -211.1 / -337.3
  for (H, T) = (1.5, 6), (1.5, 8), (2.5, 6), (2.5, 8).
* Linear model: P(H = 2.5) / P(H = 1.5) = 2.7757 vs (2.5/1.5)^2 = 2.7778 for every (T, C).
* SeaState: Hs of the simulated elevation 3.288 / 3.028 / 2.457 m vs 4 sqrt(m0) of the imported
  spectra 3.287 / 3.034 / 2.450 m; elevations of the 3 cases correlate at 0.99 (same imported
  phases); heave and power decrease with Hs (power -90.8 / -77.6 / -48.3 kW).
  Note: the spectra have *decreasing* energy SS1 > SS2 > SS3; the MATLAB title "SS1<SS2<SS3" is
  only a label.

## Source changes (src/wecsim/mcr.py)
* `xlsread` (MATLAB semantics, pure-OOXML fallback when openpyxl is not installed) for
  `simu.mcrExcelFile`.
* Every case runs inside the case directory (relative `spectrumFile`, `LoadFile`, mat/xlsx).
* `LoadFile` header implemented (`load(file)`: structs update the named objects, other variables
  go to `model['workspace']`).
* New `overrides=` (e.g. shorter `simu.endTime`) and `userDefinedFunctionsMCR=` callback.

## Known gaps
* `savedData%03d.mat` files of userDefinedFunctionsMCR.m are not written (results are returned).
