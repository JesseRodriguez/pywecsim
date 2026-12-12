# Full_Directional_Waves (pywecsim port)

OSWEC (PTO damping 12 kN m s/rad) in a frequency-dependent directional sea imported with
`waveClass('spectrumImportFullDir')` from `fullDirSpectrum.mat` (47 frequencies x 180 bins,
0:2:358 deg, Hs = 1.29 m).

## Simulink -> Python

| OSWEC.slx block | pywecsim |
|---|---|
| Rigid Body body(1) flap, body(2) base | `bodyClass` |
| Fixed constraint(1), Rotational PTO(1) | `constraintClass`, `ptoClass` |
| Excitation (full directional variant) | `wecsim.core.advanced.FullDirExcitationPlugin` (`irregExcFullDirF.m`) |

No user blocks. The commented-out OOI branch of the input file (`convertOOIToIEC.m`) is ported
as `convert_ooi_to_iec` and plotted (`figures/convertOOIToIEC.png`), not simulated.

## Validation

* Wave elevation recomputed from `waveElevFullDir` sample-by-sample (1e-9); full run:
  4 std(eta) = 1.294 m vs Hs = 1.291 m from the imported spectrum.
* Excitation recomputed independently from `irregExcFullDirF.m` (numpy interpolation in
  direction) at 120 samples: agreement 1e-15 in all DOFs.
* The base stays fixed, the flap pitches, the PTO absorbs power.

## WEC-Sim quirks reproduced on purpose (worth reporting upstream)

1. `irregExcFullDirF.m` uses `sqrt(A dw)` without the direction bin width `dTheta` (the elevation
   uses `sqrt(A dw dTheta)`), so the excitation is ~`1/sqrt(dTheta)` = 5.35x too large for 2 deg bins.
2. Bins outside the BEM direction range are `wrapTo180`'d and *sorted* before interpolation, but
   the amplitudes/phases keep the original bin order, so each bin gets the coefficients of a
   different direction (here 0..358 deg -> -178..180 deg, shifted by 90 bins).
