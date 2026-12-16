# Parity: wind loads on floating bodies

| | |
|---|---|
| **Capability** | Quadratic wind drag on the dry (above-water) panels of a body mesh with air density, body-frame drag coefficients and wind velocity relative to the panel velocity; wet/dry split at the instantaneous incident-wave surface (linear, irregular or Stokes) or at \(z = 0\); wind field with uniform / logarithmic / power-law / NPD mean profiles and optional single-point turbulence (Kaimal IEC 61400-1, API RP 2A, Ochi–Shin, Frøya, or user spectrum); opt-in per body. |
| **pywecsim API** | `wecsim.windfield.windFieldClass`, `body.windLoad = {'wind': ..., 'cd': [...]}` ([user guide](../../user-guide/bodies.md#wind-loads-on-the-hull-pywecsim-extension)); output `bodies[i].forceWind`, `dryPanelsWind` |
| **ProteusDS equivalent** | Mesh-feature `$WindLoading` ("discretized Morison load approach ... when portions of the surface mesh are in the air", manual Sec. 6.3 / Eq. 6.24 with air), `$AirDensity`, `$WindProfile` (uniform, logarithmic, power law, NPD), `$WindSpectrum` (constant, Ochi–Shin, Frøya), wind ramping — ProteusDS 2015 manual Sec. 3.5 |
| **Code** | `src/wecsim/windfield.py`, `src/wecsim/core/wind_loads.py` (reuses `panel_drag_force` and `merge_panels` from `core/advanced.py`) |
| **Tests** | `tests/test_wind_loads.py` |
| **Reproduce** | `PYTHONPATH=src python examples/validation/wind_loads_validation.py` → `docs/assets/parity/wind_spectra.png`, `wind_validation.json` |

## Validation targets

### 1. Analytic steady drag (ProteusDS validation cases AT062, AT072–AT074 analogues)

Drag formula \(F = \tfrac12 \rho C_d A U^2\) (DNV-RP-C205 *Environmental conditions and environmental
loads*, the reference ProteusDS cites for AT062; formula is textbook). Cases mirror the DSA
validation document: AT062 (2×2×2 m cube in a 10 m/s wind) and AT072–AT074 (vertical cylinder at
50 m height in log / power / NPD profiles; analytic \(\int \tfrac12\rho C_d D\,U(z)^2\,dz\)).

| case | analytic | pywecsim | rel. error |
|---|---|---|---|
| cube 2×2×2, U = 10 m/s, \(C_d = 1\), \(\rho = 1.225\) | 245.000 N | 245.000 N | 1e-16 |
| cylinder D = 2 m, h = 10 m @ 50 m, log (\(z_0 = 0.001\)), \(U_{10} = 12\) | 1946.938 N | 1946.944 N | 3.2e-6 |
| — power law (\(\alpha = 0.12\)) | 2075.912 N | 2075.919 N | 3.2e-6 |
| — NPD (DNV-RP-C205) | 1877.708 N | 1877.714 N | 3.2e-6 |
| — uniform | 1411.200 N | 1411.204 N | 3.2e-6 (720-facet discretisation) |
| floating box, only the dry half loaded; moment arm \(L_z/4\) | exact | exact | 1e-12 (unit test) |
| RM3 float held fixed in a full `wecSim` run, U = 20 m/s, `dry='mean'` | 13543.58 N (from STL dry projected area 55.28 m²) | 13543.58 N | 0 (checks the solver plumbing, not an independent formula) |

### 2. Turbulence spectrum and variance

Kaimal, J. C., Wyngaard, J. C., Izumi, Y. & Coté, O. R. (1972). Spectral characteristics of
surface-layer turbulence. *Q. J. R. Meteorol. Soc.* 98(417), 563–589.
doi:[10.1002/qj.49709841707](https://doi.org/10.1002/qj.49709841707) (paywalled), in the form of
IEC 61400-1 Ed. 3 (2005), Annex B: \(S(f) = 4\sigma^2 (L/U)/(1 + 6 f L/U)^{5/3}\),
\(L = 8.1\,\Lambda_1\), \(\Lambda_1 = 0.7\min(z, 60\,\mathrm{m})\) (standard, purchase required).
API RP 2A-WSD wind spectrum \(S(f) = \sigma^2 / [f_p (1 + 1.5 f/f_p)^{5/3}]\), \(f_p = 0.025\,U/z\)
(standard, purchase required). Both integrate analytically to \(\sigma^2 = (I U)^2\).

Setup: \(U_{ref} = 11\) m/s at 10 m, 4000 components on [0.001, 2] Hz, 3 h record at 0.2 s,
Welch PSD (\(2^{14}\) samples per segment).

| metric | Kaimal (I = 0.14) | API (I from API formula, 0.164) |
|---|---|---|
| \(\int_0^\infty S\,df\) vs \(\sigma^2\) | 2.3716 vs 2.3716 (exact) | 3.2376 vs 3.2376 (exact) |
| band-limited target \(\int_{0.001}^{2} S\,df\) | 2.1739 | 2.9840 |
| variance of the synthesised series | 2.1902 (+0.75 %) | 3.0082 (+0.81 %) |
| Welch PSD / formula, band means 0.01–0.05 / 0.05–0.2 / 0.2–1 Hz | 1.025 / 1.012 / 0.997 | 1.025 / 1.012 / 0.997 |

The band limit removes 8 % of the Kaimal variance (the IEC spectrum has a slow \(f^{-5/3}\) tail):
choose `fMax` accordingly. Turbulent mean drag (AT075 analogue, U = 15 m/s, I = 0.12, 1 h):
mean force 559.02 N vs \(\tfrac12\rho C_d A (U^2 + \sigma^2)\) = 558.46 N (+0.10 %); force standard
deviation 127.9 N vs the linearised \(\rho C_d A U \sigma\) = 126.1 N.

![Wind spectra](../../assets/parity/wind_spectra.png)

## Notes and limitations

* Turbulence is a single-point longitudinal time series (no lateral/vertical components, no spatial
  coherence); the same gust multiplies the profile at all heights (ProteusDS convention). ProteusDS'
  cosine-squared directional spreading of wind components is not implemented.
* The log profile is the neutral law \(U \propto \ln(z/z_0)\) (= ProteusDS Eq. 3.21 with
  \(\kappa = (k_a/\ln(H/z_0))^2\)); the NPD profile is the 1-hour-mean form without the gust-averaging
  factor. Heights are clipped at `zMin` (0.5 m) near the water.
* No aerodynamic added mass/inertia or shielding between panels; one Cd triple per body.
* Ochi–Shin and Frøya spectra are transcribed from the ProteusDS manual (Eqs. 3.15–3.20); only their
  band variance (sum of component variances vs the integral) is checked, not a published table.
* Not validated against ProteusDS output itself (no licence/output available).
