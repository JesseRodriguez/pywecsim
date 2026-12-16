# Coefficient laws and panel-wise Morison inertia

| | |
|---|---|
| **Capability** | (1) Re / KC / seabed-gap dependent Cd and Ca for Morison elements and panel drag (`coefficients` dict, `wecsim.core.coefficients`); (2) panel-wise Froude–Krylov + added-mass inertia for bodies without BEM data (`body.panelInertia`, `PanelInertiaPlugin`) |
| **ProteusDS equivalent** | `FluidCoefficientReynolds` (`$CDcRe`), `FluidCoefficientKC` (`$CDcKC`, `$CAcKC`), `FluidCoefficientSeabedProximity` (`$CDcSeabed`, `$CAcSeabed`) — ProteusDS 2015 manual App. A.3.3.6–A.3.3.11; rigid-body mesh model Froude–Krylov and added mass — manual §6.3.3 (Eq. 6.22) and §6.3.5 (Eq. 6.31–6.38); DSA validation tests AT035 (buoyant pendulum), AT063 (sphere spin added inertia), AT373/374 (Reynolds-dependent drag) |
| **User guide** | [Bodies → coefficient laws](../../user-guide/bodies.md#re-kc-and-seabed-proximity-coefficient-laws-pywecsim-extension), [Bodies → panel-wise Morison inertia](../../user-guide/bodies.md#panel-wise-morison-inertia-pywecsim-extension) |
| **Reproduce** | `python examples/validation/coefficients_validation.py` (≈ 6 min; `--quick` ≈ 1.5 min) → `docs/assets/validation_coefficients.json` / `.png`; unit tests `tests/test_coefficients.py`, `tests/test_panel_inertia.py` |

![Coefficient laws and panel inertia validation](../../assets/validation_coefficients.png)

## Validation targets

### A. KC-dependent Cd, Cm — Keulegan & Carpenter (1958)

* **Citation**: G. H. Keulegan and L. H. Carpenter, "Forces on cylinders and plates in an
  oscillating fluid", *Journal of Research of the National Bureau of Standards* **60**(5):423–440,
  May 1958, Research Paper 2857. DOI [10.6028/jres.060.043](https://doi.org/10.6028/jres.060.043)
  (verified: resolves to `nvlpubs.nist.gov/nistpubs/jres/60/jresv60n5p423_A1b.pdf`).
* **Access**: open access (NIST J. Res. archive). Tables 3 (cylinders, 57 runs) and 4 (plates,
  36 runs) were transcribed from the scanned PDF (page 432) into
  `wecsim.core.coefficients.KC1958_CYLINDERS` / `KC1958_PLATES`. The run printed "43" in the right
  half of Table 3 is run 34 (Table 1); Table 3 lists Cm, Cd, U_mT/D and U_mD/ν per run.
* **Built-in law**: `kc1958_cylinder` / `kc1958_plate` = Gaussian-kernel regression of the table
  in ln KC (bandwidth 0.15), no hand-picked values.
* **Test**: a 2-in horizontal cylinder (Morison element, option 1, KC laws on the heave axis,
  *running* online KC estimate) is forced sinusoidally in still water through a prescribed-motion
  PTO at the KC of each of the 57 runs (30 periods, last 5 analysed). The fixed-cylinder force is
  F_body + ρV du/dt (u = −v) and Cd, Cm are recovered with the paper's Fourier averages.
* **Metrics and results** (57 runs):

| Metric | Cm | Cd |
|---|---|---|
| online KC estimate vs prescribed KC, max rel. error | 0.29 % | |
| recovered vs model curve, median / max abs. error | 0.010 / 0.067 | 0.006 / 0.048 |
| **recovered vs K&C Table 3, RMS** | **0.153** | **0.211** |
| recovered vs K&C Table 3, median abs. | 0.067 | 0.114 |
| leave-one-out smoothed curve vs Table 3, RMS (out-of-sample) | 0.185 | 0.245 |
| constant Cm = 2, Cd = 1.2 vs Table 3, RMS | 0.714 | 0.496 |
| standard deviation of the table itself | 0.531 | 0.390 |

  The KC-dependent model reduces the error against the measurements by a factor 4.7 (Cm) and
  2.4 (Cd) relative to constant coefficients. The residual is the experimental scatter between
  cylinder diameters at the same KC (the curve is fitted to the same table, so the in-sample RMS is
  not an independent prediction; the leave-one-out RMS is). The largest recovery error is Cm at
  KC > 90, where the peak inertia force is only ≈ 20 % of the peak drag force.
  Reynolds-number effects were not modelled (K&C found no correlation with U_mD/ν).

### B. Reynolds-dependent Cd — ProteusDS default curve

* **Target**: the ProteusDS 2015 default `$CDcRe` table (manual App. A.3.3.6, "typical variation
  in cylinder drag coefficient with Reynolds number", Fig. 7.16), shipped as
  `proteusds_cylinder_re` (log-Re linear interpolation; ProteusDS does not state its interpolation
  — this is an assumption). Access: ProteusDS manual (licensed document, text available locally).
* **Test**: a fixed 0.1 m cylinder in uniform currents, Re = 10 … 10⁷ (12 runs, through the full
  solver); Cd = F/(½ρAU²).
* **Result**: max relative error 2·10⁻¹⁶ (exact table reproduction). This is a parity check of
  the implementation against ProteusDS's default data, *not* an independent experimental
  validation of the curve itself.

### C. Seabed proximity

* Table-driven only (`seabed` laws, gap/D as in ProteusDS `$CDcSeabed`/`$CAcSeabed`); unit tests
  check the gap definition and interpolation (`test_morison_seabed_gap_option2`,
  `test_panel_drag_seabed_and_axes_mask`). **No external validation target** and no built-in curve:
  no open tabulated wall-proximity data were retrieved. Candidate sources for the user to fetch:
  Yamamoto, Nath & Slotta (1974), "Wave forces on cylinders near plane boundary", *J. Waterways,
  Harbors and Coastal Eng. Div.* (ASCE) 100(4) (citation not verified); Sumer & Fredsøe,
  *Hydrodynamics around cylindrical structures* (World Scientific), chapter on wall proximity.

### D. Panel-wise added mass — analytic and Capytaine BEM

Bodies submerged with the centre at 5 radii depth; Capytaine 3.1 radiation problems at ω = 0 and
ω = ∞ bracket the free-surface influence.

| Case | Panel model (input Ca) | Analytic | Capytaine ω = 0 / ∞ |
|---|---|---|---|
| sphere surge/heave Ca (5120 panels) | 0.4989 (mesh volume −0.22 %) | 0.5 | 0.514 / 0.512 (1280 panels) |
| sphere spin added inertia [kg m²] | 2.7 (`rotation='normal'`), 855 (`'full'`) | 0 | 0.0065 |
| cylinder L/D = 5, sway/heave Ca | 0.997 (Ca = [0, 1, 1]) | 1 (2-D strip) | 0.907–0.912 / 0.886–0.891 |
| cylinder pitch added inertia [kg m²] | 2.675·10⁵ (`'full'`), 1.233·10⁵ (`'normal'`) | 2.683·10⁵ (strip) | 1.928·10⁵ / 1.909·10⁵ |

* The translational added mass equals ρ V Ca by construction; the panel model is therefore as good
  as the Ca the user supplies. For the finite cylinder the BEM value is ~10 % below strip theory
  (3-D end effects) — the user should lower Ca accordingly, as with any Morison model.
* `rotation='normal'` (ProteusDS Eq. 6.38) removes the sphere spin inertia (DSA AT063 expects ≈ 0)
  but under-predicts the cylinder pitch inertia (36 % below BEM); `'full'` (default) over-predicts
  it by 39 % with Ca = 1 (strip theory) and by ~25 % with the BEM-consistent Ca ≈ 0.9.

### E. Wave excitation of a submerged sphere — Capytaine

* Panel Froude–Krylov (pressure integration) + Ca = 0.5 fluid-acceleration force vs Capytaine
  (Froude–Krylov + diffraction), sphere R = 1 m at 5 m depth, T = 4–14 s (kR = 0.02–0.25):
  |F| ratio **0.992–0.995** in surge and heave (the difference is the BEM Ca of 0.512 vs 0.5 on the
  coarser BEM mesh). The test stops at kR = 0.25; diffraction effects beyond the Morison range are
  not represented by design.

### F. Buoyant sphere pendulum — DSA AT035 analogue (full time-domain run)

* Sphere (R = 1 m, mass ½ρV) on a 10 m rigid arm, revolute joint at 20 m depth, 5° release,
  `panelInertia` with Ca = 0.5 (implicit added-mass matrix through the solver), compared with
  T = 2π √((I + I_a)/((ρV − m) g L)), I_a = Ca ρ V L² (DSA validation document, AT035).
* **Result**: T = 8.9847 s vs 8.9804 s analytic (**+0.048 %**); without added mass 6.3594 s vs
  6.3564 s (+0.048 %, the same time-discretisation offset at dt = 0.05 s).

### G. Heave-plate Cd(KC) / Ca(KC) datasets — published experiments and CFD

* **Citations**: Oscilla Power / NREL / Sandia D5 *Numerical survivability report* (MHKDR 303),
  Figs. 6 and 8 (Triton reaction ring, forced oscillation 1:75–1:36, with full-scale CFD);
  Brown, Thomson & Rusch (2018), IEEE J. Oceanic Eng. 43(4):983–996,
  doi:10.1109/JOE.2017.2762258, Fig. 9 and Table IV; Li, Liu, Zhao & Teng (2013), Ocean Eng.
  66:82–91, doi:10.1016/j.oceaneng.2013.04.012, Fig. 7; Tao & Thiagarajan (2003b), Appl. Ocean
  Res. 25:53–62, doi:10.1016/S0141-1187(03)00046-4, Fig. 3 and Eq. 12–14 (Part I,
  doi:10.1016/S0141-1187(03)00031-2, defines the vortex-shedding regimes; no coefficients);
  Graham (1980), J. Fluid Mech. 97:331 (closed form quoted by Tao & Thiagarajan).
* **Access**: D5 is open (MHKDR); Brown, Li and Tao are journal articles (local copies). The open
  reviews of Ezoji et al. (2022, Ocean Eng. 111247) and Turner et al. (NREL/CP-5000-87275, 2024)
  were used to cross-check the trends (Cd falling as KC^−1/4…−1/3 at low KC, Ca rising with KC).
* **Reading**: Li Fig. 7 markers were extracted exactly from the vector content of the PDF and
  calibrated on the axis tick marks; the other figures are rasters, read by eye (±5 % in Cd).
  Every dataset in `wecsim.core.heave_plate.HEAVE_PLATE_DATA` records its figure and method.
* **Test**: `tests/test_heave_plate.py` checks that the built-in laws return published points
  (Li Fig. 7: Cd 8.95 at KC 0.2, 5.97 at KC 0.6, Ca 0.667 at KC 1.0; Brown Table IV: Cd 4.0,
  CM 0.44; D5 Fig. 6: 5.5 at KC 0.52, 1.5 at KC 6.3, CFD 3.0 at KC 0.52; Tao Fig. 3: peak 5.97;
  Graham: 11.8 at KC 1), the extrapolation rule and the instantaneous KC estimate (KC = UT/D
  of a sinusoid within 1.5 % mean, 4 % ripple).
* **Use**: the Triton 1:30 ring and 1:20 plate drag in the [Triton validation](../triton.md).

## Limitations

* The built-in KC curves represent one experiment (horizontal cylinders/plates in a standing-wave
  basin, Re ≈ 4·10³–3·10⁴); they are not a substitute for design curves (e.g. DNV-RP-C205), which
  were not available here.
* The running KC estimate uses finite differences between time steps (needs ≳ 20 steps per
  period) and a single dominant-period assumption in irregular seas.
* Panel inertia uses the panels wetted at the initial position for the added mass (no draft
  dependence), has no radiation damping or frequency dependence, and is intended for bodies small
  relative to the wavelength. The ProteusDS normal-projected force variant (Eq. 6.36) was not
  implemented (it yields ρ V Ca / 3 in translation for a closed convex body).
