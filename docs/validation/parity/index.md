# ProteusDS parity: capability catalogue

pywecsim began as a port of WEC-Sim. The modules below add the ProteusDS (DSA Ltd.)
capabilities most relevant to wave-energy and WEC-array work, following the ProteusDS 2015
manual. Every module is opt-in: with its switch off, results are bit-identical to the WEC-Sim
port. Each module has at least one **external validation target** (an analytic solution, a
published table or dataset, or an independent numerical method), catalogued with its citation,
metric and achieved agreement on the linked page.

| Capability | ProteusDS feature | pywecsim | Validation target (type) | Agreement | Page |
|---|---|---|---|---|---|
| WAMIT radiation/diffraction, hydrostatics | RadDiff hydrodynamic model | WEC-Sim port (`bemio`, `core`) | WEC-Sim regression outputs; WAMIT | 0.03–0.1 % RMS | [Validation](../../validation.md) |
| Nonlinear Froude–Krylov on the instantaneous wetted surface | mesh buoyancy/FK | `nonlinearHydro` | WEC-Sim regression | as WEC-Sim | [Validation](../../validation.md) |
| Panel-wise relative-velocity drag | mesh drag (Zou et al. Eq. 12) | `body.panelDrag` | frequency-domain intercepted power (via the array pipeline) | 0.3 % | [Arrays](../../user-guide/arrays.md) |
| Re-, KC- and seabed-proximity-dependent Cd/Ca | `FluidCoefficientReynolds/KC/SeabedProximity` | `wecsim.core.coefficients` | Keulegan & Carpenter (1958), J. Res. NBS 60:423, Tables 3–4 (published experiment); ProteusDS default Cd(Re) table | Cm/Cd RMS 0.15/0.21 vs 57 runs (leave-one-out 0.19/0.25); Re table exact | [Coefficients](coefficients.md) |
| Heave-plate Cd(KC)/Ca(KC) laws, instantaneous KC | `FluidCoefficientKC` with user tables | `heave_plate:<dataset>` laws (`wecsim.core.heave_plate`) | D5 (Triton ring), Brown et al. 2018, Li et al. 2013, Tao & Thiagarajan 2003 (published experiments/CFD) | published points reproduced (test) | [Coefficients](coefficients.md) |
| Panel-wise Morison inertia (FK + added mass) | mesh Morison inertia (manual §6.3) | `body.panelInertia` | analytic sphere/cylinder added mass; Capytaine; buoyant-sphere pendulum (DSA AT035 analogue) | Ca 0.4989 vs 0.5; excitation 0.99 of BEM; period +0.05 % | [Coefficients](coefficients.md) |
| Current profiles: uniform, step, shear, power law, custom, time-varying | `$CurrentProfile` 1–8 | `wecsim.currents` | analytic drag integrals | O(n⁻²), 5e-7 at 480 elements | [Currents](currents.md) |
| Current on mooring lines | current loads on cables | `mooring.moorDynCurrent` | independent shooting solution of the extensible cable in current | 1 mm / 0.016 % (N = 80), 2nd-order convergence | [Currents](currents.md) |
| Wave–current interaction (Doppler shift, blocking) | `$WaveReferenceCurrentSpeed/Heading` | `waves.waveCurrentInteraction` | analytic dispersion (Peregrine 1976); exact constant-vorticity dispersion (Thompson 1949) | 1e-13; 0.07 % with the weighted reference current | [Currents](currents.md) |
| Rigid-body seabed contact and Coulomb friction, bathymetry | seabed contact (manual §3.6) | `body.seabedContact` | analytic sliding block, stick–slip threshold, spring–dashpot bounce | 1e-13 to 2e-4 | [Seabed & cables](seabed_cables.md) |
| Cable bending stiffness | cubic-spline cable FE (bending) | `mooring.moorDynPatch` (MoorDyn EI) | exact large-deflection elastica (Mattiasson 1981 problem) | tip deflection +0.13–0.26 % (20 segments) | [Seabed & cables](seabed_cables.md) |
| Cable–seabed friction | cable seabed friction | `mooring.moorDynPatch` | Jonkman (2007) grounded catenary with friction | fairlead tension 0.1 %, RMS 0.3–0.5 % of H | [Seabed & cables](seabed_cables.md) |
| Higher-order Stokes waves (2nd–5th) and stream-function waves | higher-order Stokes waves (manual ch. 3) | `waveClass('stokes')` | Fenton (1985) Tables 2–3 (published); Rienecker & Fenton (1981) stream-function solution | coefficients to 6 decimals; error O(ε⁶) | [Stokes waves](stokes_waves.md) |
| Wind loads on hulls; wind profiles and spectra | mesh wind loading, wind profiles/spectra | `body.windLoad`, `wecsim.windfield` | analytic drag (DSA AT062, AT072–74 analogues); Kaimal / API spectra | 1e-6; variance +0.8 % | [Wind](wind.md) |
| Directional spectra, array wave field (SWAN coupling) | ProteusDS + SWAN workflow (Zou et al. 2024) | `wecsim.array` | Capytaine full-array BEM; SWAN energy budget | see page | [Arrays](../../user-guide/arrays.md) |

## Not (yet) at parity

| ProteusDS feature | Status in pywecsim |
|---|---|
| Cable **torsion**; cubic-spline FE cables | MoorDyn lumped-mass lines with axial stiffness and bending (EI); no torsion |
| 2.5-D/3-D spatially varying currents, seabed boundary layer | horizontally uniform currents only |
| Winches, payout and tension controllers | not implemented |
| Thrusters, foils, waypoint control | not implemented (not used for WECs) |
| Nets (wake and self-shielding) | not implemented (aquaculture) |
| True static friction ("sticking") | regularised Coulomb (creep below the threshold) in both MoorDyn and the rigid-body contact |

## End-to-end validation: Triton tank tests (1:30, 1:20, 1:50)

Done for the floating irregular-wave runs WT16–18 (Mundon & Rosenberg, MHKDR submission 302,
doi:10.15473/1513777; the device Zou et al. modelled in ProteusDS). The model has a reconstructed
hull, a Capytaine float + ring BEM, ring Morison drag, tension-only tendon PTOs with a damper law
identified from the load cells, and quasi-static moorings. It is driven by the measured waves and
not tuned. In the headline model (`wp1_cv`: PTO friction and inertia, the D5 Cd(KC) ring drag
law, float–ring cross-body radiation on, PTO law identified on WT16 only), mean power is 0.88–0.90 ×
the measured value in the out-of-sample runs WT17–18 (0.93 × in WT16), bow payout 1.03–1.16 ×,
stern payout 0.83–0.92 ×; heave is 15–31 % low and pitch 12–17 % low (correlation 0.62–0.90).
The mean mooring tension is low because drift forces are missing. See
[Triton 1:30 tank tests](../triton.md).

| Dataset | Runs | Result (pywecsim / measured; measured repeat-to-repeat spread in brackets) |
|---|---|---|
| Triton 1:20, Wave Energy Prize, MASK basin (MHKDR 200) | IWS2 × 4 repeats, IWS1 × 2, IWS4 × 2 (8 × 1500 s) | Headline `wp1_oos` (PTO friction, D5 Cd(KC) plate drag, cross-body radiation on; PTO law, tensions and wave offset from one calibration test per sea, so the 5 validation runs are out-of-sample): heave std 0.94–1.08 (±2 %), bow payout 0.98–1.03 in IWS2/IWS4, pitch 6–33 % low; mean power 0.69–0.77 × in IWS2/IWS1 and 0.84 × in IWS4 (±4 %): the D5 law over-damps the 1:20 plate |
| Triton 1:50, Wave Energy Prize, UMaine W2 (MHKDR 187) | M1–M5 s40, M1–M7 s80 regular | The 1:20 model Froude-scaled, with the 1:50 PTO identified from the data: heave RAO within −5…+8 % (T ≥ 1.06 s); bow PTO velocity over-predicted ×1.5–2.6 at long periods and power ×1.06–3.1; the team's own model is within −13…+38 % on power. The 1:50 device is not a scaled copy of the 1:20 one |

See [Triton 1:20 / 1:50 Wave Energy Prize tests](../triton_wep.md).

## End-to-end validation: SWELL wave-basin array (Aalborg, 1:20 Wavestar)

Faedo et al. (2023), Renew. Energy 212:699, data Mendeley doi:10.17632/n34wcksmts.2 (CC BY 4.0).
Up to five hinged Wavestar floats in nine layouts. The empty-basin, locked, free and controlled
runs share the same probes, which separates the diffracted and radiated fields.

| Dataset | Runs | Result (pywecsim / measured; measured repeatability in brackets) |
|---|---|---|
| SWELL, AAU deep basin, h = 0.9 m (Mendeley n34wcksmts v2) | 9 layouts × regular + white-noise seas (layers a–d); L0–L5 × ISS1–3 × uncontrolled/P/PI control (layer e) | Excitation 0.92–1.11 (D1), 1.05–1.29 (D5) (0.5–3 %). Array/isolated excitation magnitude ratio within 0.6–4 % median per device (0.2–4.3× repeatability), interaction effects 0.67–1.48. Diffracted-field NRMSE over WP1–13, multi-float layouts at T = 1–1.2 s: 0.19–0.67 (repeatability 0.06–0.16; probe-timing uncertainty up to ±0.30). Radiated-field NRMSE with measured motion, same subset: 0.12–0.41 (0.04–0.16; all periods 0.12–0.92). Motion after 3 corrections identified on one record: D1 regular-wave RAO 0.86–1.18, out-of-sample white noise (WNSS3) 4.5 %, D5 up to +61 %. Rigid side walls (images) worsen the probe fit in 66/81 cases (weak test). pywecsim time domain (54 runs): passive-control angle std ratio 1.00–1.15, correlation 0.90–0.99, reference-torque power ratio 1.16 median (1.01–1.39); reactive control std 1.01–1.39, power 1.31 median (1.03–1.95). Array power ratio error 0.054 median (0.064 before the ISS2-1 input fix) vs measured median |q−1| 0.09 |

See [SWELL array tests](../swell.md).

## Validation targets still to run

| Target | What it tests | Access |
|---|---|---|
| Zou et al. (2024) RM3 mooring layout in MoorDyn | the paper's moored RM3, three catenary lines | open (paper geometry) |
| Hall & Goupee (2015), Ocean Eng. 104:590, doi:10.1016/j.oceaneng.2015.05.035 | MoorDyn coupled-mooring dynamics vs DeepCwind tank tests | paywalled (OSTI record may be free) |
| Pode (1951), DTMB Report 687 | tabulated equilibrium of a flexible cable in a uniform stream (external target for currents on cables) | not obtainable (Dec 2026); the independent shooting solution stands in |
| Yamamoto, Nath & Slotta (1974), J. Waterways Harbors Coastal Eng. Div. ASCE 100(4) | seabed-proximity Cd/Cm (citation unverified) | not obtainable (Dec 2026); seabed proximity remains table-driven without an external target |
