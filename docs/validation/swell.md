# SWELL wave-basin array tests (Aalborg, 1:20 Wavestar)

This page validates pywecsim against **SWELL** (Standardised Wave Energy converter array Learning
Library; Faedo, Peña-Sanchez, Pasta, Papini, Mosquera & Ferri 2023, *Renewable Energy* 212:699–716,
doi:10.1016/j.renene.2023.05.069). SWELL is an open wave-basin dataset of up to five 1:20
Wavestar-type floats in nine layouts, with an electric PTO under force control. It is
the only open array dataset found that has a locked-body test *and* a free-body test for every
layout and sea state, with the same probes in both. Together with an empty-basin run, that lets
the **diffracted** and **radiated** wave fields be measured separately.

* Data: Mendeley Data doi:10.17632/n34wcksmts.2, version 2 (24 May 2023), **CC BY 4.0**. That is
  181 MATLAB files, 3.8 GB; `checks.py` verifies every file against the SHA-256 in the
  Mendeley metadata. The data stay outside the repository; the scripts read them from
  `$SWELL_DATA` (or `run_all.py --data`).
* Description: the submitted preprint of the paper, POLITO IRIS handle 11583/2979836, and the
  EWTEC 2023 overview (paper 379, doi:10.36688/ewtec-2023-379).
* Scripts: `examples/validation/swell/` (`run_all.py` runs the whole chain). Figures and JSON are
  in `docs/assets/swell/`.

!!! summary "Results in brief"
    All numbers below are computed from the layer JSON files by `summary.py`
    (`docs/assets/swell/summary.json`). NRMSE is over probes WP1–13; WP14 is the timing reference
    and is excluded.

    * **Excitation.** BEM / measured excitation moment of a single float is 0.92–1.11 (D1) and
      1.05–1.29 (D5); repeatability 0.5–3 %. The array/isolated excitation ratio q_F (magnitude
      only) is reproduced to 0.6–4 % median per device, which is 0.2–4.3× the repeatability (above
      it in 14 of 21 device cases). The measured interaction effect is 0.67–1.48.
    * **Diffracted field** (Test 2 − Test 1). Multi-float layouts at T = 1.0–1.2 s: NRMSE
      **0.19–0.67** (0.20–0.54 without D5 in the layout); at all periods 0.19–1.30. Repeatability
      0.06–0.16 (RSS4) and 0.15–0.44 (RSS2). Single floats: 0.38–1.08, i.e. an absolute error of
      2.5–17 % of the incident amplitude against a measured field of 4–23 % and a repeatability of
      1.5–7 %. Probe timing (alignment to WP14) is an uncertainty of up to ±0.30 on these NRMSEs.
      The BEM fields are mesh-converged. Refining the float mesh to 128 × 40 panels, adding a lid
      or changing the field evaluation moves them by < 0.01 of the measured field, so the
      short-wave error is not a resolution issue.
    * **Radiated field** (Test 3 − Test 2, linear superposition assumed). With the *measured*
      motions, multi-float layouts at T = 1.0–1.2 s: NRMSE **0.12–0.41**; at all periods
      0.12–0.92; single floats 0.28–0.89. Repeatability 0.04–0.16. Using the *predicted* motions
      changes the NRMSE by −0.10…+0.48. Alignment uncertainty up to ±0.33.
    * **Motion.** Three effective corrections are identified from one record (D1 alone, WNSS2):
      stiffness −8 Nm/rad, inertia +0.13 kg m², damping +0.23 Nms/rad. Out of sample, D1's RAO in
      regular waves is 0.86–1.18 of measured. The only real out-of-sample white-noise check is
      WNSS3: impedance amplitude error 4.7 %, RAO 4.5 % (in-sample WNSS2: 2.5 %; WNSS1 rests on 2–5
      coherent bins). The measured RAO itself varies by 25 % (median CV) between the white-noise
      levels. D5, not used in the identification, is over-predicted by up to 61 % near resonance.
      The motion interaction ratio q_θ is reproduced to 1.7–15 % median, 1.2–8× repeatability.
    * **pywecsim time domain** (54 multi-body runs, L0–L5 × ISS1-1/2-1/3-1 × uncontrolled /
      passive / reactive control, driven by the measured wave). Passive control: angle std ratio
      1.00–1.15, correlation 0.90–0.99, "measured-power" ratio 1.07 / 1.20 / 1.22 (median ISS1 /
      ISS2 / ISS3; 1.16 overall, range 1.01–1.39). Reactive control: std ratio 1.01–1.39, power
      ratio 1.31 median (1.03–1.95). Measured power here is −(torque reference) × (Kalman-filtered
      velocity), not delivered power; the motor tracks its force reference with 34–54 % RMS error.
      Array power ratio P_j / P_iso: model error 0.054 median, 0.16 at the 90th percentile, against
      a median measured |q_P − 1| of 0.09 (measured range 0.40–1.29). An input bug in ISS2-1 (a
      shared record file written by parallel runs, see 3(e)) was fixed during the SW-10 work; the
      published error before the fix was 0.064.
    * **Per-device incident wave** (each float driven by the empty-basin record at its own centre,
      section 3(f)). The incident Hm0 at the device centres differs from D1's by 3.5 % median (up to
      18 % in regular waves). Two effects have to be kept apart. In ISS2-1, which has no empty-basin
      record, the per-device record also replaces the raw WP14 proxy that the uniform model uses.
      ISS1/ISS3 are the clean test of the non-uniformity itself.
      * Clean seas (ISS1/ISS3): the error of the within-row float differences in Test-4 power goes
        0.080 → 0.054 (28 pairs, correlation 0.65), about a third. The overall q_P error does not
        improve (0.065 → 0.067), and the per-sea power medians move by ≤ 0.02 (pooled ISS1/ISS3:
        passive 1.15 → 1.11, reactive 1.26 → 1.24). Example: L1 D1/D2 in ISS1, passive control, 0.97/0.89 against
        0.97/0.97 uniform and 1.00/0.88 measured.
      * ISS2-1 (per-device effect plus proxy correction): pair error 0.094 → 0.038, q_P error
        0.050 → 0.032, passive power median 1.20 → 1.08, reactive 1.39 → 1.28.
      * All seas: pair error 0.090 → 0.046 (about half), q_P error 0.054 → 0.048; most of the
        change in the overall figures comes from ISS2-1.
      * The frequency-resolved q_θ error is unchanged with the plane-wave phase (0.055 → 0.056) and
        worse with the measured probe-to-probe phase (0.055 → 0.071).
    * **Walls.** With rigid side walls (method of images) the diffracted-field error is larger in
      66 of 81 regular-wave cases, and the early/late-window test shows no side-wall return; the
      absorbing (open-water) model is used. Both tests are weak (see section 4). The wall choice
      changes excitation by 2–4 % and motion by 2–6 % (median of the 1–3-reflection BEM runs).
    * **Dataset problems found:** the empty-basin record of every `*_ISS2_1.mat` is the ISS2-2 wave;
      the Test 2–4 probe records are offset from Test 1 by −93…+91 ms; the D2–D5 friction-test load
      cells are dead.

## 1. Dataset inventory

### Basin, wavemaker, absorbers

The tests ran in the deep-water basin of the Ocean and Coastal Engineering Laboratory, Aalborg
University. The basin is 19.3 × 14.6 × 1.5 m, with an active test area of 13 m (along the
wavemaker) × 8 m (wave direction). The water depth was **0.9 m**. The wavemaker is a VTI
long-stroke segmented wavemaker with 30 individually controlled paddles and active absorption,
driven by AwaSys 7. It generated long-crested waves at 0°. The basin also has passive absorbers
made of stainless-steel and galvanised stretch-metal sheets. The paper does not state the
reflection coefficients, the side-wall construction or the absorber positions.

Dimensions from the schematic (paper Fig. 2), in the model frame (X down-wave, Y along the
wavemaker, origin at the D1 centre):

| Item | Position |
|---|---|
| Wavemaker face | X = −4.20 m (4.20 m from the device row) |
| Passive absorber (down-wave end) | X = +3.80 m (2.93 m behind D5) |
| Side wall, D1 side | Y = +6.21 m |
| Side wall, D4 side | Y = −6.79 m (5.62 m from D4); 13.0 m between the walls |

### Devices

The device is a 1:20 Wavestar float on an arm hinged at an out-of-water point A, with the arm
at ≈30° at equilibrium. It has a single degree of freedom, rotation about A. Table 1 of the paper:

| Parameter | Value |
|---|---|
| Floater mass; moment of inertia about A | 4 kg; 1 kg m² |
| Arm mass; moment of inertia about A | 1.157 kg; 0.060 kg m² |
| Draft; diameter at the still-water level | 0.110 m; 0.256 m |
| CoG relative to A (horizontal, vertical) | 0.415 m, −0.206 m |
| CoB relative to A | 0.437 m, −0.321 m |
| Linkage L_AC, L_CB (eq.), L_AB, L_AE | 0.412, 0.381, 0.200, 0.484 m |

The float profile r(z) is taken from the WECCCOMP model of the same AAU prototype
(`WEC-Sim_Applications/WECCCOMP/geometry/Float.STL`). With the SWELL draft of 0.110 m, its
waterline diameter is 0.257 m (Table 1: 0.256 m). Its displaced volume is 3.46 L (the WECCCOMP
WAMIT run gives 3.446 L), and its CoB lies 0.319 m below A (Table 1: 0.321 m). So the profile
and the Table 1 geometry agree. A sits 0.28 m above the still-water level and 0.437 m from the
float axis.

**Device orientation.** The paper does not say on which side of the float the hinge is. In the
photographs and Fig. 2, D1–D4 share the front of the gantry and D5 is mounted "flipped" on its
rear. The hinge side matters because the float moves along an arc that is tilted 30° from the
vertical. The measured excitation settles it. At T = 0.8–1.0 s, D1 alone feels 1.3–2.2× the
moment D5 alone feels (140 vs 63 Nm/m at RSS1, ratio 2.2). The BEM gives D1 > D5 (130 vs 81,
ratio 1.6) only with **the D1–D4 hinges on the up-wave side and the D5 hinge on the down-wave
side**. The other assignment inverts the ratio (81 vs 130). This also matches the WECCCOMP model, in which the
hinge is up-wave. This is a discrete geometric choice, not a fitted parameter.

**Sign convention of the data.** Positive `angularPos` means the float goes *down*: at RSS5
(T = 1.5 s), θ is −(η/0.437) within 25 %. Torques follow the same sign. The scripts multiply
both by −1, so a positive model dof lifts the float.

**Static balance.** Table 1 is not internally consistent. At a 0.110 m draft, buoyancy gives a
moment of 14.8 Nm about A. The weight of float + arm (5.157 kg at 0.415 m) gives 21.0 Nm, and the
float alone (4 kg) gives 16.3 Nm. Either a mass, the CoG or the draft is off, or the linkage
carries a static load. Only the gravity term of the hinge stiffness depends on this, about
10 % of it (see the model section).

### PTO

The PTO is a LinMot P01-37×240F linear motor on the upper link (B–C) with a LinMot E1200 drive
(±200 N). It runs in force control: a PID loop in the drive tracks a reference force against a
Futek LSB302 load cell. The other instruments are a laser position sensor (MicroEpsilon
ILD-1402-600), a dual-axis accelerometer on the float (ADXL203) and a Speedgoat real-time target.
All channels are sampled at 200 Hz and zero-phase Chebyshev-filtered at 50 rad/s. The angle and
angular acceleration are reconstructed from the motor position and the accelerometer (paper
Eq. 1). The angular velocity comes from a Kalman filter.

Control laws (Test 4, paper Table 5) are tuned by impedance matching for D1 alone and applied
unchanged to every device:

| Sea | Passive φ_P (Nms/rad) | Reactive φ_PI (Nms/rad) | ψ_PI (Nm/rad) |
|---|---|---|---|
| ISS1 | 9.57 | 2.74 | −32.31 |
| ISS2 | 16.74 | 4.14 | −24.73 |
| ISS3 | 2.81 | 2.79 | −2.59 |

`pto.py` regresses the recorded torque reference on the recorded angle and angular velocity
(R² ≥ 0.996). This recovers the table and fixes the sign: the torque on the float is
**τ = −(φ θ̇ + ψ θ)**. The negative ψ_PI of Table 5 therefore *softens* the hinge.

Motor characterisation files (`Linear motors/D1…D5`):

* `IO_tests.mat`: 15 N and 17.5 N chirps, 0.1–15 rad/s, reference force against load-cell force.
  The load cell tracks the reference with gain ≈1.0 and a lag of 15–18° at 3–10 rad/s. A
  first-order lag of 0.09–0.11 s with gain 1.2 and a 26–45 ms lead fits this. The RMS tracking
  error is 34–54 % of the RMS reference: the stick-slip peaks that the paper attributes to
  friction.
* `Friction_tests.mat`: the float is moved by hand, slowly and then fast. **Only D1's load-cell
  channel is live.** D2–D5 read a constant ≈ −5850 N with quantised steps, a 4–6 N band compared
  with 22 N for D1. For D1, `F = m a + c v + F_c sign(v)` fits with R² = 0.78: moving mass
  4.3 kg (≈0.17 kg m² at the hinge), viscous term 22 N s/m (≈0.9 Nms/rad at the hinge) and a
  Coulomb term of 0.14 N. These numbers are not used in the model. They are a consistency check
  on the identified corrections below.

### Probes

There are 19 resistive probes (VTI WG-8CH). WP15–19 sit at the device centres and are present
only in the empty-basin test. WP14 is a "control" probe, 3.55 m to the side of D1.

| Probe | X (m) | Y (m) | Role |
|---|---|---|---|
| WP1, WP2, WP3 | −1.355, −1.105, −0.905 | 0 | up-wave of D1 |
| WP4 … WP8 | 0 | +0.195, −0.195, −0.585, −0.975, −1.365 | between / beside D1–D4 |
| WP9 … WP12 | +0.408 | 0, −0.39, −0.78, −1.17 | behind D1–D4 |
| WP13 | +1.67 | −0.39 | behind D5 |
| WP14 | 0 | +3.545 | control probe |
| WP15 … WP18 | 0 | 0, −0.39, −0.78, −1.17 | D1–D4 centres (Test 1 only) |
| WP19 | +0.87 | −0.39 | D5 centre (Test 1 only) |

The devices sit at D1 (0, 0), D2 (0, −0.39), D3 (0, −0.78), D4 (0, −1.17) and D5 (0.87, −0.39).
Centre-to-centre spacing is 0.39 m = 1.5 float diameters.

### Layouts and sea states

| Layout | L0 | L1 | L2 | L3 | L4 | L5 | L6 | L7 | L8 |
|---|---|---|---|---|---|---|---|---|---|
| Devices | D1 | D1 D2 | D1 D3 | D1 D4 | D1–D3 | D1 D3 D5 | D1–D4 | D1–D5 | D5 |

There are 19 records per layout. The regular waves are RSS1–5 (T = 0.8, 0.9, 1.0, 1.2, 1.5 s,
H = 0.05 m, 60 s), with three realisations each of RSS2 and RSS4. There is one bimodal sea. The
irregular seas are JONSWAP ISS1 (Hs 0.063 m, Tp 1.412 s), ISS2 (0.104 m, 1.836 s) and ISS3
(0.021 m, 0.988 s, γ = 1), with two phase realisations each and 300 s per record. The white-noise
seas WNSS1–3 have Hs 0.01, 0.03 and 0.05 m, 0.5–10 rad/s and 300 s per record. Measured Hm0 in
the empty basin matches the targets within 0–10 %. Across the probes, regular-wave amplitudes
spread by 5–11 %. That is the basin's own non-uniformity.

### Tests, and which of them separate the wave fields

Every record of every layout holds the following runs, synchronised to the wavemaker trigger:

| Test | Devices | Variables | What it isolates |
|---|---|---|---|
| **Test 1**, empty basin | none | η at WP1–19 | **incident** wave, including at the device centres |
| **Test 2**, excitation | **locked** (motor shaft locked) | torque about A per device, η at WP1–14 | **excitation** moment, and the **diffracted field = Test 2 − Test 1** |
| **Test 3**, uncontrolled | free, PTO force reference 0 | angle, angular velocity, acceleration, motor position, η at WP1–14 | motion; **radiated field ≈ Test 3 − Test 2** (linear superposition) |
| **Test 4**, controlled (L0–L5, ISS*-1 only) | P and PI control | as Test 3 + torque/force reference | controlled motion, absorbed power |
| Motor I/O, friction | single motor | chirp reference/response; force, position, velocity | PTO tracking, friction |

**There are no free-decay tests, no forced-oscillation tests and no still-water radiation
tests.** The radiated field can therefore only be estimated as Test 3 − Test 2, as Stratigaki et
al. (2014) do. That estimate holds only under linear superposition: it also contains whatever is
nonlinear in the moving-body problem.

**Timing.** The tests are separate runs. The device channels of Tests 2–4 are consistent with the
Test-1 probes: the phase of torque / Test-1 elevation agrees within 1–6° across WNSS1–3
(`checks.py`). The **probe records of the Test 2–4 runs, however, are offset from the Test-1
record by −93…+91 ms** at the control probe WP14 (`inventory.json`), and the offset grows with
wave amplitude (median −16, −25 and −63 ms in WNSS1, 2 and 3). At T = 1 s, 90 ms is 30° of phase,
which would swamp the diffracted and radiated differences. The scripts therefore shift the
Test 2–4 probe records onto the Test-1 time base using the WP14 lag (`swell_common.load_aligned`)
and leave the device channels as published; shifting the device channels too makes them *less*
repeatable (excitation-phase spread across WNSS1–3 of 2–10° instead of 1–6°).

WP14 is not wave-free: the BEM puts a diffracted field of 3–10 % and a radiated field of up to
~20 % of the incident amplitude there, so aligning on it absorbs up to ~6° (Test 2) and ~11°
(Test 3) of real phase. Layers (b) and (c) therefore (i) exclude WP14 from their error metrics and
(ii) repeat every comparison with the lag estimated after removing the *modelled* phase at WP14
(diffraction for Test 2; diffraction + radiation with the measured motions for Test 3). The
difference between the two alignments is reported as an uncertainty on the field errors.

**A mislabelled record.** `inventory.py` correlates WP14 between the Test-1 run and every other
run of every file. In all other 162 test files the peak correlation is 0.92–1.00 at lags under
0.07 s (lowest for the small-amplitude ISS3)
**except `*_ISS2_1.mat` in all nine layouts**. There the peak is 0.19 at a 7.5 s lag. The Test-1
record stored with ISS2-1 is the ISS2-2 wave: it correlates 0.994 at zero lag with the ISS2-2
Test-3 run (`checks.py`). ISS2-1 therefore has no empty-basin record. Layer (e) drives ISS2-1
with the same run's WP14 record instead (WP14 is on the device row, 3.5 m to the side), with no
timing correction and with whatever scattered wave WP14 carries.

## 2. Model

* **BEM.** Capytaine through `wecsim.array.linear.ArrayBEM`, water depth 0.9 m, no mesh symmetry
  (in our runs Capytaine failed every finite-depth problem with symmetric meshes). Each float is an
  axisymmetric quad mesh of the wetted profile (32 × 10 panels, no lid; the first irregular
  frequency is ≈14 rad/s, above the 2–12 rad/s range). The mesh, the lid and the field evaluation
  are checked at the regular-wave periods in
  [Short-wave convergence](#short-wave-convergence-of-the-bem-fields): the fields change by < 0.01
  of the measured field. Each device has **one dof: rotation
  about the horizontal hinge axis through A**, Capytaine's `Pitch` with `rotation_center` = A.
  The arm stays out of the water. A heave-equivalent body would lose the 30° tilt of the float
  path, and with it the D1/D5 difference that the data clearly show.
* **Flipped device.** `ArrayBEM` gained an `orientations` argument for this validation: per-device
  headings, with the bodies *and their dofs* rotated before translation. D1–D4 use heading 180°
  and D5 heading 0°. Unit tests check that a flipped hinged float in head seas equals the
  unflipped float in following seas, and that a finite-depth two-device layout of a non-axisymmetric
  off-centre body at headings 0/180 is its own mirror image (forces and both free-surface field
  methods). `isolated()` now refuses to build a heading-0 reference for a rotated array unless a
  device index is given.
* **Hinge statics.** K = ρg(I_wp,A + V z_B,A) − m g z_G,A = 99.3 − 10.8 + 10.4 = **98.9 Nm/rad**,
  with m = 5.157 kg (float + arm) and z_G,A = −0.206 m. The inertia about A is I = 1.0 + 0.06 =
  **1.06 kg m²** (Table 1).
* **Free surface.** `ArrayBEM.free_surface_transfer` gives η_D and η_R,j at the probes. It uses
  John's eigenfunction expansion of the finite-depth Green function, exact at any distance.
* **Identified corrections, from one test only.** The intrinsic impedance Z = τ_exc/θ comes from
  the Test-2 torque and Test-3 angle of **D1 alone (L0) in WNSS2**. On it, a least-squares fit
  `Z_meas − Z_BEM = ΔK − ω² ΔI − iω B_v` over 4–8.5 rad/s gives **ΔK = −8.2 Nm/rad, ΔI =
  +0.13 kg m², B_v = +0.23 Nms/rad**. The ΔI is consistent with the motor's moving mass seen in
  the D1 friction test (≈0.17 kg m²). These three numbers are used everywhere else, in every
  other sea state, D5, every array and every controlled test. The "a priori" model (Table 1 +
  BEM, no corrections) is reported alongside. The WECCCOMP model of the same prototype uses
  1.8 Nms/rad of linear damping; that would damp the resonance far more than the SWELL data
  allow.
* **Walls.** See [section 4](#4-basin-walls). Absorbing walls (open water) are the default.

## 3. Results

### (a) Single-device hydrodynamics

![single device](../assets/swell/layer_a_single_device.png)

Excitation moment per unit incident amplitude at the device centre, regular waves (BEM /
measured; phase error in brackets). D1 is in L0 and D5 in L8:

| Sea | T (s) | D1 | D5 |
|---|---|---|---|
| RSS1 | 0.8 | 0.92 (+8°) | 1.29 (+9°) |
| RSS2 ×3 | 0.9 | 1.01–1.05 (−14…−19°) | 1.11–1.19 (+1…+5°) |
| RSS3 | 1.0 | 0.94 (−8°) | 1.08 (+10°) |
| RSS4 ×3 | 1.2 | 1.08–1.11 (−5…−9°) | 1.05–1.06 (+5…+10°) |
| RSS5 | 1.5 | 1.08 (−2°) | 1.07 (+7°) |

Repeatability of the measured excitation (coefficient of variation across the realisations) is
2.1 / 1.3 % (D1, RSS2/RSS4) and 3.0 / 0.5 % (D5). In white noise (4–10 rad/s, coherent bins) the
median amplitude error is 2–5 % (D1) and 7–9 % (D5). The spread between WNSS1–3 is 2–3 %.

Response amplitude operator θ/η (model / measured), regular waves:

| Sea | D1 a priori | D1 identified | D5 a priori | D5 identified |
|---|---|---|---|---|
| RSS1 | 1.17 | 0.86 | 1.77 | 1.29 |
| RSS2 | 0.80–0.84 | 1.03–1.09 | 1.17–1.24 | 1.52–1.61 |
| RSS3 | 0.70 | 1.03 | 0.96 | 1.41 |
| RSS4 | 0.89–0.92 | 1.14–1.18 | 0.88–0.89 | 1.13–1.15 |
| RSS5 | 0.91 | 1.07 | 0.91 | 1.07 |

RAO repeatability between realisations is 2.2 / 1.3 % (D1) and 2.4 / 0.6 % (D5). In white noise
WNSS2 is the identification record, so only WNSS1 and WNSS3 are checks, and WNSS1 (Hs 1 cm) has
just 5 coherent bins for the impedance and 2 for the RAO. D1, identified model, median amplitude
error in 4–10 rad/s:

| Record | impedance Z | RAO θ/η | note |
|---|---|---|---|
| WNSS1 | 36.5 % (5 bins) | 6.7 % (2 bins) | too weak to be a test |
| WNSS2 | 2.5 % | 5.9 % | in-sample (identification) |
| WNSS3 | 4.7 % | 4.5 % | the out-of-sample white-noise check |

The a priori model gets 26–61 % (impedance) and 22–27 % (RAO). The measured RAO is itself
amplitude-dependent: its median coefficient of variation across WNSS1–3 is 25 % (D1) and 15 %
(D5), which is larger than these model errors. D5 (not identified) gets 15–18 % RAO error with the
corrections and 21–28 % without. The real part of Z
(`layer_a_impedance_real.png`) shows the a priori hinge stiffness about 10 % high for both
floats. D5 resonates lower and is more heavily damped than D1, which D1-identified corrections
cannot capture. The regular waves near resonance are large-amplitude (θ ≈ 0.17 rad, float
excursion ±75 mm), so viscous and kinematic nonlinearities are expected there.

### (b) Diffracted field

The measured diffracted field is (η_Test2 − η_Test1) at WP1–13, per unit incident amplitude at the
first device's centre (WP15/WP19). The model is the BEM η_D at the probe positions. NRMSE is
√(Σ|model − meas|² / Σ|meas|²) over the 13 probes (WP14, the alignment reference, is excluded).
Repeatability is the same metric between the three RSS2 and RSS4 realisations (÷√2), and between
WNSS2 and WNSS3. The figure shades the alignment-sensitivity band.

![diffracted](../assets/swell/layer_b_diffracted_nrmse.png)
![per probe](../assets/swell/layer_b_per_probe.png)

| Layout | RSS1 | RSS2 ×3 | RSS3 | RSS4 ×3 | RSS5 | alignment shift (max) | repeat RSS2 / RSS4 | white noise (repeat) |
|---|---|---|---|---|---|---|---|---|
| L0 D1 | 0.55 | 0.71–0.96 | 0.76 | 0.38–0.44 | 0.63 | 0.30 | 0.30 / 0.20 | 0.66 (0.34) |
| L1 D1 D2 | 0.42 | 0.23–0.26 | 0.30 | 0.37–0.43 | 0.42 | 0.19 | 0.15 / 0.12 | 0.32 (0.64) |
| L2 D1 D3 | 0.71 | 0.69–0.80 | 0.54 | 0.21–0.31 | 0.56 | 0.22 | 0.28 / 0.10 | 0.41 (0.56) |
| L3 D1 D4 | 0.48 | 0.37–0.57 | 0.34 | 0.21–0.36 | 0.57 | 0.29 | 0.26 / 0.16 | 0.71 (0.80) |
| L4 D1–D3 | 0.62 | 0.21–0.36 | 0.23 | 0.22–0.27 | 0.46 | 0.21 | 0.18 / 0.06 | 0.35 (0.44) |
| L5 D1 D3 D5 | 1.07 | 0.59–0.96 | 0.67 | 0.21–0.32 | 0.58 | 0.25 | 0.44 / 0.16 | 1.01 (0.35) |
| L6 D1–D4 | 1.30 | 0.24–0.49 | 0.34 | 0.20–0.29 | 0.49 | 0.13 | 0.23 / 0.10 | 0.48 (0.57) |
| L7 D1–D5 | 0.31 | 0.45–0.82 | 0.27 | 0.19–0.27 | 0.50 | 0.18 | 0.22 / 0.08 | 0.44 (0.44) |
| L8 D5 | 0.58 | 0.52–0.65 | 0.82 | 0.52–0.61 | 1.08 | 0.10 | 0.36 / 0.21 | 0.95 (0.51) |

Values are the absorbing-wall NRMSE with the WP14 alignment; "alignment shift" is the largest
change of any regular-wave NRMSE of that layout under the alternative alignment. Per-probe complex
errors and amplitudes are in `layer_b.json`. For the single floats the field is small, so absolute
errors are the better measure: 0.025–0.17 of the incident amplitude against a measured field of
0.04–0.23 (RMS over probes) and a repeatability of 0.015–0.07.

The diffracted field is the largest part of the error budget. For the multi-float layouts at
T = 1.0–1.2 s the NRMSE is 0.19–0.67 (0.20–0.54 without D5), 1.5–5× the RSS4 repeatability; at
T = 0.8–0.9 s and with D5 in the layout (L5, L8) it reaches 0.6–1.3. The D5 field is the least well
reproduced; WP13, the only probe behind D5, and WP10 dominate there. The white-noise
"repeatability" is poor for the single floats, whose diffracted field is ~0.05 of the incident
amplitude.

### (c) Radiated field

The measured radiated field is (η_Test3 − η_Test2) at WP1–13, normalised as in (b). The model is
Σ_j θ_j η_R,j, either with the **measured** θ_j (this tests the radiated-field model alone) or
with the **predicted** θ_j from the coupled array model with the identified corrections.

![radiated](../assets/swell/layer_c_radiated_nrmse.png)

| Layout | RSS1 | RSS2 ×3 | RSS3 | RSS4 ×3 | RSS5 | alignment shift (max) | repeat RSS2 / RSS4 | white noise (repeat) |
|---|---|---|---|---|---|---|---|---|
| L0 D1 | 0.37 / 0.30 | 0.56–0.77 / 0.56–0.75 | 0.68 / 0.69 | 0.28–0.37 / 0.39–0.54 | 0.72 / 0.76 | 0.33 | 0.14 / 0.14 | 0.38 / 0.24 (0.58) |
| L1 D1 D2 | 0.20 / 0.28 | 0.16–0.28 / 0.23–0.34 | 0.18 / 0.21 | 0.35–0.38 / 0.31–0.34 | 0.39 / 0.44 | 0.14 | 0.10 / 0.07 | 0.37 / 0.25 (0.15) |
| L2 D1 D3 | 0.92 / 0.89 | 0.40–0.61 / 0.37–0.51 | 0.31 / 0.29 | 0.17–0.29 / 0.20–0.42 | 0.60 / 0.61 | 0.29 | 0.15 / 0.16 | 0.16 / 0.21 (0.16) |
| L3 D1 D4 | 0.33 / 0.32 | 0.26–0.32 / 0.39–0.45 | 0.26 / 0.32 | 0.12–0.16 / 0.18–0.28 | 0.39 / 0.47 | 0.20 | 0.11 / 0.08 | 0.72 / 0.70 (0.27) |
| L4 D1–D3 | 0.53 / 0.57 | 0.19–0.23 / 0.21–0.24 | 0.32 / 0.31 | 0.21–0.23 / 0.28–0.42 | 0.55 / 0.66 | 0.28 | 0.08 / 0.09 | 0.27 / 0.22 (0.10) |
| L5 D1 D3 D5 | 0.66 / 0.60 | 0.27–0.49 / 0.62–0.97 | 0.41 / 0.45 | 0.14–0.16 / 0.15–0.16 | 0.41 / 0.44 | 0.16 | 0.15 / 0.05 | 0.46 / 0.39 (0.16) |
| L6 D1–D4 | 0.24 / 0.34 | 0.25–0.29 / 0.36–0.49 | 0.14 / 0.18 | 0.14–0.19 / 0.20–0.21 | 0.44 / 0.51 | 0.20 | 0.11 / 0.06 | 0.31 / 0.36 (0.14) |
| L7 D1–D5 | 0.28 / 0.30 | 0.27–0.38 / 0.49–0.67 | 0.18 / 0.33 | 0.12–0.14 / 0.17–0.22 | 0.37 / 0.44 | 0.15 | 0.10 / 0.04 | 0.35 / 0.33 (0.12) |
| L8 D5 | 0.89 / 0.88 | 0.50–0.64 / 0.81–0.86 | 0.53 / 0.56 | 0.28–0.38 / 0.31–0.41 | 0.37 / 0.43 | 0.30 | 0.52 / 0.15 | 0.82 / 0.82 (0.23) |

Each cell is NRMSE with measured motion / predicted motion; ranges cover the three realisations
of RSS2 and RSS4. "Alignment shift" is as in (b), for the measured-motion model.

### Diffracted vs radiated error

At T = 1.0–1.2 s, the radiated-field model fed with measured motion (NRMSE 0.12–0.41 for the
multi-float layouts) is somewhat more accurate than the diffracted-field model (0.19–0.67). At the
other periods both reach ~0.9–1.3 for some layouts (radiated: L2 at RSS1 0.92; diffracted: L6 at
RSS1 1.30). The radiated field is larger at those periods, 0.2–0.6 of the incident amplitude
against 0.1–0.35, so in absolute terms its error is similar. Feeding the model its own
*predicted* motion changes the radiated NRMSE by −0.10…+0.48, the increase concentrated near
resonance (RSS2). **Motion prediction, not the radiated-wave model, is the weak link for the
radiated field.** For the diffracted field the weak points are short waves (T ≤ 0.9 s) and the D5
surroundings. Both fields are reproduced worst for the single floats, whose scattered field is
small compared with the basin's own non-uniformity (5–11 % between probes in the empty basin).
The probe-timing uncertainty (±0.3 at worst) is of the same order as the differences between
layouts, so single-case comparisons should not be over-read.

### Short-wave convergence of the BEM fields

The diffracted-field error is largest at T = 0.8–0.9 s and around D5 (W6 in the SWELL improvement
plan). The float mesh (32 × 10 panels, no lid) had never been checked at short waves.
`convergence.py` re-solves L0 (D1), L8 (D5), L5 (D1 D3 D5) and L7 (D1–D5) at the five
regular-wave periods. It uses 16 × 5, 32 × 10, 64 × 20 and 128 × 40 panels per float, a refinement
ratio of 2 in both directions. The 32 × 10 and 64 × 20 meshes are also solved with an interior
lid. The fields at WP1–13 are evaluated four ways:

* the default John eigenfunction expansion;
* the same expansion with the series tolerances tightened from 10⁻⁶/10⁻⁷ to 10⁻¹¹/10⁻¹²;
* Capytaine's Green function (exact panel integration) for every probe within 0.15 m of a panel.
  This covers the between-float probes WP4–8, 0.065 m from the waterline;
* Capytaine's Green function for every probe.

The reference is the Richardson extrapolation of the three finest meshes. The observed order is
1.76–1.94 for the diffracted field and 1.62–1.82 for the radiated field (about 2, as expected for
constant panels at refinement ratio 2). It is one value per layout and field, from norm ratios over
all records; there is no per-period check of the asymptotic range. A field change is given as ‖η_mesh − η_ref‖ / ‖η_measured‖ over WP1–13, the same
normalisation as the NRMSE. That makes it directly comparable with the repeatability. The 32 × 10
model reproduces the layer (b)/(c) NRMSEs exactly.

**Report-only sensitivity.** Nothing here is fitted to the probe fields. The script also perturbs:

* every device position by N(0, 1 cm) in x and y (12 draws);
* every probe position, including the reference probe at the device centre, by N(0, 1 cm)
  (48 draws);
* the float draft by ±5 mm;
* the hinge position A by ±1 cm horizontally and vertically.

The survey uncertainty is not published: the positions are read off the paper's Fig. 2. 1 cm is an
assumed value. The position draws were repeated at σ = 3 cm (`--stage sigma`, the same
standard-normal draws scaled; probe draws that land inside a float are dropped). The field changes
are 2.83–3.09 times the 1 cm values, so they scale linearly with σ.

![convergence](../assets/swell/convergence.png)

Diffracted field (radiated field: measured motion; ranges over the nine regular records unless noted):

| Layout | 32 × 10 vs Richardson, T 0.8–0.9 / 1.0–1.5 s | radiated, all T | NRMSE change | lid on/off | Capytaine GF field | device pos. σ = 1 cm (T 0.8–0.9 s, rms) | probe pos. σ = 1 cm (T 0.8–0.9 s, rms) | draft ±5 mm | repeat RSS2 / RSS4 | NRMSE T 0.8–0.9 s |
|---|---|---|---|---|---|---|---|---|---|---|
| L0 D1 | 0.005 / 0.006 | 0.006 | 0.003 | 0.001 | 0.004 | 0.075 | 0.086 | 0.024 | 0.30 / 0.20 | 0.55–0.96 |
| L8 D5 | 0.005 / 0.006 | 0.006 | 0.003 | 0.001 | 0.003 | 0.065 | 0.070 | 0.026 | 0.36 / 0.21 | 0.52–0.65 |
| L5 D1 D3 D5 | 0.006 / 0.007 | 0.006 | 0.003 | 0.001 | 0.004 | 0.116 | 0.070 | 0.032 | 0.44 / 0.16 | 0.59–1.07 |
| L7 D1–D5 | 0.009 / 0.006 | 0.007 | 0.005 | 0.002 | 0.007 | 0.119 | 0.076 | 0.028 | 0.22 / 0.08 | 0.31–0.82 |

* **Mesh.** At 32 × 10 the largest panel is 0.021 m, which is λ/48 at T = 0.8 s (λ = 1.0 m). That
  is far below λ/8. Against the Richardson limit, the 32 × 10 fields change by at most 0.009 of the
  measured field. That is 25–50× below the RSS2 repeatability (0.22–0.44) and 10–25× below the
  RSS4 repeatability (0.08–0.21). The NRMSE against the measurement moves by at most 0.005.
  Excitation, added mass and radiation damping change by at most 0.7 %, 0.7 % and 1.1 % (16 × 5:
  3.1 %, 3.0 %, 4.4 %). The excitation repeatability is 0.5–3 %.
* **Irregular frequencies.** The lid changes the fields by at most 0.002 and the excitation by at
  most 0.3 %. The first irregular frequency (≈14 rad/s) is well above the 7.9 rad/s of T = 0.8 s.
* **Field evaluation.** The tighter series tolerances change the fields by < 10⁻⁸. Exact panel
  integration for the near probes changes them by ≤ 0.002. Capytaine's Green function everywhere
  changes them by ≤ 0.007. That is a second, independent evaluation of the same source
  distribution.
* **Positions and geometry.** A 1 cm position uncertainty of the devices or the probes moves the
  short-wave diffracted field by 0.07–0.12. The 5–95 % band of the NRMSE across draws is at most
  0.13 wide (L7 RSS1, 0.28–0.41), and is mostly ±0.02–0.05. The draft changes the field by ≤ 0.03.
  The hinge position does not affect the diffracted field at all (the float is locked in Test 2)
  and changes the radiated field by ≤ 0.03.

**Verdict.** The 32 × 10 mesh is converged and stays the default. The short-wave diffracted-field
error is **not a resolution, irregular-frequency or field-evaluation issue**. Plausible device and
probe position errors are the largest of the candidates checked, but at σ = 1 cm they are still
below the repeatability and explain a small fraction of the 0.3–1.1 short-wave NRMSE. At σ = 3 cm
the short-wave field changes by 0.21–0.35 (largest per layout). With the linear scaling, a position error that accounts
for the NRMSE would have to be several centimetres (from about 3 cm for the smallest NRMSE to more
than 10 cm for the largest). Not tested here:

* wave steepness: H/λ = 0.05 at T = 0.8 s, so nonlinear diffraction is possible;
* the basin non-uniformity (W5);
* the probe timing (±0.3, W9);
* partial wall reflection (W8).

### (d) Array interaction

Ratios to the isolated device. The isolated device is D1 alone (L0) for D1–D4, which are
identical, and D5 alone (L8) for D5. Each quantity is normalised by the Test-1 elevation at the
device's own centre:
q_F = (τ_j^L/η_j)/(τ_iso/η_iso) and q_θ = (θ_j^L/η_j)/(θ_iso/η_iso). The values below are medians
over 4–9.5 rad/s, white noise, with WNSS2/WNSS3 giving the repeatability.

![L7 q](../assets/swell/layer_d_L7_q.png)
![summary q](../assets/swell/layer_d_summary.png)

| Layout | Device | measured q_F range | q_F error (repeat) | measured q_θ range | q_θ error (repeat) |
|---|---|---|---|---|---|
| L1 | D1 / D2 | 0.99–1.21 / 0.97–1.22 | 0.015 (0.010) / 0.031 (0.007) | 0.76–1.26 / 0.64–1.48 | 0.031 (0.010) / 0.097 (0.014) |
| L2 | D1 / D3 | 0.86–1.08 / 0.90–1.10 | 0.014 (0.013) / 0.015 (0.013) | 0.84–1.21 / 0.82–1.14 | 0.019 (0.015) / 0.035 (0.018) |
| L3 | D1 / D4 | 0.89–1.09 / 0.91–1.09 | 0.017 (0.017) / 0.029 (0.015) | 0.85–1.14 / 0.90–1.25 | 0.017 (0.006) / 0.100 (0.014) |
| L4 | D1 / D2 / D3 | 1.03–1.16 / 0.97–1.40 / 1.02–1.17 | 0.008 / 0.028 / 0.013 (0.012–0.016) | 0.88–1.19 / 0.38–1.81 / 0.79–1.17 | 0.028 / 0.106 / 0.057 (0.012–0.043) |
| L5 | D1 / D3 / D5 | 0.83–1.12 / 0.83–1.12 / 0.76–0.96 | 0.006 / 0.011 / 0.014 (0.008–0.023) | 0.80–1.29 / 0.84–1.22 / 0.45–1.06 | 0.021 / 0.033 / 0.040 (0.018–0.026) |
| L6 | D1 / D2 / D3 / D4 | 1.06–1.21 / 1.00–1.37 / 1.01–1.37 / 1.00–1.17 | 0.019 / 0.012 / 0.015 / 0.040 (0.011–0.031) | 0.71–1.14 / 0.47–1.57 / 0.61–1.54 / 0.81–1.37 | 0.147 / 0.089 / 0.070 / 0.058 (0.018–0.028) |
| L7 | D1 / D2 / D3 / D4 / D5 | 1.06–1.23 / 1.01–1.48 / 1.02–1.44 / 1.00–1.24 / 0.67–0.93 | 0.020 / 0.008 / 0.017 / 0.026 / 0.027 (0.014–0.043) | 0.66–1.26 / 0.47–1.63 / 0.57–1.59 / 0.79–1.38 / 0.11–1.07 | 0.132 / 0.100 / 0.055 / 0.051 / 0.055 (0.019–0.037) |

These are magnitude comparisons only (|q|); phases are not compared. The excitation interaction
is captured to within 0.2–4.3× the repeatability: the error exceeds the repeatability in 14 of 21
device cases, by 2–4× for L1 D2, L3 D4, L6 D4 and L7 D4. That is still small against the
interaction itself, e.g. the +48 % enhancement on the inner floats of the 5-float row and the
−33 % shadowing of D5 behind D2. The motion interaction is captured in shape (see the L7 figure),
with median errors of 1.7–15 %, 1.2–8× the repeatability. The largest errors are on L6/L7 D1 (an
end float) and on the inner float D2 of L4/L7, above 8 rad/s. There, the model's resonance shift (identified on D1 alone) and the narrow trapped
response between closely spaced floats meet.

### (e) Controlled-PTO time series in irregular seas

This layer uses the **pywecsim time-domain solver** (`timedomain.py`), not the frequency-domain
model.

* **Hydrodynamics.** One 6-dof body per float with full body-to-body interaction, from
  `wecsim.bem.run_bem` → BEMIO `.h5` (radiation and excitation IRFs, 0.25–20 rad/s).
* **Hinge.** Each float is held by a `Rotational PTO` joint at its point A, with the axis along
  the hinge. The body mass is the displaced mass, the CoG sits on the float axis 0.307 m below A,
  and the inertia is chosen so that I_A = 1.06 + 0.13 kg m². The 6-dof BEM projected onto the
  hinge reproduces the 1-dof model (`checks.py`): K 98.2 vs 98.9 Nm/rad, and A, B and F within
  1 % at 4–8 rad/s.
* **PTO.** A `ForcePlugin` applies τ = −(φθ̇ + ψθ), the Table 5 gains (none in Test 3), plus the
  identified −(B_v θ̇ + ΔK θ).
* **Waves.** `elevationImport` of the measured empty-basin elevation at WP15, the D1 centre and
  global origin. The excitation IRF carries the propagation to every float. ISS2-1 uses the same
  run's WP14 instead, because of the mislabelled record, without timing correction; WP14 also
  carries a weak scattered wave, which partly explains the lower ISS2-1 correlations.
  *Input fix (SW-10 work):* the first version wrote this record to one file per layout and sea,
  shared by the Test 3, P and PI runs that ran in parallel. For ISS2-1, whose record differs
  between the three runs (each run's own WP14), some runs read another run's record. The record
  is now passed in memory. This changed the ISS2-1 results by up to 3.8 % in std(θ) (3.9 % in
  power) and the other seas by at most 1.2 × 10⁻⁴; the table below gives the corrected values with
  the old ones in brackets where they differ (`summary.json`: `e`, `e_before_input_fix`; the old
  file is kept as `layer_e_before_input_fix.json`).
* **Runs and statistics.** 300 s per run at dt = 0.01 s (ode4; one 3-float run needed
  0.005 s). Statistics are taken from t = 20 s.

There are 54 runs (L0–L5 × ISS1-1/2-1/3-1 × Test 3, P, PI), plus 12 with a 0.05 s first-order
lag on the control torque (L0, L4). Values are pywecsim / measured, per device; correlation is
of θ(t) over 20–300 s:

| Sea | Mode | std(θ) ratio, median (range) | correlation of θ(t) | "measured-power" ratio, median (range) |
|---|---|---|---|---|
| ISS1-1 (Tp 1.41 s) | Test 3 | 1.10 (1.06–1.17) | 0.95–0.97 | — |
|  | P | 1.02 (1.00–1.09) | 0.97–0.99 | 1.07 (1.01–1.19) |
|  | PI | 1.18 (1.01–1.39) | 0.71–0.95 | 1.22 (1.03–1.95) |
| ISS2-1 (Tp 1.84 s) | Test 3 | 1.19 (1.14–1.27) [old: 1.19 (1.11–1.22)] | 0.87–0.94 [0.89–0.95] | — |
|  | P | 1.11 (1.05–1.14) | 0.97–0.99 [0.97–0.98] | 1.20 (1.09–1.33) |
|  | PI | 1.21 (1.13–1.33) | 0.85–0.94 | 1.39 (1.25–1.93) [1.41 (1.24–1.93)] |
| ISS3-1 (Tp 0.99 s) | Test 3 | 1.04 (1.00–1.17) | 0.91–0.97 | — |
|  | P | 1.08 (1.04–1.15) | 0.90–0.97 | 1.22 (1.11–1.39) |
|  | PI | 1.09 (1.04–1.17) | 0.89–0.97 | 1.29 (1.09–1.36) |

![layer e scatter](../assets/swell/layer_e_scatter.png)
![layer e time series](../assets/swell/layer_e_timeseries_L4_ISS1_PI.png)

**What "measured power" means.** SWELL records the torque *reference* sent to the motor, not the
delivered torque, so "measured power" here is −(torque reference) × (Kalman-filtered angular
velocity). The motor tracks its force reference with a 34–54 % RMS error (IO chirps), so this is
not the delivered power. Under passive control the reference is φθ̇ exactly, so the power ratio is
just the squared velocity-std ratio and adds no independent information.

SWELL repeats no irregular realisation, so there is no sample-by-sample repeatability. The
std(θ) of the two phase realisations ISS*-1/ISS*-2 (Test 3) differ by 0.3–4 %. That is a lower
bound on the statistical noise, below the model errors.

* **Passive control is reproduced best.** The angle std ratio is 1.00–1.15 and the correlation
  0.90–0.99. The power ratio is 1.07 / 1.20 / 1.22 (median, ISS1 / ISS2 / ISS3; 1.16 overall,
  range 1.01–1.39).
* **Reactive control is over-predicted.** Std ratio 1.01–1.39 and power ratio 1.03–1.95 (median
  1.31), worst for D5 of L5 (power ×1.95 in ISS1-1, ×1.93 in ISS2-1), then (×1.4–1.55) for
  D2 or D3 of L1, L2, L4 and L5, mostly in ISS2. This is the regime where the
  identified corrections matter most: ψ_PI removes a third of the hinge stiffness, so the
  closed-loop resonance moves onto the wave spectrum. It is also where the real motor's tracking
  lag, stick-slip friction (visible as flat spots in the measured θ(t)) and large-amplitude
  effects act.
* **Tracking-lag sensitivity.** A 0.05 s lag on the control torque, matching the IO chirps
  (15–18° at 3–10 rad/s), reduces the reactive-control std ratio from 1.05–1.27 to 0.88–1.18
  (L0, L4). It changes reactive-control power by only −5…+4 %, because the lag also shifts the
  force-velocity phase; passive-control power drops by 4–11 %. So the reactive-control power
  excess is not a motor-lag artefact.
* **Array power ratios.** For q_P = P_j^L / P_D1^L0 (Test 4), the measured interaction ranges
  from 0.40 (D5 behind D2 in L5) to 1.29, with a median |q_P − 1| of 0.09. The model error
  |Δq_P| is 0.054 median (0.064 before the ISS2-1 input fix; 0.065 in ISS1/ISS3 both before and
  after, 0.056 → 0.050 in ISS2-1) and 0.16 at the 90th percentile:
  comparable to the typical interaction,
  much smaller than the strong cases. The model reproduces the strong D5 shadow (ISS3: 0.43/0.44
  model vs 0.41/0.44 measured) and the inner-float reduction under reactive control (L4 D2: 0.67 vs
  0.54). With one incident wave it cannot reproduce the measured difference between mirror-image
  floats such as L1 D1/D2 (1.00 vs 0.88, ISS1 P): it feeds every float the WP15 wave, and the
  empty basin is not uniform at that level. Section 3(f) drives each float with its own incident
  wave.

### (f) Per-device incident wave (SW-10)

`incident.py` drives each float with the empty-basin elevation at its own centre, using
pywecsim's body-specific incident wave (`bodyClass.setIncidentWave`, see the
[waves guide](../user-guide/waves.md#body-specific-incident-waves-pywecsim-extension)). Each
record is declared at the device centre, so pywecsim re-references the BEM excitation from the
global origin (D1) to that centre and removes the propagation phase. The global wave (WP15) still
sets the radiation treatment. In the frequency domain, each float's excitation is scaled by its own
complex incident amplitude (`solve_response(..., incident=...)`, a local-plane-wave
approximation). Test-1 records are inputs only; nothing is adjusted to Tests 2–4.

**Choice of record.** Every device centre has its own Test-1 probe (WP15–WP19), so the probe at
the centre is used and nothing is interpolated. ISS2-1 has no empty-basin record. For it, the same
run's WP14 record (as in the uniform model) is filtered by the empirical WP14 → centre transfer
function, measured in the ISS2-2 empty basin (same spectrum, other phases; 2.5–14 rad/s, coherence
≥ 0.8). In ISS2-1 the per-device record therefore also corrects the WP14 proxy itself, including
for D1 alone. The ISS1/ISS3 rows are the clean test of W5.

**How non-uniform is the incident wave, and how certain** (`incident.json`,
`nonuniformity`)? The empty-basin record is the same file in all nine layouts, so there is no
repeat of it. Relative to D1 (WP15):

* Incident amplitude at the other centres: 3.5 % median difference, up to 18 % (D5 in RSS5). In
  the irregular seas D2 sees 2.2–3.9 % less Hm0 than D1, i.e. 4–8 % less incident power.
* Between the two phase realisations of the same irregular spectrum (ISS*-1 vs ISS*-2), the
  centre ratios change by 0.4 % median (max 2.8 %). The pattern is a property of the basin, not of
  one realisation.
* Between the three repeats of RSS2 and of RSS4 they change by 6 % median (max 11 %). The
  regular-wave pattern is not reproducible, so only the irregular seas are run here.
* Over half a float spacing (WP4/WP5, 0.195 m either side of D1): 2 % median (max 8 %). This is
  as large as the effect itself, so a point probe is an uncertain proxy for the wave that a 0.26 m
  float integrates. It is the main uncertainty of this input.

![per-device incident](../assets/swell/incident_per_device.png)

**Layer (e), uniform vs per-device incident.** Same 54 runs; values are pywecsim / measured. The
uniform columns are the corrected section 3(e) values (two-decimal values are the `summary.json`
values rounded half-up):

| Sea | Mode | std(θ) ratio, uniform → per device | correlation | power ratio, uniform → per device |
|---|---|---|---|---|
| ISS1-1 | Test 3 | 1.10 (1.06–1.17) → 1.09 (1.05–1.17) | 0.95–0.97 → 0.95–0.98 | — |
|  | P | 1.02 (1.00–1.09) → 1.02 (0.99–1.10) | 0.97–0.99 → 0.98–1.00 | 1.07 (1.01–1.19) → 1.05 (0.96–1.26) |
|  | PI | 1.18 (1.01–1.39) → 1.15 (1.01–1.46) | 0.71–0.95 → 0.77–0.96 | 1.22 (1.03–1.95) → 1.22 (0.96–2.11) |
| ISS2-1 | Test 3 | 1.19 (1.14–1.27) → 1.15 (1.12–1.18) | 0.87–0.94 → 0.93–0.95 | — |
|  | P | 1.11 (1.05–1.14) → 1.04 (1.02–1.12) | 0.97–0.99 → 0.98–0.99 | 1.20 (1.09–1.33) → 1.08 (1.05–1.28) |
|  | PI | 1.21 (1.13–1.33) → 1.14 (1.10–1.30) | 0.85–0.94 → 0.87–0.96 | 1.39 (1.25–1.93) → 1.28 (1.20–1.86) |
| ISS3-1 | Test 3 | 1.04 (1.00–1.17) → 1.06 (0.99–1.20) | 0.91–0.97 → 0.92–0.96 | — |
|  | P | 1.08 (1.04–1.15) → 1.08 (1.03–1.21) | 0.90–0.97 → 0.89–0.98 | 1.22 (1.11–1.39) → 1.21 (1.08–1.59) |
|  | PI | 1.09 (1.04–1.17) → 1.09 (1.00–1.19) | 0.89–0.97 → 0.91–0.98 | 1.29 (1.09–1.36) → 1.27 (1.02–1.52) |

L0 (D1 alone) is unchanged in ISS1/ISS3: its record is WP15 in both models. Over all seas, the
passive-control power ratio goes from 1.16 to 1.09 (median) and the reactive one from 1.31 to 1.26.
Most of that comes from ISS2-1 (1.20 → 1.08 and 1.39 → 1.28), where the per-device record also
corrects the WP14 proxy. In ISS1/ISS3 the per-sea medians move by ≤ 0.02 and the ranges widen:
the per-device input moves individual floats up or down, not the array as a whole.
(The ISS2-1 per-device runs were made after the input fix of 3(e), so neither column contains the
race bug.)

**Test-4 power ratios q_P** (`summary.json`, `f.by_subset`). The per-device input matters for
the *differences between floats of a row*, not for the overall q_P error. The table separates the
clean seas from ISS2-1, where the per-device record also replaces the WP14 proxy:

| q_P, uniform → per device | ISS1/ISS3 (clean) | ISS2-1 (W5 + proxy) | all seas |
|---|---|---|---|
| \|Δq_P\| median (values) | 0.065 → 0.067 (48) | 0.050 → 0.032 (24) | 0.054 → 0.048 (72) |
| \|Δq_P\| 90th percentile | 0.191 → 0.172 | 0.116 → 0.078 | 0.159 → 0.162 |
| correlation with measured | 0.910 → 0.912 | 0.782 → 0.834 | 0.885 → 0.901 |
| within-row pairs (no D5) | 28 | 14 | 42 |
| measured \|difference\|, median | 0.092 | 0.099 | 0.093 |
| model \|difference\|, median (uniform: 0) | 0.056 | 0.054 | 0.056 |
| pair error, median | 0.080 → 0.054 | 0.094 → 0.038 | 0.090 → 0.046 |
| per-device correlation / same sign | 0.65 / 22 of 28 | 0.88 / 14 of 14 | 0.71 / 36 of 42 |
| slope, model on measured (OLS / through 0) | 0.42 / 0.42 | 0.56 / 0.56 | 0.43 / 0.47 |

In the clean seas the per-device wave removes about a third of the within-row pair error, with
the right sign in 22 of 28 pairs, but the overall q_P error stays at 0.065–0.067: floats whose
q_P moves the right way relative to their row partner do not all move closer to the measured
value. In ISS2-1 both errors drop much more. That improvement still contains W5 (the per-device
records differ by the WP14 → centre transfer function of the ISS2-2 empty basin, the same
spectrum with other phases) but also the replacement of the raw WP14 proxy, which carries the
array's scattered wave and is not time-aligned. The ISS2-1 figures are therefore an upper bound
on the W5 effect.

| L1, q_P D1 / D2 | measured | uniform | per device |
|---|---|---|---|
| ISS1-1, P | 1.00 / 0.88 | 0.97 / 0.97 | 0.97 / 0.89 |
| ISS1-1, PI | 0.91 / 0.69 | 0.80 / 0.80 | 0.81 / 0.74 |
| ISS2-1, P | 0.96 / 0.86 | 0.95 / 0.95 | 0.95 / 0.88 |
| ISS3-1, P | 0.97 / 1.00 | 0.96 / 0.96 | 0.96 / 0.92 |

**Layer (d).** The model q_F does not change: the excitation of each float scales with its own
incident amplitude, and q_F is already normalised by the elevation at the float's own centre. The
model q_θ changes, because each float's motion also responds to its neighbours' excitation:
θ_j/η_j = Σ_k G_jk F_k/E_k · (η_k/η_j), with the Test-1 transfer function η_k/η_j between the
centre probes (WNSS2/WNSS3). The frequency-resolved q_θ error (median over the 21 device cases)
gets worse with the measured complex transfer function, 0.055 → 0.071 (6 of 21 cases improve).
With its magnitude and the plane-wave phase it is unchanged, 0.055 → 0.056 (10 of 21 improve).
The probe-to-probe phase is the noisier part of the input. The across-case pattern improves: the
correlation between the measured and modelled median q_θ goes from 0.13 to 0.46 (plane-wave phase)
or 0.49 (measured phase).

**Verdict on W5.** Basin non-uniformity is a real part of the differences between floats in a
row, but a smaller one than the all-seas figures suggest:

* It reproduces a third (ISS1/ISS3, pair error 0.080 → 0.054) to a half (all seas, 0.090 → 0.046)
  of the measured within-row differences in Test-4 power. The regression slope of the modelled on
  the measured differences is 0.42 in the clean seas (0.43 over all seas).
* For L1 D1/D2 it explains about two thirds of the passive-control difference in ISS1 and ISS2
  (0.075 of 0.12, 0.069 of 0.11), a third of the reactive one (0.07 of 0.21), and gets the sign
  wrong in ISS3, where the measured difference is small (−0.02).
* It improves the across-case pattern of q_θ.

It does not improve the overall q_P error in the clean seas (0.065 → 0.067). The all-seas
improvements in q_P (0.054 → 0.048) and in the power medians (passive 1.16 → 1.09, reactive 1.31
→ 1.26) come mostly from ISS2-1, where the per-device record also corrects the WP14 proxy. W5 is
not the main cause of the q-ratio scatter in frequency (q_θ error unchanged with the plane-wave
phase, worse with the measured phase), nor of the power over-prediction (W1): the per-sea passive
and reactive medians in ISS1/ISS3 move by ≤ 0.02. The remaining within-row differences are largest
under reactive control, where per-device dissipation (motor friction, W1/W7) acts. The
parameter-scatter ensemble (SW-9) should include this incident input, with its ±2 %
(half-spacing) uncertainty.

## 4. Basin walls

**Assumption.** The wall positions are taken from the active test area drawn in paper Fig. 2
(13 m × 8 m, walls 6.21 m and 6.79 m from the array). The paper says Fig. 2 is not to scale and
gives the whole basin as 19.3 × 14.6 m, so the side boundaries could be farther away or be
absorbers rather than walls. At T = 0.8–1.5 s the side walls are 1.9–6.8 wavelengths from the
array. The preprint (Sec. 4.1, Fig. 17) notes that in the *empty* basin, during ISS1-1, wave
reflections arrive from one side (near WP8), so the side boundaries are not perfect absorbers
either. Three questions were asked (`walls.py`).

**Method of images and convergence.** For waves travelling parallel to the walls, the incident
wave already satisfies the wall condition. The scattered field of the image array at a probe
equals the real array's field at the mirrored probe (`field.py`), weighted by R per reflection.
For rigid walls (R = 1) the image sum is a slowly (conditionally) convergent sum of cylindrical
waves that decay as 1/√r. It converges except at the channel cut-off frequencies kW = nπ, where it
resonates. At the probes it still oscillates by ±10–20 % of the single-float field after 16
reflections. The cut-offs are ~0.15 rad/s apart at 8–10 rad/s, finer than the 0.25 rad/s BEM grid,
so the spikes at 7.9 and 9.5 rad/s in the diffracted-field figure (and the peak values in the table
below) are under-resolved. A physically meaningful steady state also needs either absorption
(R < 1) or a finite time window: within a 60 s regular-wave record only 0–5 reflections can arrive.

![image convergence](../assets/swell/walls_image_convergence.png)

**What the probes say.** Against the diffracted field (WP1–13):

* With the time-limited rigid-wall image sum, the error is larger than with absorbing walls in
  **66 of 81** regular-wave cases. This tally treats reflections that arrive part-way through the
  15–45 s fit window as if they were steady, which biases it towards "absorbing".
* In an *early* window that ends before any scattered wave can have returned from a side wall,
  the absorbing-wall error for the arrays is 0.12–0.37 (L1, L4, L6, L7 at RSS3–RSS4).
* In the *late* window it grows to 0.21–0.45. Adding the rigid-wall images does not reduce it
  (0.23–0.44).

So the late-record degradation is not explained by rigid side walls. It may come from the
down-wave absorber, re-reflection from the wavemaker, partial side reflections, or the basin
non-uniformity already visible in the empty-basin probes. The probe data mildly favour
**absorbing side walls**, and that is the model used; the evidence is not strong enough to rule
out partial reflection.

**How much it matters.** Image floats were put inside the BEM, so the wall-mediated hydrodynamic
interaction is included. Results over 4–10 rad/s, median (max), with the a priori impedance. With
1–3 reflections these are indications, not bounds (the image sum is not converged), and the
maxima are under-resolved in frequency:

| Layout, reflections | Excitation change | Impedance change | Motion change |
|---|---|---|---|
| L0, 1 / 2 / 3 | 3.0 (6.1) / 4.3 (10) / 3.8 (12) % | 4.2 / 7.6 / 7.5 % | 3.0 (10) / 4.7 (16) / 5.2 (20) % |
| L4, 1 / 2 | 1.8 (5.4) / 2.4 (9.0) % | 4.0 / 4.4 % | 1.8 (25) / 2.4 (65) % |
| L7, 1 | 2.9 (21) % | 3.8 % | 6.3 (70) % |

The wall treatment is a few-percent effect in the median, comparable to the excitation errors and
smaller than the diffracted-field errors, but it can reach tens of percent near the transverse
sloshing modes. For synthetic layout datasets in open water, the absorbing-wall (open-water) model
is the relevant one anyway.

## 5. Limitations

* **No radiation or decay tests.** The radiated field is Test 3 − Test 2 under linear
  superposition, and the motion model needs three corrections identified from one white-noise
  test. Their physical origin (motor moving mass, residual force-loop dynamics, linkage
  stiffness) cannot be separated with SWELL alone.
* **D5 differs from D1–D4.** D5 resonates lower and is more damped, and its diffracted field is
  the least well reproduced. Plausible causes: the mounting of the flipped device, different motor
  friction (its friction-test load cell is dead), or a slightly different position.
* **Short-wave diffracted field.** At T = 0.8–0.9 s the NRMSE is 0.3–1.1. The BEM mesh, lid and
  field evaluation are converged to < 0.01, and 1 cm position errors account for ≤ 0.12, so the
  cause lies elsewhere. It is not yet identified: wave steepness, basin non-uniformity, probe
  timing and partial wall reflection remain (see
  [Short-wave convergence](#short-wave-convergence-of-the-bem-fields)).
* **Large motions near resonance.** In the regular waves near resonance, θ ≈ 0.17 rad and the
  float moves ±75 mm against a 110 mm draft. Linear hydrostatics and radiation are stretched
  there, and the resonant RAO error is largest.
* **Basin non-uniformity.** Incident amplitudes in the empty basin vary by 3.5 % median (up to
  18 %) between the device centres, and by 2 % over half a float spacing. Layers (a)–(e) use a
  single incident reference: the elevation at each device centre to normalise the measured
  forces and motions, WP15 for the time-domain forces and motion, and the first device's centre
  for the probe fields. Section 3(f) drives each float with its own centre record instead: this
  reproduces a third (ISS1/ISS3) to a half (all seas, including the ISS2-1 proxy correction) of
  the within-row power differences, but does not improve the overall q_P error in the clean seas.
  The probe fields (layers b, c) are still computed with one incident wave.
* **Probe timing.** The Test 2–4 probe records had to be re-aligned to Test 1 with the control
  probe WP14, which carries a 3–20 % scattered/radiated wave of its own. The two alignments
  (raw WP14 vs model-corrected) differ by up to 0.30 (diffracted) and 0.33 (radiated) in NRMSE.
* **Power.** The "measured" power uses the torque reference, not the delivered torque.
* **Phase in white noise.** Excitation phases differ by up to 10–20° at 9–10 rad/s between the
  white-noise levels for some floats. That is the practical phase-repeatability limit at high
  frequency.

## 6. Follow-up datasets: WECfarm (Ghent University)

| Dataset | Contents | Licence | Field separation |
|---|---|---|---|
| WECfarm, AAU two-WEC row (Vervaet et al.), Mendeley doi:10.17632/hfcy92wkm8.1, 2025, 4.3 GB | 52 Speedgoat logs (1 kHz) of two heaving point absorbers with active PTOs. Single- and both-WEC **locked** tests in JONSWAP seas; **still-water torque chirps** on one WEC with the other free, locked or also chirped; resistive and reactive power absorption, decentralised and centralised (cross-coupled) control; wave-only runs; eight in-basin wave gauges, logged in the Speedgoat files according to the paper (WG1–3 up-wave of WEC A, WG4–6 in its lee, WG7 between the WECs, WG8 an incident-wave reference; Fig. 5, Table 5); separate AwaSys files with the 30 paddle gauges. Companion paper: Vervaet et al. 2024, Ocean Eng. 309:118399 | CC BY 4.0 | Excitation (locked) and **radiation/intrinsic impedance including cross-coupling from the still-water chirps**: the forced-motion tests SWELL lacks. The eight gauges give the total field at eight points around the pair (not downloaded; whether they suffice to separate the diffracted and radiated fields is not checked) |
| WECfarm, Ghent COB array (Vervaet, Cromheeke, Quartier, Streicher, Stratigaki, Troch), Zenodo doi:10.5281/zenodo.15188315, 2025, 31.9 GB | One to five WECfarm heaving point absorbers in irregular **long- and short-crested** seas, centralised control. Simulink logs (1 kHz), VTI wave gauges in and around the array (40 Hz), wavemaker logs, a wave-only characterisation setup. Companion paper: Appl. Ocean Res. 156:104467 | CC BY 4.0 | Wave-only setup gives the incident field and the gauges give the total field. The record does not say whether locked runs exist for each array, so separating the fields needs a closer look at the test list (not downloaded) |

The AAU WECfarm chirps would close SWELL's main gap: a direct radiation-impedance (and
cross-radiation) measurement for an array. The COB dataset adds short-crested seas and a
larger array.

## Reproduce

```bash
python examples/validation/swell/run_all.py --data /path/to/SWELL --jobs 10
```

`--data` (or `$SWELL_DATA`) is required. This runs the inventory, PTO checks, BEM of all nine
layouts, layers (a)–(d), the wall study, the short-wave convergence study (`convergence.py`), the
pywecsim time-domain runs, `checks.py` (SHA-256, timing, hinge projection, ISS2-1) and
`summary.py` (the numbers quoted on this page). The raw files
are read with `python -I` and never written to.
