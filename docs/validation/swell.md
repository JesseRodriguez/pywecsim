# SWELL wave-basin array tests (Aalborg, 1:20 Wavestar)

This page validates pywecsim against **SWELL** (Standardised Wave Energy converter array Learning
Library; Faedo, Peña-Sanchez, Pasta, Papini, Mosquera & Ferri 2023, *Renewable Energy* 212:699–716,
doi:10.1016/j.renene.2023.05.069). SWELL is an open wave-basin dataset of up to five 1:20
Wavestar-type floats in nine layouts, with an electric PTO under force control. It is
the only open array dataset found that has a locked-body test *and* a free-body test for every
layout and sea state, with the same probes in both. Together with an empty-basin run, that lets
the **diffracted** and **radiated** wave fields be measured separately.

* Data: Mendeley Data doi:10.17632/n34wcksmts.2, version 2 (24 May 2023), **CC BY 4.0**. That is
  181 MATLAB files, 3.8 GB, all SHA-256 checksums verified. They are kept outside the repository
  (`/Users/scsl/Documents/WECStuff/data/swell/`).
* Description: the submitted preprint of the paper, POLITO IRIS handle 11583/2979836, and the
  EWTEC 2023 overview (paper 379, doi:10.36688/ewtec-2023-379).
* Scripts: `examples/validation/swell/` (`run_all.py` runs the whole chain). Figures and JSON are
  in `docs/assets/swell/`.

!!! summary "Result in one paragraph"
    The array **excitation** is reproduced well. Capytaine's excitation moment for a single float is
    within −8…+11 % of the measurement for D1 and +5…+29 % for D5. The interaction ratio
    q_F = array excitation / isolated excitation is within 0.6–4 % (median per device) of the
    measured ratio in every layout. That is the same size as the run-to-run repeatability
    (1–4 %), while the interaction effect itself reaches −33…+48 %.
    The **diffracted field** at the 14 probes (Test 2 − Test 1) has a probe-averaged normalised
    error (NRMSE) of 0.2–0.35 for the multi-float layouts at T = 1.0–1.2 s, against a measured
    repeatability of 0.06–0.16. Single floats scatter only 4–22 % of the incident amplitude, so
    their relative errors are larger (0.45–1.1). The absolute error there is 2.5–13 % of the
    incident amplitude, versus 1.4–7 % repeatability.
    The **radiated field** (Test 3 − Test 2), driven by the *measured* motions, has NRMSE 0.14–0.4
    for the arrays (repeatability 0.04–0.16). With *predicted* motions the error rises by
    0–0.4, most near resonance.
    Uncontrolled **motion** needs three effective corrections. They are identified from one test
    only (D1 alone, WNSS2): stiffness −8 Nm/rad (−8 %), inertia +0.13 kg m² (+12 %) and damping
    +0.23 Nms/rad. With them, the motion of D1 in the other tests is within −14…+18 %
    (regular waves) and 5–7 % (white noise). D5, not used in the identification, is
    over-predicted by up to 60 % near resonance. The motion interaction ratio is within 2–15 %
    (repeatability 1–4 %).
    **Side walls** modelled as rigid mirrors (method of images) make the diffracted-field error
    *worse* in 65 of 81 regular-wave cases. The image sum does not converge (it oscillates with
    the transverse basin modes), and the early-window/late-window test shows no side-wall
    return. Absorbing (open-water) walls are therefore the model used. The wall choice
    changes the excitation by 2–4 % and the motion by 2–6 % (median), with peaks of 20–70 % near
    the transverse sloshing frequencies.
    **pywecsim time domain** (layer e) ran 54 multi-body simulations: L0–L5 × three JONSWAP seas ×
    uncontrolled, passive and reactive control, driven by the measured empty-basin wave. Under
    passive control the angle std is within 0–14 % with correlation 0.90–0.99, and mean power is
    1–39 % high (7 % median in the design sea). Reactive control is over-predicted: std
    +1…+39 %, power +2…+95 %. The array power ratio P_j/P_iso is reproduced to 0.06 (median),
    against a measured interaction of up to −60 %. The dataset itself has problems: the
    empty-basin record stored with every ISS2-1 file is the ISS2-2 wave, the Test 2–4 probe records
    are offset from Test 1 by up to 90 ms, and the D2–D5 friction load cells are dead. All three
    are documented and handled below.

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
moment D5 alone feels (140 vs 63 Nm/m at RSS1). The BEM gives the same ratio (130 vs 81) only
with **the D1–D4 hinges on the up-wave side and the D5 hinge on the down-wave side**. The other
assignment inverts the ratio (81 vs 130). This also matches the WECCCOMP model, in which the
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
**τ = −(φ θ̇ + ψ θ)**. Positive ψ_PI therefore *softens* the hinge.

Motor characterisation files (`Linear motors/D1…D5`):

* `IO_tests.mat`: 15 N and 17.5 N chirps, 0.1–15 rad/s, reference force against load-cell force.
  The load cell tracks the reference with gain ≈1.0 and a lag of 15–18° at 3–10 rad/s. A
  first-order lag of 0.09–0.11 s with gain 1.2 and a 30–45 ms lead fits this. The RMS tracking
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
Test-1 probes: the phase of torque / Test-1 elevation agrees within 1–6° across WNSS1–3. The
**probe records of the Test 2–4 runs, however, are offset from the Test-1 record by −90…+60 ms**,
measured at the control probe WP14. At T = 1 s that is 30° of phase, which would swamp the
diffracted and radiated differences. The scripts therefore shift the Test 2–4 probe records onto
the Test-1 time base using the WP14 lag (`swell_common.load_aligned`), and leave the device
channels as published. Shifting the device channels too makes them *less* repeatable (excitation
phase spread across WNSS1–3 of 2–10° instead of 1–6°), which supports leaving them alone.

**A mislabelled record.** `inventory.py` correlates WP14 between the Test-1 run and every other
run of every file. In all other 162 test files the peak correlation is 0.92–1.00 at lags under
0.07 s (lowest for the small-amplitude ISS3),
**except `*_ISS2_1.mat` in all nine layouts**. There the peak is 0.19 at a 7.5 s lag. The Test-1
record stored with ISS2-1 is the ISS2-2 wave: it correlates 0.994 at zero lag with the ISS2-2
Test-3 run. ISS2-1 therefore has no empty-basin record. Layer (e) drives ISS2-1 with the same
run's WP14 record instead (WP14 is on the device row, 3.5 m to the side).

## 2. Model

* **BEM.** Capytaine through `wecsim.array.linear.ArrayBEM`, water depth 0.9 m, no mesh symmetry
  (Capytaine fails every finite-depth problem with symmetric meshes). Each float is an
  axisymmetric quad mesh of the wetted profile (32 × 10 panels, no lid; the first irregular
  frequency is ≈14 rad/s, above the 2–12 rad/s range). Each device has **one dof: rotation
  about the horizontal hinge axis through A**, Capytaine's `Pitch` with `rotation_center` = A.
  The arm stays out of the water. A heave-equivalent body would lose the 30° tilt of the float
  path, and with it the D1/D5 difference that the data clearly show.
* **Flipped device.** `ArrayBEM` gained an `orientations` argument for this validation: per-device
  headings, with the bodies *and their dofs* rotated before translation. D1–D4 use heading 180°
  and D5 heading 0°. A unit test checks that a flipped hinged float in head seas equals the
  unflipped float in following seas.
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

RAO repeatability is 2.2 / 1.3 % (D1) and 2.4 / 0.6 % (D5). In white noise the identified model
is within 5–7 % median amplitude error for D1, against 22–27 % for the a priori model. D5 gets
15–18 %, against 21–28 % a priori. The real part of Z
(`layer_a_impedance_real.png`) shows the a priori hinge stiffness about 10 % high for both
floats. D5 resonates lower and is more heavily damped than D1, which D1-identified corrections
cannot capture. The regular waves near resonance are large-amplitude (θ ≈ 0.17 rad, float
excursion ±75 mm), so viscous and kinematic nonlinearities are expected there.

### (b) Diffracted field

The measured diffracted field is (η_Test2 − η_Test1) at WP1–14, per unit incident amplitude at the
first device's centre (WP15/WP19). The model is the BEM η_D at the probe positions. NRMSE is
√(Σ|model − meas|² / Σ|meas|²) over the 14 probes. Repeatability is the same metric between the
RSS2 and RSS4 realisations (÷√2), and between WNSS2 and WNSS3.

![diffracted](../assets/swell/layer_b_diffracted_nrmse.png)
![per probe](../assets/swell/layer_b_per_probe.png)

| Layout | RSS1 | RSS2 | RSS3 | RSS4 | RSS5 | repeat RSS2 / RSS4 | white noise (repeat) |
|---|---|---|---|---|---|---|---|
| L0 D1 | 0.56 | 0.72 | 0.76 | 0.45 | 0.64 | 0.29 / 0.21 | 0.68 (0.35) |
| L1 D1 D2 | 0.42 | 0.23 | 0.30 | 0.43 | 0.43 | 0.15 / 0.12 | 0.33 (0.66) |
| L2 D1 D3 | 0.70 | 0.80 | 0.54 | 0.32 | 0.57 | 0.29 / 0.10 | 0.42 (0.58) |
| L3 D1 D4 | 0.50 | 0.58 | 0.37 | 0.36 | 0.57 | 0.26 / 0.16 | 0.71 (0.81) |
| L4 D1–D3 | 0.62 | 0.35 | 0.23 | 0.27 | 0.47 | 0.18 / 0.06 | 0.35 (0.45) |
| L5 D1 D3 D5 | 1.07 | 0.96 | 0.67 | 0.32 | 0.58 | 0.44 / 0.16 | 1.00 (0.34) |
| L6 D1–D4 | 1.30 | 0.49 | 0.34 | 0.29 | 0.50 | 0.23 / 0.10 | 0.48 (0.59) |
| L7 D1–D5 | 0.32 | 0.82 | 0.27 | 0.27 | 0.51 | 0.22 / 0.08 | 0.44 (0.44) |
| L8 D5 | 0.59 | 0.52 | 0.83 | 0.62 | 1.08 | 0.36 / 0.21 | 0.94 (0.51) |

The values are absorbing-wall model NRMSE over the 14 probes; the per-probe complex errors and
amplitudes are in `layer_b.json`. Absolute errors and measured RMS, both in units of the incident
amplitude:

* L0: 0.03–0.12 against a measured field of 0.04–0.19, with repeatability 0.014 (RSS4) and
  0.049 (RSS2).
* L7: 0.06–0.25 against a measured field of 0.14–0.40, with repeatability 0.018 / 0.069.

Where it is reliable, the diffracted field is the dominant part of the error budget. For the
arrays at T = 1.0–1.2 s, 0.2–0.35 is 2–4× the repeatability. At T = 0.8–0.9 s and with D5 in the
layout (L5, L8), errors reach 0.6–1.3. The D5 field is the least well reproduced of the five.
WP13, the only probe behind D5, and WP10 dominate there. The white-noise "repeatability" is poor
for the single floats, whose diffracted field is ~0.05 of the incident amplitude.

### (c) Radiated field

The measured radiated field is (η_Test3 − η_Test2), normalised as in (b). The model is
Σ_j θ_j η_R,j, either with the **measured** θ_j (this tests the radiated-field model alone) or
with the **predicted** θ_j from the coupled array model with the identified corrections.

![radiated](../assets/swell/layer_c_radiated_nrmse.png)

| Layout | RSS1 | RSS2 | RSS3 | RSS4 | RSS5 | repeat RSS2 / RSS4 | white noise (repeat) |
|---|---|---|---|---|---|---|---|
| L0 D1 | 0.39 / 0.31 | 0.61 / 0.62 | 0.69 / 0.70 | 0.36 / 0.50 | 0.73 / 0.77 | 0.14 / 0.14 | 0.38 / 0.24 (0.60) |
| L1 D1 D2 | 0.20 / 0.28 | 0.24 / 0.32 | 0.18 / 0.21 | 0.39 / 0.35 | 0.40 / 0.45 | 0.10 / 0.07 | 0.38 / 0.25 (0.15) |
| L2 D1 D3 | 0.93 / 0.90 | 0.61 / 0.52 | 0.31 / 0.29 | 0.18 / 0.21 | 0.61 / 0.62 | 0.15 / 0.16 | 0.16 / 0.23 (0.16) |
| L3 D1 D4 | 0.35 / 0.32 | 0.27 / 0.45 | 0.29 / 0.36 | 0.17 / 0.28 | 0.39 / 0.47 | 0.11 / 0.09 | 0.73 / 0.71 (0.27) |
| L4 D1–D3 | 0.53 / 0.57 | 0.23 / 0.21 | 0.32 / 0.32 | 0.24 / 0.43 | 0.56 / 0.67 | 0.08 / 0.09 | 0.27 / 0.22 (0.10) |
| L5 D1 D3 D5 | 0.67 / 0.60 | 0.50 / 0.98 | 0.41 / 0.45 | 0.15 / 0.16 | 0.42 / 0.45 | 0.15 / 0.06 | 0.46 / 0.40 (0.16) |
| L6 D1–D4 | 0.24 / 0.34 | 0.25 / 0.48 | 0.14 / 0.18 | 0.19 / 0.20 | 0.45 / 0.52 | 0.11 / 0.06 | 0.32 / 0.36 (0.14) |
| L7 D1–D5 | 0.29 / 0.31 | 0.34 / 0.65 | 0.18 / 0.33 | 0.14 / 0.22 | 0.38 / 0.45 | 0.10 / 0.04 | 0.36 / 0.33 (0.12) |
| L8 D5 | 0.89 / 0.88 | 0.55 / 0.87 | 0.53 / 0.57 | 0.29 / 0.33 | 0.38 / 0.44 | 0.52 / 0.15 | 0.82 / 0.81 (0.25) |

Each cell is NRMSE with measured motion / predicted motion.

### Diffracted vs radiated error

For the arrays at T = 1.0–1.2 s, the radiated-field model fed with measured motion
(NRMSE 0.14–0.3) is about as accurate as the diffracted-field model (0.23–0.35). The radiated
field is larger at those periods: 0.2–0.6 of the incident amplitude, against 0.1–0.35. In
absolute terms its error is therefore similar or larger. Feeding the model its own *predicted*
motion adds 0–0.4 to the radiated error near resonance (RSS2) and little elsewhere. **Motion
prediction, not the radiated-wave model, is the weak link for the radiated field.** For the
diffracted field the weak points are short waves (T ≤ 0.9 s) and the D5 surroundings. Both
fields are reproduced worst for the single floats, whose scattered field is small compared with
the basin's own non-uniformity (5–11 % between probes in the empty basin).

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

The excitation interaction is captured within repeatability nearly everywhere. Examples are the
+48 % shielding/enhancement on the inner floats of the 5-float row and the −33 % shadowing of D5
behind D2. The motion interaction is captured in shape (see the L7 figure), with median errors of
2–15 %, 2–5× the repeatability. The largest errors are on the end floats D1/D4 of the long rows
above 8 rad/s. There, the model's resonance shift (identified on D1 alone) and the narrow trapped
response between closely spaced floats meet.

### (e) Controlled-PTO time series in irregular seas

This layer uses the **pywecsim time-domain solver** (`timedomain.py`), not the frequency-domain
model.

* **Hydrodynamics.** One 6-dof body per float with full body-to-body interaction, from
  `wecsim.bem.run_bem` → BEMIO `.h5` (radiation and excitation IRFs, 0.25–20 rad/s).
* **Hinge.** Each float is held by a `Rotational PTO` joint at its point A, with the axis along
  the hinge. The body mass is the displaced mass, the CoG sits on the float axis 0.307 m below A,
  and the inertia is chosen so that I_A = 1.06 + 0.13 kg m². The 6-dof BEM projected onto the
  hinge reproduces the 1-dof model: K 98.2 vs 98.9 Nm/rad, and A, B and F within 1 % at
  4–8 rad/s.
* **PTO.** A `ForcePlugin` applies τ = −(φθ̇ + ψθ), the Table 5 gains (none in Test 3), plus the
  identified −(B_v θ̇ + ΔK θ).
* **Waves.** `elevationImport` of the measured empty-basin elevation at WP15, the D1 centre and
  global origin. The excitation IRF carries the propagation to every float. ISS2-1 uses the same
  run's WP14 instead, because of the mislabelled record.
* **Runs and statistics.** 300 s per run at dt = 0.01 s (ode4; one 3-float run needed
  0.005 s). Statistics are taken from t = 20 s.

There are 54 runs (L0–L5 × ISS1-1/2-1/3-1 × Test 3, P, PI), plus 12 with a 0.05 s first-order
lag on the control torque (L0, L4). Values are pywecsim / measured, per device; correlation is
of θ(t) over 20–300 s:

| Sea | Mode | std(θ) ratio, median (range) | correlation of θ(t) | mean power ratio, median (range) |
|---|---|---|---|---|
| ISS1-1 (Tp 1.41 s) | Test 3 | 1.10 (1.06–1.17) | 0.95–0.97 | — |
|  | P | 1.02 (1.00–1.09) | 0.97–0.99 | 1.07 (1.01–1.19) |
|  | PI | 1.18 (1.01–1.39) | 0.71–0.95 | 1.22 (1.02–1.95) |
| ISS2-1 (Tp 1.84 s) | Test 3 | 1.19 (1.11–1.22) | 0.89–0.94 | — |
|  | P | 1.11 (1.05–1.14) | 0.97–0.98 | 1.20 (1.09–1.33) |
|  | PI | 1.21 (1.13–1.33) | 0.85–0.94 | 1.41 (1.24–1.93) |
| ISS3-1 (Tp 0.99 s) | Test 3 | 1.04 (1.00–1.17) | 0.91–0.97 | — |
|  | P | 1.08 (1.04–1.15) | 0.90–0.97 | 1.22 (1.11–1.39) |
|  | PI | 1.09 (1.04–1.17) | 0.89–0.97 | 1.29 (1.09–1.36) |

![layer e scatter](../assets/swell/layer_e_scatter.png)
![layer e time series](../assets/swell/layer_e_timeseries_L4_ISS1_PI.png)

SWELL repeats no irregular realisation, so there is no sample-by-sample repeatability. The
std(θ) of the two phase realisations ISS*-1/ISS*-2 (Test 3) differ by 0.2–2 %. That is a lower
bound on the statistical noise, far below the model errors.

* **Passive control is reproduced best.** The angle std is within 0–14 % and the correlation is
  0.90–0.99. Absorbed power is 1–39 % high, 7 % (median) in the design sea ISS1.
* **Reactive control is over-predicted.** Std is +1…+39 % and power +2…+95 %, worst for the
  inner float D2 of L4, D3 of L5, and in ISS2. This is the regime where the identified
  corrections matter most: ψ_PI removes a third of the hinge stiffness, so the closed-loop
  resonance moves onto the wave spectrum. It is also where the real motor's tracking lag, stick-slip
  friction (visible as flat spots in the measured θ(t)) and large-amplitude effects act.
* **Tracking-lag sensitivity.** A 0.05 s lag on the control torque, matching the IO chirps
  (15–18° at 3–10 rad/s), reduces the reactive-control std ratio from 1.05–1.27 to 0.88–1.18
  (L0, L4). It changes reactive-control power by only −6…+6 %, because the lag also shifts the
  force-velocity phase; passive-control power drops by 5–11 %. So the reactive-control power
  excess is not a motor-lag artefact.
* **Array power ratios.** For q_P = P_j^L / P_D1^L0 (Test 4), the measured interaction ranges
  from 0.40 (D5 behind D2 in L5) to 1.29. The model error |Δq_P| is 0.064 median and 0.16 at the
  90th percentile, against a median measured |q_P − 1| of 0.09. The model reproduces the strong D5
  shadow (ISS3: 0.43/0.44 model vs 0.41/0.44 measured) and the inner-float reduction under reactive
  control (L4 D2: 0.67 vs 0.54). It cannot reproduce the measured difference between mirror-image
  floats such as L1 D1/D2 (1.00 vs 0.88, ISS1 P). The model feeds every float the WP15 wave, and
  the empty basin is not uniform at that level: regular-wave amplitudes spread by 5–11 % across
  the probes, which is 10–20 % in power.

## 4. Basin walls

The side walls are 6.2 and 6.8 m from the array, 11–25 wavelengths at the test frequencies.
Three questions were asked (`walls.py`).

**Method of images and convergence.** For waves travelling parallel to the walls, the incident
wave already satisfies the wall condition. The scattered field of the image array at a probe
equals the real array's field at the mirrored probe (`field.py`), weighted by R per reflection.
For rigid walls (R = 1) the image sum **does not converge**. It is a conditionally convergent
sum of cylindrical waves that decay as 1/√r, and at the probes it keeps oscillating by
±10–20 % of the single-float field out to 16 reflections. It resonates near the transverse basin
modes kW = nπ (the spikes at 7.9 and 9.5 rad/s in the diffracted-field figure). A physically
meaningful steady state needs either absorption (R < 1) or a finite time window: within a 60 s
regular-wave record only 0–5 reflections can arrive.

![image convergence](../assets/swell/walls_image_convergence.png)

**What the probes say.** Against the diffracted field:

* With the time-limited rigid-wall image sum, the error is *larger* than with absorbing walls in
  **65 of 81** regular-wave cases.
* In an *early* window that ends before any scattered wave can have returned from a side wall,
  the absorbing-wall error for the arrays is 0.13–0.37 (L1, L4, L6, L7 at RSS3–RSS4).
* In the *late* window it grows to 0.21–0.46. Adding the rigid-wall images does not reduce it
  (0.23–0.44).

So the late-record degradation is not side-wall reflection. It is more likely the down-wave
absorber, re-reflection from the wavemaker, or the basin non-uniformity already visible in the
empty-basin probes. The probe data favour **absorbing side walls**, and that is the model used.

**How much it matters.** Image floats were put inside the BEM, so the wall-mediated hydrodynamic
interaction is included. Results over 4–10 rad/s, median (max), with the a priori impedance:

| Layout, reflections | Excitation change | Impedance change | Motion change |
|---|---|---|---|
| L0, 1 / 2 / 3 | 3.0 (6.1) / 4.3 (10) / 3.8 (12) % | 4.2 / 7.6 / 7.5 % | 3.0 (10) / 4.7 (16) / 5.2 (20) % |
| L4, 1 / 2 | 1.8 (5.4) / 2.4 (9.0) % | 4.0 / 4.4 % | 1.8 (25) / 2.4 (65) % |
| L7, 1 | 2.9 (21) % | 3.8 % | 6.3 (70) % |

The wall treatment is a few-percent effect in the median. It is comparable to the excitation
errors and smaller than the diffracted-field errors, but it reaches tens of percent at isolated
frequencies near the transverse sloshing modes. For synthetic layout datasets in open water,
the absorbing-wall (open-water) model is the relevant one anyway.

## 5. Limitations

* **No radiation or decay tests.** The radiated field is Test 3 − Test 2 under linear
  superposition, and the motion model needs three corrections identified from one white-noise
  test. Their physical origin (motor moving mass, residual force-loop dynamics, linkage
  stiffness) cannot be separated with SWELL alone.
* **D5 differs from D1–D4.** D5 resonates lower and is more damped, and its diffracted field is
  the least well reproduced. Plausible causes: the mounting of the flipped device, different motor
  friction (its friction-test load cell is dead), or a slightly different position.
* **Large motions near resonance.** In the regular waves near resonance, θ ≈ 0.17 rad and the
  float moves ±75 mm against a 110 mm draft. Linear hydrostatics and radiation are stretched
  there, and the resonant RAO error is largest.
* **Basin non-uniformity.** Regular-wave amplitudes in the empty basin vary by 5–11 % between
  probes. The model is driven by a single incident reference: the elevation at each device
  centre for forces and motion, and at the first device's centre for the probe fields.
* **Probe timing.** The Test 2–4 probe records had to be re-aligned to Test 1 with the control
  probe WP14. WP14 sees a weak scattered wave of its own, so a few degrees of phase bias remain
  for the large arrays.
* **Phase in white noise.** Excitation phases differ by up to 10–20° at 9–10 rad/s between the
  white-noise levels for some floats. That is the practical phase-repeatability limit at high
  frequency.

## 6. Follow-up datasets: WECfarm (Ghent University)

| Dataset | Contents | Licence | Field separation |
|---|---|---|---|
| WECfarm, AAU two-WEC row (Vervaet et al.), Mendeley doi:10.17632/hfcy92wkm8.1, 2025, 4.3 GB | 52 Speedgoat logs (1 kHz) of two heaving point absorbers with active PTOs. Single- and both-WEC **locked** tests in JONSWAP seas; **still-water torque chirps** on one WEC with the other free, locked or also chirped; resistive and reactive power absorption, decentralised and centralised (cross-coupled) control; wave-only runs; AwaSys paddle-gauge records. Companion paper: Vervaet et al. 2024, Ocean Eng. 309:118399 | CC BY 4.0 | Excitation (locked) and **radiation/intrinsic impedance including cross-coupling from the still-water chirps**: the forced-motion tests SWELL lacks. No in-basin wave-probe field in the file list (only the 30 paddle gauges), so no diffracted/radiated *field* |
| WECfarm, Ghent COB array (Vervaet, Cromheeke, Quartier, Streicher, Stratigaki, Troch), Zenodo doi:10.5281/zenodo.15188315, 2025, 31.9 GB | One to five WECfarm heaving point absorbers in irregular **long- and short-crested** seas, centralised control. Simulink logs (1 kHz), VTI wave gauges in and around the array (40 Hz), wavemaker logs, a wave-only characterisation setup. Companion paper: Appl. Ocean Res. 156:104467 | CC BY 4.0 | Wave-only setup gives the incident field and the gauges give the total field. The record does not say whether locked runs exist for each array, so separating the fields needs a closer look at the test list (not downloaded) |

The AAU WECfarm chirps would close SWELL's main gap: a direct radiation-impedance (and
cross-radiation) measurement for an array. The COB dataset adds short-crested seas and a
larger array.

## Reproduce

```bash
python examples/validation/swell/run_all.py --data /path/to/SWELL --jobs 10
```

This runs the inventory, PTO checks, BEM of all nine layouts, layers (a)–(d), the wall study and
the pywecsim time-domain runs. The raw files are read with `python -I` and never written to.
