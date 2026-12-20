# Triton 1:30 tank tests (end-to-end validation)

This page compares a complete pywecsim model with tank measurements. The model is the
Oscilla Power **Triton**: a moored, multi-mode, two-body WEC whose surface float drives three
tendon PTOs that react against a submerged reaction ring. It was tested at 1:30 scale in the OSU
Large Wave Flume in 2018. The open data are Mundon & Rosenberg, *Triton: 1:30 scale tank testing*,
MHKDR submission 302, [doi:10.15473/1513777](https://doi.org/10.15473/1513777).

The comparison covers the three floating-configuration irregular-wave runs, which are the
largest operational seas tested:

| Run | Nominal (model scale) | Full-scale | Measured at WG2 (analysis window) | Window |
|---|---|---|---|---|
| WT16 | Hs 0.158 m, Tp 1.68 s, Bretschneider | Hs 4.75 m, Tp 9.2 s | Hm0 0.170 m, Tp 1.54 s | 666 s |
| WT17 | Hs 0.175 m, Tp 2.96 s | Hs 5.25 m, Tp 16.2 s | Hm0 0.171 m, Tp 2.80 s | 853 s |
| WT18 | Hs 0.208 m, Tp 3.47 s | Hs 6.25 m, Tp 19.0 s | Hm0 0.203 m, Tp 3.60 s | 1153 s |

!!! summary "Result in one paragraph (December 2026 update, revised after audit)"
    Four work packages ([section 6](#6-closing-the-gaps-december-2026)) add physics without
    fitting any simulated response. **PTO friction and sheave inertia** (WP4) cut the mean-power
    over-prediction from +45–49 % to +21–32 %. **Replacing the constant ring drag by the D5
    Cd(KC) law of the Triton ring**, evaluated per element from the instantaneous KC (WP1),
    removes the rest. The PTO law is identified from the PTO load cells; in the headline model
    `wp1_cv` it is identified on WT16 alone, so **WT17–18 are out-of-sample for the PTO law**
    (spring, damper, friction, inertia; the end-stop law and the still-water mooring pretension
    are pooled over WT16–18): there mean
    power is **0.88–0.90 ×** the measured value, bow payout 1.14–1.16 ×, stern payout
    0.89–0.92 ×, tensions 0.85–1.07 × (WT16, the calibration run: power 0.93 ×). Identifying
    the law on all three runs (in-sample, `wp1`) changes these by at most 0.015. Correlations are
    slightly lower than before the work packages (0.62–0.90). Part of this agreement is for the
    wrong reason: the bow PTO absorbs 1.07–1.11 × and the stern PTOs 0.68–0.79 × the measured
    power, because pitch is 12–17 % low, and heave is still 15–31 % low. The same D5 law
    over-damps the 1:20 model ([1:20 page](triton_wep.md)), the only out-of-scale test of the
    law, so the 1:30 power agreement may be partly coincidental; the law's reference area is
    also undocumented (annulus assumed; the full disc would lower power to 0.68–0.85 ×).
    All runs include the float–ring cross-body radiation terms of the coupled BEM
    (`simu.b2b = 1`); they change every reported number by ≤ 0.015 and explain none of the
    deficits ([b2b](#body-to-body-radiation-coupling-b2b)).
    **Nonlinear hydrostatics and Froude–Krylov** on a watertight hull (WP3) do not close the
    heave deficit and lower the correlations even with a converged mesh and per-step updates (a
    0.05 s update hold used earlier inflated pitch and power and has been removed); the cause of
    the decorrelation is unresolved. **The submerged runs WT23–28** (WP2,
    own BEM at three depths): the tensions are 3–60 % high, but the payouts are 1.2–4 × and the
    power 2–5 × the measured values. Driving the identified PTO law with the *measured* tension,
    with no hydrodynamics, already over-predicts the submerged damper power by 1.7–2.6 × while
    reproducing the floating runs: the PTO law fails at small strokes (stiction or backlash).
    The submerged model also relies on an artificial 78–88 N static lift (about 8.4 kg
    missing in the documented mass balance), which changes the strokes by only a few per cent.
    A 20-member Latin-hypercube ensemble over the undocumented inputs brackets the measured
    power and largest tension in all three floating runs, but not heave, the submerged stroke or
    most 1:20 channels: 13 of 30, 6 of 20 and 3 of 16 outputs lie inside the 5–95 % band.

??? note "Original summary (baseline model run with `simu.b2b = 0`, before the December 2026 work packages and the b2b fix; numbers kept as published)"
    The model's only inputs are the drawings, the documented masses, a PTO law identified from the
    PTO load cells, and the waves measured up-wave. No parameter was tuned to the measured motions.
    With these inputs, the standard deviations of float pitch and surge and of the three tendon
    tensions are within **0–16 %** of the measured ones. Their phase-resolved correlation with the
    measured time series is **0.72–0.90**. Float heave is under-predicted by 11–25 %. PTO payout is
    over-predicted by 18–40 %, so the mean absorbed power is over-predicted by about **45–48 %**.
    The bow mooring tension standard deviation is 16–42 % low, and its mean is only 47–66 % of the
    measured mean, because the model has no second-order drift force. The largest tendon tension
    is within 0–6 % for WT16–17 and 16 % low for WT18. The baseline numbers are kept in
    `docs/assets/triton/comparison_baseline.json`.

## Reproduce

The dataset is not distributed with pywecsim. Download the MHKDR 302 files (the `WT16-01.mat`,
`WT17-01.mat` and `WT18-01.mat` records and the D6/D9/D10 documents), then run:

```bash
export PYTHONPATH=$PWD/src
python examples/validation/triton/run_all.py --data /path/to/triton_mhkdr302 [--quick]
```

This takes about 15 min on 8 cores for the baseline: a 40 s BEM run, then 11 time-domain runs
at 4–5 ms per step. The December 2026 additions are run with

```bash
python examples/validation/triton/compare.py --model-variants base wp4 wp3 wp1_ring wp1 wp13 wp4_cv wp1_cv \
    wp1_disc --variants wp3_m1 wp1_impl --headline wp1_cv
python examples/validation/triton/submerged.py --variants wp4 wp1 --sens  # WT23-28, 3 BEM depths
python examples/validation/triton/pto_replay.py                           # PTO law driven by measured tension
python examples/validation/triton/wp3_checks.py --max-dur 200             # WP3 small-amplitude + mesh/hold study
python examples/validation/triton_ensemble.py --n 20 --max-dur 600        # uncertainty ensemble
```

(each 1–3 h on 28 cores). The scripts in `examples/validation/triton/` are:

| Script | Purpose | Outputs (`docs/assets/triton/`) |
|---|---|---|
| `triton_data.py` | reader, unit conversion to tendon-equivalent SI, analysis windows | – |
| `pto_identification.py` | spring/damper/end-stop laws from the load cells | `pto_identification.{json,png}` |
| `wave_reconstruction.py` | linear propagation WG → WEC, gauge-to-gauge checks | `wave_reconstruction.{json,png}` |
| `mesh_builder.py` | float hull and reaction-ring panel meshes from the drawings | `float_mesh.{json,png}` |
| `triton_params.py` | every model parameter with its source | `model_params.json` |
| `bem_triton.py` | Capytaine BEM (float + ring, h = 2.7 m) → BEMIO `.h5` | `_cache/triton.h5` |
| `model.py` | pywecsim model: tendon-PTO and mooring plugins, Morison drag | – |
| `compare.py` | runs of every model version (`base`, `wp4`, `wp3`, `wp1_ring`, `wp1`, `wp13`, cross-validated `wp4_cv`, `wp1_cv`, area sensitivity `wp1_disc`), metrics, figures | `comparison.json`, `before_after.png`, `spectra.png`, `timeseries.png`, `summary_ratios.png` |
| `submerged.py` | survival configuration WT23–28: hull depth from pressure, BEM at 3 depths, depth-matched comparison, D9 Table 5, static-balance sensitivity (`--sens`) | `submerged.json`, `submerged.png` |
| `pto_replay.py` | identified PTO law driven by the measured tension (no hydrodynamics), WT16–18 and WT23–28 | `pto_replay.json` |
| `wp3_checks.py` | nonlinear hydrostatics: small-amplitude check, mesh and update-interval convergence on WT16 | `wp3_checks.json` |
| `../triton_ensemble.py` | Latin-hypercube ensemble (1:30 floating and submerged, 1:20) | `ensemble.json`, `ensemble.png` |
| `../triton_doc_tables.py` | the markdown tables of this page and the 1:20 page, regenerated from the JSON assets | – |

## 1. PTO identification (data only, no hydrodynamics)

Each PTO turns the tendon around a 60 mm sheave. The sheave axle drives a Kinetrol S-CRD rotary
oil damper (100 000 cSt silicone oil) directly, and an extension spring through a 2.45:1 chain
drive. A cam end stop acts at ±95° of sheave rotation. Every element has its own load cell. The
`.FS` fields of the files reveal the conversion OPI used from load cell to tendon. The ratio
FS/Model is 27 × a factor, with Froude scale 30 and no density correction. The factors are
0.055/0.030 for the damper (torque arm over sheave radius), 1/2.45 for the spring and 1.1417 for
the end stop (cam radius 34.25 mm). The identification uses the analysis windows of all three
runs, about 2700 s and 270 000 samples per tendon.

![PTO identification](../assets/triton/pto_identification.png)

| Element | Law (at the tendon, x = payout = 0.03 θ) | Bow | Port | Starboard | Spread |
|---|---|---|---|---|---|
| spring | F = F0 + k x | k = 1797 N/m, F0 = 138.6 N | 1748 N/m, 156.9 N | 1817 N/m, 141.4 N | k ± 1.3 N/m between runs; residual 0.5–1.2 N RMS |
| damper (used) | shear-thinning, F = c0 v (1 + (\|v\|/vc)²)^((n−1)/2) | c0 = 1142 N s/m, vc = 0.034 m/s, n = 0.52 | 1221, 0.027, 0.53 | 1264, 0.023, 0.56 | c0 ± 25–32, n ± 0.005–0.019 between runs; residual 1.8–2.4 N RMS |
| damper, power law | F = C sign(v)\|v\|^n | C = 357, n = 0.72 | 418, 0.76 | 413, 0.75 | residual 2.2–3.5 N |
| damper, best linear | F = c v | 766 ± 54 N s/m (0.69 N m s/rad) | 885 ± 64 (0.80) | 901 ± 65 (0.81) | residual 3.8–8.7 N |
| end stop | F = k_e (\|θ\| − θ0) | k_e = 612 N/rad (20.4 kN/m), θ0 = 99.3° | – | – | 43 contact samples (bow, payout side only) |

Findings:

* **The damper is not linear.** D10 gives a nominal damping of 0.345 N m s/rad, i.e. 383 N s/m
  at the tendon. The best linear fit is twice that (0.69–0.81 N m s/rad), and it still leaves
  2–3× the residual of the shear-thinning law. The force–velocity curve is steep near zero
  (about 1200 N s/m) and grows only with |v|^0.5 above v ≈ 0.03 m/s, as expected for a
  high-viscosity silicone oil at high shear rate. Viscous + Coulomb (residual 3.2–6.5 N) and a
  first-order lag on the power law (lag 5–15 ms, at most 10 % lower residual) explain less. A
  small dead band of about ±5 N at v ≈ 0, from backlash, is not modelled.
* **Spring:** linear to ±1 N with k ≈ 1.75–1.82 kN/m at the tendon. The waves log names this
  setting "maximum K1650"; 1650 N/m is presumably the nominal value.
* **Force balance:** F_tether ≈ F_spring + F_damper + F_endstop with a mean offset of ±5–6 N per
  tendon and a residual of 4–5 N RMS. The offset is the zero offset between load cells; the
  residual is chain/sheave friction and inertia, about 12–18 % of the tension standard deviation.
* **Friction and inertia (identified in December 2026, `wecsim.pto.identify_friction_inertia`).**
  The force-balance residual F_tether − F_spring − F_damper − F_endstop is regressed on the payout
  rate and acceleration (a = Savitzky–Golay derivative of the measured rate) as offset + m a +
  c_v v + F_c tanh(v/v_ε), with m, c_v, F_c ≥ 0 and v_ε scanned. Pooled over the three runs:

    | Tendon | F_c [N] | c_v [N s/m] | v_ε [mm/s] | m [kg] | residual RMS before → after [N] | run-to-run spread of F_c |
    |---|---|---|---|---|---|---|
    | bow | 3.59 | 0 | 2 | 2.40 | 4.19 → 2.41 | ± 0.04 |
    | port | 4.43 | 1.3 | 5 | 0.68 | 4.37 → 2.14 | ± 0.05 |
    | starboard | 5.24 | 6.8 | 10 | 0 | 4.92 → 2.80 | ± 0.61 |

    Coulomb friction explains two thirds to three quarters of the residual variance; the inertia
    term contributes 0.1–0.5 N RMS. The offsets (−4.8, −5.6, +6.2 N) are load-cell zeros and are
    not modelled. These parameters use the load cells only (no hydrodynamics), so using them
    does not fit any simulated response. They are, however, identified on the same runs that
    are reported (tension and payout are reported channels), so the comparison of the pooled
    versions is in-sample for the PTO law; the cross-validated versions of section 6 identify
    the law on WT16 only.
* **Rare events in the data** (analysis windows; slack = tendon tension < 5 N, end stop =
  end-stop load cell > 2 N):

    | Run | end-stop events | slack events | time fraction | min / max tendon tension |
    |---|---|---|---|---|
    | WT16 | 1 (bow) | 0 | 1e-4 | 13.7 / 311 N |
    | WT17 | 0 | 1 (bow) | 1e-4 | 2.3 / 268 N |
    | WT18 | 1 (bow) | 1 (bow, snap to −12 N) | 3e-4 / 2e-4 | −12.5 / 307 N |

    The retraction side of each sheave rotates past 95° (to −105° in WT18) without any end-stop
    force, so that pad has no load cell. The model uses symmetric stops. Only the bow tendon ever
    approaches slack or the end stops. The sea states are therefore at the edge of the linear
    regime, not deep in it.

## 2. Model

### Float hull (no CAD or offsets published)

The hull is reconstructed from the rasterised D6 drawing sheets 1 (1:10) and 3 (1:24) by tracing
the outlines column by column (`mesh_builder.py`):

* **Frame.** x points to the bow (the single PTO tower) and z points up. The origin is the centre
  of the outline on the static waterline. The bow faces the wave maker, so the waves travel
  towards −x (`waves.direction = 180`).
* **Waterplane.** 1.002 m × 0.767 m. The stern is an elliptic corner (semi-axes 0.265 m × 0.310 m)
  and the bow corners are circular with R = 0.11 m. The mooring eyes lie on the waterline in sheet
  3 and at the 767 mm beam in the end view, so the chine is at the waterline.
* **Keel line, traced from the side view.** It is flat at the 192 mm draft from x = −0.39 to
  −0.06 m. It rises roughly linearly to the waterline at the bow, and curves up to a 0.127 m deep,
  0.147 m wide transom at the stern. The 13 mm keel step near x = −0.36 m is ignored.
* **Sections.** Hard-chine V sections with a flat bottom whose half-width is 0.274 × the local
  half-beam (105/383 mm at the deepest section). The sides have a fullness exponent q
  (q = 1 is straight).
* **Displacement.** The float mass is the *measured* 25.43 kg plus the 1 kg trim ballast that the
  waves log adds for the operational tests (the drawing says 25.1 kg). The vertical pull of the
  measured static tendon tensions adds 434 N. The displacement target is therefore 0.07064 m³ in
  fresh water. Straight-sided sections give 0.0677 m³ (−4 %), and q = 1.17 sets the volume exactly.
  This is the single adjusted geometric parameter, well within the accuracy of the digitisation.
  The resulting centre of buoyancy is at x = −0.074 m and z = −0.069 m, and the waterplane area is
  0.728 m².

![float mesh](../assets/triton/float_mesh.png)

The CoG is that of sheet 3, (−17.5, 3.6, −19.3) mm, lowered to z = −24.2 mm by the 1 kg sump
ballast, whose height is assumed to be −0.15 m. The inertia is (1.18, 2.25, 3.13) kg m² from
sheet 3.

### Reaction ring

* **Geometry.** Annulus with OD 1.210 m, ID 0.990 m and height 0.220 m, bottom 2.079 m below the
  waterline (sheets 2–3). The rounded lower outer edge is ignored.
* **Mass.** The ring is built from 3-D-printed, open-top cells (D5 Fig. 2), so the water inside
  moves with it. The hydrodynamic body is therefore the full annulus envelope (0.0835 m³), and
  the trapped water is rigid mass. The mass is ρV plus the net weight carried by the tendons,
  434 N (D6 gives 47.1 kg submerged), which makes 127.7 kg. The dry ring is 73 kg, so the trapped
  water is 54.7 kg. Its inertia is added to the dry inertia of sheet 3.
* **The ring sits 0.072 m aft of the float origin.** With the tendon geometry below, this is the
  position where the three static tensions balance horizontally, and sheet 3 shows the same
  offset (about 0.067 m measured on the drawing).
* **Hydrodynamics.** The ring is part of the same Capytaine run as the float, so its excitation,
  radiation and the float–ring interaction are included. At 2.08 m depth in 2.7 m of water,
  cosh k(h+z)/cosh kh ≈ 0.62 at Tp = 3.5 s, so the "ring sees no waves" assumption of the
  full-scale studies does not hold in the flume.
* **Added mass.** The BEM gives 60.8 kg in heave and 88.6 kg in surge (ω = 2 rad/s). D5 Fig. 6
  reports C_a ≈ 2.5–3.0 from experiments and 2.3–2.5 from CFD for heave, without stating the
  reference volume. Referenced to the ring's *displaced* volume, 73 − 47.1 = 25.9 L, the BEM value
  corresponds to C_a = 2.35, which fits the D5 data. Referenced to the envelope it would be 0.73.
* **Drag.** Drag-only Morison elements (`body.morisonElement` option 1 with V = 0 and C_a = 0, so
  the inertia comes from the BEM), 12 around the ring, with relative fluid velocity. C_d,heave = 3.0
  is digitised from D5 Fig. 6 at KC ≈ 1.5–3 and Re ≈ 10⁴, applied to the plan area 0.380 m².
  C_d,horizontal = 5.0 is from D5 Fig. 8 (surge, KC > 2), applied to the side area OD · h.
  The reference areas of D5 are not stated, so these are assumptions; see the sensitivity study.

### Float viscous damping

Four drag-only Morison elements at mid-draft, with relative velocity, C_d = 1 in all three
directions. The areas are the waterplane area in z and about 60 % of the bounding underwater
rectangle in x and y. These are a-priori values; the sensitivity study scales them by ×0.5 and ×2.

### Tendon PTOs (`TendonPTOPlugin` in `model.py`)

The tendons run between the hull fairleads and the ring padeyes, which the drawings do not
dimension. The positions below were measured off sheets 3 and 6:

* bow fairlead at (0.355, 0) m, port/starboard fairleads at (−0.29, ±0.25) m, each on the hull
  surface (z = −0.072 / −0.099 m);
* ring padeyes at radius 0.55 m, at 0° and ±120°, 69 mm above the ring top.

The tendon lengths are then 1.72 and 1.71 m; the nominal length is 1.67 m. Each tendon is
tension-only, with stiffness k_t = 4·10⁴ N/m: 2 mm UHMWPE plus load cell and shackles over
1.7 m, an estimate. It acts in series with a massless PTO whose payout s is a state:

\[
T = k_t \max(d - L_0 - s,\,0), \qquad
\dot s = F_d^{-1}\!\left(T - F_0 - k\,s - F_e(s)\right)
\]

Here d is the instantaneous fairlead–padeye distance and F_d is the identified shear-thinning
damper law, inverted by table. When a tendon goes slack (T = 0), the spring reels the sheave in
through the damper. The tendon forces act at the actual attachment points as external wrenches on
both bodies, so all six float modes drive the PTOs. Absorbed power is F_d(ṡ) · ṡ, the same
definition used for the measurements (damper load cell × payout rate).

### Mooring (`QuasiStaticMooringPlugin`)

D9 Table 1 and D6 sheet 4 describe each leg. An upper line runs from the hull end eye at
x = ±0.535 m on the waterline to a line float 2.25 m from the WEC. It includes a steel spring of
1.1 lb/in (193 N/m). The line float has 0.0015 m³ of buoyancy. A lower line (8.21 m, with a rubber
cord of 0.2 lb/in = 35 N/m) runs to an anchor on the floor 10 m from the WEC. The drawing distance
float–anchor is 8.207 m, which confirms the geometry. Line diameters and masses, the float's
shape and mass, and the line damping are not documented. MoorDyn was therefore not used. Each leg
is solved **quasi-statically** at every time step for the line-float position, with tension-only
segments and a float that is a vertical cylinder (D = 0.11 m assumed, mass 0.15 kg assumed) with
draft-dependent buoyancy. The unstretched lengths are set so that the still-water tension equals
the measured 3.0 N (bow) and 3.8 N (stern). The force is held between steps, as with MoorDyn.

### Static balance

The model starts in the drawing pose with the measured still-water tendon and mooring tensions.
The remaining static wrench on each body comes from the reconstructed centre of buoyancy, the
undocumented exact CoGs and the attachment points, and a constant correction wrench cancels it.
On the float the correction is (0.8, −2.1, −0.3) N and (4.6, −10.5, 0.4) N m, equivalent to
moving the CoB by 15 mm. On the ring it is (0, 2.1, 0) N and (−7.7, −5.3, −0.3) N m, equivalent to
a CoG offset of 1–2 cm. Without the correction, the float would trim by several degrees in the
simulation but not in the tank.

### Numerical set-up

* Capytaine at finite depth: 968 float panels and 1296 ring panels, using the xOz symmetry and an
  irregular-frequency lid on the float. 70 frequencies from 0.4 to 14 rad/s, plus A∞.
  Capytaine's finite-depth Green function fails below kh ≈ 0.13.
* BEMIO: radiation IRF and state-space fit over 10 s.
* pywecsim: both bodies "Floating (6DOF)", state-space radiation with the float–ring cross-body
  terms (`simu.b2b = 1`, [b2b](#body-to-body-radiation-coupling-b2b)), implicit added mass, RK4 with
  dt = 0.01 s. Each run has a 100 s pre-run with a 20 s ramp, followed by the analysis window.

## 3. Wave input

The analysis window runs from 60 s after the waves reach WG3 (and at least 20 s after the D10
"after ramping" time) to the end of the PhaseSpace record. The incident wave at the WEC
(x = 25.1 m) is reconstructed from **WG2** (x = 21.5 m, 3.6 m up-wave). Every FFT component of
the window is shifted by −k(ω)Δx using the linear dispersion relation at h = 2.7 m.

The components are passed to pywecsim as a `spectrumImport` file with a phase column: f, S(f) and
φ for 0.07–2.0 Hz with Δf = 1/T_window, which is 1100–2300 components. The resulting sum of
cosines reproduces the reconstructed record exactly over the window. The same components drive
the BEM excitation and the Morison fluid kinematics, at the actual element depths.
`elevationImport` was not used, because pywecsim, like WEC-Sim, does not support Morison
elements with it.

![wave reconstruction](../assets/triton/wave_reconstruction.png)

| Check (correlation of propagated vs measured record) | WT16 | WT17 | WT18 |
|---|---|---|---|
| WG1 → WG2 (3.7 m) | 0.77 | 0.95 | 0.96 |
| WG2 → WG3 (3.6 m; WG3 is 1.38 m beside the WEC) | 0.89 | 0.95 | 0.96 |
| std ratio WG1→WG2 | 1.007 | 1.008 | 0.999 |
| two-gauge reflection estimate (median, energetic bins) | (ill-conditioned) | 0.13 | 0.06 |

Linear propagation works well for the long-period runs. For WT16 (steepness H/L ≈ 0.04) the best
WG1→WG2 match needs a 5 % shorter distance. This is amplitude dispersion, and the coherence
between the gauges drops above 0.8 Hz from bound harmonics and breaking. Taking the closer gauge
(WG2) halves this error. Using WG1 instead (the `wg1` variant) changes the response statistics by
1–3 %. Both gauges also record waves radiated and reflected by the model itself. In a 3.7 m wide
flume these are plane waves, which this reconstruction cannot separate. For WT16 the peak
frequency falls where the two-gauge (Goda–Suzuki) split is singular, k·Δx ≈ 2π, so no reflection
estimate is possible.

## 4. Results of the original model (baseline, "before")

The tables in this section are the original model (run with `simu.b2b = 0`, without the
float–ring cross-body radiation terms). The December 2026 model versions are compared
in [section 6](#6-closing-the-gaps-december-2026).

Measured motions come from PhaseSpace in the flume frame. Simulated motions are converted to that
frame (x, y, roll and pitch change sign) at the float origin. The PhaseSpace reference point is
undocumented. Pitch correlates positively with the measurement (+0.78 to +0.87), which confirms
the sign conventions. Statistics are over the full analysis windows; "corr" is the zero-lag
correlation of the simulated and measured time series.

![spectra](../assets/triton/spectra.png)

![time series](../assets/triton/timeseries.png)

![std ratios](../assets/triton/summary_ratios.png)

**Standard deviation, pywecsim / measured (correlation)**

| Channel | WT16 | WT17 | WT18 |
|---|---|---|---|
| float heave | 0.75 (0.78) | 0.85 (0.89) | 0.89 (0.90) |
| float pitch | 0.97 (0.78) | 0.96 (0.85) | 0.97 (0.87) |
| float surge, total | 0.92 (0.72) | 1.01 (0.90) | 1.02 (0.90) |
| float surge, f > 0.2 Hz | 1.21 (0.86) | 1.08 (0.95) | 1.08 (0.94) |
| float surge, f < 0.2 Hz (std meas / sim) | 81 / 29 mm | 58 / 32 mm | 56 / 34 mm |
| bow PTO payout | 1.18 (0.82) | 1.38 (0.89) | 1.40 (0.89) |
| port / stbd payout | 1.22 / 1.26 (0.76 / 0.77) | 1.27 / 1.31 (0.84 / 0.85) | 1.27 / 1.31 (0.86 / 0.86) |
| bow tendon tension | 1.10 (0.79) | 1.16 (0.83) | 1.16 (0.83) |
| port / stbd tension | 1.06 / 1.07 (0.77 / 0.79) | 1.02 / 1.02 (0.83 / 0.84) | 1.00 / 1.00 (0.83 / 0.84) |
| bow mooring tension | 0.58 (0.67) | 0.81 (0.82) | 0.84 (0.82) |
| stern mooring tension | 1.36 (0.50) | 1.10 (0.60) | 1.08 (0.61) |
| sway / roll / yaw | 0.08 / 0.41 / 0.92 | 0.07 / 0.46 / 0.89 | 0.14 / 0.46 / 0.83 |

**Power and extremes**

| | WT16 meas / sim | WT17 meas / sim | WT18 meas / sim |
|---|---|---|---|
| mean absorbed power, 3 PTOs [W, model scale] | 3.48 / 5.16 (×1.48) | 1.53 / 2.26 (×1.48) | 1.40 / 2.04 (×1.45) |
| bow / port / stbd power [W] | 1.60, 0.96, 0.92 / 2.27, 1.43, 1.45 | 0.76, 0.39, 0.37 / 1.15, 0.55, 0.56 | 0.69, 0.37, 0.35 / 1.04, 0.49, 0.50 |
| max tendon tension [N] | 311 / 330 (+6 %) | 268 / 268 (0 %) | 307 / 259 (−16 %) |
| min tendon tension [N] | 13.7 / 0.8 | 2.3 / 0 | −12.5 / 0 |
| slack events (bow) | 0 / 2 | 1 / 5 | 1 / 4 |
| end-stop events (bow) | 1 / 3 | 0 / 2 | 1 / 1 |
| max \|payout\| [mm] | 53.7 / 55.2 | 43.6 / 53.4 | 55.1 / 54.0 |
| mean bow mooring tension [N] | 9.0 / 4.2 | 6.8 / 4.4 | 6.6 / 4.3 |
| max bow mooring tension [N] | 31.0 / 15.3 | 25.1 / 17.8 | 28.9 / 19.1 |

For reference, D9 reports that OrcaFlex predicted the maximum tendon tension of these runs to
within 2.5 % and the maximum mooring tension to within 13–27 %. That model used OPI's own hull
geometry and Nemoh BEM, a lumped-mass mooring, and longer statistics over six realisations rather
than the measured phases.

### Sensitivity (WT16)

Standard-deviation ratio pywecsim / measured for WT16 (power: ratio of the means; max T: largest
simulated tendon tension, measured 311 N). These variants are relative to the baseline model; their
numbers are kept in `comparison_baseline.json` (`sensitivity`):

| Variant | heave | pitch | surge | bow payout | bow tension | port tension | bow mooring | power | max T [N] |
|---|---|---|---|---|---|---|---|---|---|
| base | 0.75 | 0.97 | 0.92 | 1.18 | 1.10 | 1.06 | 0.58 | 1.48 | 330 |
| incident wave from WG1 instead of WG2 (`wg1`) | 0.78 | 0.97 | 0.93 | 1.20 | 1.11 | 1.08 | 0.58 | 1.52 | 305 |
| ring and float drag × 0.5 (`cd_half`) | 0.80 | 1.08 | 0.99 | 1.26 | 1.15 | 1.20 | 0.61 | 1.80 | 388 |
| ring and float drag × 2 (`cd_double`) | 0.70 | 0.86 | 0.84 | 1.11 | 1.05 | 0.93 | 0.54 | 1.20 | 309 |
| linear damper, D10 nominal 0.345 N m s/rad (`linear_d10`) | 0.69 | 0.79 | 0.89 | 1.67 | 1.09 | 0.98 | 0.56 | 1.57 | 355 |
| linear damper, best fit 766–901 N s/m (`linear_fit`) | 0.77 | 1.00 | 0.93 | 1.09 | 1.10 | 1.08 | 0.58 | 1.43 | 325 |
| tendon stiffness 2·10⁴ N/m (`kt_soft`) | 0.75 | 0.95 | 0.92 | 1.19 | 1.11 | 1.06 | 0.58 | 1.48 | 324 |
| no end stops (`no_endstop`) | 0.75 | 0.97 | 0.92 | 1.18 | 1.10 | 1.06 | 0.58 | 1.48 | 323 |

The viscous drag of the ring and float has by far the largest effect: ×0.5…×2 moves the power
ratio from 1.80 to 1.20 and pitch by ±11 %. The documented linear damper (D10) gives 67 % too
much stroke and 21 % too little pitch. The identified laws, Carreau or best-fit linear, give
nearly the same statistics, because the stroke is dominated by the hydrodynamics. Tendon
compliance and the end stops change the statistics by less than 2 %; they affect only the
extremes.

## 5. What limits the agreement

This section is the diagnosis of the **baseline** model, written before the December 2026 work
packages. It is kept as written because it motivated them; what changed is in
[section 6](#6-closing-the-gaps-december-2026).

1. **Heave is under-predicted by 11–25 %; the deficit is largest for the steepest sea (WT16) and
   at 0.7–1.1 Hz.** The likely causes are the reconstructed hull, linear hydrostatics and
   Froude–Krylov forces on a 0.19 m-draft hull in 0.17–0.20 m waves, and the 0.8 Hz energy in the
   measured heave and payout, which looks like second-harmonic response. These are the main
   suspects. Nonlinear Froude–Krylov (`body.nonlinearHydro`) is available but was not used, to
   keep the run a priori.
2. **PTO payout is over-predicted by 18–40 % and power by about 45 %**, while the tensions agree
   to within 0–16 %. More stroke at about the same force points to the float–ring dynamics: ring
   added mass and drag, or tendon compliance. The PTO law is identified directly and is not the
   cause; the identified law already lowers the power error relative to the D10 linear damper,
   see the sensitivity study. The ring drag coefficients are taken from plots with unstated
   reference areas, and doubling them removes about 60 % of the power error (×1.48 → ×1.20). Adjusting them to
   fit is left undone on purpose.
3. **Surge, sway, roll and yaw.** Surge at wave frequency agrees (std ratio 1.08–1.21, correlation 0.86–0.95).
   Low-frequency surge, the mean mooring tension and its slow-drift spectrum are under-predicted:
   the bow line mean is 9.0 N measured and 4.2 N simulated for WT16. The cause is that the model
   has no mean or slow-drift second-order force. Mean-drift QTFs of the coupled float–ring system
   were not computed. Sway and roll in the tank come from small asymmetries (port/stbd preload
   differences, a 3.6 mm CoG offset, cable bundle, flume walls) that the symmetric model barely
   excites. Simulated yaw has the right magnitude but is not correlated with the measurement, so
   it is not resolved.
4. **Mooring.** The quasi-static legs omit line inertia, drag and the rubber cord's nonlinearity.
   D9 says the cord is stiffer at small and softer at large extension. They also omit the dynamics
   of the line floats, so high-frequency mooring tension is low.
5. **Extremes.** Slack and end-stop events are rare in the tank (at most one per run, ≤ 3·10⁻⁴ of
   the time). The model predicts 2–5 slack events per run on the bow tendon. This follows from
   the over-predicted stroke and is consistent with point 2. Maximum tension, one sample of a
   heavy-tailed process, is within 0–16 %.
6. **Wave input.** Linear reconstruction cannot remove model-radiated and model-reflected waves
   at the gauges, nor bound harmonics in WT16.

## 6. Closing the gaps (December 2026)

Four work packages addressed the shortcomings above, in the order WP4, WP3, WP2, WP1. The rule
throughout: no parameter is tuned to a simulated response. Parameters come from the drawings,
from published data selected by geometry, or from data that use no hydrodynamics (the PTO load
cells and payout). The PTO law is the one exception to a clean split: in the versions `base` to
`wp13` it is identified on the same runs WT16–18 that are reported (in-sample system
identification, see WP4). The cross-validated versions `wp4_cv` and `wp1_cv` identify it on
WT16 alone, so WT16 is their calibration run and WT17–18 are validation runs. The model versions
are cumulative and are all kept in `comparison.json` (`variants`, `variant_table`):

| Version | Contents |
|---|---|
| `base` | the original model (sections 2–4) |
| `wp4` | + PTO Coulomb/viscous friction and sheave inertia from the force balance |
| `wp3` | `wp4` + nonlinear hydrostatics and Froude–Krylov on the float (`nonlinearHydro = 2`, watertight hull) |
| `wp1_ring` | `wp4` + KC-dependent ring drag (D5 heave and surge laws, instantaneous KC per element) |
| `wp1` | `wp1_ring` + panel drag on the float hull (literature Cd); PTO law pooled over WT16–18 (in-sample) |
| `wp13` | `wp1` + nonlinear hydrostatics / Froude–Krylov |
| `wp4_cv`, `wp1_cv` | `wp4`, `wp1` with the whole PTO law (spring, damper, friction, inertia) identified on WT16 only — **`wp1_cv` is the headline model** |
| `wp1_disc` | `wp1_cv` with the ring drag referenced to the full disc instead of the annulus (sensitivity, M5) |

**Cross-validated headline.** WT16 is the calibration run of `wp1_cv`; WT17 and WT18 are
out-of-sample for the PTO law (spring, damper, friction, inertia). Two identified quantities
remain pooled over WT16–18: the end-stop law (WT16 has only 9 contact samples; it sets the WT18
largest tension) and the still-water mooring pretension (`static_from_data`).
Everything else comes from the drawings, the documents or the literature. The PTO law of WT16 differs little from the pooled one,
and so do the results (std ratio pywecsim / measured; power: ratio of the means):

| Channel | `wp1` (in-sample) WT16 / WT17 / WT18 | `wp1_cv`: WT16 (calibration) | `wp1_cv`: WT17 / WT18 (validation) |
|---|---|---|---|
| mean power | 0.93 / 0.89 / 0.87 | 0.93 | 0.90 / 0.88 |
| bow payout | 1.03 / 1.14 / 1.16 | 1.03 | 1.14 / 1.16 |
| port payout | 0.82 / 0.87 / 0.90 | 0.83 | 0.89 / 0.92 |
| bow tension | 1.03 / 1.07 / 1.07 | 1.03 | 1.07 / 1.07 |
| port tension | 0.89 / 0.86 / 0.85 | 0.89 | 0.86 / 0.85 |
| heave | 0.69 / 0.81 / 0.85 | 0.69 | 0.81 / 0.85 |
| pitch | 0.83 / 0.86 / 0.88 | 0.83 | 0.86 / 0.88 |
| max tension | 0.98 / 0.95 / 0.79 | 0.98 | 0.95 / 0.79 |

Correlations change by at most 0.01, std ratios by at most 0.015 (WT18 port payout). Per PTO, `wp1_cv` gives 1.07–1.11 × the measured bow power
and 0.68–0.79 × the stern powers. The tables below show the in-sample versions; the
`wp4_cv`/`wp1_cv` columns are in `variant_table` (`python examples/validation/triton_doc_tables.py
variants 30 wp4,wp4_cv,wp1,wp1_cv`).

![before / after](../assets/triton/before_after.png)

**Standard-deviation ratio pywecsim / measured (power: ratio of the means)**

| Channel (WT16 / WT17 / WT18) | `base` | `wp4` | `wp3` | `wp1_ring` | `wp1` | `wp13` |
|---|---|---|---|---|---|---|
| heave | 0.76 / 0.85 / 0.88 | 0.78 / 0.85 / 0.89 | 0.70 / 0.87 / 0.90 | 0.70 / 0.82 / 0.86 | 0.69 / 0.81 / 0.85 | 0.62 / 0.82 / 0.86 |
| pitch | 0.97 / 0.96 / 0.97 | 1.01 / 0.98 / 0.99 | 1.03 / 1.11 / 1.10 | 0.87 / 0.88 / 0.91 | 0.83 / 0.86 / 0.88 | 0.71 / 0.87 / 0.90 |
| surge | 0.93 / 1.01 / 1.02 | 0.93 / 1.01 / 1.02 | 1.29 / 1.18 / 1.17 | 0.88 / 0.96 / 0.97 | 0.82 / 0.89 / 0.90 | 0.91 / 0.94 / 0.94 |
| bow payout | 1.18 / 1.37 / 1.39 | 1.12 / 1.28 / 1.29 | 0.96 / 1.30 / 1.34 | 1.02 / 1.21 / 1.24 | 1.03 / 1.14 / 1.16 | 0.77 / 1.12 / 1.16 |
| port payout | 1.23 / 1.27 / 1.26 | 1.14 / 1.13 / 1.12 | 0.73 / 0.95 / 0.98 | 0.89 / 0.95 / 0.98 | 0.82 / 0.87 / 0.90 | 0.55 / 0.78 / 0.83 |
| bow tension | 1.10 / 1.16 / 1.16 | 1.10 / 1.16 / 1.15 | 0.92 / 1.15 / 1.17 | 1.03 / 1.10 / 1.11 | 1.03 / 1.07 / 1.07 | 0.80 / 1.03 / 1.04 |
| port tension | 1.07 / 1.02 / 1.00 | 1.09 / 1.05 / 1.03 | 0.81 / 0.92 / 0.91 | 0.93 / 0.91 / 0.90 | 0.89 / 0.86 / 0.85 | 0.67 / 0.77 / 0.77 |
| bow mooring | 0.58 / 0.81 / 0.84 | 0.58 / 0.81 / 0.84 | 0.85 / 1.01 / 1.03 | 0.55 / 0.77 / 0.81 | 0.51 / 0.67 / 0.70 | 0.59 / 0.79 / 0.81 |
| mean power | 1.49 / 1.48 / 1.45 | 1.32 / 1.24 / 1.21 | 0.71 / 1.03 / 1.04 | 0.99 / 0.99 / 0.98 | 0.93 / 0.89 / 0.87 | 0.47 / 0.73 / 0.75 |
| max tension | 1.07 / 1.00 / 0.84 | 1.04 / 1.00 / 0.84 | 0.91 / 0.98 / 0.88 | 0.98 / 0.95 / 0.82 | 0.98 / 0.95 / 0.79 | 0.88 / 0.94 / 0.84 |

**Zero-lag correlation with the measured time series**

| Channel (WT16 / WT17 / WT18) | `base` | `wp4` | `wp3` | `wp1_ring` | `wp1` | `wp13` |
|---|---|---|---|---|---|---|
| heave | 0.78 / 0.89 / 0.91 | 0.78 / 0.89 / 0.91 | 0.50 / 0.81 / 0.85 | 0.79 / 0.89 / 0.90 | 0.80 / 0.89 / 0.90 | 0.62 / 0.84 / 0.87 |
| pitch | 0.78 / 0.85 / 0.87 | 0.77 / 0.85 / 0.87 | 0.44 / 0.62 / 0.68 | 0.76 / 0.85 / 0.86 | 0.76 / 0.84 / 0.86 | 0.56 / 0.75 / 0.78 |
| surge | 0.73 / 0.90 / 0.90 | 0.72 / 0.90 / 0.90 | 0.67 / 0.88 / 0.88 | 0.72 / 0.88 / 0.89 | 0.62 / 0.85 / 0.84 | 0.75 / 0.90 / 0.89 |
| bow payout | 0.82 / 0.89 / 0.89 | 0.82 / 0.89 / 0.88 | 0.45 / 0.73 / 0.75 | 0.82 / 0.84 / 0.84 | 0.83 / 0.84 / 0.84 | 0.61 / 0.75 / 0.76 |
| port payout | 0.76 / 0.84 / 0.86 | 0.76 / 0.85 / 0.86 | 0.74 / 0.79 / 0.79 | 0.78 / 0.82 / 0.82 | 0.76 / 0.80 / 0.81 | 0.77 / 0.75 / 0.75 |
| bow tension | 0.79 / 0.84 / 0.83 | 0.78 / 0.84 / 0.83 | 0.47 / 0.66 / 0.68 | 0.79 / 0.80 / 0.80 | 0.79 / 0.79 / 0.79 | 0.63 / 0.71 / 0.71 |
| port tension | 0.77 / 0.83 / 0.83 | 0.76 / 0.82 / 0.83 | 0.73 / 0.77 / 0.77 | 0.77 / 0.80 / 0.81 | 0.75 / 0.78 / 0.79 | 0.78 / 0.76 / 0.75 |
| bow mooring | 0.67 / 0.82 / 0.83 | 0.67 / 0.82 / 0.82 | 0.57 / 0.78 / 0.79 | 0.68 / 0.81 / 0.81 | 0.63 / 0.79 / 0.79 | 0.68 / 0.81 / 0.81 |

### WP4: PTO friction and inertia

The tendon PTO is now a core plugin, `wecsim.pto.TendonPTOPlugin`, with viscous + regularised
Coulomb friction and the sheave/chain inertia (see
[Constraints & PTOs](../user-guide/constraints-ptos.md#tendon-ptos-pywecsim-extension)); the
identification is in section 1. The Coulomb friction force is 3.6–5.2 N on each tendon, which
is comparable to the damper force at small payout rates. With friction and inertia, the mean
power ratio falls from 1.45–1.49 to **1.21–1.32** and the
payout std ratio from 1.18–1.39 to 1.12–1.29 (bow) and from 1.23–1.27 to 1.12–1.14 (stern).
Heave, pitch, surge and the tensions change by less than 4 %. Friction therefore removes about a
third (WT16) to a half (WT18) of the power excess (power is the damper force times the payout
rate, as measured; the friction dissipates energy that the dampers then do not see, and slightly
reduces the stroke). The inertia term is small (2.4 kg on the bow sheave, ≤ 0.7 kg on the stern
ones).

**In-sample identification.** The PTO law (spring, Carreau damper, friction, inertia) is
identified from the PTO load cells and the payout of WT16–18, the same three runs that are
reported here, and tension, payout and power are reported channels. This is system
identification of the PTO's input/output relation, not a fit of simulated responses, but it is
not a calibrate-on-one / validate-on-others split. The cross-validated versions `wp4_cv` and
`wp1_cv` therefore use the whole PTO law identified on **WT16 alone** (`pto_block_from_run`;
the end stop, which WT16 hits only 9 samples, and the still-water mooring pretension stay
pooled over WT16–18). WT16 is then the calibration run and **WT17–18 are out-of-sample for the
PTO law**. The headline numbers of this page are those of `wp1_cv`; the
pooled versions are kept and labelled in-sample.

### WP3: nonlinear hydrostatics and Froude–Krylov

The hull above the waterline was added from the D6 side and end views: near-vertical topsides
following the waterplane outline up to a deck 0.077 m above the waterline aft of midships, falling
to 0.051 m at the bow (rounded deck edges and the PTO towers ignored). The watertight mesh
(`mesh_builder.float_closed_panels`, 0.1218 m³) reproduces the open-hull displacement exactly.
pywecsim, like WEC-Sim, decides wet or dry per panel centroid (no panel clipping, which is not
implemented), so the restoring force is a staircase with a step set by the panel rows; and the
nonlinear forces were held for 0.05 s between updates. **Both are numerical suspects**, so
`wp3_checks.py` (`wp3_checks.json`) tests them on the first 200 s of WT16 (`wp4` + nonlinear,
mode 2):

| WT16, first 200 s | heave std (corr) | pitch std (corr) | bow payout std (corr) | power |
|---|---|---|---|---|
| linear (`wp4`) | 0.74 (0.75) | 0.99 (0.79) | 1.09 (0.82) | 1.26 |
| coarse mesh (3 rows in the freeboard), 0.05 s hold | 0.70 (0.46) | 1.22 (0.41) | 1.06 (0.40) | 0.84 |
| coarse mesh, updated every step (0.01 s) | 0.65 (0.40) | 1.05 (0.39) | 0.93 (0.40) | 0.64 |
| medium mesh (4 rows), every step | 0.65 (0.41) | 1.06 (0.40) | 0.93 (0.39) | 0.65 |
| fine mesh (16 rows, 9800 panels), every step | 0.65 (0.41) | 1.05 (0.39) | 0.93 (0.40) | 0.64 |

* **The mesh is converged.** Coarse, medium and fine meshes agree within 1 % at full amplitude,
  so the centroid staircase is not the cause.
* **The 0.05 s hold was a real artefact.** On the same coarse mesh it inflates pitch by 16 % and
  power by 30 % at full amplitude. At 0.05× amplitude, against the linear model:

    | WT16 × 0.05 | heave std (corr) | pitch std (corr) | bow payout std (corr) |
    |---|---|---|---|
    | coarse mesh, 0.05 s hold | 1.34 (0.978) | 1.52 (0.947) | 1.84 (0.919) |
    | coarse mesh, every step | 1.05 (0.999) | 1.06 (0.997) | 1.08 (0.996) |
    | fine mesh, every step | 1.05 (0.999) | 1.06 (0.997) | 1.08 (0.996) |

    so the small-amplitude excess is the hold, not the mesh. With per-step updates the
  nonlinear model reproduces the linear one at small amplitude (std +5 to +8 %, correlation
  0.996–0.999; the remaining excess is the closed-mesh vs BEM hydrostatic stiffness). The
  earlier small-amplitude check of this page (correlation 0.9995) was not produced by a
  committed script and is withdrawn. **The example's default (`model.build_case`) is now one
  update per time step** (the core `simulationClass` default already was), and `wp3`, `wp13`
  and `wp3_m1` were rerun with it.
* **The decorrelation is not numerical.** With a converged mesh and per-step updates the
  correlations stay at 0.39–0.41 (linear 0.75–0.82) and heave falls further (0.65 against
  0.74). **Its cause is unresolved.** The candidates are the part of the hull that only the
  nonlinear model sees (the bow freeboard is 0.051 m against waves of Hs 0.17 m, so the bow deck
  is often immersed, and the deck shape, the PTO towers and the green-water loads are not known
  from the documents) and the inconsistency of nonlinear Froude–Krylov forces with radiation and
  diffraction that stay linear about the mean waterline. Neither has been tested.

Full windows, coarse mesh, per-step updates:

Std ratio:

| Channel (WT16 / WT17 / WT18) | `wp4` | `wp3` |
|---|---|---|
| heave | 0.78 / 0.85 / 0.89 | 0.70 / 0.87 / 0.90 |
| pitch | 1.01 / 0.98 / 0.99 | 1.03 / 1.11 / 1.10 |
| surge | 0.93 / 1.01 / 1.02 | 1.29 / 1.18 / 1.17 |
| bow payout | 1.12 / 1.28 / 1.29 | 0.96 / 1.30 / 1.34 |
| port payout | 1.14 / 1.13 / 1.12 | 0.73 / 0.95 / 0.98 |
| bow tension | 1.10 / 1.16 / 1.15 | 0.92 / 1.15 / 1.17 |
| port tension | 1.09 / 1.05 / 1.03 | 0.81 / 0.92 / 0.91 |
| bow mooring | 0.58 / 0.81 / 0.84 | 0.85 / 1.01 / 1.03 |
| mean power | 1.32 / 1.24 / 1.21 | 0.71 / 1.03 / 1.04 |
| max tension | 1.04 / 1.00 / 0.84 | 0.91 / 0.98 / 0.88 |

Correlation:

| Channel (WT16 / WT17 / WT18) | `wp4` | `wp3` |
|---|---|---|
| heave | 0.78 / 0.89 / 0.91 | 0.50 / 0.81 / 0.85 |
| pitch | 0.77 / 0.85 / 0.87 | 0.44 / 0.62 / 0.68 |
| surge | 0.72 / 0.90 / 0.90 | 0.67 / 0.88 / 0.88 |
| bow payout | 0.82 / 0.89 / 0.88 | 0.45 / 0.73 / 0.75 |
| port payout | 0.76 / 0.85 / 0.86 | 0.74 / 0.79 / 0.79 |
| bow tension | 0.78 / 0.84 / 0.83 | 0.47 / 0.66 / 0.68 |
| port tension | 0.76 / 0.82 / 0.83 | 0.73 / 0.77 / 0.77 |
| bow mooring | 0.67 / 0.82 / 0.82 | 0.57 / 0.78 / 0.79 |

**WP3 is not adopted in the headline model**; `wp13` (WP1 + nonlinear) shows the same
degradation. Compared with the earlier runs with the 0.05 s hold, per-step updates
lower the `wp3` pitch excess (1.19–1.21 → 1.03–1.11) and power (0.92–1.27 → 0.71–1.04) and change
heave by −7 to −2 %; the correlations stay low (heave 0.50–0.85, pitch 0.44–0.68, against
0.78–0.91 and 0.77–0.87 linear). Heave changes by −10 % to +2 % against `wp4`, so nonlinear
hydrostatics do **not** close the heave deficit. Mode 1 (mean free surface, no wave stretching;
WT16 only, `sensitivity` in `comparison.json`) decorrelates less (heave 0.57, pitch 0.56, bow
payout 0.60) but still far more than the linear model.

### WP1: drag from physics

**Ring.** The constant C_d of 3.0 (heave) and 5.0 (horizontal) is replaced by the D5 Cd(KC) laws
of the Triton ring itself (`heave_plate:triton_d5_heave`, `heave_plate:triton_d5_surge`,
[heave-plate laws](../user-guide/bodies.md#heave-plate-laws)), evaluated per element from the
instantaneous relative-velocity KC (KC = 2π a/OD). The D5 ring is the same Oscilla design family
at 1:75–1:36, so it is the geometry match; the Brown et al. (2018) open flat plate, Li et al.
(2013) and Tao & Thiagarajan (2003) curves are alternatives (at KC 0.2–0.6 they span Cd ≈ 5–15,
the D5 extrapolation lies inside). **In the flume the ring works at KC 0.05–0.4 in heave (median
0.2) and 0.02–0.14 horizontally**, below the smallest D5 KC (0.52 and 0.79). There the law is
extrapolated along the slope of its first two points for at most a factor 3 in KC and then held
constant. In heave the clamp is at KC 0.173 (Cd ≈ 9), so the law is a constant 9 for about half
of the heave samples and 6–9 above. **Horizontally the clamp is at KC 0.263 (Cd 23.7), above the
whole flume range (0.02–0.14), so the horizontal law is in effect a constant Cd ≈ 24, almost
5× the old 5.0**; its KC dependence plays no role. This extrapolation is the largest single
assumption of the new model; the ensemble brackets it (D5 lower / median / upper envelopes,
×0.7–1.4). Two further caveats on the alternative datasets: Tao & Thiagarajan's Fig. 3 has a
sharp dip below KC 0.078 that the table omits, and their 4.0·KC^-1/4 fit applies to the
uni-directional shedding regime only (independent regime: 0.15·KC^-3/4). The D5 surge
"Ca = Cm − 1" is an assumption (a forced-oscillation fit may already report the added-mass
coefficient); the model does not use it (BEM added mass).

**Reference area and length scale (assumptions).** D5 states no reference area, no KC length
and no KC definition; it cites a Morison formulation and the 1:75–1:36 rings only (the
definitions are presumably in Mundon et al. 2017, EWTEC, which we do not have). The other
sources reference Cd to the plate area projected normal to the motion (Brown et al. 2018:
"projected area of the heave plate normal to the flow"; Li et al. 2013: "the area of the plate";
Tao & Thiagarajan 2003b: the disk area) and KC to the outer diameter or width. For an open
annulus the projected area normal to the motion is the annulus, so the model uses the **annulus
plan area (0.380 m²) in heave, OD·h (the side projection) horizontally, and KC = 2π a/OD**. If D5 used
the full disc (1.150 m², 3.03×), the drag force for the same Cd would be three times larger. The
ensemble does not cover this (its ×0.7–1.4 factor is far smaller), so it is reported as an
uncovered uncertainty and as the sensitivity version `wp1_disc` (`wp1_cv` with the full-disc
area; `variant_table` in `comparison.json`): with the full disc, mean power falls from 0.93 / 0.90 / 0.88 to 0.68 / 0.82 / 0.85 (WT16 / 17 /
18), heave from 0.69–0.85 to 0.57–0.79 and pitch from 0.83–0.88 to 0.63–0.78; power, heave, pitch, surge, stern
tension and mooring move away from the measurement in all three runs. The data therefore favour the
annulus, but that is a statement about the fit, not a definition, and it is not used to choose
the area (that would be tuning to the reported channels). Brown et al. do not say whether their
open plate's area excludes the hole either, and the D4 full-scale plate (30 m × 6 m) maps
inconsistently onto the 1:30 ring (OD 1.21 m ↔ 36 m, ID 0.99 m ↔ 30 m), so the D5 ring being
"the same design" is plausible from the photos but not documented.

The D5 Ca(KC) is flat (2.8 ± 0.1 for KC 0.5–6.3) and within 20 % of the BEM
added mass, so the BEM added mass is kept and Ca enters only the ensemble (×0.85–1.25).

**Float.** The four Morison quadrants are replaced by panel drag on the wetted hull
(`body.panelDrag`, `side='upstream'`, relative velocity) with C_d = 1.9 normal to the bottom
(DNV-RP-C205, flat plate normal to the flow) and 1.0 horizontally (bluff body), not fitted.

Effect, relative to `wp4`:

* **Ring drag (`wp1_ring`) removes the power excess**: mean power ratio 0.98–0.99, bow payout
  1.02–1.24, stern payout 0.89–0.98, bow tension 1.03–1.11. Correlations stay at 0.68–0.90
  (slightly lower than `wp4`). Heave drops a further 3–10 % (0.70–0.86) and pitch by 8–14 %
  (0.87–0.91).
* **Float panel drag (`wp1`)** lowers everything by another 2–13 % (bow mooring −9 to −13 %,
  power −6 to −11 %): power 0.87–0.93,
  pitch 0.83–0.88, surge 0.82–0.90, bow mooring 0.51–0.70. It moves heave and pitch *away* from
  the measurement, so either the literature Cd is too high for this hull or the heave/pitch
  deficit has another cause (section 5, point 1). It is kept in the headline because it was
  fixed a priori; the ensemble varies it ×0.5–2.
* **The total power is now right for partly the wrong reason.** Per PTO, `wp1` gives
  1.07–1.11 × the measured bow power and 0.68–0.78 × the stern powers (baseline: 1.36–1.60 on
  all three). The bow/stern split follows pitch, which is 12–17 % low. The slack events on the
  bow tendon fall from 2–5 per run to 1–3 (measured 0–1). The measured end-stop hits are one
  in WT16 and one in WT18: `wp1` reproduces neither (`base` has 2 in WT16 and 1 in WT18). Without
  the cross-body radiation terms (`b2b = 0`, see [b2b](#body-to-body-radiation-coupling-b2b)) `wp1`
  had one WT18 hit and `base` 3 in WT16: a single hit is a threshold event that a 1 % change in
  the bow stroke can switch on or off.

### WP2: the submerged runs WT23–28

WT23–25 repeat the seas of WT16–18 with the float ballasted under water (60.5 kg of lead) and
hanging from the mooring floats; WT26–28 are the 50-year contour (Hs 0.21–0.33 m). WT27 (trial 02)
and WT28 have no PhaseSpace. The submerged float is a different BEM problem: `submerged.py` solves
the closed hull and the ring at depth with Capytaine at h = 2.7 m, without symmetry, at three hull
depths. The hull depth is measured by the 31 hull pressure transducers (relative to the floating
draft). It oscillates slowly between 0.16 and 0.84 m (period ≈ 35 s; D9: "≈ 200 s full scale"),
with run means of 0.54 (WT23), 0.44, 0.42, 0.38, 0.22 and 0.26 m (WT28); the PhaseSpace z offset
is not consistent between test days. The outputs of the three depth runs (0.25, 0.45, 0.65 m)
are interpolated to the measured low-passed depth at every sample. Undocumented and assumed: the
lead position (sump), the tendon shortening (0.25 m, the minimum that keeps the ring off the
floor at the deepest submergence) and the survival-mooring line elasticity. Motions are compared above 0.2 Hz (the slow depth oscillation is not modelled).

!!! warning "Static imbalance: the submerged model is held up by an artificial 78–88 N lift"
    As built from the documents, the submerged model is too heavy to hang from its floats:
    float + 60.5 kg lead weigh 852.7 N, the closed hull displaces 0.1218 m³ (1195 N), the ring's
    net weight is 433.8 N, so the system is 91.5 N heavy, and the two 1.5 L line floats can
    carry at most about 26.5 N. The static-balance plugin (as in the floating runs, where it
    corrects −0.3 N) makes the initial pose an equilibrium with a constant wrench; here it
    applies **78–88 N upward on the float** at every depth (`static_correction` in
    `submerged.json`). That is about 8.4 kg missing: less lead than documented, lead outside the
    hull, more hull volume (deck, towers) than reconstructed, or trapped air. A second,
    possibly related inconsistency: the upper mooring length solved from the measured
    still-water mooring tension is **1.05–1.26 m, not the documented 1.67 m** (it grows with the
    BEM hull depth: 1.05–1.11 m at 0.25 m, 1.10–1.17 m at 0.45 m, 1.18–1.26 m at 0.65 m).

    The sensitivity cases (`submerged.py --sens`, `static_sensitivity` in `submerged.json`,
    WT23 / WT24, wave-frequency std ratios):

    | Case | static lift [N] | bow payout | port payout | bow tension | pitch (corr) | power |
    |---|---|---|---|---|---|---|
    | `wp1` (lead 60.5 kg, solved lines) | 78–86 | 1.61 / 1.79 | 2.37 / 3.01 | 1.16 / 1.11 | 0.84 (0.52) / 1.09 (0.56) | 3.05 / 3.26 |
    | `wp1_lead` (lead 52.1 kg) | −4…+3 | 1.62 / 1.87 | 2.43 / 3.07 | 1.17 / 1.14 | 0.91 (0.60) / 1.12 (0.67) | 3.16 / 3.49 |
    | `wp1_line` (lines 1.67 m) | 91 | 1.59 / 1.60 | 2.24 / 2.93 | 1.15 / 1.03 | 0.59 (0.39) / 0.88 (−0.03) | 2.87 / 2.76 |
    | `wp1_lead_line` (both) | 8 | 1.61 / 1.65 | 2.29 / 2.95 | 1.16 / 1.05 | 0.63 (0.41) / 0.92 (0.07) | 2.94 / 2.90 |

    Assigning the imbalance to the lead removes the artificial lift and changes the strokes and
    the power by only 1–7 % (pitch correlation improves from 0.52–0.56 to 0.60–0.67), so the
    stroke and power excess does not come from the static correction. The other assignment,
    extra buoyancy high on the hull (which would also change the pitch restoring), was not
    tested; `wp1_lead` also keeps the BEM and panel-drag mesh of the documented-lead centre of
    gravity (about 3 mm away). With the documented
    1.67 m upper lines the model's mooring goes slack (zero tension in still water and in waves,
    against 11–12 N measured), the float loses its pitch restoring from the lines and the pitch
    correlation collapses. The line-float geometry of the model (anchor and float positions
    relative to the hull, or the hull-depth reference) is therefore not that of the tank. **The
    cause of both inconsistencies is unresolved**; the headline submerged model keeps the
    documented lead and the solved lines, and the pitch and stroke results carry this
    uncertainty.

![submerged](../assets/triton/submerged.png)

**Wave-frequency (> 0.2 Hz) standard-deviation ratio pywecsim / measured, `wp4` / `wp1`** (power:
ratio of the means; pk-pk: largest minus smallest value in the analysis window, which reproduces the D9 Table 5 values)

| Run | mean depth [m] | bow payout | stern payout (port, stbd) | bow tension | stern tension (port) | pitch | mean power | bow T_pp `wp4`, `wp1` / meas [N] | bow payout pk-pk `wp4`, `wp1` / meas [mm] |
|---|---|---|---|---|---|---|---|---|---|
| WT23 | 0.54 | 1.66 / 1.61 | 2.40, 2.13 / 2.37, 2.10 | 1.19 / 1.16 | 1.39 / 1.38 | 1.12 / 0.84 | 3.15 / 3.05 | 149, 145 / 147 | 34, 33 / 31 |
| WT24 | 0.44 | 1.99 / 1.79 | 3.66, 3.39 / 3.01, 2.81 | 1.20 / 1.11 | 1.55 / 1.39 | 1.85 / 1.09 | 4.12 / 3.26 | 151, 131 / 132 | 39, 32 / 24 |
| WT25 | 0.42 | 2.45 / 2.11 | 4.12, 3.93 / 3.28, 3.17 | 1.30 / 1.17 | 1.59 / 1.38 | 1.80 / 1.07 | 5.01 / 3.71 | 160, 126 / 92 | 47, 36 / 18 |
| WT26 | 0.38 | 1.24 / 1.21 | 2.20, 2.02 / 2.11, 1.93 | 1.06 / 1.03 | 1.36 / 1.33 | 1.32 / 0.88 | 2.25 / 2.10 | 237, 223 / 250 | 73, 68 / 63 |
| WT27 | 0.22 | 1.28 / 1.22 | 2.48, 2.30 / 2.20, 2.04 | 1.08 / 1.03 | 1.43 / 1.35 | – | 2.28 / 1.98 | 261, 244 / 234 | 88, 79 / 64 |
| WT28 | 0.26 | 1.53 / 1.68 | 2.56, 2.39 / 2.35, 2.20 | 1.17 / 1.25 | 1.48 / 1.43 | – | 2.61 / 2.71 | 253, 265 / 332 | 83, 88 / 57 |

**D9 Table 5: reduction of the bow pk-pk values from floating to submerged** (1 − submerged /
floating). "Measured here" is our processing of the same records; it reproduces D9 to within 1 %.

| Pair (floating → submerged) | tension: D9 / measured here / `wp4` / `wp1` | payout: D9 / measured here / `wp4` / `wp1` |
|---|---|---|
| WT16 → WT23 | 0.51 / 0.51 / 0.54 / 0.52 | 0.67 / 0.67 / 0.67 / 0.64 |
| WT17 → WT24 | 0.50 / 0.50 / 0.44 / 0.48 | 0.71 / 0.71 / 0.58 / 0.62 |
| WT18 → WT25 | (not in D9) / 0.71 / 0.38 / 0.48 | (not in D9) / 0.83 / 0.53 / 0.61 |

**Extremes in the 50-year seas (WT26–28)**

| Run | max tension meas / `wp4` / `wp1` [N] | min tension meas / `wp4` / `wp1` [N] | slack events, all tendons, meas / `wp4` / `wp1` | end-stop events meas / sim | max payout meas / `wp4` / `wp1` [mm] | max mooring tension meas / `wp4` / `wp1` [N] |
|---|---|---|---|---|---|---|
| WT26 | 272 / 307 / 295 | 7 / 40 / 46 | 0 / 0 / 0 | 0 / 0 | 41 / 47 / 43 | 52 / 40 / 38 |
| WT27 | 236 / 316 / 299 | −6 / 0 / 2 | 1 (bow) / 1 (stbd) / 1 (stbd) | 0 / 1 (`wp4`), 0 (`wp1`) | 36 / 52 / 48 | 85 / 81 / 68 |
| WT28 | 218 / 270 / 275 | −117 / 6 / 10 | 4 (bow) / 0 / 0 | 0 / 0 | 30 / 48 / 47 | 84 / 84 / 107 |

What the submerged runs show:

* **The tension fluctuation is roughly right, the stroke is not.** Bow tension std is 3–30 % high
  and the bow tension pk-pk is within ±15 % in four of six runs, but the bow payout is 1.2–2.5 ×
  and the stern payouts 2–4 × the measured values, so the mean power is **2–5 × too high**
  (`wp4`; `wp1` 2.0–3.7 ×). The error is largest where the measured stroke is smallest
  (WT25: 18 mm bow pk-pk, 1 mm stern std).
* **The error is not hydrostatic.** The submerged float has no waterplane and no deck immersion,
  yet the stroke excess is larger than in the floating runs. So the floating-run stroke excess was
  not a hydrostatic effect either, which agrees with WP3.
* **KC ring and float drag do not explain it.** Together (`wp1` vs `wp4`) they change the
  submerged power by only −26 % to +4 %. In the floating runs the ring KC
  law fixed the *total* power; the submerged runs show that it is not the whole story.
* **The PTO law fails at small strokes: a hydrodynamics-free replay.** `pto_replay.py` drives
  the identified PTO law (Carreau damper + friction, massless) with the *measured* tendon
  tension minus the measured spring and end-stop forces and solves it for the payout rate (plus
  a constant offset per tendon that removes the drift, i.e. the static preload difference of
  the run). No hydrodynamic model is involved (`pto_replay.json`):

    | Runs | payout-rate std ratio replay / measured | correlation | damper power ratio, total |
    |---|---|---|---|
    | WT16–18 (floating, in-sample for the law) | 1.04–1.07 | 0.99–1.00 | 1.07–1.09 |
    | WT23–25 (submerged, seas of WT16–18) | 1.35–2.14 | 0.68–0.95 | 2.13–2.64 |
    | WT26–28 (submerged, 50-year seas) | 1.21–2.49 | 0.53–0.98 | 1.72–2.62 |

    Fed with the measured force, the law reproduces the floating payout rate but over-predicts
  the submerged one by up to 2.5× and the damper power by 1.7–2.6×. In WT23–25 the payout std is
  only 1–2 mm and the payout rate is below 5 mm/s for 78–91 % of the time (floating: 14–30 %);
  there the spring (1.5–3.6 N std) and damper forces (4–8 N std) are no larger than the
  force-balance residual (4–8 N std). The tank PTO resists small, slow motions more than the identified law:
  stiction (break-away above the sliding friction), backlash and seal stick-slip are the
  candidates. The regularised Coulomb term cannot hold the PTO still: below v_ε (picked from a
  5-point grid) it is a viscous term of slope F_c/v_ε = 520–1800 N s/m, and on the starboard
  tendon (v_ε = 10 mm/s) that covers almost the whole submerged range. (An earlier version of this page compared effective linear
  damping, 1090–1290 N s/m submerged against 690–960 floating. That comparison was misleading:
  the identified shear-thinning law itself already predicts 979–1217 N s/m at the submerged
  rates, `c_eff_law_on_meas_rates` in the JSON.)
* **Apportioning the submerged error.** The replay gives the part of the power error that the
  PTO law alone causes, whatever the hydrodynamics: 1.7–2.6× of the simulated 2.0–3.7× (`wp1`).
  The remainder, simulated / replay = 1.0–1.45×, together with the 3–30 % excess in the bow
  tension std, is what the submerged-float hydrodynamics, the depth and tendon-length
  assumptions and the static imbalance (below) have to account for. In the floating runs: friction
  removes a third to a half of the power excess; KC ring drag the rest (1.21–1.32 → 0.98–0.99);
  nonlinear hydrostatics change nothing systematically (see WP3); float drag lowers all responses
  by 2–13 %.
* **D9 Table 5.** The model reproduces the floating → submerged reduction for the short-period
  sea (WT16 → WT23: tension 0.52–0.54 vs 0.51, payout 0.64–0.67 vs 0.67), but under-predicts it in
  the long-period seas (WT18 → WT25: tension 0.38–0.48 vs 0.71, payout 0.53–0.61 vs 0.83). The
  measured reduction *grows* with wave period; the model's does not.
* **Extremes (WT26–28).** No end-stop hits measured, as D9 reports, and none in `wp1` (`wp4` has one in WT27). The largest
  tension is over-predicted by 8–34 % (272/236/218 N measured). The measured WT28 bow tension goes
  to −117 N four times (slack, then a snap the load cell reads as compression); the model's bow
  tendon never goes slack in WT28. The maximum payout is over-predicted by 5–60 %, consistent
  with the stroke excess.

### Uncertainty ensemble

`examples/validation/triton_ensemble.py` (tool:
[`wecsim.ensemble`](../user-guide/mcr.md#uncertainty-ensembles-pywecsim-extension)) draws a
20-member Latin hypercube over the inputs the documents leave open: the D5 heave-law envelope
(lower / median / upper), a drag scale factor 0.7–1.4 (Reynolds and edge effects; not the factor-3 reference-area ambiguity), ring added mass ×0.85–1.25,
float drag ×0.5–2, float inertia ×0.85–1.15, tendon stiffness 2–8·10⁴ N/m and PTO friction
×0.8–1.2, on `wp1` (pooled, in-sample PTO law; rerun with `b2b = 1`). To keep the cost sensible every member runs only the
first 600 s of each analysis window (`--max-dur 600`); the measured statistics use the same
window. Runs: WT16–18, the 1:20 Tests 15 (IWS2) and 19 (IWS4), and the submerged WT23–24
(depth-matched, three BEM depths each).

![ensemble](../assets/triton/ensemble.png)

**Ensemble 5–95 % band divided by the measured value (median in brackets); in = measured value inside the band.** 1:30 floating:

| Output | WT16 | WT17 | WT18 |
|---|---|---|---|
| heave | 0.46–0.76 (0.69) **out** | 0.64–0.85 (0.82) **out** | 0.71–0.89 (0.87) **out** |
| pitch | 0.49–0.95 (0.83) **out** | 0.62–0.95 (0.87) **out** | 0.69–0.97 (0.87) **out** |
| surge | 0.76–0.91 (0.83) **out** | 0.77–1.01 (0.85) **in** | 0.80–1.04 (0.88) **in** |
| bow payout | 1.00–1.19 (1.07) **in** | 1.06–1.56 (1.25) **out** | 1.11–1.74 (1.29) **out** |
| port payout | 0.55–1.09 (0.88) **in** | 0.79–1.07 (0.94) **in** | 0.87–1.24 (1.04) **in** |
| bow tension | 1.01–1.14 (1.05) **out** | 1.03–1.30 (1.14) **out** | 1.03–1.38 (1.15) **out** |
| port tension | 0.65–1.06 (0.91) **in** | 0.78–0.99 (0.90) **out** | 0.82–0.99 (0.92) **out** |
| bow mooring | 0.46–0.56 (0.51) **out** | 0.56–0.75 (0.64) **out** | 0.61–0.80 (0.69) **out** |
| mean power | 0.65–1.31 (0.99) **in** | 0.77–1.19 (1.02) **in** | 0.79–1.25 (1.09) **in** |
| max tension | 0.89–1.07 (1.01) **in** | 0.92–1.10 (1.00) **in** | 0.97–1.21 (1.02) **in** |
| **inside the band** | **5 / 10** | **4 / 10** | **4 / 10** |

1:20 (Tests 15, IWS2, and 19, IWS4):

| Output | T15 | T19 |
|---|---|---|
| heave | 0.79–1.00 (0.96) **in** | 0.85–0.96 (0.94) **out** |
| pitch | 0.53–0.70 (0.67) **out** | 0.83–0.99 (0.92) **out** |
| surge | 1.16–1.34 (1.26) **out** | 0.58–0.67 (0.63) **out** |
| bow payout | 0.85–1.16 (1.03) **in** | 0.66–1.19 (1.02) **in** |
| port payout | 0.58–0.89 (0.77) **out** | 0.54–0.86 (0.77) **out** |
| bow tension | 0.73–0.95 (0.86) **out** | 0.63–1.05 (0.92) **in** |
| port tension | 0.60–0.84 (0.77) **out** | 0.52–0.73 (0.67) **out** |
| mooring 1 | 0.79–0.84 (0.82) **out** | 0.65–0.74 (0.70) **out** |
| mean power | 0.45–0.92 (0.74) **out** | 0.40–1.14 (0.88) **in** |
| max tension | 0.91–0.95 (0.92) **out** | 0.95–1.01 (0.99) **in** |
| **inside the band** | **2 / 10** | **4 / 10** |

1:30 submerged (wave-frequency part, depth-matched):

| Output | WT23 | WT24 |
|---|---|---|
| pitch (wf) | 0.48–0.93 (0.82) **out** | 0.44–1.38 (1.07) **in** |
| bow payout (wf) | 1.54–2.13 (1.69) **out** | 1.68–2.91 (1.86) **out** |
| port payout (wf) | 2.30–3.65 (2.49) **out** | 2.72–4.87 (3.16) **out** |
| bow tension (wf) | 1.13–1.38 (1.20) **out** | 1.07–1.56 (1.14) **out** |
| port tension (wf) | 1.35–1.81 (1.43) **out** | 1.33–1.92 (1.44) **out** |
| mean power | 2.87–5.50 (3.33) **out** | 2.82–7.00 (3.56) **out** |
| bow tension pk-pk | 0.96–1.26 (1.03) **in** | 0.87–1.33 (0.96) **in** |
| bow payout pk-pk | 1.02–1.56 (1.14) **out** | 1.12–2.12 (1.26) **out** |
| **inside the band** | **1 / 8** | **2 / 8** |

Coverage (measured value inside the 5–95 % band): **13 of 30 outputs for WT16–18, 6 of 20 for
the 1:20 tests and 3 of 16 for WT23–24** (without the cross-body radiation terms: 14, 5 and 3). The band is the 5th–95th percentile (linear
interpolation) of n = 20 members (18 for WT16), which is essentially the 2nd–19th order
statistic, so each coverage count carries a sampling noise of about ±1 output; n ≥ 50 would be
needed for firmer counts. The ensemble varies only the inputs listed above, around the pooled
(in-sample) PTO law. It does **not** cover the drag reference area (annulus vs full disc, a factor
3, see WP1), the KC length, the choice of heave-plate dataset, or the submerged static imbalance.

* **Floating 1:30.** Mean power and the largest tension are inside the band in all three runs,
  and the power band is wide (0.65–1.31 × in WT16): the open inputs alone allow about ±30 % in
  power. Heave is outside the band, below it, in every run, so the input uncertainties cannot
  explain the heave deficit. The upper edge of the pitch band (0.95–0.97) just misses. In WT17–18
  the bow payout and tension bands lie above the measurement. The bow mooring band lies far below
  it, because the model has no drift force.
* **1:20.** In IWS4 (Test 19) power, bow payout and bow tension are inside. In IWS2 (Test 15) only
  the bow payout and heave are: the measured power lies above the band (0.45–0.92 ×), and pitch,
  surge, the stern channels and the mooring are outside. The plate drag law over-damps the 1:20 model over
  its whole uncertainty range.
* **Submerged.** Only the bow tension pk-pk (and WT24 pitch) are inside. The stroke and power
  excess (power band 2.8–7 ×) is far outside the input uncertainty, so it is a structural model
  error, not a parameter error (see WP2).
* **Cost and failures.** 20 members × 7 runs = 220 simulations of 600 s (the submerged runs at
  three depths each). Two WT16 members diverged in the explicit PTO-inertia update and are
  dropped (WT16 uses 18 members): the one that also failed in the earlier run without the
  cross-body radiation terms (tendon stiffness 7.3·10⁴ N/m, lower drag envelope) and, with
  `b2b = 1`, a second one (6.2·10⁴ N/m, also the lower drag envelope). The shear-thinning
  damper's slope at high payout rate is too small for the lagged-acceleration scheme. The new
  `inertia_scheme="implicit"` of `TendonPTOPlugin` removes the inertia/damping limit m/c that
  these members violated. It is not unconditionally stable: the
  tendon stiffness stays explicit, so dt·(k_t + k)/(c + m/dt) < 2.8 is still required (see the
  [user guide](../user-guide/constraints-ptos.md)). For WT16 (`wp1_impl` against `wp1`) the implicit and
  explicit schemes agree within 0.2 % on every reported std ratio and correlation (power 0.15 %) (`sensitivity` → `wp1_impl`
  in `comparison.json`), so the published runs are unaffected.

### Body-to-body radiation coupling (b2b)

The float and the ring are solved as one Capytaine problem, so the BEM file holds the full
12 × 12 added-mass, damping and radiation-IRF matrices. Until December 2026 the time-domain
model left `simu.b2b` at its WEC-Sim default of 0 and therefore used only the two 6 × 6
diagonal blocks: the radiation force on each body from the other body's motion was dropped
(the excitation, from the coupled diffraction problem, was complete). `model.build_case` now
sets `b2b = 1` by default, and every version on this page (and the submerged runs and the
ensemble) was rerun with it. The cross terms are small: the float–ring heave added mass is
1–3 % of the geometric mean of the two diagonal terms over the wave band (−3.2 kg against
235 kg and 61 kg at 0.3 Hz, `bem_info.json`), in the submerged cases ≤ 4 %. The cross
radiation damping is 1–3 % of the float's own heave damping, but 30–120 × the ring's own (0.3–0.9 Hz): the
deep ring radiates little, so the radiation force on the ring is set mainly by the float's
motion.

Nothing was re-tuned. The PTO laws come from the load cells alone (`pto_identification.py` and
`pto_replay.py` use no hydrodynamic model), and the static balance does not involve radiation.
The headline without the cross terms is kept as `wp1_cv_b2b0` (`variant_table` in
`comparison.json`); the submerged `wp1` without them is the `wp1_b2b0` variant of `compare.py`:

| Channel (WT16 / WT17 / WT18) | `wp1_cv_b2b0` (before) | `wp1_cv` |
|---|---|---|
| mean power | 0.925 / 0.904 / 0.886 | 0.931 / 0.898 / 0.876 |
| bow / stern power | 1.11 / 0.77, 1.10 / 0.71, 1.09 / 0.69 | 1.11 / 0.78, 1.09 / 0.71, 1.07 / 0.69 |
| heave | 0.686 / 0.806 / 0.853 | 0.693 / 0.806 / 0.851 |
| pitch | 0.831 / 0.860 / 0.880 | 0.833 / 0.861 / 0.880 |
| bow payout | 1.026 / 1.154 / 1.178 | 1.027 / 1.142 / 1.163 |
| port payout | 0.822 / 0.894 / 0.928 | 0.827 / 0.888 / 0.918 |
| bow tension | 1.030 / 1.075 / 1.073 | 1.031 / 1.069 / 1.065 |
| port tension | 0.881 / 0.857 / 0.854 | 0.885 / 0.856 / 0.852 |
| bow mooring | 0.504 / 0.670 / 0.703 | 0.506 / 0.671 / 0.703 |

Std ratios change by at most 0.015 (WT18 bow payout) and correlations by at most 0.004. In the
submerged runs (`wp1`, WT23–28) the power ratio changes by −0.03 to +0.01 (WT23: 3.08 → 3.05)
and the other wave-frequency std ratios and correlations by ≤ 0.01. **The coupling explains none
of the deficits listed below**: heave stays 15–31 % low and pitch 12–17 % low, so the bow/stern
power split is unchanged. The only qualitative change is threshold events: `wp1` no longer
has the single WT18 end-stop hit, `base` has 2 instead of 3 in WT16, and `wp4` gains one in
the submerged WT27. The WP3 convergence study (`wp3_checks.py`, `wp3_checks.json`) and the
PTO-replay are relative or hydrodynamics-free checks and were not rerun; the WP3 checks use
`b2b = 0`.

### What remains unexplained

1. **Heave is 15–31 % low in the headline model** (WT16 worst) and 10–38 % low in the nonlinear versions. The
   candidates are the reconstructed hull (no CAD: displacement and waterplane area are right, but
   the flare is not known), the undocumented PhaseSpace reference point (if it is not at the
   float origin, the "heave" channel mixes in pitch), and second-order and bound-wave content in
   the steep WT16 input (the measured 0.8 Hz energy). The float–ring radiation coupling is not
   the cause: including it changes heave by ≤ 0.007 ([b2b](#body-to-body-radiation-coupling-b2b)).
2. **Pitch is 12–17 % low with the new drag**, so the bow/stern power split is wrong: bow
   1.07–1.11 ×, stern 0.68–0.79 × (unchanged by the b2b coupling). The pitch inertia is from the drawings; the ensemble varies it
   by ±15 %.
3. **The ring drag below the measured KC.** The flume KC (0.02–0.4) lies under the smallest D5 KC
   (0.52 heave, 0.79 surge). The extrapolation, clamped at a factor 3 in KC, is the largest single
   assumption of the headline model. The same law over-damps the 1:20 trough
   ([1:20 page](triton_wep.md#8-closing-the-gaps-december-2026)). Forced-oscillation data for an
   annular ring at KC 0.02–0.5 are needed; none of the four published datasets reaches below
   KC 0.2 for this geometry.
4. **The submerged stroke excess**: the small-amplitude PTO law (stiction, backlash; the
   tension-driven replay attributes 1.7–2.6× of the 2.0–3.7× power excess to it), the
   submerged-float hydrodynamics, the static imbalance (78–88 N artificial lift, about 8.4 kg
   missing) and the line-float geometry (upper line 1.05–1.26 m solved against 1.67 m documented;
   with 1.67 m the model's mooring goes slack), and the long-period floating → submerged
   reduction (WT18 → WT25: 0.38–0.48 simulated against 0.71 measured).
5. **Low-frequency surge and the mean mooring tension.** There is still no second-order drift
   force, and the bow mooring std is now 30–50 % low.
6. **Sway, roll and yaw** come from tank asymmetries that the symmetric model does not contain
   (unchanged).
7. **Snap loads.** The WT28 bow tendon goes slack and then snaps four times in the tank (minimum
   −117 N on the load cell); the model does not reproduce this.

## Assumptions not fixed by the documents

| Quantity | Value used | Basis |
|---|---|---|
| hull shape (keel line, outline, sections) | traced from D6 sheets 1 and 3; fullness q = 1.17 sets the displacement | no CAD/offsets published |
| fairlead / padeye coordinates | (0.355, 0), (−0.29, ±0.25) m; padeyes r = 0.55 m, +69 mm | measured off sheets 3 and 6 |
| trim ballast height | z = −0.15 m (1 kg) | waves log mentions only "sump" |
| tendon stiffness | 4·10⁴ N/m (20 kN/m in sensitivity) | 2 mm UHMWPE estimate |
| ring C_d (heave / horizontal), reference areas | 3.0 on the annulus plan area / 5.0 on OD·h (`base`); D5 Cd(KC) on the same areas (WP1) | D5 Figs. 6, 8 (references not stated) |
| float drag | C_d = 1 on waterplane / ~60 % of bounding underwater areas | engineering estimate |
| trapped water in the ring | rigid, full envelope volume | open-top cells (D5 Fig. 2, D9) |
| mooring line float | cylinder D = 0.11 m, 0.15 kg | buoyancy only documented |
| mooring legs | quasi-static, linear springs, measured still-water pretension | line properties incomplete |
| lower end stop | same as the identified upper stop | no load cell on that pad |
| hull above the waterline (WP3) | vertical topsides, deck 0.077 m (aft) to 0.051 m (bow) above the waterline; towers ignored | D6 side / end views |
| ring Cd below KC 0.52 (WP1) | D5 law extrapolated along its first-segment slope over ≤ ×3 in KC, then constant | no data below KC 0.52 |
| float panel-drag Cd (WP1) | 1.9 normal to the bottom, 1.0 horizontal | DNV-RP-C205 flat plate / bluff body |
| submerged: lead position, tendon shortening (WP2) | sump (z = −0.15 m); 0.25 m | D9 gives only the lead mass; D6 "slightly shortened" |
| PhaseSpace reference point | float origin (waterline centre) | not documented |
