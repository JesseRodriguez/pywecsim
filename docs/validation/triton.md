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

!!! summary "Result in one paragraph"
    The model's only inputs are the drawings, the documented masses, a PTO law identified from the
    PTO load cells, and the waves measured up-wave. No parameter was tuned to the measured motions.
    With these inputs, the standard deviations of float pitch and surge and of the three tendon
    tensions are within **0–16 %** of the measured ones. Their phase-resolved correlation with the
    measured time series is **0.72–0.90**. Float heave is under-predicted by 11–25 %. PTO payout is
    over-predicted by 18–40 %, so the mean absorbed power is over-predicted by about **45–48 %**.
    The bow mooring tension standard deviation is 16–42 % low, and its mean is only 47–66 % of the
    measured mean, because the model has no second-order drift force. The largest tendon tension
    is within 0–6 % for WT16–17 and 16 % low for WT18. All the numbers are in
    `docs/assets/triton/comparison.json`.

## Reproduce

The dataset is not distributed with pywecsim. Download the MHKDR 302 files (the `WT16-01.mat`,
`WT17-01.mat` and `WT18-01.mat` records and the D6/D9/D10 documents), then run:

```bash
export PYTHONPATH=$PWD/src
python examples/validation/triton/run_all.py --data /path/to/triton_mhkdr302 [--quick]
```

This takes about 15 min on 8 cores: a 40 s BEM run, then 11 time-domain runs at
4–5 ms per step. The scripts in `examples/validation/triton/` are:

| Script | Purpose | Outputs (`docs/assets/triton/`) |
|---|---|---|
| `triton_data.py` | reader, unit conversion to tendon-equivalent SI, analysis windows | – |
| `pto_identification.py` | spring/damper/end-stop laws from the load cells | `pto_identification.{json,png}` |
| `wave_reconstruction.py` | linear propagation WG → WEC, gauge-to-gauge checks | `wave_reconstruction.{json,png}` |
| `mesh_builder.py` | float hull and reaction-ring panel meshes from the drawings | `float_mesh.{json,png}` |
| `triton_params.py` | every model parameter with its source | `model_params.json` |
| `bem_triton.py` | Capytaine BEM (float + ring, h = 2.7 m) → BEMIO `.h5` | `_cache/triton.h5` |
| `model.py` | pywecsim model: tendon-PTO and mooring plugins, Morison drag | – |
| `compare.py` | runs, metrics, figures, sensitivity variants | `comparison.json`, `spectra.png`, `timeseries.png`, `summary_ratios.png` |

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
  cosh k(h+z)/cosh kh ≈ 0.55 at Tp = 3.5 s, so the "ring sees no waves" assumption of the
  full-scale studies does not hold in the flume.
* **Added mass.** The BEM gives 60.8 kg in heave and 88.6 kg in surge (ω = 2 rad/s). D5 Fig. 6
  reports C_a ≈ 2.5–3.0 from experiments and 2.3–2.5 from CFD for heave, without stating the
  reference volume. Referenced to the ring's *displaced* volume, 73 − 47.1 = 25.9 L, the BEM value
  corresponds to C_a = 2.35, which fits the D5 data. Referenced to the envelope it would be 0.73.
* **Drag.** Drag-only Morison elements (`body.morisonElement` option 1 with V = 0 and C_a = 0, so
  the inertia comes from the BEM), 12 around the ring, with relative fluid velocity. C_d,heave = 3.0
  is digitised from D5 Fig. 6 at KC ≈ 1.5–3 and Re ≈ 10⁴, applied to the plan area 0.380 m².
  C_d,horizontal = 5.0 is from D5 Fig. 8 (surge, KC > 2), applied to the side area 2 · OD · h.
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
* pywecsim: both bodies "Floating (6DOF)", state-space radiation, implicit added mass, RK4 with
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

## 4. Results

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
simulated tendon tension, measured 311 N):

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
   the time). The model predicts 1–5 slack events per run on the bow tendon. This follows from
   the over-predicted stroke and is consistent with point 2. Maximum tension, one sample of a
   heavy-tailed process, is within 0–16 %.
6. **Wave input.** Linear reconstruction cannot remove model-radiated and model-reflected waves
   at the gauges, nor bound harmonics in WT16.

## Assumptions not fixed by the documents

| Quantity | Value used | Basis |
|---|---|---|
| hull shape (keel line, outline, sections) | traced from D6 sheets 1 and 3; fullness q = 1.17 sets the displacement | no CAD/offsets published |
| fairlead / padeye coordinates | (0.355, 0), (−0.29, ±0.25) m; padeyes r = 0.55 m, +69 mm | measured off sheets 3 and 6 |
| trim ballast height | z = −0.15 m (1 kg) | waves log mentions only "sump" |
| tendon stiffness | 4·10⁴ N/m (20 kN/m in sensitivity) | 2 mm UHMWPE estimate |
| ring C_d (heave / horizontal), reference areas | 3.0 on plan area / 5.0 on 2·OD·h | D5 Figs. 6, 8 (references not stated) |
| float drag | C_d = 1 on waterplane / ~60 % of bounding underwater areas | engineering estimate |
| trapped water in the ring | rigid, full envelope volume | open-top cells (D5 Fig. 2, D9) |
| mooring line float | cylinder D = 0.11 m, 0.15 kg | buoyancy only documented |
| mooring legs | quasi-static, linear springs, measured still-water pretension | line properties incomplete |
| lower end stop | same as the identified upper stop | no load cell on that pad |
| PhaseSpace reference point | float origin (waterline centre) | not documented |
