# Triton Wave Energy Prize tank tests (1:20 and 1:50)

This page extends the [Triton 1:30 validation](triton.md) to the two Wave Energy Prize (WEP)
datasets of the same developer, Oscilla Power:

* **1:20, primary.** NSWC Carderock MASK basin, September 2016, 6.1 m (20 ft) deep, fresh water.
  MHKDR submission 200. Irregular JONSWAP seas, 50 Hz LabVIEW records of the PTOs, tether and
  mooring loads and 15 wave gauges, plus NaturalPoint 6-DOF float motion.
* **1:50, secondary and assumption-laden.** UMaine W2 basin (30 × 9 × 5 m), January 2016.
  MHKDR submission 187. Regular waves M1–M7 and irregular P1–P5. There is no description of
  the 1:50 device at all.

The 1:20 Triton is a different design from the 1:30 model of MHKDR 302. The float is 1.5 m long
with a deep blunt end, and the reaction body is a half-elliptic annular trough ("heave plate")
hung 1.3 or 2.6 m below the float on three tethers. Each tether drives a sheave with a rotary
oil damper and an air spring. The shared parts of the 1:30 chain now live in
`examples/validation/triton_common.py`: linear wave propagation, the tension-only tendon-PTO
plugin, quasi-static mooring legs, the static-balance correction, panel utilities and the
comparison metrics. The 1:30 scripts import them, and a 25 s 1:30 run is bit-identical before
and after the move.

!!! summary "Result in one paragraph (December 2026 update, revised after two audits)"
    The [section 8](#8-closing-the-gaps-december-2026) work packages add PTO friction identified
    from the PTO force balance (WP4) and a KC-dependent plate drag law chosen by geometry (WP1).
    As in the original study, a single along-wave offset dx0 per sea state places the up-wave
    gauge relative to the float and is fitted to the *phase* of the response. In the headline
    version `wp1_oos` the PTO law, the still-water tensions and dx0 all come from one calibration
    test per sea (Tests 1, 4 and 8), so the validation runs (Tests 6, 15, 16, 17 and 19) are fully
    out-of-sample: only their up-wave gauge record is used. **Friction alone brings the mean
    power of the validation runs from 1.13–1.25 to 0.94–1.05 × the measured value in IWS2 and
    IWS1, and from 1.70 to 1.35 × in IWS4** (`wp4_oos`); heave, pitch and surge change by ≤ 4 %,
    except in Test 17, where the Test 4 PTO law transfers less well (section 8). The plate drag
    law (the D5 Triton-ring curve, extrapolated to the basin KC of 0.04–0.34) then **over-damps**
    the 1:20 model: in `wp1_oos` the validation-run power is 0.69–0.77 × (IWS2, IWS1) and 0.84 ×
    (IWS4). The bow payout becomes right in IWS2 and IWS4 (0.98–1.03), and the IWS4 end-stop hits
    disappear as in the tank, but the stern payouts and tensions fall 20–34 % low in IWS2 and
    IWS4 and pitch is 6–33 % low. Heave stays at 0.94–1.08. Identifying everything on each run
    itself (in-sample, `wp1`) gives nearly the same numbers (power 0.70–0.78 and 0.82).
    All runs include the float–plate cross-body radiation terms of the coupled BEM
    (`simu.b2b = 1`); they change the IWS2 and IWS1 numbers by ≤ 0.012 and lower the IWS4 power
    by 0.04 ([b2b](#body-to-body-radiation-coupling-b2b)). The 1:20
    trough evidently needs its own drag data; the 1:20 results cannot be used to re-select the
    law without tuning to them.

??? note "Original summary (baseline model run with `simu.b2b = 0`, before the December 2026 work packages and the b2b fix; numbers kept as published)"
    Eight 1:20 runs were compared, in three low-steepness seas: IWS2 × 4 repeats, IWS1 × 2 and
    IWS4 × 2, all without end-stop hits. The model's inputs are the drawings, the documented
    target masses, PTO laws identified per run from the PTO load cells, and the wave measured at
    gauge G6. A single along-wave offset per sea state is fitted to the *phase* of the response.
    The wavemaker replays identical wave trains, so the repeats give a sample-by-sample
    repeatability yardstick: between IWS2 repeats, the standard deviations agree to within
    ±4 %, the PTO channels correlate at 0.86–1.00 and mean power agrees to within ±4 %.
    Against that, pywecsim reproduces float heave inside the repeatability band in every sea
    (std ratio 0.93–1.07, correlation 0.92–0.97). In IWS2 the stern PTO payouts and damper forces
    are within +1…+10 % (correlation 0.94–0.96) and the bow tether tension within −1…−3 %. Bow
    payout is 29–32 % high, pitch 23–28 % low and surge 31 % high, so **mean absorbed power is
    12–24 % high (IWS2, IWS1) and 68–75 % high in IWS4**. In IWS4 the model's bow tether goes
    slack and hits the end stops, which the tank device does not. Plate and float viscous drag is
    the dominant, undocumented uncertainty: doubling it gives −7 % power in IWS2. The 1:50
    model is the same concept but **not** a Froude-scaled copy of the 1:20 model, and its PTO
    springs are 2× stiffer. Scaled with the identified 1:50 PTO, the 1:20 model reproduces the
    1:50 heave RAO within ±6 % but over-predicts the bow PTO and the power at long periods, where
    the team's own model is within −13…+38 %. All numbers are in
    `docs/assets/triton_wep/comparison.json` and `wep50.json`.

## Reproduce

The data are not distributed with pywecsim. Download the MHKDR 200 files ("2-1/2-2 Test_Data
LabVIEW", "2-3/2-4 Test_Data NaturalPoint", "5 - Results", `Oscilla_Test_Plan.docx`) and the
MHKDR 187 "1 - Data" zip, extract them, then run:

```bash
export PYTHONPATH=$PWD/src
python examples/validation/triton_wep/run_all.py --data20 /path/to/1to20/extracted \
    --data50 "/path/to/1to50/extracted/1 - Data" [--quick]
```

This takes about 45 min on 11 cores. The raw files are parsed with plain-text and XML readers
only: the `.xlsm` workbook of MHKDR 187 contains VBA macros, which are never executed. Parsed
data, meshes, BEM files and simulations are cached in `examples/validation/triton_wep/_cache/`,
which is git-ignored.

| Script | Purpose | Outputs (`docs/assets/triton_wep/`) |
|---|---|---|
| `wep20_data.py` | 1:20 LabVIEW + NaturalPoint reader, unit conversion, test → file map | – |
| `pto20.py` | per-run identification of spring, damper, static loads | `pto_identification.{json,png}` |
| `wave20.py` | gauge layout from the data, gauge checks, NaturalPoint clock | `wave_reconstruction.{json,png}` |
| `mesh20.py` | float hull and heave plate meshes from the drawings | `float_mesh.{json,png}` |
| `wep20_params.py` | every model parameter with its source | `model_params.json` |
| `bem20.py` | Capytaine BEM (float + plate, h = 6.1 m), one per tether setting | `_cache/triton20_L*.h5` |
| `model20.py` | pywecsim model (shared plugins + Morison drag) | – |
| `compare20.py` | per-sea dx0 identification, runs of every model version (`base`, `wp4`, `wp1_plate`, `wp1`, cross-validated `wp4_cv`, `wp1_cv`, fully out-of-sample `wp4_oos`, `wp1_oos`), metrics, repeatability, the `--variants` sensitivity runs (now `wp1_disc`; the original study's sensitivity variants are kept in `comparison_baseline.json`), figures | `comparison.json`, `before_after.png`, `spectra.png`, `timeseries.png`, `summary_ratios.png` |
| `wep50_data.py`, `wep50.py`, `xlsx_lite.py` | 1:50 reader, PTO identification, scaled model, team model | `wep50.json`, `wep50_rao.png` |
| `run_all.py` | the whole chain in order | all of the above |

## 1. 1:20 data and run selection

The run log maps the "Results Test #" of the official analysis to the LabVIEW `SPOT #n` files
(Test n is `SPOT #(n+8)` for n ≥ 2; Test 1 is `SPOT #8`). The candidate runs are the low-steepness
seas without end-stop hits. Their official mean power is reproduced to within 1.5 % from
torque × encoder rate (`pto20.py`):

| Test | Sea (Hs, Tp, γ, heading) | Mooring | Tethers | Encoders | Official / our mean power | Used |
|---|---|---|---|---|---|---|
| 1 | IWS2 (0.132 m, 2.20 s, 1, 0°) | original (stiff) | 75 % | ok | 5.84 / 5.80 W | yes |
| 6 | IWS2 | original | 75 % | ok | 5.63 / 5.58 W | yes |
| 15 | IWS2 | anchors re-set after Tests 13–14 | 75 % | new encoder 1 | 5.87 / 5.82 W | yes |
| 16 | IWS2 | + bungees on all lines | 75 % | ok | 5.65 / 5.60 W | yes |
| 24 | IWS2 | bungees | 75 % | **encoder 2 dead** | 4.10 / – | no |
| 4 | IWS1 (0.117 m, 1.63 s, 1, +10°) | original | 75 % | encoder 3 replaced before the run | 5.52 / 5.45 W | yes |
| 17 | IWS1 | bungees | 75 % | ok | 5.58 / 5.50 W | yes |
| 8 | IWS4 (0.103 m, 2.84 s, 1, −10°) | original | 37.5 % | ok | 2.88 / 2.87 W | yes |
| 19 | IWS4 | bungees | 37.5 % | ok (1 end-stop event) | 2.91 / 2.91 W | yes |

Tether lengths come from the notes ("changed tendon length to 37.5 %" at Tests 8 and 19, "75 %"
at Tests 1, 12 and 24). The 1:20 lengths of test plan Table 3 are 2.59 m (75 %) and 1.30 m
(37.5 %). **The four IWS2 runs share their PTO settings to within 2.5 %, and so do the two IWS4
runs. The two IWS1 runs do not:** Test 4 had 35–60 % more damping than Test 17. All four IWS2
runs are kept even though Tests 1 and 6 used the original moorings, which the analysts call
"far stiffer than they should have been". The mooring change is one of the things the repeats
measure.

Conventions found in the data (none is documented):

* **Orientation.** The squared end of the hull carries the single PTO (tether 1) and the single
  mooring line (line 1, anchor A, up-wave in test plan Fig. 20). It faces the waves. During the
  waves the float drifts towards −x of the NaturalPoint frame, tether 1 sits at +x, and the
  tension of line 1 rises. This contradicts the caption of test plan Fig. 6, which shows the
  blunt end towards the waves, but it agrees with the mooring layout, the run notes ("forward
  (number 1) encoder"), the documented centre of gravity "behind centre", and the photos.
* **Port and starboard.** Tether 2 is on the port side: payout₂ − payout₃ is in phase with the
  measured roll, with coherence 0.96–0.97 in IWS1.
* **Encoder 1** counts the other way round: its spring force falls with angle. The torque sign
  and the encoder sign are corrected together.
* **The wave gauges are logged positive downwards.** Every gauge has negative skewness (−0.1 to
  −0.3 in IWS1/IWS2, while real crests are sharper than troughs). The model response is also in
  anti-phase with the logged elevation in every channel, including the tether tensions, which
  have no sign ambiguity. `wep20_data.py` flips the sign.
* **NaturalPoint clock.** The CSV export starts with its own clock. The NP-X analog channel
  logged by LabVIEW matches the CSV x position with correlation 0.997 at a lag of 0.14 s, which
  is used for every run. The analog channel's own latency is unknown.
* **NaturalPoint glitches.** Isolated frames with marker swaps, for example a 100° pitch spike
  in Test 19, are dropped (more than 5 cm or 5° from a 0.5 s running median; at most 2·10⁻⁴ of
  the frames) and interpolated over. The motion is that of the hard-mounted origin marker. Its
  position on the float is estimated at (−0.058, 0, 0.30) m from test plan Table 5; the height
  is a guess.
* **NaturalPoint axes.** Y is up, x is along the wave axis towards the bow, and z points to
  starboard. Pitch is −(rotation about z), which bow-up payouts confirm.

## 2. PTO identification (data only, no hydrodynamics)

Each tether wraps once around a sheave of 118.95 mm diameter. A Kinetrol T-CRD damper sits on
the sheave axle, with a 176.3 mm torque arm whose load cell is logged as torque. An air spring
acts through a sprocket of 72.90 mm pitch diameter, a chain and a lever arm (586.46 / 338.07 mm).
The spring load cell therefore reads 2.83 × the tether-equivalent spring force. The still-water
tether tensions confirm the 2.83 ratio to within 0.5–3 %. The damper dial, air volume and tether
length of each run were not logged, so every run is identified separately, at the tether (s =
payout = r θ):

![PTO identification](../assets/triton_wep/pto_identification.png)

| Element (at the tether; bow / port / stbd) | IWS2 (Tests 1, 6, 15, 16) | IWS1 Test 4 vs Test 17 | IWS4 (Tests 8, 19) |
|---|---|---|---|
| damper, power law F = C sign(v)\|v\|^n | C = 360–368 / 536–554 / 626–633, n = 0.89 / 0.87 / 0.89 | C = 462 / 777 / 902 (n 0.86) vs 368 / 569 / 640 | C = 205 / 230–233 / 298–302, n = 0.92 / 0.83 / 0.91 |
| damper, best linear (N m s/rad) | 1.61–1.65 / 2.69–2.78 / 2.99–3.01 | 2.23 / 4.27 / 4.89 vs 1.65 / 2.88 / 3.01 | 0.85–0.86 / 1.36 / 1.34–1.37 |
| air spring k (N/m) | 1266–1283 / 1333–1371 / 1376–1400 | 1294 / 1400 / 1454 vs 1289 / 1405 / 1419 | 1012–1018 / 1221–1228 / 1217–1237 |
| still-water tether tension (N) | 437–442 / 485–492 / 487–489 | 442 / 488 / 485 vs 443 / 485 / 487 | 431–432 / 489–494 / 496–499 |

Findings:

* **The damper is mildly shear-thinning.** The power law with n ≈ 0.83–0.92 halves the residual
  of the best linear fit, which is 2.4–3.3 N RMS against 1.2–2.3 N in IWS2. The model uses the
  power law. The dampers are 1.5–2.6 × stiffer than the catalogue curves of the test plan
  (T = 0.574–1.862 · ω N m for dial 0–100 %). Only the bow damper in IWS4 lies inside the
  catalogue range, so the dial setting cannot be read off. A 3× viscosity (30 000 cSt oil against
  a 10 000 cSt calibration) would explain the factor, but this is a guess.
* **Repeatability of the settings.** The IWS2 runs differ by ≤ 2.5 % in damping, ≤ 3 % in spring
  stiffness and ≤ 1.2 % in static tension.
* **Force balance.** Tether tension at the plate ≈ spring + damper, with a mean offset of −3 to
  −13 N (load-cell zeros and fairlead friction) and a residual of 6–8 N RMS. That residual is
  12–15 % of the tension standard deviation in IWS2 and 25 % in IWS4. It is not modelled.
* **End stops.** The air cylinder bottoms at ±121° of sheave rotation (spot checks), i.e. ±125 mm
  of payout. The bow sheave reaches −116° in Test 19, which is the run's one official end-stop
  event. The other runs stay below 88°.
* **Static loads.** The three still-water tensions sum to 1410–1425 N (143.7–145.3 kg). The test
  plan's target underwater mass of the plate is 148.75 kg. The still-water mooring tensions are
  3–8 N per line.

## 3. Waves

### Gauge layout, recovered from the data

The documents list 8 wave gauges without positions, while the files contain 15 (OSSI-01..15).
`wave20.py` recovers the layout from the data:

* **Three 5-gauge clusters.** G1–5, G6–10 and G11–15 are internally coherent (γ² ≥ 0.96 at
  0.3–0.75 Hz). Only G6–10 is coherent with the float motion (γ² 0.93–0.98). The cross-spectral
  phase with dispersion puts G11–15 about 22 m up-wave of G6 and roughly 18 m to the side, using
  the ±10° seas. Its coherence with G6 is 0.4–0.8, and linear propagation G11 → G6 reaches only
  correlation 0.80–0.95 (NRMSE 0.31–0.62). G1–5 is further still.
* **Shapes, from the phase offsets.** In the 0° sea the offsets give dx. In the ±10° seas they
  give dx cos β + dy sin β and hence dy, but the sign convention of the headings is undocumented.
  G11–15 and G1–5 have the same shape (0, 0.80, 1.05, 0.95, 2.43 m along the waves). G6–10 is at
  (dx, dy) = (0, 0), (0.35, −0.28), (0.91, −0.81), (0.09, −1.40) and (1.39, −0.63) m.
* **G10 and G8 see less wave.** Propagating G6 to them over-predicts their standard deviation
  by 5–17 % in every run, while the prediction for G7 and G9 is within ±3 %. This could be the
  float's lee or a basin-scale pattern; the oblique-sea offsets below suggest the latter. G6 → G7
  reaches correlation 0.96–0.98 (NRMSE 0.20–0.29).

![wave gauges](../assets/triton_wep/wave_reconstruction.png)

### Incident wave at the device

The model is driven by G6, the most up-wave gauge of the device cluster, propagated linearly by
dx = dx0 − x̄_NP, as in the 1:30 work:

* x̄_NP is the run's mean NaturalPoint position along the wave axis. The float moved 0.15–0.39 m
  up-wave when the moorings were reset after Tests 13–14.
* **dx0 is the only quantity fitted to the device response, and only to its phase.** It is
  identified per sea state from 600 s pilot runs of the repeats: the measured response is the
  model response propagated by dx0, so the cross-spectral phase is −k dx0, and the
  coherence-weighted fit is summed over heave, pitch, surge, bow payout and the three tensions.
* **IWS2 (0°).** The fit gives dx0 = −1.49 m. The channels individually give −0.9 to −2.0 m,
  which measures the model's phase error (about 20–25° at the peak). The value is the same for
  the runs before and after the mooring reset (spread 0.1 m), which confirms the x̄_NP
  correction.
* **Oblique seas.** IWS1 (+10°) gives −4.69 m and IWS4 (−10°) gives +2.15 m, each consistent
  across channels to ±0.4 m. The two are symmetric about the IWS2 value (−3.2 / +3.6 m), which is
  what a lateral offset does: dy sin 10° ≈ 3.4 m, i.e. **G6 is ≈ 19 m to the side of the float**,
  provided the nominal headings hold. The device cluster is thus probably not right beside the
  float, and G6 records the incident field rather than the scattered field. Its Hm0 is within
  −2.5…+1.5 % of the far gauges G3 and G11 in seven of the eight runs (+7 % in Test 4).
* **Headings.** The model uses 180° (head seas) for every run. The per-sea dx0 absorbs the
  oblique phase, but the ±10° obliquity of the excitation (roll, sway, yaw, port/starboard
  asymmetry) is not modelled.

## 4. Model

### Float (no CAD; reconstructed from test plan Fig. 24, "dimensions in inches")

![float and plate meshes](../assets/triton_wep/float_mesh.png)

* **Plan.** The plan outline is traced at 9.16 px/in: 58.9 × 45.1 in (1.496 × 1.146 m), a rounded
  stern of radius ≈ 0.31 m and bow corners of ≈ 0.19 m.
* **Keel line.** From the side view: a near-vertical stern face with a ≈ 0.1 m bilge radius, a
  flat keel at the 288 mm operating draft up to 25.5 in from the stern, then a fair curve rising
  to 22 mm below the SWL at the bow transom.
* **Sections.** From the end view: 35° flared sides that start at the waterline outline (the
  chine is on the SWL), cut by the keel, i.e. depth(x, y) = min(z_k(x), tan 35° (b(x) − |y|)).
* **Volume.** The drawing gives 0.2404 m³ at the 288 mm draft. The measured floating weight,
  95 kg plus the still-water tether pull (mean 1417 N), needs 0.2394 m³ in fresh water. A depth
  scale of 0.996 matches it; this is the only geometric adjustment. The test plan states
  0.244 m³.
* **Centre of buoyancy.** At x = −0.079 m, z = −0.100 m, against "105 mm behind centre, 153.8 mm
  above the bottom" in the test plan, which are design targets. The waterplane area is 1.62 m².
* **Mass properties.** Mass 95 kg, VCG 0.280 m above the bottom, inertias roll 16.1 / pitch 12.5
  / yaw 16.86 kg m² (test plan Table 2, "target" values; no as-built values were published). The
  LCG is set to −0.026…−0.036 m so that the float floats level with the measured tether
  tensions. The documented −0.105 m equals the documented LCB and would leave a 70 N m
  still-water pitch moment.
* **Viscous drag.** Four drag-only Morison elements at mid-draft (C_d = 1, relative velocity).

### Heave plate

* **Geometry.** An annular trough of half-elliptic section, open at the top (test plan Fig. 25
  and the photo): 0.300 m deep × 0.150 m wide on a 1.500 m mid-diameter (OD 1.649 m, ID 1.350 m,
  matching the measured 1.651 / 1.346 m). The water in the trough moves with it, so the
  hydrodynamic body is the closed half-ellipse annulus (0.165 m³) and the trapped water is rigid
  mass, as for the 1:30 ring.
* **Mass.** ρV + still-water net weight gives 308–310 kg. The documented dry mass (148.75 + 70.3
  = 219 kg) leaves 89–91 kg of trapped water, close to the geometric 95 kg. The inertia is the
  documented dry inertia (66.4, 66.4, 108.4 kg m²) plus that of the trapped-water ring.
* **Attachment.** Gussets at 120° on the rim, the bow one under the bow fairlead. The plate sits
  0.085 m aft so that the three still-water tensions balance horizontally.
* **Hydrodynamics.** BEM, coupled with the float. The heave added mass is only 104 kg (C_a 0.63
  on the envelope volume) and the surge added mass is 188 kg, so the plate is mostly a
  structural-inertia reaction body. Drag-only Morison elements around the rim use C_d = 3.0 in
  heave (on the 0.707 m² plan area) and 1.5 horizontally. These coefficients are assumed: the
  test plan only says that the plate is rough concrete and drag-insensitive.

### PTO, tethers and mooring

* **Tether PTOs.** The shared `TendonPTOPlugin` with the identified per-run laws. The fairleads
  are the sheave axles digitised from the plan view, on the hull bottom: bow (0.534, 0, −0.104)
  m, port/starboard (−0.401, ±0.392, −0.124) m. The tether lengths are those of Table 3, and the
  tether stiffness is 5·10⁴ N/m (3 mm Amsteel plus load cell; an estimate). The end stops are at
  ±125 mm payout with 10⁵ N/m (cylinder bottoming; assumed).
* **Mooring.** Three quasi-static legs (`MooringLeg`). The fairleads are the bow transom and the
  two corners of the rounded stern, on the SWL. The anchors are those of test plan Table 4. Each
  leg has a line float (the 100 × 196.6 mm foam cylinder of Fig. 21, 0.3 kg assumed) and a lower
  line of the documented 11.37 m. The upper length is solved so that the full quasi-static
  equilibrium reproduces the measured still-water tension of the run. It comes out at
  4.74–4.95 m, against "~5 m" in the test plan. The line stiffness is 2·10⁴ N/m, with a
  300 N/m bungee in series from Test 16 on; the bungee stiffness is not documented.
* **Static balance.** As in the 1:30 model, constant wrenches make the drawing pose an
  equilibrium: up to 1.5 N on the float and 35 N m in pitch on the plate. The gusset geometry
  does not balance the measured tensions' moments, which is equivalent to a 2.5 cm CoG offset of
  the plate.
* **Simulation.** dt = 0.01 s, a 100 s pre-run with a 20 s ramp, radiation in state-space form
  with the float–plate cross-body terms (`simu.b2b = 1`), implicit added mass. The sea is a `spectrumImport` of the propagated G6 record (0.1–2 Hz)
  that reproduces it over the 250–1750 s window.

## 5. Results, 1:20

The tables of sections 5 and 6 are the **original (baseline) model**, run with `simu.b2b = 0`
(without the float–plate cross-body radiation terms); their numbers are kept in
`comparison_baseline.json`. The December 2026 versions are compared in
[section 8](#8-closing-the-gaps-december-2026); the figures of this section now show the headline
version `wp1`.

All metrics are over the 1500 s window 250–1750 s, about 680 peak periods in IWS2. The figures
of each run are in `comparison.json`. "Correlation" is the zero-lag correlation of the model
and measured time series, means removed. Surge, sway, yaw and the mooring tensions are also
split at 0.2 Hz in the JSON.

### Measured repeatability: the yardstick

The wavemaker replays the same wave train in every repeat of a sea state: G6 correlates at
0.92–0.98 between repeats once they are aligned on the wavemaker trigger. The repeats can
therefore be compared sample by sample (`repeatability` in `comparison.json`). For the four IWS2
runs (six pairs; the PTO settings agree within 2.5 %, and two different mooring
configurations are involved):

| Channel | std ratio between repeats | correlation between repeats | pywecsim / measured std (4 runs) | pywecsim correlation |
|---|---|---|---|---|
| float heave | 0.98–1.02 | 0.94–1.00 | **1.00–1.02** | **0.96–0.97** |
| float pitch | 0.98–1.02 | 0.84–1.00 | 0.72–0.77 | 0.74–0.80 |
| float surge (marker, all frequencies) | 0.96–1.01 | 0.95–0.99 | 1.31–1.32 | 0.70–0.75 |
| bow payout | 0.96–1.01 | 0.86–1.00 | 1.29–1.32 | 0.79–0.82 |
| port / stbd payout | 0.97–1.01 | 0.90–1.00 | 1.00–1.07 | **0.95–0.96** |
| bow tether tension | 0.96–1.03 | 0.80–0.99 | **0.97–0.99** | 0.71–0.76 |
| port / stbd tether tension | 0.97–1.04 | 0.88–1.00 | 0.84–0.91 | **0.95–0.96** |
| bow damper force | 0.97–1.04 | 0.77–0.99 | 1.10–1.14 | 0.73–0.78 |
| port / stbd damper force | 0.99–1.03 | 0.88–1.00 | 1.02–1.10 | 0.94–0.95 |
| mooring line 1 (bow, up-wave) | 0.75–1.05 | 0.90–0.97 | 0.82–0.93 | 0.64–0.74 |
| mooring lines 2/3 (stern) | 0.46–1.57 | 0.87–0.95 | 1.8–5.3 | 0.48–0.61 |
| **mean absorbed power** | **0.96–1.04** | – | **1.12–1.24** | – |

The low end of the repeat correlations comes from the pairs that straddle the mooring reset:
the float moved 0.15–0.4 m, which shifts the phase. At the best lag (±0.16 s) every repeat pair
correlates at 0.97–0.99 in the PTO channels. The pywecsim model is inside the repeatability band
for heave (std and correlation), the stern PTO payouts and damper forces (std), and the bow
tether tension (std). Its correlation for the stern payouts and tensions (0.95–0.96) is at the
level of repeats taken across the mooring change. Outside the band are: bow payout +30 %,
bow damper force +12 %, stern tensions −13 %, pitch −25 %, surge +31 %, the stern mooring lines,
and mean power **+12…+24 %**, against a run-to-run spread of ±4 %. With the bow payout too
large, the bow PTO absorbs 21–31 % too much and the stern PTOs 3–23 % too much.

![summary](../assets/triton_wep/summary_ratios.png)

### All runs

Model/measured standard deviation (correlation in brackets):

| Test (sea) | heave | pitch | surge | bow payout | port payout | bow tension | port tension | mooring 1 | mean power |
|---|---|---|---|---|---|---|---|---|---|
| 1 (IWS2) | 1.01 (0.97) | 0.77 (0.80) | 1.31 (0.75) | 1.31 (0.81) | 1.05 (0.95) | 0.97 (0.74) | 0.87 (0.96) | 0.82 (0.67) | 1.21 |
| 6 (IWS2) | 1.02 (0.97) | 0.77 (0.80) | 1.31 (0.71) | 1.32 (0.79) | 1.07 (0.95) | 0.99 (0.71) | 0.91 (0.95) | 0.92 (0.65) | 1.24 |
| 15 (IWS2) | 1.00 (0.96) | 0.72 (0.74) | 1.32 (0.70) | 1.29 (0.81) | 1.01 (0.95) | 0.97 (0.76) | 0.84 (0.95) | 0.85 (0.64) | 1.12 |
| 16 (IWS2) | 1.02 (0.96) | 0.75 (0.78) | 1.31 (0.73) | 1.32 (0.82) | 1.05 (0.95) | 0.99 (0.76) | 0.87 (0.95) | 0.93 (0.74) | 1.21 |
| 4 (IWS1) | 1.07 (0.92) | 0.87 (0.86) | 1.47 (0.42) | 0.96 (0.56) | 1.30 (0.92) | 0.82 (0.47) | 1.10 (0.90) | 1.03 (0.45) | 1.21 |
| 17 (IWS1) | 1.03 (0.92) | 0.82 (0.81) | 1.30 (0.47) | 0.96 (0.80) | 1.23 (0.92) | 0.78 (0.76) | 1.00 (0.92) | 0.90 (0.55) | 1.12 |
| 8 (IWS4) | 0.93 (0.95) | 1.05 (0.66) | 0.62 (0.54) | 1.36 (0.84) | 1.33 (0.48) | 1.14 (0.78) | 0.86 (0.40) | 0.91 (0.65) | 1.68 |
| 19 (IWS4) | 0.93 (0.95) | 1.08 (0.65) | 0.63 (0.54) | 1.40 (0.87) | 1.32 (0.53) | 1.16 (0.82) | 0.85 (0.46) | 0.73 (0.71) | 1.75 |

For the single repeat pairs of the other seas: IWS1 Tests 4/17 (with *different* damper
settings) differ by 0.89–1.26 in std and correlate at 0.94–0.98 in the PTO channels, with power
within 1 %. IWS4 Tests 8/19 differ by 0.99–1.02 and correlate at 0.90–0.98, with power within
1.5 %.

![spectra](../assets/triton_wep/spectra.png)

![time series](../assets/triton_wep/timeseries.png)

Findings:

* **Heave is right in every sea**: std within −7…+7 %, correlation 0.92–0.97.
* **IWS1 (Tp 1.63 s).** Heave, pitch and the stern PTOs correlate at 0.81–0.94. The
  Test-4-vs-17 damper change is followed: with Test 4's higher damping the measured bow payout
  std is 16.3 mm against 18.5 mm in Test 17, and the model gives 15.7 against 17.7 mm. The bow-channel correlation of Test 4
  (0.47–0.56) recovers to 0.80 at a 0.2 s lag.
* **IWS4 (Tp 2.84 s, 37.5 % tethers, short 1.30 m tethers).** This sea is the model's worst.
  The bow payout is 36–40 % high. The model's bow sheave reaches the ±125 mm end stops 4–6 times
  and its bow tether goes slack, which produces snap loads of 950–1150 N against a measured
  maximum of 568–575 N. The measured payout reaches 113–120 mm without slack (1 official
  end-stop event in Test 19). Mean power is therefore 68–75 % high, and surge is 37 % low. The
  stern PTOs correlate at only 0.40–0.61: this is a sea in which the stern tethers respond to the
  long-period plate pendulum and the mooring, both of which the quasi-static model represents
  poorly.
* **Extremes.** In IWS2 the maximum tether tension is 7–9 % low on the bow and 2–5 % low on the
  stern, the minimum is within ±6 %, and the maximum payout is within −3…+11 %. Neither the model
  nor the tank has end-stop events in IWS1/IWS2.
* **Mooring.** The mean bow-line tension (the drift force) is 25–45 % low (6.7–7.7 N vs 8.9–11.1
  N in IWS2), as expected without second-order drift. The measured line-1 peaks of 104–123 N
  with the original stiff moorings (Tests 1, 6, 15; 52 N with bungees, Test 16) are snap loads
  that a quasi-static, weightless-line model cannot produce (≈ 30 N). The stern lines are
  2–5 × too lively in the model.
* **The measured roll, sway and yaw in head seas are not reproduced.** Roll is 0.3–1° and yaw
  1° in the tank, but the model is symmetric, so they come out near zero (correlation ≈ 0).

### Sensitivity (Test 15, IWS2 / Test 19, IWS4)

| Variant | heave | pitch | bow payout | port payout | bow tension | mean power |
|---|---|---|---|---|---|---|
| base | 1.00 / 0.93 | 0.72 / 1.08 | 1.29 / 1.40 | 1.01 / 1.32 | 0.97 / 1.16 | 1.12 / 1.75 |
| drag C_d × 0.5 (plate and float) | 1.03 / 0.95 | 0.78 / 1.16 | 1.38 / 1.56 | 1.11 / 1.44 | 1.03 / 1.35 | 1.28 / 2.49 |
| drag C_d × 2 | 0.97 / 0.91 | 0.65 / 0.98 | 1.18 / 1.19 | 0.89 / 1.17 | 0.89 / 0.99 | **0.93 / 1.29** |
| linear damper (best linear fit) | 1.00 / 0.93 | 0.72 / 1.08 | 1.29 / 1.39 | 1.01 / 1.33 | 0.97 / 1.15 | 1.12 / 1.72 |
| tether stiffness 2·10⁴ N/m | 0.99 / 0.92 | 0.71 / 1.07 | 1.31 / 1.40 | 1.02 / 1.35 | 0.98 / 1.15 | 1.14 / 1.71 |
| roll/pitch inertia swapped | 1.00 / 0.93 | 0.73 / 1.09 | 1.29 / 1.40 | 1.01 / 1.32 | 0.97 / 1.16 | 1.13 / 1.74 |
| incident wave from G9 | 1.05 / 0.93 | 0.72 / 1.08 | 1.35 / 1.38 | 1.04 / 1.31 | 1.01 / 1.14 | 1.18 / 1.68 |
| no bungee (affects Test 19 only) | 1.00 / 0.93 | 0.72 / 1.09 | 1.29 / 1.39 | 1.01 / 1.34 | 0.97 / 1.16 | 1.12 / 1.75 |

* **Viscous drag is the one parameter that matters.** Doubling the plate and float drag brings
  IWS2 power from +12 % to −7 % and IWS4 from +75 % to +29 %, but it lowers pitch and the
  stern tensions further. No single drag scaling fixes all channels, and the plate drag
  coefficients are not documented. They were not tuned.
* **Everything else is second order:** the damper law (power law vs linear), the tether
  stiffness, the swap of the documented "pitch" and "roll" inertias, the gauge used for the
  incident wave, and the mooring bungee.

## 6. What limits the agreement (1:20)

This is the diagnosis of the baseline model; points 1 and 4 were addressed in
[section 8](#8-closing-the-gaps-december-2026).

Most to least important, as far as the data and the sensitivity runs show:

1. **Viscous damping of the plate and the float.** The bow payout and power excess, and the
   IWS4 slack and end-stop events, all respond strongly to drag (± 20–60 % in power for drag
   × 0.5…× 2). The test plan gives no drag data for the 1:20 concrete plate, and the float's
   flared hull with its blunt stern certainly sheds more vorticity than four Morison quadrants
   represent. Pitch, at 23–28 % low, points the same way only partly: more drag lowers it
   further. The pitch error is more likely in the undocumented float mass distribution (the
   "target" inertias of Table 2, or an LCG different from the one fitted).
2. **Undocumented geometry and mass.** The float mass, CoG and inertia are design targets. The
   fairlead and gusset positions are digitised from small drawings (±2–5 cm). The plate CoG and
   gusset geometry leave a 35 N m static pitch moment that is cancelled by a constant correction.
   The marker height for surge is a guess, which matters because surge is +31 %.
3. **The incident wave.** G6 is the only coherent gauge, and its position relative to the
   device is identified, not measured. The headings of IWS1/IWS4 are not modelled.
   Gauge-to-gauge prediction inside the cluster reaches correlation 0.94–0.98, so this is a
   ≈ 5 % level effect.
4. **PTO details not modelled.** Fairlead/sheave friction and PTO inertia (6–8 N RMS of the
   force balance, 12–25 % of the tension std), the slightly non-linear air spring, and the
   end-stop law, which is assumed.
5. **Mooring.** The quasi-static weightless lines with a surface float miss the drift force
   (25–45 % low mean) and the snap loads of the stiff original lines. The stern lines are 2–5 ×
   too lively. The bungee stiffness is not documented. The mooring hardly affects the PTO
   channels (no-bungee variant: < 1 %).
6. **Things that are not limits.** The tether stiffness, the damper law (linear vs power law),
   the documented roll/pitch inertia labels, and the choice of G6 vs G9 each change the PTO
   channels by < 5 %.


## 7. 1:50 regular waves (secondary, assumption-laden)

MHKDR 187 has records and the team's SSTF workbook, but no description of the device: no
drawings, masses, tether lengths, PTO kinematics, mooring layout or probe positions.

**Is it the same design?** Partly. The photos show the same hull family: a deep blunt end
tapering to a shallow wedge, a flat deck, and an annular trough heave plate on three tethers.
Its proportions agree with the 1:20 drawing to within what photos allow (~10 %). The PTO is
different: three arms with linear dampers, springs and LVDTs, and the mooring is a two-line
bow/stern system. The data confirm that the PTO differs:

* **Stiffness.** The tether-level spring stiffness from the tension load cells (T/X = k − ω²m + iωc
  over 12 regular cases) is k = 472 / 409 / 432 N/m. That is 2.0–2.3 × the Froude-scaled 1:20
  air springs (205–222 N/m).
* **Damping.** The linear damper from "Dynamic PTO" / "Kinematic PTO" is c = 107 / 65 / 69 N s/m
  in the steepness-40 session and 74 / 48 / 50 N s/m in the steepness-80 session, against 47 /
  80 / 86 N s/m scaled from 1:20 IWS2. The LVDT moves 0.690 × the tether.
* **Net plate weight.** The static tension cells change their zero between sessions (24 N or
  59–64 N per tether, while the spring cells read 51–53 N in every case), so the net plate
  weight is unknown.

The comparison therefore uses the **1:20 model scaled by 20/50 = 0.4**: geometry, masses
(× 0.064), inertias, tether pretension, tether and end-stop stiffness. Three things come from
1:50 sources instead: the identified per-session damper and spring per tether, the W2 depth of
5.0 m, and a soft linear horizontal mooring (5 N/m, 0.5 N m/rad yaw) in place of the
undocumented lines, which carry < 1 N of wave-frequency tension. The tether length is the scaled
75 % setting (1.04 m); it is not documented. Only RAO **magnitudes** are compared, because the
probe positions are unknown. The measured amplitudes are least-squares harmonic fits over
100–220 s of each 240 s record. Our measured power agrees with the measured power in the SSTF
workbook to within 0–4 % for all 12 cases.

**Motion defect, confirmed.** In the 0° / steepness-80 set, the motion columns of M5 and M6 are
sample-identical (max difference 0.0) although their waves differ. M2–M5 hold the next case's
motion, so their "heave RAO" is 0.02–0.05. Float motion RAOs are therefore taken from the
steepness-40 runs only. The PTO channels of the steepness-80 set are fine.

![1:50 RAOs](../assets/triton_wep/wep50_rao.png)

| Case (1:50) | T [s] | H [mm] | heave | pitch | bow / port PTO velocity | bow / port damper force | power, pywecsim | power, team model (SSTF) |
|---|---|---|---|---|---|---|---|---|
| M1 s40 | 0.85 | 28 | 1.60 | 1.24 | 0.96 / 1.18 | 1.28 / 1.97 | 1.53 | 1.07 |
| M2 s40 | 1.06 | 45 | 1.08 | 0.60 | 0.65 / 1.38 | 0.53 / 1.57 | 1.07 | 0.92 |
| M3 s40 | 1.27 | 63 | 1.05 | 0.43 | 1.14 / 1.25 | 1.09 / 1.22 | 1.40 | 1.38 |
| M4 s40 | 1.48 | 86 | 0.95 | 0.21 | 1.38 / 1.13 | 1.44 / 0.93 | 1.18 | 0.91 |
| M5 s40 | 1.70 | 114 | 0.96 | 0.62 | 2.01 / 1.11 | 1.88 / 0.87 | 2.04 | 1.26 |
| M1–M7 s80 | 0.85–2.12 | 14–89 | – | – | 0.62–2.62 / 0.87–1.46 | 0.52–2.57 / 0.71–1.58 | 1.06–3.13 | 0.87–1.17 |

All entries are model/measured ratios of the first-harmonic amplitude (power: mean).

* **Heave works.** The Froude-scaled model reproduces the measured heave RAO within −5…+8 % for
  T ≥ 1.06 s. The 0.85 s case, where heave is only 0.18 a, is 60 % high.
* **Pitch and the bow PTO do not.** Pitch is 40–79 % low at 1.06–1.48 s, and too high at long
  periods. Above T ≈ 1.5 s the bow PTO velocity is over-predicted by a factor 1.5–2.6, so the
  absorbed power is over-predicted (×1.06–3.1). The port/starboard PTO velocities are within −16…+50 %.
* **The team's own model is better for power.** It is within −13…+38 % of the measured power
  in every regular case (the SSTF summary sheet).
* **P1–P5.** The SSTF workbook has no model predictions for the irregular cases: the
  "Model Hs=…" sheets are empty templates and the summary reports "#DIV/0!". No team-vs-measured
  comparison is possible, and our own P1–P5 runs were not made, given how far the scaled model is
  from the 1:50 device in pitch.
* **Outcome.** The 1:50 model is the same concept, but not a Froude-scaled copy of the 1:20
  model: its PTO springs are about 2× stiffer, its plate weight and tether length are unknown,
  and its pitch dynamics evidently differ. The scaled 1:20 model reproduces the 1:50 heave and the
  stern-PTO response, but not the bow PTO or pitch. A proper 1:50 validation needs at least the
  float mass properties, the tether length and the plate weight.

## 8. Closing the gaps (December 2026)

The work packages of the [1:30 page](triton.md#6-closing-the-gaps-december-2026) were applied to
the 1:20 model. Two things are identified from response channels of the runs being reported.
(1) The PTO laws (spring, damper, friction) are identified per run from the PTO load cells and
payout of the run itself in `base` to `wp1` (in-sample system identification). (2) The along-wave
offset dx0 between gauge G6 and the float, one per sea state, is **fitted to the phase** between
model and measurement of heave, pitch, surge, bow payout and the three tensions, on all runs of
the sea, validation runs included (section 4); each run also uses its own still-water tether and
mooring tensions (first 25 s, before the waves). The `_cv` versions replace only (1) by the law
of one calibration run per sea state. The `_oos` versions are fully out-of-sample: the PTO law,
the still-water tensions and dx0 all come from the calibration test (dx0 from its phase alone:
−1.50 / −4.80 / +2.05 m against −1.49 / −4.69 / +2.15 m from all runs), so nothing of a
validation run is used except its up-wave gauge record. The model versions are
cumulative and all kept in `comparison.json` (`variants`, `variant_table`); `comparison_baseline.json`
holds the original numbers of section 5.

| Version | Contents |
|---|---|
| `base` | the original model (sections 4–5) |
| `wp4` | + Coulomb/viscous PTO friction identified per run from the force balance |
| `wp1_plate` | `wp4` + KC-dependent plate drag (D5 heave and surge laws, instantaneous KC per element) |
| `wp1` | `wp1_plate` + panel drag on the float hull (C_d 1.9 normal to the bottom, 1.0 horizontal); PTO law of each run (in-sample) |
| `wp4_cv`, `wp1_cv` | `wp4`, `wp1` with the PTO law of the calibration test of the sea state (IWS2: Test 1, IWS1: Test 4, IWS4: Test 8); still-water tensions and dx0 as in `wp1` |
| `wp4_oos`, `wp1_oos` | `_cv` with the still-water tensions and dx0 also from the calibration test — **`wp1_oos` is the headline** |
| `wp1_disc` | `wp1_oos` with the plate heave drag referenced to the full disc of the outer diameter (Tests 15 and 19; `sensitivity`) |

**Cross-validated versions** (std ratio pywecsim / measured; power: ratio of the means). Tests 1,
4 and 8 are the calibration runs; the validation runs are:

| Channel (6 / 15 / 16 / 17 / 19) | `wp4` | `wp4_cv` | `wp4_oos` | `wp1` | `wp1_cv` | `wp1_oos` |
|---|---|---|---|---|---|---|
| mean power | 1.06 / 0.95 / 1.02 / 0.99 / 1.34 | 1.04 / 0.94 / 1.02 / 0.97 / 1.35 | 1.05 / 0.94 / 1.02 / 0.97 / 1.35 | 0.78 / 0.70 / 0.75 / 0.78 / 0.82 | 0.77 / 0.69 / 0.75 / 0.74 / 0.84 | 0.77 / 0.69 / 0.75 / 0.74 / 0.84 |
| bow payout | 1.19 / 1.17 / 1.20 / 0.90 / 1.26 | 1.18 / 1.16 / 1.19 / 0.77 / 1.28 | 1.18 / 1.17 / 1.21 / 0.77 / 1.28 | 1.02 / 1.00 / 1.03 / 0.82 / 0.97 | 1.01 / 0.99 / 1.02 / 0.70 / 0.98 | 1.01 / 1.00 / 1.03 / 0.70 / 0.98 |
| port payout | 0.99 / 0.91 / 0.95 / 1.12 / 0.92 | 0.99 / 0.94 / 0.97 / 0.91 / 0.92 | 0.99 / 0.94 / 0.97 / 0.91 / 0.93 | 0.80 / 0.74 / 0.77 / 0.94 / 0.74 | 0.81 / 0.77 / 0.80 / 0.74 / 0.74 | 0.80 / 0.77 / 0.79 / 0.74 / 0.74 |
| bow tension | 0.98 / 0.95 / 0.98 / 0.81 / 1.12 | 0.98 / 0.95 / 0.98 / 0.90 / 1.12 | 0.98 / 0.95 / 0.99 / 0.90 / 1.12 | 0.87 / 0.84 / 0.87 / 0.76 / 0.88 | 0.87 / 0.84 / 0.87 / 0.83 / 0.88 | 0.87 / 0.84 / 0.87 / 0.83 / 0.88 |
| port tension | 0.94 / 0.87 / 0.90 / 1.06 / 0.77 | 0.94 / 0.87 / 0.89 / 1.18 / 0.77 | 0.93 / 0.87 / 0.89 / 1.18 / 0.77 | 0.80 / 0.74 / 0.77 / 0.92 / 0.65 | 0.80 / 0.74 / 0.76 / 1.01 / 0.65 | 0.79 / 0.74 / 0.76 / 1.01 / 0.66 |
| mooring 1 | 0.92 / 0.86 / 0.94 / 0.90 / 0.75 | 0.92 / 0.85 / 0.93 / 0.92 / 0.76 | 0.94 / 0.89 / 1.07 / 1.16 / 0.89 | 0.89 / 0.82 / 0.89 / 0.86 / 0.71 | 0.89 / 0.81 / 0.89 / 0.87 / 0.71 | 0.91 / 0.86 / 1.03 / 1.11 / 0.84 |
| heave | 1.05 / 1.03 / 1.05 / 1.09 / 0.96 | 1.05 / 1.03 / 1.05 / 1.18 / 0.96 | 1.05 / 1.03 / 1.05 / 1.18 / 0.96 | 0.98 / 0.96 / 0.98 / 1.02 / 0.94 | 0.98 / 0.96 / 0.98 / 1.08 / 0.94 | 0.98 / 0.96 / 0.98 / 1.08 / 0.94 |
| pitch | 0.80 / 0.75 / 0.78 / 0.86 / 1.11 | 0.80 / 0.74 / 0.78 / 0.97 / 1.10 | 0.80 / 0.75 / 0.78 / 0.97 / 1.11 | 0.71 / 0.66 / 0.70 / 0.80 / 0.94 | 0.71 / 0.66 / 0.69 / 0.88 / 0.93 | 0.71 / 0.67 / 0.69 / 0.87 / 0.94 |

In IWS2 and IWS4 the calibration-run law reproduces the in-sample results within 0.03, as the
±1 N repeatability of the friction parameters suggests. Taking dx0 and the still-water tensions
from the calibration test as well (`_oos`) changes power, strokes, tensions and motions by at
most 0.03 more (in `wp4_oos` the Test 19 largest bow tension is 1.24 × against 1.20 × in `wp4`; without
the cross-body radiation terms one end-stop event raised it to 1.70 ×); the mooring channel moves most, by up to +0.23 (Test 17: 0.87 → 1.10), because
the still-water mooring tension sets the upper mooring-line length. In IWS1 the Test 4 law transfers less
well to Test 17: the PTO strokes change by 10–20 % and the heave and pitch by 6–13 %
against the in-sample law. That is the
cross-validation error of the per-run PTO identification.

WP3 (nonlinear hydrostatics) was not run at 1:20: heave is already inside the repeatability band,
and at 1:30 it made the phase worse. The 1:20 float has no submerged runs (WP2).

![before / after, 1:20](../assets/triton_wep/before_after.png)

**Standard-deviation ratio pywecsim / measured (power: ratio of the means)**

| Channel (1 / 6 / 15 / 16 / 4 / 17 / 8 / 19) | `base` | `wp4` | `wp1_plate` | `wp1` |
|---|---|---|---|---|
| heave | 1.02 / 1.03 / 1.01 / 1.03 / 1.09 / 1.05 / 0.93 / 0.94 | 1.04 / 1.05 / 1.03 / 1.05 / 1.11 / 1.09 / 0.96 / 0.96 | 0.98 / 0.99 / 0.98 / 0.99 / 1.04 / 1.03 / 0.93 / 0.94 | 0.97 / 0.98 / 0.96 / 0.98 / 1.02 / 1.02 / 0.93 / 0.94 |
| pitch | 0.77 / 0.77 / 0.72 / 0.75 / 0.88 / 0.82 / 1.06 / 1.09 | 0.80 / 0.80 / 0.75 / 0.78 / 0.91 / 0.86 / 1.08 / 1.11 | 0.72 / 0.72 / 0.67 / 0.70 / 0.83 / 0.81 / 0.93 / 0.95 | 0.71 / 0.71 / 0.66 / 0.70 / 0.82 / 0.80 / 0.92 / 0.94 |
| surge | 1.31 / 1.32 / 1.33 / 1.31 / 1.47 / 1.30 / 0.64 / 0.64 | 1.32 / 1.33 / 1.33 / 1.32 / 1.48 / 1.31 / 0.65 / 0.66 | 1.23 / 1.24 / 1.24 / 1.22 / 1.40 / 1.26 / 0.61 / 0.63 | 1.22 / 1.22 / 1.22 / 1.21 / 1.39 / 1.25 / 0.61 / 0.62 |
| bow payout | 1.30 / 1.32 / 1.29 / 1.32 / 0.97 / 0.96 / 1.35 / 1.39 | 1.17 / 1.19 / 1.17 / 1.20 / 0.91 / 0.90 / 1.24 / 1.26 | 1.01 / 1.04 / 1.01 / 1.04 / 0.83 / 0.82 / 0.96 / 0.99 | 1.00 / 1.02 / 1.00 / 1.03 / 0.83 / 0.82 / 0.95 / 0.97 |
| port payout | 1.06 / 1.08 / 1.02 / 1.05 / 1.31 / 1.24 / 1.24 / 1.24 | 0.96 / 0.99 / 0.91 / 0.95 / 1.21 / 1.12 / 0.93 / 0.92 | 0.81 / 0.83 / 0.77 / 0.80 / 1.01 / 0.96 / 0.76 / 0.75 | 0.78 / 0.80 / 0.74 / 0.77 / 0.98 / 0.94 / 0.75 / 0.74 |
| bow tension | 0.97 / 0.99 / 0.97 / 0.99 / 0.82 / 0.78 / 1.13 / 1.15 | 0.95 / 0.98 / 0.95 / 0.98 / 0.85 / 0.81 / 1.10 / 1.12 | 0.85 / 0.88 / 0.85 / 0.87 / 0.79 / 0.76 / 0.88 / 0.89 | 0.85 / 0.87 / 0.84 / 0.87 / 0.79 / 0.76 / 0.87 / 0.88 |
| port tension | 0.88 / 0.91 / 0.85 / 0.87 / 1.11 / 1.01 / 0.81 / 0.81 | 0.91 / 0.94 / 0.87 / 0.90 / 1.15 / 1.06 / 0.77 / 0.77 | 0.79 / 0.82 / 0.76 / 0.78 / 1.00 / 0.93 / 0.67 / 0.66 | 0.77 / 0.80 / 0.74 / 0.77 / 0.98 / 0.92 / 0.66 / 0.65 |
| mooring 1 | 0.82 / 0.92 / 0.85 / 0.93 / 1.03 / 0.90 / 0.93 / 0.74 | 0.83 / 0.92 / 0.86 / 0.94 / 1.03 / 0.90 / 0.93 / 0.75 | 0.81 / 0.90 / 0.84 / 0.91 / 1.01 / 0.88 / 0.93 / 0.75 | 0.80 / 0.89 / 0.82 / 0.89 / 0.99 / 0.86 / 0.88 / 0.71 |
| mean power | 1.21 / 1.25 / 1.13 / 1.22 / 1.23 / 1.13 / 1.64 / 1.70 | 1.02 / 1.06 / 0.95 / 1.02 / 1.08 / 0.99 / 1.29 / 1.34 | 0.77 / 0.80 / 0.72 / 0.78 / 0.85 / 0.79 / 0.83 / 0.85 | 0.74 / 0.78 / 0.70 / 0.75 / 0.82 / 0.78 / 0.81 / 0.82 |
| max bow tension | 0.92 / 0.92 / 0.91 / 0.94 / 0.92 / 0.92 / 1.66 / 1.90 | 0.92 / 0.93 / 0.92 / 0.94 / 0.93 / 0.92 / 1.15 / 1.20 | 0.90 / 0.90 / 0.89 / 0.91 / 0.90 / 0.90 / 0.98 / 0.98 | 0.89 / 0.89 / 0.88 / 0.90 / 0.91 / 0.91 / 0.98 / 0.98 |

**Zero-lag correlation with the measured time series**

| Channel (1 / 6 / 15 / 16 / 4 / 17 / 8 / 19) | `base` | `wp4` | `wp1_plate` | `wp1` |
|---|---|---|---|---|
| heave | 0.97 / 0.97 / 0.96 / 0.96 / 0.92 / 0.92 / 0.95 / 0.96 | 0.97 / 0.97 / 0.96 / 0.96 / 0.92 / 0.92 / 0.95 / 0.96 | 0.96 / 0.97 / 0.96 / 0.96 / 0.92 / 0.90 / 0.95 / 0.95 | 0.96 / 0.96 / 0.96 / 0.96 / 0.92 / 0.90 / 0.95 / 0.95 |
| pitch | 0.80 / 0.80 / 0.74 / 0.78 / 0.86 / 0.81 / 0.62 / 0.62 | 0.80 / 0.80 / 0.74 / 0.78 / 0.85 / 0.81 / 0.59 / 0.58 | 0.83 / 0.83 / 0.78 / 0.81 / 0.85 / 0.81 / 0.62 / 0.62 | 0.83 / 0.84 / 0.78 / 0.81 / 0.86 / 0.81 / 0.63 / 0.63 |
| surge | 0.75 / 0.71 / 0.70 / 0.72 / 0.42 / 0.47 / 0.51 / 0.51 | 0.75 / 0.71 / 0.70 / 0.72 / 0.42 / 0.47 / 0.50 / 0.49 | 0.76 / 0.73 / 0.72 / 0.74 / 0.45 / 0.52 / 0.59 / 0.60 | 0.74 / 0.71 / 0.70 / 0.72 / 0.44 / 0.50 / 0.58 / 0.58 |
| bow payout | 0.81 / 0.79 / 0.81 / 0.82 / 0.57 / 0.80 / 0.83 / 0.86 | 0.82 / 0.80 / 0.82 / 0.83 / 0.57 / 0.81 / 0.83 / 0.85 | 0.80 / 0.77 / 0.80 / 0.81 / 0.53 / 0.79 / 0.81 / 0.85 | 0.81 / 0.78 / 0.81 / 0.82 / 0.54 / 0.80 / 0.81 / 0.85 |
| port payout | 0.95 / 0.95 / 0.94 / 0.95 / 0.92 / 0.92 / 0.48 / 0.53 | 0.95 / 0.95 / 0.94 / 0.95 / 0.91 / 0.92 / 0.52 / 0.57 | 0.95 / 0.95 / 0.95 / 0.95 / 0.89 / 0.92 / 0.57 / 0.63 | 0.95 / 0.95 / 0.94 / 0.95 / 0.90 / 0.92 / 0.58 / 0.64 |
| bow tension | 0.75 / 0.72 / 0.76 / 0.77 / 0.47 / 0.76 / 0.78 / 0.83 | 0.79 / 0.75 / 0.80 / 0.80 / 0.50 / 0.79 / 0.79 / 0.83 | 0.77 / 0.73 / 0.78 / 0.79 / 0.47 / 0.78 / 0.77 / 0.82 | 0.78 / 0.74 / 0.79 / 0.79 / 0.47 / 0.78 / 0.77 / 0.82 |
| port tension | 0.95 / 0.95 / 0.94 / 0.95 / 0.90 / 0.92 / 0.41 / 0.46 | 0.94 / 0.95 / 0.93 / 0.94 / 0.90 / 0.90 / 0.47 / 0.51 | 0.95 / 0.95 / 0.94 / 0.95 / 0.89 / 0.91 / 0.53 / 0.58 | 0.95 / 0.95 / 0.93 / 0.94 / 0.89 / 0.91 / 0.54 / 0.59 |
| mooring 1 | 0.67 / 0.65 / 0.64 / 0.74 / 0.45 / 0.55 / 0.63 / 0.69 | 0.67 / 0.65 / 0.64 / 0.74 / 0.45 / 0.55 / 0.61 / 0.67 | 0.68 / 0.66 / 0.66 / 0.76 / 0.48 / 0.60 / 0.67 / 0.73 | 0.68 / 0.66 / 0.66 / 0.76 / 0.47 / 0.59 / 0.67 / 0.72 |


End-stop events of the bow tether in IWS4 (Tests 8 / 19; measured 0 / 1): `base` 3 / 5, `wp4`
3 / 2, `wp1_plate` and `wp1` 0 / 0.

### WP4: PTO friction

The force-balance residual (tether tension − spring − damper force) is fitted per run with a
regularised Coulomb term plus viscous friction and an inertia term (`identify_friction_inertia`):
F_c = 4.4–7.4 N, c_v = 0–9 N s/m (bow) and 23–50 N s/m (stern), no measurable inertia. The
residual falls from 6.1–7.8 N RMS to 2.5–4.4 N RMS, and the parameters repeat to within ±1 N
between the IWS2 runs (`pto_identification.json`, `friction`). These are in-sample numbers
(the law of each run is used for that run); the cross-validated `wp4_cv` numbers are above. With
friction, **mean power falls
from 1.13–1.25 to 0.95–1.08 in IWS2 and IWS1 and from 1.64–1.70 to 1.29–1.34 in IWS4**; the bow
payout excess falls from 29–32 % to 17–20 % in IWS2. Heave, pitch and surge change by ≤ 4 %.
Friction alone thus closes most of the 1:20 power gap in the moderate seas.

### WP1: plate and float drag

The 1:20 reaction body is a half-elliptic annular trough. Of the published datasets
([heave-plate laws](../user-guide/bodies.md#heave-plate-laws)) the geometrically closest is again
the D5 Triton reaction ring: an annulus with a deep section, not a thin flat plate (Brown et al.
2018, Li et al. 2013, Tao & Thiagarajan 2003 are all thin plates or disks). In the basin the plate
works at heave KC 0.04–0.34 (5–95 %, median 0.15–0.19) and horizontal KC 0.03–0.19, so the D5
law is extrapolated as at 1:30: heave Cd ≈ 6–9 (held constant below KC 0.17), horizontal Cd ≈ 24 (held constant below
KC 0.26).

* **The plate law over-damps the 1:20 model.** `wp1_plate` lowers power to 0.72–0.85 in IWS2/IWS1
  and 0.83–0.85 in IWS4, the tensions to 0.66–1.00 and pitch to 0.67–0.95. The bow payout becomes
  right in IWS2 (1.01–1.04) and IWS4 (0.96–0.99), and the IWS4 end-stop hits disappear, as in the
  tank. Heave stays within −7…+4 %, but in IWS2 the stern payouts and tensions (`base` 0.85–1.08)
  fall to 0.76–0.83 and the bow tension to 0.85–0.88.
* **Float panel drag** (`wp1`) changes the 1:20 responses by 0–4 % (power −3 %), except
  the IWS4 mooring (Test 8: 0.93 → 0.88, −6 %; Test 19: 0.75 → 0.71, −6 %).
* **Reference area.** As at 1:30, D5 does not say whether its Cd refers to the annulus or the
  full disc; the model uses the trough's annulus plan area. With the full disc (`wp1_disc`,
  Tests 15 / 19) the power falls from 0.69 / 0.84 to 0.51 / 0.55 and all channels except surge move further
  below the measurement; this uncertainty is not in the ensemble.
* At 1:30 the same ring law alone (`wp1_ring` vs `wp4`) brought the power from 1.21–1.32 to
  0.98–0.99 (0.87–0.93 with the float panel drag added). At 1:20 the plate law alone overshoots:
  0.95–1.08 → 0.72–0.85 in IWS2/IWS1. The D5 law, measured at KC ≥ 0.52 on a different annulus,
  and its extrapolation to KC 0.04–0.3 are therefore not a reliable drag model for the 1:20
  trough. The 1:20 data cannot be used to re-select it without violating the no-tuning rule, so
  the headline stays `wp1_oos` and the over-damping is reported. A forced-oscillation measurement of
  the trough at KC 0.05–0.5 would settle it.

### Body-to-body radiation coupling (b2b)

As at 1:30 ([b2b](triton.md#body-to-body-radiation-coupling-b2b)), the float and the plate are
one coupled Capytaine problem, but the time-domain model used to leave `simu.b2b = 0`, which
drops the cross-body added mass, damping and radiation IRF. `model20.build_case` and the 1:50
model (`wep50.py`) now use `b2b = 1`. The float–plate heave added mass is up to 3 % of the geometric
mean of the diagonal terms with the 75 % tethers (L750, IWS2 and IWS1) and up to 9 % with the
37.5 % tethers (L375, IWS4), where the plate hangs half as deep. Nothing was re-tuned: the PTO
laws come from the load cells, and dx0 was kept at its earlier values (`--dx0-json`; its pilot
runs were not repeated). The headline without the cross terms
is kept as `wp1_oos_b2b0`:

| Channel (6 / 15 / 16 / 17 / 19) | `wp1_oos_b2b0` (before) | `wp1_oos` |
|---|---|---|
| mean power | 0.77 / 0.69 / 0.75 / 0.73 / 0.88 | 0.77 / 0.69 / 0.75 / 0.74 / 0.84 |
| heave | 0.97 / 0.95 / 0.97 / 1.07 / 0.93 | 0.98 / 0.96 / 0.98 / 1.08 / 0.94 |
| pitch | 0.71 / 0.66 / 0.69 / 0.87 / 0.94 | 0.71 / 0.67 / 0.69 / 0.87 / 0.94 |
| bow payout | 1.02 / 1.00 / 1.04 / 0.70 / 1.01 | 1.01 / 1.00 / 1.03 / 0.70 / 0.98 |
| port payout | 0.80 / 0.76 / 0.79 / 0.74 / 0.80 | 0.80 / 0.77 / 0.79 / 0.74 / 0.74 |
| bow tension | 0.88 / 0.84 / 0.88 / 0.83 / 0.90 | 0.87 / 0.84 / 0.87 / 0.83 / 0.88 |
| port tension | 0.79 / 0.74 / 0.76 / 1.00 / 0.69 | 0.79 / 0.74 / 0.76 / 1.01 / 0.66 |
| mooring 1 | 0.91 / 0.86 / 1.03 / 1.10 / 0.83 | 0.91 / 0.86 / 1.03 / 1.11 / 0.84 |

In IWS2 and IWS1 every std ratio changes by ≤ 0.012 (heave +0.007 to +0.012) and every
correlation by ≤ 0.006. IWS4, the only sea with the short tethers (and the oblique sea), moves most: power −5 % (Test 8: 0.85 → 0.81,
Test 19: 0.88 → 0.84), the stern payouts −7 % and the stern tensions −5 %, and the pitch and
surge correlations fall by 0.02–0.03. The over-damping by the plate law and the low pitch are
therefore not caused by the missing coupling. At 1:50 heave, pitch and power change by ≤ 3 % and the stern PTO amplitudes by ≤ 5 % (M6, M7 s80); section 7 shows the `b2b = 1` numbers.
In the original-model rows the IWS4 end-stop hits fall from 4 / 6 to 3 / 5 (`base`).

### Uncertainty ensemble (1:20)

Tests 15 (IWS2) and 19 (IWS4) are part of the 1:30 ensemble run (same sampled inputs; float
inertia ×0.8–1.2 and tendon stiffness 2.5–10·10⁴ N/m for the 1:20 design targets). Results are on
the [1:30 page](triton.md#uncertainty-ensemble) and in `docs/assets/triton/ensemble.json`.
In short: in IWS4 (Test 19) power, bow payout, bow tension and the largest tension are inside the
5–95 % band. In IWS2 (Test 15) only the bow payout and heave are; the measured power lies above the band
(0.45–0.92 × the measured value). The plate drag law over-damps the model over its whole
uncertainty range.
