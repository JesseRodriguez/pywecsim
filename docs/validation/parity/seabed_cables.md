# Parity: seabed interaction and cable bending

ProteusDS (DSA Ltd) has three related capabilities: seabed contact with normal stiffness/damping
and Coulomb friction for cables and rigid bodies, bathymetry meshes, and cubic-spline FE cables
with axial, bending and torsional stiffness (ProteusDS 2015 manual §3.6 and the cable chapter).
pywecsim provides them as follows:

| Capability | ProteusDS equivalent | pywecsim | Validation target | Metric | Achieved |
|---|---|---|---|---|---|
| Rigid-body seabed contact: normal | Seabed contact model §3.6.1 (penalty pressure *K d* + (*C*₁ + *C*₂ *d*) *u̇*·*n̂* on mesh polygons) | `body.seabedContact` → `wecsim.core.seabed.SeabedContactPlugin` | Exact Kelvin–Voigt impact with no-adhesion clip (own derivation; gravity included) | restitution *e*, ζ = 0…0.4 | \|Δe\| ≤ 2×10⁻⁴ (dt = 1e-4 s; bounded by detecting separation from output samples) |
| Rigid-body seabed contact: friction | Karnopp dead-zone Coulomb friction §3.6.2, Eq. 3.26 | same (`friction='deadzone'`, or `'tanh'`) | Coulomb block on a 20° slope; block under a horizontal force | sliding acceleration; stick–slip threshold; dead-zone creep speed | rel. error < 10⁻¹⁴ (sliding acceleration, creep speed); threshold exactly μ*mg* |
| Bathymetry (rigid bodies) | `.obj` bathymetry mesh | `FlatSeabed`, `PlaneSeabed`, `GridSeabed` (bilinear; reads/writes the MoorDyn-C `SeafloorFile` format) | Plane vs grid identity; MoorDyn `GetDepthAt` on the same file | depth, normal | identical to 1e-5 m (unit tests) |
| Cable seabed contact + friction | Cable seabed contact and friction §3.6 | MoorDyn options `kBot`, `cBot`, `FrictionCoefficient`, `FricDamp`, `StatDynFricScale` set from Python (`mooring.moorDynPatch`, `MoorDynInput.set_seabed`) | Quasi-static grounded catenary with seabed friction, Jonkman (2007) Eqs. 2-37, 2-42, 2-46 | fairlead tension; slope of grounded tension; RMS tension error on the seabed | fairlead −0.11 % (μ = 0.5) / −0.13 % (μ = 1.0); slope −0.007 % / −0.7 %; RMS 0.31 % / 0.48 % of *H* |
| Cable bathymetry | Bathymetry mesh | MoorDyn `SeafloorFile` set from Python (`GridSeabed` → file) | MoorDyn `GetDepthAt` vs `GridSeabed.query` | depth | agreement to 1e-5 m |
| Cable bending stiffness | Cubic-spline FE cable, bending (*EI*) | MoorDyn line `EI` set from Python (`moorDynPatch['lineTypes']`, `MoorDynInput.set_line_type`) | Exact elastica of a cantilever under a tip load (elliptic integrals; the problem tabulated by Mattiasson 1981), plus linear *PL*³/3*EI* | tip deflection / *L* | 0.13 % (α = 0.1) … 0.26 % (α = 10) with 20 segments; 0.05 % with 40 segments (α = 2); converges ≈ *N*⁻¹·⁵ |
| Cable torsion | FE cable torsion | **not available** (MoorDyn has no torsional DOF) | — | — | — |

Reproduce everything with (about 7 minutes in total):

```bash
export PYWECSIM_REF=/path/to/ref
PYTHONPATH=src python examples/validation/seabed_cables/rigid_body_contact.py
PYTHONPATH=src python examples/validation/seabed_cables/cable_bending.py
PYTHONPATH=src python examples/validation/seabed_cables/cable_seabed_friction.py
pytest -q tests/test_seabed_contact.py tests/test_moordyn_seabed_bending.py   # add -m "not slow" for the fast subset
```

Numbers are written to `docs/assets/seabed_cables/*.json` and figures to
`docs/assets/seabed_cables/*.png`. MoorDyn used: Python package `moordyn` 2.7.2 (MoorDyn-C).

## 1. Rigid-body seabed contact

**Model.** For every contact point (mesh panel centroid with its area, or a user point set) the
plugin computes σ = *K d* − (*C*₁ + *C*₂ *d*) *v*ₙ, *F*ₙ = *A* max(σ, 0) **n**, and
*F*ₜ = −μ|*F*ₙ| min(|*v*ₜ|/*v*_dz, 1) **v̂**ₜ. The penetration *d* is measured along the local
seabed normal of a flat, plane or bilinear-grid seabed. The wrench about the CG enters the body
equations as an applied force. Details are in [Bodies → Seabed contact](../../user-guide/bodies.md#seabed-contact-pywecsim-extension).

**Targets** (analytic, derived here):

* *Block on a slope* (α = 20°, contact point at the CG, *K* for 20 Hz, ζ = 0.7). When μ < tan α the
  block slides with *a* = −*g*(sin α − μ cos α). When μ > tan α it sticks, and the dead-zone law
  then gives an exact creep speed *v* = −*v*_dz tan α/μ, which also checks the regularisation.
* *Box on a flat seabed under a horizontal force* (2 × 2 × 1 m, 1000 kg, 3 × 3 panels per face
  from the mesh, μ = 0.3). The box sticks with creep *v* = *v*_dz *F*/(μ*mg*) while *F* < μ*mg*,
  and slides with *a* = (*F* − μ*mg*)/*m* above the threshold.
* *Drop and bounce* (point mass, 10 Hz contact, *h*₀ = 0.5 m). The coefficient of restitution of a
  linear spring–dashpot with the no-adhesion clip (contact ends when *kδ* + *cδ̇* = 0) and gravity
  during the contact is computed exactly from the closed-form δ(t)
  (`spring_dashpot_impact`). The classical exp(−ζπ/√(1−ζ²)) assumes adhesion and is shown for
  comparison only. The clipped model loses less energy (*e* = 0.346 vs 0.254 at ζ = 0.4).

**Results** (`rigid_body_contact.json`, ode4, dt = 1e-3 s; 1e-4 s for the bounce):

| Case | pywecsim | Analytic | Error |
|---|---|---|---|
| Slope, μ = 0.2: acceleration [m/s²] | −1.511541 | −1.511541 | 4×10⁻¹⁵ (rel.) |
| Slope, μ = 0.5: creep speed [m/s] | −7.2794×10⁻³ | −7.2794×10⁻³ | 2×10⁻¹⁵ (rel.) |
| Box, *F*/μ*mg* = 0.5 / 0.9: speed [m/s] | 0.0050 / 0.0090 | 0.0050 / 0.0090 (creep) | < 10⁻¹² |
| Box, *F*/μ*mg* = 1.1 / 1.5 / 2.0: acceleration [m/s²] | 0.2943 / 1.4715 / 2.9430 | 0.2943 / 1.4715 / 2.9430 | < 10⁻¹³ |
| Bounce *e*, ζ = 0 / 0.05 / 0.1 / 0.2 / 0.4 | 1.00003 / 0.85419 / 0.73581 / 0.55876 / 0.34581 | 1.00000 / 0.85409 / 0.73589 / 0.55878 / 0.34561 | ≤ 1.9×10⁻⁴ |

![rigid body contact](../../assets/seabed_cables/rigid_body_contact.png)

The stick/creep results hold only if the time step resolves the regularisation: RK4 is unstable
for dt > 2.8 *v*_dz/(μ g), and the plugin warns past 2.5. The same validation run with
*v*_dz = 1e-3 m/s and dt = 1e-3 s gave creep speeds 1.2–1.9× too high. ProteusDS has the same
regularisation and the same caveat: "Sticking and viscous friction is neglected" (manual §3.6.2).

## 2. Cable bending stiffness (MoorDyn EI)

**Setup.** A MoorDyn line (*L* = 10 m, *EI* = 1e5 N m², *EA* = 1e7 N, *D* = 0.1 m) is neutrally
buoyant (mass/length = ρπ*D*²/4). It is clamped horizontally by attaching end A to the end of a
fixed rod (`R1B`, a cantilevered end in MoorDyn). End B is a free point carrying a weight
*P* = α*EI*/*L*². The file is built with `build_moordyn_input`, and *EI* is then set with
`MoorDynInput.set_line_type` (the passthrough under test). The static shape comes from MoorDyn's
dynamic-relaxation initialisation (`ICgenDynamic 1`, threshold 1e-7).

**Target.** The inextensible elastica *EI φ''* = −*P* cos φ, solved exactly with elliptic
integrals (√α = K(k) − F(ψ₁, k), k² = (1 + sin φ₀)/2, sin ψ₁ = 1/(k√2);
*y*_tip/*L* = 1 − 2[E(k) − E(ψ₁, k)]/√α; *x*_tip/*L* = √(2 sin φ₀/α)). This is the
classical cantilever problem tabulated by Mattiasson (1981). The values here were computed
independently (`wecsim.mooring.analytic.cantilever_elastica`) and cross-checked against direct
ODE integration to 10⁻¹³. For α = 1 they give δ/*L* = 0.301721 and *u*/*L* = 0.056433. The small-deflection
check is α = 0.1 against *PL*³/3*EI*.

**Results** (`cable_bending.json`, 20 segments):

| α = *PL*²/*EI* | δ/*L* MoorDyn | δ/*L* exact | rel. error | *x*/*L* MoorDyn | *x*/*L* exact |
|---|---|---|---|---|---|
| 0.1 | 0.033337 | 0.033295 (linear 0.033333) | +0.13 % | 0.99933 | 0.99933 |
| 0.5 | 0.16235 | 0.16214 | +0.13 % | 0.98406 | 0.98408 |
| 1 | 0.30211 | 0.30172 | +0.13 % | 0.94351 | 0.94357 |
| 2 | 0.49415 | 0.49346 | +0.14 % | 0.83918 | 0.83936 |
| 5 | 0.71508 | 0.71379 | +0.18 % | 0.61194 | 0.61237 |
| 10 | 0.81268 | 0.81061 | +0.26 % | 0.44434 | 0.44500 |

At α = 2 the error converges with refinement: +0.47 % (10 segments), +0.14 % (20), +0.05 % (40).

![cable bending](../../assets/seabed_cables/cable_bending.png)

## 3. Cable seabed friction (MoorDyn)

**Setup.** A chain (*L* = 150 m, *D* = 0.1 m, 100 kg/m, so *w* = 902.0 N/m submerged; *EA* = 2e6 N;
30 segments) runs from an anchor on a flat seabed (*h* = 50 m) to a coupled fairlead. kBot = 3e6
and cBot = 3e5, with friction set through `MoorDynInput.set_seabed`. MoorDyn initialises the
line almost slack (fairlead at *x* = 101 m), and the fairlead is then pulled at 0.05 m/s to
*x* = 125 m. Every grounded node that slips moves toward the fairlead, so Coulomb friction acts
toward the anchor. That is the assumption of the target model.

**Target.** The quasi-static elastic catenary with seabed friction of Jonkman (2007): fairlead
excursions Eq. (2-37a,b), grounded length (2-38), anchor tension (2-42) and the effective tension
on the seabed *T*(*s*) = max(*H* + *C*_B *w*(*s* − *L*_B), 0) (2-46), with *C*_B = μ. The same
closure is used by WEC-Sim's `nonLinearStaticMooring.m`: pywecsim's `calculateHV` returns a
residual of 1.2×10⁻¹² at the analytic solution.

**Results** (`cable_seabed_friction.json`, at the end of the pull):

| Case | Fairlead tension MoorDyn / Jonkman [kN] | Grounded slope MoorDyn / μ*w* [N/m] | RMS tension error on seabed / *H* | Anchor tension MoorDyn / Jonkman [N] |
|---|---|---|---|---|
| μ = 0 | 65.049 / 65.016 (+0.05 %) | 0.16 / 0 | 0.02 % | 20 858 / 20 863 |
| μ = 0.5, FricDamp 2e7 | 66.191 / 66.262 (−0.11 %) | 450.98 / 451.01 (−0.007 %) | 0.31 % | 45 / 0 |
| μ = 1.0, FricDamp 2e7 | 66.470 / 66.554 (−0.13 %) | 895.8 / 902.0 (−0.7 %) | 0.48 % | 56 / 0 |
| μ = 0.5, FricDamp 1e6 | 65.670 / 66.262 (−0.9 %) | 198 / 451 (−56 %) | 22 % | 9 311 / 0 |
| μ = 0.5, FricDamp 200 (MoorDyn default) | 65.051 / 66.262 (−1.8 %) | 0.25 / 451 | 51 % | 20 861 / 0 |

![cable seabed friction](../../assets/seabed_cables/cable_seabed_friction.png)

MoorDyn-C friction is *saturated damping*, min(μ FricDamp |*v*|, μ|*F*ₙ|). It matches the
Coulomb/Jonkman result only when FricDamp is large enough that the slow, stretch-driven node slip
saturates it. With the default FricDamp = 200 the friction is practically absent in this test.
The node has no stiction: after the fairlead stopped and was held for 300 s, the anchor tension
crept from 45 N to 1.15 kN as the grounded tensions evened out. Housner et al. (2022, §3.3,
Fig. 8) describe this behaviour qualitatively when they compare MoorDyn with OrcaFlex. Large
FricDamp needs a small `dtM` (≲ 2 *m*_node/(μ FricDamp); 5e-5 s here).

**Housner et al. (2022).** This paper verifies MoorDyn's bathymetry and friction against OrcaFlex
for the VolturnUS-S / IEA 15 MW semi-taut system at 850 m depth. It gives the setup (μ_kT = 1.0,
μ_kA = 0.69, μ_s = 1.33 / 0.92, *c*_v = 10⁶) but reports results **only as figures**: node tensions
within 5 % for axial sliding and 5–15 % for transverse sliding. No tabulated numbers are given, so
it was not reproduced quantitatively. Its axial/transverse friction model is MoorDyn-F
(OpenFAST). The MoorDyn-C (v2.7.2) used by pywecsim has a single isotropic coefficient
(`FrictionCoefficient`).

## Limitations

* Cables use MoorDyn's lumped-mass model with discrete-curvature bending. There is **no torsion**
  and no cubic-spline FE as in ProteusDS. MoorDyn seabed contact is vertical-only and its friction
  horizontal-only, even on a sloped `SeafloorFile`.
* MoorDyn-C friction is isotropic saturated damping (no separate axial/transverse coefficients,
  no stiction). Getting the Coulomb limit needs a large FricDamp and a small dtM.
* Rigid-body contact is evaluated at panel centroids (as ProteusDS does) or at user points. There
  is no polygon clipping, so use panels that are small compared with the expected penetration
  footprint. There is no true stiction: below the threshold the body creeps at
  *v*_dz *F*/(μ*N*).
* The bathymetry is a rectangular bilinear grid, not an arbitrary `.obj` mesh. Convert meshes to a
  grid first.

## References

* DSA Ltd, *ProteusDS 2015 Manual*, §3.6 Seabed contact model (normal contact Eq. 3.25,
  friction Eq. 3.26). Proprietary manual.
* Jonkman, J. M. (2007). *Dynamics Modeling and Loads Analysis of an Offshore Floating Wind
  Turbine*. NREL/TP-500-41958, National Renewable Energy Laboratory. doi:10.2172/921803
  (OSTI 921803; open access, https://docs.nlr.gov/docs/fy08osti/41958.pdf). Eqs. (2-37), (2-38),
  (2-42) and (2-46) were checked against the PDF.
* Mattiasson, K. (1981). Numerical results from large deflection beam and frame problems
  analysed by means of elliptic integrals. *Int. J. Numer. Meth. Eng.* 17(1):145–153.
  doi:10.1002/nme.1620170113 (metadata verified via Crossref; **paywalled**, not consulted: the
  exact solution was computed independently).
* Housner, S., Lozon, E., Martin, B., Brefort, D., Hall, M. (2022). Seabed bathymetry and friction
  modeling in MoorDyn. *J. Phys.: Conf. Ser.* 2362:012018. doi:10.1088/1742-6596/2362/1/012018
  (open access, CC BY 3.0).
* MoorDyn source (`source/Line.cpp`: seabed contact and friction, bending; `source/Seafloor.cpp`:
  bathymetry), https://github.com/FloatingArrayDesign/MoorDyn.
