# Parity catalogue: currents and wave–current interaction

Module: `wecsim.currents` (+ hooks in `waves.py`, `core/advanced.py`, `objects/body.py`,
`mooring/moordyn_coupling.py`). User guide: [Currents & wave–current interaction](../../user-guide/currents.md).

Reproduce every number below (about 5 min; Capytaine and the `moordyn` package needed for cases 5–6):

```bash
python examples/validation/currents/validate_currents.py --out docs/assets/currents
```

Output: `docs/assets/currents/currents_validation.json` (all metrics) and
`docs/assets/currents/currents_validation.png`. Unit tests: `tests/test_currents.py` (fast).

![currents validation](../../assets/currents/currents_validation.png)

## Summary

| # | Capability | ProteusDS equivalent | Validation target (type) | Metric | Achieved |
|---|---|---|---|---|---|
| 1 | Doppler-shifted dispersion, blocking | wave–current interaction (Manual §3.4.3.2, Eq. 3.13) | analytic: deep-water closed form \(k/k_0 = (\sqrt{1+4\tau}-1)^2/4\tau^2\), \(\tau = U\omega/g\), blocking at \(\tau=-1/4\) (Peregrine 1976 §2); finite-depth blocking \(c_g(k_b)=-U\) | max rel. error in \(k\) | 6.9e-14 (deep, closed form); 8.3e-13 (finite-depth root at kh≫1 vs closed form); blocking frequency at h=10 m, U=−1 m/s: rel. error 2e-16; dispersion residual 6e-14 |
| 2 | Wave kinematics in a current (fixed probe) | particle velocities with wave–current interaction | analytic Airy wave on uniform current, \(k\) from an independent root of \((\omega-kU)^2=gk\tanh kh\) | period at fixed probe, wavelength from 2-probe phase, period seen by a probe drifting with the current, velocity amplitude; T = 8 s, h = 30 m, U = −1.5…1.5 m/s | 0 (period = 8.000 s exactly), 1.2e-14, 1.0e-8, 1.1e-14 (relative) |
| 3 | Reference current for sheared profiles | `$WaveReferenceCurrentSpeed/Heading`; surface velocity for linear shear | analytic: exact constant-vorticity dispersion \(\sigma^2=(gk-\Omega\sigma)\tanh kh\) (Thompson 1949; Peregrine 1976 §3) | max rel. error in \(k\), \(\omega\)=0.4–2.5 rad/s, h = 20 m, U₀ = 1 m/s following / opposing | `weighted` 0.060 % / 0.068 %; `surface` (ProteusDS rule) 3.6 % / 10.2 %; `depthAverage` 16 % / 55 % |
| 4 | Current profiles in Morison loads | `$CurrentProfile` 2, 4, 5, 8 | analytic drag integral \(F=\tfrac12\rho C_d D\int U^2dz\), \(M_y=\tfrac12\rho C_dD\int zU^2dz\) on a fixed vertical cylinder (D = 2 m, 30 m draft, h = 40 m, U₀ = 1.5 m/s) | rel. error F, M (n = 30/120/480 elements) | linear 1.2e-4/7.4e-6/4.7e-7 (F); 1/7 power 1.9e-5/1.2e-6/7.6e-8; custom table 1.6e-4/9.7e-6/6.0e-7; surface step exact; O(n⁻²) |
| 4b | Time-varying / custom profile interpolation | AT145, AT150, AT176 (DSA validation document) | semantics described in the DSA document (linear in depth and time, clamped outside) — no numbers published there | unit tests with hand-computed values | exact (`test_time_varying_profile_at145_semantics`, `test_profile_types`, `test_proteusds_file_reader`) |
| 5 | Current on MoorDyn lines | current loads on Cable objects | independent numerical: shooting solution of the extensible-cable equilibrium with MoorDyn's drag definition (`cable_shooting.py`, Newton on anchor tension, DOP853 rtol 1e-11); U = 0 self-check vs closed-form elastic catenary (Irvine 1981) | max node-position error, max tension error; 50 m line, EA = 1e7 N, w = 215 N/m, N = 20/40/80 segments | transverse 1 m/s: 16.9/4.2/1.05 mm, 0.25/0.063/0.016 %; in-plane 0.8 m/s: 15.1/3.8/0.94 mm; 1/7-power 1.5 m/s at 45°: 12.6/3.1/0.80 mm, 0.21/0.056/0.016 %; second-order convergence. Lateral offset 3.1928 m (MoorDyn N=40) vs 3.1913 m. Shooting residual < 4e-12 m; catenary self-check 3.5e-11 m |
| 5b | Coupled MoorDyn force in current (full pywecsim path) | – | same shooting reference | fairlead force vector, N = 16, ramped current (dynamic table) | 0.13 % (`test_moordyn_coupler_line_in_current_vs_shooting`) |
| 6 | Excitation of a fixed body in waves on a current (optional, code-to-code) | – (ProteusDS has no BEM current correction documented) | Capytaine 3.1 forward-speed diffraction (body moving at −U in still water), truncated cylinder R = 5 m, draft 5 m, deep water | max rel. difference in |X| (surge, heave), ω = 0.6–1.2 rad/s, U = −0.5, +0.5, +1.0 m/s | `intrinsic`: 5.0 / 4.4 / 8.3 %; `absolute`: 13.6 / 8.7 / 14.6 %; Froude–Krylov part: ≤ 0.1 % (exact theory; residual = table interpolation) |

## Notes on the targets

* **1–3** are analytic. Case 2 exercises the full user path (`waveClass.setup` →
  `morison_wave_constants` → `fluid_kinematics`) and computes its reference wavenumber with an
  independent `brentq` on the squared dispersion relation (no `wecsim.currents` code).
* **4** uses `morison_force` (WEC-Sim option 1, `noWave`) with a `CurrentProfile`; the analytic
  integrals are closed form (linear, power law, step) or exact quadrature of the piecewise-linear
  table.
* **5** runs the real pywecsim → MoorDyn path (`write_moordyn_current` writes
  `current_profile.txt` and sets `Currents 1` in a copy of the input file) with the pip `moordyn`
  2.7.2 package, settles 80 s with the line ends fixed, and compares all nodes. The reference uses
  the per-unstretched-length drag of MoorDyn v2 (normal `Cdn`, tangential `π·Cdt`; `Cdt = 0` in
  the case so the π-convention does not matter) and no seabed contact (the line is suspended).
  MoorDyn's node tensions are compared with the reference at the same arc length (end values at the
  end-segment midpoints, where MoorDyn reports them). This verifies the current reaches MoorDyn
  with the right magnitude, direction and depth dependence, and MoorDyn's static response to it;
  it is not an experimental validation.
* **6** is code-to-code between two first-order approximations: Capytaine's forward-speed solver
  uses the zero-speed Green function at the encounter frequency and the pressure
  \(-\rho(\partial_t - V\partial_x)\phi\); pywecsim's options interpolate zero-speed BEM
  coefficients at \(\omega\) or \(\sigma\). The Froude–Krylov agreement confirms the mapping
  (body fixed in current U ↔ body at speed −U, Capytaine `omega` = σ, encounter = ω). The
  remaining difference is the \(O(U\omega/g)\) effect of the current on the diffracted field,
  which neither pywecsim option models.

## Not validated / not implemented

* Spatially varying (2.5-D/3-D) currents, `$InitialCurrentSpeed`, seabed boundary layer, net
  shielding: not implemented.
* No experimental or published numerical benchmark with numbers was used for wave–current
  kinematics, current-loaded cables or forward-speed excitation (none was available offline).
  Candidates the user may fetch (citations given from memory: verify DOIs; access not verified):
    * Pode, L. (1951). *Tables for computing the equilibrium configuration of a flexible cable in
      a uniform stream.* David Taylor Model Basin Report 687 (tabulated inextensible-cable
      solutions; would give an external numeric target for case 5 with normal-only drag).
    * Thomas, G. P. (1981). Wave–current interactions: an experimental and numerical study.
      Part 1. Linear waves. *J. Fluid Mech.* 110, 457–474. doi:10.1017/S0022112081000839
      (measured wavelengths/velocity profiles of waves on currents; paywalled).
    * Swan, C., Cummins, I. P. & James, R. L. (2001). An experimental study of two-dimensional
      surface water waves propagating on depth-varying currents. *J. Fluid Mech.* 428, 273–304.
      doi:10.1017/S0022112000002457 (paywalled).
* ProteusDS acceptance tests AT145/AT150/AT176 are described in the DSA validation document
  without numbers; only their interpolation semantics are reproduced.
* Radiation coefficients with current/forward speed, wave-action conservation, multi-directional
  seas with current: not modelled (see the user guide).

## References (DOI, access status)

| Reference | DOI | Access |
|---|---|---|
| Peregrine, D. H. (1976). Interaction of water waves and currents. *Adv. Appl. Mech.* 16, 9–117 | 10.1016/S0065-2156(08)70087-5 | paywalled (Elsevier) |
| Jonsson, I. G. (1990). Wave–current interactions. In Le Méhauté & Hanes (eds), *The Sea*, Vol. 9A, Wiley, 65–120 | – (book chapter) | print / paywalled |
| Thompson, P. D. (1949). The propagation of small surface disturbances through rotational flow. *Ann. N. Y. Acad. Sci.* 51(3), 463–474 | 10.1111/j.1749-6632.1949.tb27285.x | paywalled (Wiley) |
| Kirby, J. T. & Chen, T.-M. (1989). Surface waves on vertically sheared flows: approximate dispersion relations. *J. Geophys. Res.* 94(C1), 1013–1027 | 10.1029/JC094iC01p01013 | AGU; access status not verified |
| Skop, R. A. (1987). Approximate dispersion relation for wave-current interactions. *J. Waterw. Port Coast. Ocean Eng.* 113(2), 187–195 | 10.1061/(ASCE)0733-950X(1987)113:2(187) | paywalled (ASCE) |
| Irvine, H. M. (1981). *Cable Structures*. MIT Press (Dover reprint 1992) | – | print |
| Hall, M. & Goupee, A. (2015). Validation of a lumped-mass mooring line model with DeepCwind semisubmersible model test data. *Ocean Eng.* 104, 590–603 | 10.1016/j.oceaneng.2015.05.035 | paywalled; MoorDyn docs open (moordyn.readthedocs.io) |
| Ancellin, M. & Dias, F. (2019). Capytaine: a Python-based linear potential flow solver. *JOSS* 4(36), 1341 | 10.21105/joss.01341 | open access |
| Morison, J. R. et al. (1950). The force exerted by surface waves on piles. *J. Pet. Technol.* 2(5), 149–154 | 10.2118/950149-G | paywalled (SPE) |
| DSA Ltd. *ProteusDS 2015 Manual* §3.3, §3.4.3.2, App. A.1.1.2; *ProteusDS Software Validation and Quality* (AT145, AT150, AT176) | – | vendor documents (local copies) |
