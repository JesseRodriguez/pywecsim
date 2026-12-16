# Parity: nonlinear regular waves (Stokes 2nd–5th order)

| | |
|---|---|
| **Capability** | Nonlinear regular waves: Fenton (1985) Stokes theory of order 1–5 in finite or infinite depth, with the Eulerian-current or mass-transport mean-flow criterion; Fourier stream-function solution (Rienecker & Fenton 1981) as the high-accuracy option. Elevation, velocity, local acceleration and Bernoulli pressure feed Morison elements, panel drag, the wind-load wet/dry split and the nonlinear Froude–Krylov force on the instantaneous wetted surface. Validity warnings (breaking limit, Ursell number, \(L/d\), series convergence). Linear BEM excitation stays linear. |
| **pywecsim API** | `waveClass('stokes')` or `waves.stokes = {...}` on a `'regular'`/`'regularCIC'` wave; `wecsim.stokes.StokesWave`, `StreamFunctionWave` ([user guide](../../user-guide/waves.md#nonlinear-regular-waves-stokes-2nd5th-order-pywecsim-extension)) |
| **ProteusDS equivalent** | `$WaveType` 2 (Stokes 2nd order) and 5 (Stokes 5th order, "Fourier series methodology"), wave validity warnings and breaking-limit error (`$AllowExceedWaveBreakingLimit`), `$WaveReferenceCurrentSpeed` Doppler shift — ProteusDS 2015 manual Sec. 3.4.2–3.4.3 |
| **Code** | `src/wecsim/stokes.py`; wiring in `src/wecsim/waves.py` and `src/wecsim/core/advanced.py` (`wave_kinematics`, `PanelDragPlugin._fluid`, `nonlinear_fk`/`_stokes_pressures`, `wave_elevation_panels`) |
| **Tests** | `tests/test_stokes_waves.py` |
| **Reproduce** | `PYTHONPATH=src python examples/validation/stokes_waves_validation.py` → `docs/assets/parity/stokes_*.png`, `stokes_validation.json` |

## Validation targets

### 1. Published coefficient table — Fenton (1985), Table 2, column 4

Fenton, J. D. (1985). A fifth-order Stokes theory for steady waves. *J. Waterway, Port, Coastal and
Ocean Engineering* 111(2), 216–234. doi:[10.1061/(ASCE)0733-950X(1985)111:2(216)](https://doi.org/10.1061/(ASCE)0733-950X(1985)111:2(216)).
Access: author's copy, <https://www.johndfenton.com/Papers/Fenton85d-A-fifth-order-Stokes-theory-for-steady-waves.pdf>.

Table 2 column 4 lists all 22 coefficients (\(A_{ij}, B_{ij}, C_i, D_i, E_i\)) for \(d/L = 0.12\)
(the Skjelbreia & Hendrickson worked example), given to 6 decimals "to provide a check if others
write programs from the formulas in Table 1".

| metric | target | achieved |
|---|---|---|
| \(\max |\mathrm{round}_6(\text{computed}) - \text{published}|\) over 22 coefficients | 0 | **0** (all 22 identical to 6 decimals) |
| deep-water limits (Table 2, column 2: \(B_{22}=\tfrac12, B_{31}=-\tfrac38, \ldots, E_4 = \tfrac14\)) | exact | exact to \(10^{-12}\) |

### 2. Free-surface boundary-condition residual orders — Fenton (1985), Table 3

Fenton's numerical check (his Eqs. 20–21): the amplitude of the \(j\)-th Fourier component of the
kinematic (\(\psi(x,\eta) + Q\)) and dynamic (Bernoulli) residuals behaves like
\(\varepsilon^{n(j)}\); \(n(j)\) estimated from \(\varepsilon_1 = 0.01, \varepsilon_2 = 0.02\).
Published for the present (correct) fifth-order theory: \(n = 6, 7, 6, 7, 6, 7, 6, 7\) for
\(j = 0..7\), both conditions (Skjelbreia & Hendrickson fail with \(n(1) = 5\) in the dynamic condition).

| order | kinematic \(n(j)\), \(j = 0..4\) (\(0..7\) for order 5) | dynamic \(n(j)\) | expected min |
|---|---|---|---|
| 1 | 2, 3, 2, 3, 4 | 2, 3, 2, 3, 4 | 2 |
| 2 | 4, 3, 4, 3, 4 | 4.01, 3.01, 4, 3, 4 | 3 |
| 3 | 4, 5, 4, 5, 4 | 4, 5, 4, 5, 4 | 4 |
| 4 | 6, 5, 6, 5, 6 | 6.03, 5, 6.01, 5, 6 | 5 |
| **5** | **6, 6.99, 6, 7, 6, 7, 6, 7** | **6, 7, 5.96, 7, 6, 7, 6, 7** | **Fenton Table 3: 6 7 6 7 6 7 6 7** |

(\(kd = 1\); Fenton does not state the \(kd\) of his Table 3, the orders are independent of it.)
The residual magnitude decreases with order at fixed steepness, with slope \(N+1\):

![BC residuals](../../assets/parity/stokes_bc_residuals.png)

### 3. Independent numerical reference — Fourier stream-function solution

Rienecker, M. M. & Fenton, J. D. (1981). A Fourier approximation method for steady water waves.
*J. Fluid Mech.* 104, 119–137. doi:[10.1017/S0022112081002851](https://doi.org/10.1017/S0022112081002851)
(paywalled; the method is also described in Fenton, J. D. (1988), The numerical solution of steady
water wave problems, *Computers & Geosciences* 14(3), 357–368,
doi:[10.1016/0098-3004(88)90066-0](https://doi.org/10.1016/0098-3004(88)90066-0)).
Implemented independently in `StreamFunctionWave` (32 modes, Newton with height stepping;
converged to free-surface residuals ≤ 1e-14), it is exact for any non-breaking steady wave.
Compared quantities over one wavelength at the same phase: elevation (relative to \(H\)), velocity
(relative to \(\max|u|\), on the surface and down to mid-depth), dynamic pressure (relative to
\(\rho g H/2\)), wavenumber; steepness sweep \(H/H_b = 0.03 \ldots 0.55\) (\(H_b = 0.142 L \tanh kd\)).

| case | \(\varepsilon = kH/2\) | order 5: \(\eta\) error / \(H\) | velocity | pressure | fitted slope (rel. error vs \(\varepsilon\)), orders 1..5 |
|---|---|---|---|---|---|
| deep, \(d = 200\) m, \(T = 8\) s | 0.013 → 0.232 | 3.0e-10 → 9.4e-4 | 1.7e-10 → 7.3e-4 | 1.7e-10 → 7.8e-4 | 1.00, 2.02, 3.00, 4.03, 5.08 |
| intermediate, \(d = 20\) m, \(T = 6\) s | 0.013 → 0.229 | 3.3e-10 → 1.1e-3 | 4.2e-11 → 7.6e-4 | 5.0e-11 → 8.1e-4 | 1.00, 2.02, 3.00, 4.03, 5.09 |
| shallow-ish, \(d = 10\) m, \(T = 8\) s (\(L/d = 7.1\), Ursell ≤ 22) | 0.009 → 0.165 | 5.4e-9 → 1.3e-2 | 8.5e-9 → 2.1e-2 | 9.2e-9 → 2.4e-2 | 1.00, 2.02, 3.01, 4.03, 5.02 |

The relative error of order \(N\) falls like \(\varepsilon^{N}\), i.e. the absolute error is
\(O(\varepsilon^{N+1})\) — **\(O(\varepsilon^6)\) for the fifth-order theory**, as required. The
mass-transport criterion (closed tank, \(c_S = 0\)) gives the same agreement (order 5 at the steepest
case: \(\eta\) 9.6e-4, velocity 7.2e-4, pressure 8.0e-4, \(k\) 3.1e-5 in deep water). The
shallow-ish case shows the expected degradation as \(L/d\) approaches Fenton's limit of 10.

![Stokes vs stream function](../../assets/parity/stokes_vs_streamfunction.png)
![Profile](../../assets/parity/stokes_profile.png)

### 4. Further checks (unit tests)

* order 1 reproduces pywecsim's linear Airy kinematics and elevation to round-off;
* \(-\nabla p_{dyn}/\rho = Du/Dt\) (Euler) for the Bernoulli pressure of both the Stokes and the
  stream-function flow (finite differences, relative 1e-6);
* mean-flow criteria: \(c_E = 0\) has no mean flow; \(c_S = 0\) has a return current and a slower wave;
  a following current lengthens the wave;
* nonlinear FK: for order 1 on a fixed submerged box the correction equals the panel integral of the
  quadratic Bernoulli term;
* end-to-end RM3 (float + spar, `nonlinearHydro = 2`, panel drag) runs in a 5th-order wave.
  Demonstration (H = 3 m, T = 8 s): float heave range 2.401 m (linear) vs 2.405 m (Stokes 5), mean
  heave shift +0.008 m.

## Notes and limitations

* Linear BEM excitation/radiation are unchanged (linear diffraction at the first harmonic): with
  `nonlinearHydro` the total is "linear diffraction + nonlinear FK". The subtracted linear FK is
  evaluated at the body's current horizontal position (avoids a spurious first-order force when
  the body drifts in surge; WEC-Sim's linear variant does this implicitly).
* With `nonlinearHydro`, the Stokes FK pressure is ramped once (WEC-Sim's linear variant ramps the
  elevation and the force, i.e. twice, during `rampTime`); it is also applied for
  `nonlinearHydro = 1` (WEC-Sim's linear variant gives zero there).
* Morison elements keep WEC-Sim's mean-surface wetting (`z <= 0`) but use the Stokes kinematics.
* Steady waves need the current or mass flux to fix the wave speed (Fenton 1985); the default
  \(c_E = 0\) (Stokes' first definition) matches ProteusDS' zero reference current.
* Validity warnings follow ProteusDS' intent; the exact Le Méhauté chart boundaries used by
  ProteusDS are not reproduced (we use Ursell > 30, \(L/d > 10\) and the size of the highest-order
  term). Skjelbreia & Hendrickson (1960) is not implemented (wrong at fifth order per Fenton 1985).
* Not validated against ProteusDS output itself (no licence/output available).
