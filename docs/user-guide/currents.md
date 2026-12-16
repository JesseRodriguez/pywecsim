# Currents & wave–current interaction

WEC-Sim's `waves.current` struct (option 0 uniform, 1 1/7-power law, 2 linear, 3 none) feeds the
Morison elements only. pywecsim keeps it unchanged and adds, as **opt-in Python-only extensions**
(ProteusDS parity):

* general current profiles — uniform, surface/bottom step, linear shear, power law, custom depth
  table, time-varying table — through one object, `waves.currentProfile`;
* the same current in **MoorDyn** line drag (`mooring.moorDynCurrent = True`);
* **wave–current interaction** for a uniform (reference) current: Doppler-shifted dispersion with
  the user's wave frequency as the absolute (fixed-frame) frequency.

With none of these set, every result is bit-identical to the WEC-Sim port.

!!! info "Validation"
    Every capability on this page is checked against an analytic or independent numerical
    reference: see [validation catalogue: currents](../validation/parity/currents.md)
    (`examples/validation/currents/validate_currents.py`).

| ProteusDS (`$CurrentProfile`) | pywecsim |
|---|---|
| 0 no current | `waves.currentProfile = None` and `waves.current.option = 3` (default) |
| 1 uniform (`$CurrentSpeed`, `$CurrentHeading`) | `CurrentProfile.uniform(speed, direction)` |
| 2 surface step (`$SurfaceCurrentStepDepth`) | `CurrentProfile.step(speed, direction, step_depth, where="surface")` |
| 3 bottom step (`$BottomCurrentStepDepth`) | `CurrentProfile.step(speed, direction, step_depth, where="bottom")` |
| 4 linear shear | `CurrentProfile.linear(speed, direction, depth=None)` (zero at `depth`, default the water depth) |
| 5 custom profile (`$CurrentCustomProfileData`) | `CurrentProfile.table([[depth, speed, heading], ...])` |
| 6/7 3-D / 2.5-D spatially varying | **not implemented** (horizontally uniform currents only) |
| 8 power law (`$CurrentPowerLawExponent`, `$CurrentPowerLawPercentDepth`) | `CurrentProfile.power_law(speed, direction, depth=None, exponent=1/7, percent_depth=100)` |
| 9 time-varying custom profile (`$CurrentCustomProfileFile`) | `CurrentProfile.time_table(rows)` / `CurrentProfile.from_proteusds_file(path)` |
| `$InitialCurrentSpeed` | not implemented; the current is ramped from 0 with `simu.rampTime` (WEC-Sim), or not at all with `profile.ramp = False` |
| `$WaveReferenceCurrentSpeed/Heading` | `waves.waveReferenceCurrent = (speed, heading)` |
| seabed boundary layer, net shielding | not implemented |

## Current profiles

```python
from wecsim import waveClass
from wecsim.currents import CurrentProfile

waves = waveClass("regular")
waves.currentProfile = CurrentProfile.power_law(1.2, direction=30.0)   # 1/7 law, zero at the seabed
# or a custom table: [depth (m, positive down), speed (m/s), heading (deg)]
waves.currentProfile = CurrentProfile.table([[0, 1.5, 0], [10, 1.0, 10], [40, 0.2, 20]])
# or time-varying: rows [time, depth, speed, heading]
waves.currentProfile = CurrentProfile.time_table([[0, 0, 1.0, 0], [0, 50, 0.0, 0],
                                                  [600, 0, 1.5, 90], [600, 50, 0.0, 90]])
```

Conventions:

* World axes, z up, z = 0 at the still-water level; depths are positive downwards.
* `direction`/heading is the direction the current flows **towards**, in degrees counter-clockwise
  from +x: \(\mathbf U = U\,[\cos\theta_c,\ \sin\theta_c,\ 0]\) (WEC-Sim's convention; ProteusDS's
  "0 = global X, 90 = global Y" maps onto the same formula).
* Tables are interpolated linearly in depth and in time **component-wise** (u_x, u_y), and clamped
  to the first/last row outside the tabulated range (the behaviour ProteusDS acceptance tests
  AT145/AT150 check). Step profiles are discontinuous at `step_depth`.
* `profile.ramp` (default `True`; `False` for `time_table`) multiplies the current by WEC-Sim's
  cosine ramp over `simu.rampTime`, exactly as `waves.current`.
* `linear`/`power_law` with `depth=None` take the water depth (`waves.waterDepth`) at run time.

`waves.currentProfile` overrides `waves.current` wherever a current is used. The single evaluation
function is `wecsim.currents.current_velocity(z, t, current, rampTime)` (re-exported by
`wecsim.core.advanced`); it accepts a `CurrentProfile` or the WEC-Sim
`(speed, direction, depth, option)` tuple.

### Where the current acts

| Consumer | Current used? |
|---|---|
| Morison elements, option 1 | yes (relative velocity in drag) |
| Morison elements, option 2 | yes with waves; **no** for `noWave` (WEC-Sim's `noWaveMorison.m` option 2 ignores the current — reproduced) |
| panel drag (`body.panelDrag`) | yes, at every panel centroid |
| MoorDyn lines / rods / points | only with `mooring.moorDynCurrent = True` (below) |
| body `quadDrag` / `linearDamping` | no (WEC-Sim: body velocity only) — use panel drag or Morison elements for current loads on the hull |
| `cableClass`, MooringMatrix, lookup-table and nonlinear-static moorings | no |
| BEM excitation / radiation / hydrostatics | no steady current load; see wave–current interaction for the wave terms |

## Current on MoorDyn lines

```python
mooring.moorDyn = 1
mooring.moorDynInputFile = "Mooring/lines.txt"
mooring.moorDynCurrent = True            # Python-only
mooring.moorDynCurrentDir = "pywecsim_current"   # default; relative to the input file's folder
```

At initialisation pywecsim (`wecsim.currents.write_moordyn_current`):

1. copies the MoorDyn input file into `<input folder>/pywecsim_current/` (your file is never
   modified) and sets the MoorDyn v2 option `Currents` there;
2. writes MoorDyn's own current table next to it, on a z grid from the seabed to the surface that
   keeps step/table breakpoints sharp:
   * `Currents 1` + `current_profile.txt` (steady grid) for a steady, un-ramped current;
   * `Currents 2` + `current_profile_dynamic.txt` (dynamic grid) when the current is ramped
     (`simu.rampTime > 0`, `profile.ramp`) or time-varying. The table is sampled uniformly from
     MoorDyn time 0 (= `simu.startTime`) to beyond `simu.endTime`, because MoorDyn wraps its
     time index periodically past the last row.
3. MoorDyn then adds the current to the relative velocity in its Morison drag of every line node,
   rod and point (MoorDyn interpolates linearly in z and clamps outside the table; currents are
   horizontally uniform). MoorDyn's outputs (`.out`) are written into `pywecsim_current/`; the
   mooring model's `outputs()["inputFile"]` is the copied input file, so
   `read_moordyn_output(that_path, nLines)` reads them.

!!! note "MoorDyn initial conditions"
    MoorDyn 2.7.2 (the pip `moordyn` package) generates its initial conditions **without** the
    current and applies it from t = 0 of the coupled run; newer MoorDyn sources apply the current
    during IC generation when `WaveKin_rampT = 0`. With the default WEC-Sim ramp the current
    builds up smoothly either way; with `rampTime = 0` expect a start-up transient.

## Wave–current interaction

```python
waves = waveClass("irregular")
...
waves.currentProfile = CurrentProfile.uniform(1.0, direction=180.0)   # opposing current
waves.waveCurrentInteraction = True
waves.waveReferenceCurrent = "surface"     # 'surface' | 'depthAverage' | 'weighted' | (speed, heading)
waves.currentExcitation = "absolute"       # or 'intrinsic'
```

### Theory

For linear waves on a depth-uniform current \(\mathbf U\) the dispersion relation in the fixed
(earth/body) frame is (Peregrine 1976 §2; Jonsson 1990)

\[
\omega = \sigma(k) + \mathbf k\cdot\mathbf U, \qquad \sigma^2 = g k \tanh kh ,
\]

where \(\omega\) is the **absolute** frequency — the frequency a probe or a body fixed in space
sees, i.e. `waves.period`/`waves.omega` and the frequencies of the spectrum — and \(\sigma\) the
**intrinsic** frequency in the frame moving with the current. pywecsim solves it for the root
continuous with the no-current wavenumber (closed form in deep water,
\(\sqrt{k} = 2\omega/[\sqrt g + \sqrt{g + 4U\omega}]\); bracketed root finding otherwise).
Following currents lengthen the waves, opposing currents shorten them. For an opposing current
the root exists only while \(c_g(k) \le -U\) (wave blocking; deep water \(U\omega/g \ge -1/4\);
finite depth also requires \(|U| < \sqrt{gh}\)). Blocked components cannot reach the body: their
amplitude is set to 0 and a warning lists how many were removed (`waves.currentBlocked`).

The potential in the earth frame is that of an Airy wave of wavenumber \(k\) oscillating at
\(\sigma\) in the current frame:
\(\phi = \frac{gA}{\sigma}\frac{\cosh k(z+h)}{\cosh kh}\sin(\mathbf k\cdot\mathbf x - \omega t)\).

### What pywecsim changes (and what it does not)

With `waveCurrentInteraction = True`, `waves.setup` replaces `waves.wavenumber` by the Doppler
wavenumber and stores `waves.intrinsicOmega` (\(\sigma\)) and `waves.wavenumberNoCurrent`. Then:

| Quantity | With interaction |
|---|---|
| elevation at the origin `waveAmpTime`, absolute frequency, phases, amplitude spectrum | unchanged (the spectrum is the one measured at a fixed point, in absolute frequency); blocked components removed |
| wave markers, `waveElevationGrid`, `largeXYDisplacement` phase, nonlinear-hydro free surface | use the Doppler \(k\) (wavelength in a current) |
| Morison / panel-drag velocity | \(u = A\,gk/\sigma\,\cosh k(z+h)/\cosh kh\,\cos(\cdot)\) plus the current profile at the point |
| Morison inertia acceleration | the linearised **material** acceleration \((\partial_t + \mathbf U\cdot\nabla)\mathbf u\) of the wave field, amplitude \(A g k \ldots\) — the pressure gradient that drives the Froude–Krylov/inertia force. For U = 0 it is the WEC-Sim local acceleration. |
| nonlinear Froude–Krylov pressure | unchanged formula \(\rho g A\,\cosh k(z+h)/\cosh kh\,\cos(\cdot)\) with the Doppler \(k\): exact for the linearised pressure \(p = -\rho(\partial_t + \mathbf U\cdot\nabla)\phi\) |
| excitation force time dependence | \(\cos(\omega t + \varphi)\): a body fixed in space is excited at the absolute frequency (encounter frequency = \(\omega\)) |
| excitation coefficients | `currentExcitation='absolute'` (default): BEM \(X(\omega)\); `'intrinsic'`: BEM \(X(\sigma)\) — exact for the Froude–Krylov part (the incident-wave pressure on the hull equals that of a no-current wave of wavenumber \(k\)), approximate for diffraction |
| radiation (added mass, damping, IRF), hydrostatics, mean drift, QTFs | **unchanged** (BEM at zero speed, evaluated at the absolute frequency) |
| `waves.power` | **unchanged** (no-current energy flux; with a current the flux is \((c_g + U)E\)) |

**Not modelled**: forward-speed/current corrections of the radiation problem (encounter-frequency
added mass and damping with \(U\)-dependent "m-terms", e.g. Salvesen, Tuck & Faltinsen 1970;
Capytaine's `forward_speed` option), the steady-flow/wave interaction on the hull (diffraction
by the double-body flow), current-induced wave refraction or amplitude change (wave-action
conservation over current gradients: the amplitude you specify is the amplitude at the body),
vertically sheared currents in the wave kinematics (the shear enters only through the reference
current in the dispersion relation), multi-directional seas (the Doppler wavenumber depends on
direction: `waveCurrentInteraction` requires a single `waves.direction`; full-directional and
`elevationImport` waves are not supported) and time-varying dispersion (the reference current is
evaluated from the profile at t = 0).

!!! info "Accuracy of the excitation options"
    Against Capytaine's forward-speed diffraction solution for a fixed truncated cylinder
    (an independent, also first-order, approximation), `'intrinsic'` is about twice as close as
    `'absolute'` (max |X| deviation 4–8 % vs 9–15 % for \(|U\omega/g| \le 0.12\)); the
    Froude–Krylov parts agree to 0.1 %. Neither is exact: the difference is the \(O(U\omega/g)\)
    current effect on the diffracted field. See the [validation catalogue](../validation/parity/currents.md).

### Reference current (sheared profiles)

The dispersion relation needs one current speed. `waves.waveReferenceCurrent`:

* `'surface'` (default, ProteusDS: "for uniform or linear shear profiles the surface velocity is
  used");
* `'depthAverage'` — the depth-averaged current;
* `'weighted'` — per frequency, \(\tilde U(k) = \frac{2k}{\sinh 2kh}\int_{-h}^0 U(z)\cosh 2k(z+h)\,dz\)
  (Skop 1987; Kirby & Chen 1989; deep-water form of Stewart & Joy 1974), iterated with the
  Doppler wavenumber. For a linear shear current it reproduces the exact constant-vorticity
  dispersion relation (Thompson 1949) to 0.07 %, versus 4–10 % for `'surface'` and 16–55 % for
  `'depthAverage'` in the validation case;
* `(speed, heading)` — explicit (ProteusDS `$WaveReferenceCurrentSpeed/Heading`, required there
  for custom and time-varying profiles).

Only the component along the wave direction matters. Without a `currentProfile`, the WEC-Sim
`waves.current` struct is used.

## API summary

| Function / attribute | Purpose |
|---|---|
| `wecsim.currents.CurrentProfile` | profile object (constructors above), `velocity(z, t, apply_ramp_time=None)`, `depth_average(h)`, `weighted_average(k, h)` |
| `wecsim.currents.current_velocity(z, t, current, rampTime)` | the single current evaluation used by all consumers |
| `wecsim.currents.doppler_wavenumber(omega, U, h, g)` | `(k, sigma, blocked)` |
| `wecsim.currents.reference_current(profile, wave_dir, h, omega, mode)` | along-wave reference current |
| `wecsim.currents.linear_shear_wavenumber(omega, U0, shear, h, g)` | exact constant-vorticity dispersion (validation) |
| `wecsim.currents.write_moordyn_current(profile, input_file, out_dir, water_depth, t_end, rampTime, t0)` | MoorDyn current files + input copy |
| `waves.currentProfile`, `waves.waveCurrentInteraction`, `waves.waveReferenceCurrent`, `waves.currentExcitation` | inputs |
| `waves.intrinsicOmega`, `waves.wavenumberNoCurrent`, `waves.currentBlocked` | set by `setup` |
| `mooring.moorDynCurrent`, `mooring.moorDynCurrentDir` | MoorDyn current coupling |

## References

* Peregrine, D. H. (1976). Interaction of water waves and currents. *Adv. Appl. Mech.* 16, 9–117. doi:10.1016/S0065-2156(08)70087-5
* Jonsson, I. G. (1990). Wave–current interactions. In *The Sea*, Vol. 9A, Wiley, 65–120.
* Thompson, P. D. (1949). The propagation of small surface disturbances through rotational flow. *Ann. N. Y. Acad. Sci.* 51, 463–474. doi:10.1111/j.1749-6632.1949.tb27285.x
* Skop, R. A. (1987). Approximate dispersion relation for wave-current interactions. *J. Waterw. Port Coast. Ocean Eng.* 113(2), 187–195. doi:10.1061/(ASCE)0733-950X(1987)113:2(187)
* Kirby, J. T. & Chen, T.-M. (1989). Surface waves on vertically sheared flows: approximate dispersion relations. *J. Geophys. Res.* 94(C1), 1013–1027. doi:10.1029/JC094iC01p01013
* Stewart, R. H. & Joy, J. W. (1974). HF radio measurements of surface currents. *Deep-Sea Res.* 21, 1039–1049. doi:10.1016/0011-7471(74)90066-7
* Salvesen, N., Tuck, E. O. & Faltinsen, O. (1970). Ship motions and sea loads. *Trans. SNAME* 78, 250–287.
* Hall, M. & Goupee, A. (2015). Validation of a lumped-mass mooring line model with DeepCwind semisubmersible model test data. *Ocean Eng.* 104, 590–603. doi:10.1016/j.oceaneng.2015.05.035
