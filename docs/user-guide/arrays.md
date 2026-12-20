# WEC arrays & SWAN

`wecsim.array` evaluates WEC arrays **including the disturbance of the wave field by the
devices**. It is an open-source counterpart of the ProteusDS + SWAN framework of
[Zou et al. (2024)](https://doi.org/10.1016/j.renene.2024.120719): pywecsim replaces the
commercial time-domain solver, mainline [SWAN](https://swanmodel.sourceforge.io) propagates the
disturbed sea, and Capytaine provides a linear potential-flow reference for the whole array.

```mermaid
flowchart LR
    A[Incident sea<br/>PM / JONSWAP, cos^s] --> B[SWAN: spectra<br/>at row r]
    B --> C[pywecsim: time-domain<br/>run of each device]
    C --> D[Intercepted power<br/>P_PTO + P_drag + P_mooring]
    D --> E[FFT, rebin,<br/>redistribute]
    E --> F["Kt(f, θ) obstacles"]
    F --> B
```

## Installing SWAN

SWAN is GPL software and is not bundled. Download the binary for your platform from the
[SWAN download page](https://swanmodel.sourceforge.io/download/download.htm) (there is an
official `macOS-Silicon` build) and either put `swan.exe` on your `PATH` or set

```bash
export PYWECSIM_SWAN=/path/to/SWAN-41.51-macOS-Silicon/bin/swan.exe
```

On macOS the official binary links against Homebrew's gcc runtime; if Homebrew gcc is not
installed, pywecsim automatically points the dynamic loader at the identical `libgfortran` /
`libgomp` shipped inside the Capytaine (or SciPy) wheel, so no extra installation is needed.

## Quick start

```python
from wecsim import bodyClass, constraintClass, ptoClass, simulationClass
from wecsim.array import ArrayStudy, Device, make_multidirectional_h5

h5 = str(make_multidirectional_h5("rm3.h5", "rm3_md.h5"))   # headings by axisymmetry

def rm3(waves):                       # build one device for the given (directional) waves
    simu = simulationClass()
    body = [bodyClass(h5), bodyClass(h5)]
    body[0].mass, body[0].inertia = "equilibrium", [20907301, 21306090.66, 37085481.11]
    body[1].mass, body[1].inertia = "equilibrium", [94419614.57, 94407091.24, 28542224.82]
    c = constraintClass("Constraint1", "Floating (3DOF)", "world", 2); c.location = [0, 0, 0]
    p = ptoClass("PTO1", "Translational PTO", 2, 1); p.location = [0, 0, 0]; p.damping = 1.2e6
    return dict(simu=simu, body=body, constraint=[c], pto=[p])

study = ArrayStudy(Device(rm3, width=20.0), positions=[[200, 1000], [200, 724], [440, 1000]],
                   hs=2.5, tp=8.0, direction=0.0, spread_power=2, depth=70.0)
high = study.run_high()                # SWAN-coupled, row by row
print(high.device_power, study.q_factor(high), high.quality())
x, y, d = high.disturbance()           # % Hs reduction map
```

`run_low()` (isolated devices) and `run_mid()` (attenuation only) give the two reference models
of Zou et al.; all three share one random-phase realisation shifted by each device's position, so
the array power time series contains the inter-device phase differences that smooth the power.

A complete reproduction of the paper's RM3 study is in
[`examples/arrays/zou2024_rm3.py`](https://github.com/JesseRodriguez/pywecsim/tree/main/examples/arrays).

## Method

### Intercepted power, spectrally resolved

Following [Luczko et al. (2018)](https://doi.org/10.1016/j.renene.2017.11.040), the power a WEC
removes from the waves is

$$ P_{icp}(t) = P_{PTO}(t) + P_{v}(t) + P_{m}(t), $$

each term being minus force times velocity on the body (PTO internal mechanics; viscous drag
with the body velocity relative to the fluid at the CG, Zou et al. Eq. 16, when
[panel drag](bodies.md#panel-wise-morison-drag-pywecsim-extension) is used; mooring force times fairlead
velocity). Each force/velocity pair is Fourier transformed, and the mean power in FFT bin $k$ is

$$ \bar P_k = c_k \,\Re\{F_k V_k^*\}, \qquad c_k = 2 \text{ except at DC/Nyquist}, $$

which is exactly Luczko's "mean of the product of the phase-resolved sinusoids" and sums to the
time-averaged power (Parseval). The bins are summed into the SWAN frequency bins, power above the
incident power of a bin is redistributed to its neighbours (equal split; outwards when saturated),
and

$$ RCW(f) = \frac{\bar P_{icp}(f)}{J(f)\,w}, \qquad K_t(f) = \sqrt{1 - RCW(f)} $$

with $J$ the incident energy flux per unit crest length (finite depth, from the group velocity)
and $w$ the device width (the SWAN obstacle length).

!!! tip "Leakage-free spectra"
    The device's wave components are placed on the FFT frequencies $k/T$ of the analysis window
    $T$ (`Device.analysis_time`). Each FFT bin then contains exactly one wave component, and the
    per-frequency intercepted power is exact for linear devices -- see validation below. With
    arbitrary frequency grids (as in WEC-Sim's defaults) closely spaced components leak into each
    other's bins and the bin-wise RCW scatters by tens of percent.

### Directional transmission and SWAN obstacles

SWAN (since version 41.10) accepts frequency- and direction-dependent obstacle transmission
(`OBSTACLE TRANS2D`), so Sandia's SNL-SWAN fork is not needed. `transmission_2d` offers

* `method='proportional'` (default): the intercepted power is spread over directions in
  proportion to the incident directional flux -- $K_t$ independent of direction, removes
  exactly $P_{icp}(f)$ from whatever (possibly already disturbed) spectrum arrives;
* `method='cos2'`: Zou et al. Eqs. 26-27, $P_{icp}(f,\theta) = P_{icp}(f)\,D(\theta)\,\Delta\theta$
  with $D = \tfrac{2}{\pi}\cos^2(\theta-\theta_p)$.

### Energy-conserving coupling

Testing the SWAN obstacle against SWAN's own energy transport shows two effects that the
published method does not account for (`ArrayStudy(energy_conserving=True)`, the default,
corrects both; `False` reproduces the paper's convention):

1. **Oblique incidence.** A SWAN line obstacle acts on the energy *crossing* it,
   $J(\theta)\cos(\theta-\theta_n)$, while the RCW is defined with the omnidirectional flux.
   With cos² spreading SWAN therefore removes about 15 % less than $P_{icp}$.
   pywecsim normalises by the crossing flux.
2. **Grid discretisation.** SWAN blocks the grid links the line crosses, so an obstacle acts over
   (number of crossed links) × (grid spacing), not its nominal length; an obstacle lying exactly
   on a grid line is shifted by 1 % of a mesh and its effect becomes erratic. For a 100 m
   obstacle we measured 1.06-1.58 × the intended removal depending on resolution and alignment,
   and up to 3.5 × for obstacles one or two cells wide (an RM3 is 20 m). pywecsim snaps obstacle
   end points to mid-cell positions, keeps lines off grid lines and rescales
   $1-K_t'^2 = (1-K_t^2)\,w/w_{eff}$.

With both corrections the flux deficit SWAN produces downstream equals the prescribed
intercepted power to within 1 % with SWAN's diffraction on (as `ArrayStudy` runs it), for
obstacles one to ten grid cells wide. With diffraction off the residual is 2-4 % under-removal for
obstacles several cells wide (see `tests/test_array_swan.py`) and 15 % *over*-removal for
obstacles one cell wide, an interaction between the obstacle and SWAN's propagation stencil.

### SWAN numerics

* **Grid spacing.** SWAN's phase-decoupled diffraction approximation is unstable on grids much
  finer than the wavelength: with Tp = 16.4 s (L = 356 m at 70 m depth) and dx = 10-20 m the
  obstacle-free solution diverged to Hs of tens of metres, while dx between L/12 and L/6 was
  stable. `ArrayStudy` therefore defaults to dx = L_p/10 and refuses to continue if the
  obstacle-free SWAN run does not reproduce the incident Hs at the devices to 5 %.
* **Scaling the smoothing does not fix fine grids.** Keeping dx = 10 m and scaling SWAN's
  diffraction smoothing (`smnum`) with the wavelength removes most of the divergence but still
  leaves local spikes of 10-33 m Hs in long-period seas; dx ~ L/10 with the default smoothing
  was the only setting with diffraction that was stable in all four Zou sea states.
  Switching diffraction off is stable at any resolution and, behind an RM3 array, was as close
  to the linear reference as the best diffraction setting
  (`examples/arrays/swan_vs_linear.py`).
* **Phase-averaged limits.** Against the linear potential-flow reference (same absorbed power,
  full array hydrodynamics) SWAN reproduces the far field to ~1 % but underestimates the near
  wake (Hs ratio 0.93 vs 0.83 20 m behind an RM3 at Tp = 8.8 s), where the device's scattering,
  absent from an absorbing obstacle, deepens the shadow. Per row, SWAN reproduces the rear-row
  power loss (2.6-4.2 % vs 2.6-3.2 % in the linear solution) but not the 0.4-2.2 % *gain* of the
  front row, which comes from waves scattered back upstream by the array; one-way, row-by-row
  coupling cannot represent it. (The +1 to +4 % Hs peaks just in front of the second-row devices
  in the linear field are those devices' own reflected waves -- a larger peak appears in front of
  the first row (6 % vs 4 % in SS1) -- not focusing by the first row.)
* **Obstacles narrower than a mesh** (an RM3 is 20 m wide) act over one grid link; the
  width correction above keeps the removed energy right, but the wake is then one mesh wide.
* Convergence: `NUMERIC STOPC` with 50 iterations; SWAN errors are raised as exceptions.

## Validation

| Check | Result |
|---|---|
| Parseval: Σ bins = time-averaged intercepted power | machine precision |
| Time-domain RM3 intercepted-power spectrum vs exact frequency-domain absorbed power (same BEM data) | 0.3 % total, < 0.5 % in every energetic SWAN bin |
| SWAN free field (Hs, spectrum, direction) | < 1 % |
| SWAN long obstacle: transmitted Hs ratio = Kt | < 1 % |
| `TRANS2D` frequency/direction ordering | verified by sector blocking |
| SWAN flux deficit = prescribed intercepted power (energy-conserving coupling) | 2.5-3.5 % |
| Full-directional wave kinematics (panel drag) vs simulated elevation | 1e-4 |

!!! warning "WEC-Sim full-directional excitation"
    WEC-Sim's `irregExcFullDirF.m` omits the direction-bin width $\Delta\theta$ in the excitation
    force while the wave elevation includes it, so `spectrumImportFullDir` forces are too large by
    $\sqrt{1/\Delta\theta}$ (×3.4 in amplitude, ×11.5 in power for 5° bins). pywecsim reproduces
    WEC-Sim by default; set `waves.fullDirIncludeDTheta = True` for physically consistent forces
    (`wecsim.array` does this automatically).

!!! note "WEC-Sim's `b2b = 0` default"
    By default WEC-Sim (and pywecsim) neglects radiation coupling between bodies. For the RM3
    float and spar this changes the absorbed power per frequency bin by up to 16 % (PTO
    1.2 MN s/m, Hs 2.5 m, Tp 8 s: 1.4 % in total) and, with the Zou et al. PTO damping
    (9.88 MN s/m), by up to 24 % per bin and -2 to +13 % in total over the four PacWave sea
    states. For arrays, inter-device coupling is what the SWAN approach approximates.

## Case study: reproducing Zou et al. (2024), RM3 array

Six RM3s in two rows of three (Zou's layout, 276 m across, 240 m between rows), PacWave sea
states, PM spectra with cos² spreading, PTO damping 9.87755e6 N s/m (Zou Table 1), panel drag
on the float (Cd = 1, upstream faces), 600 s analysed after a 100 s ramp, SWAN 41.51 at 70 m
depth with dx = L_p/10, 37 frequencies × 36 directions. Devices use WEC-Sim's deep-water WAMIT
`rm3.h5` (no mooring). Each sea state runs in about 50 min on one M-series core set
(`examples/arrays/zou2024_rm3.py`); the linear reference (full six-device hydrodynamics,
Capytaine, 49 frequencies × 16 headings, converged) takes 15 min (`examples/arrays/linear_array_rm3.py --nw 49 --dir-step 11.25`).

![q-factor](../assets/arrays/q_factor.png)

| | SS1 (1.65 m, 8.81 s) | SS2 (4.33 m, 13.97 s) | SS3 (1.96 m, 16.42 s) | SS4 (2.19 m, 11.92 s) |
|---|---|---|---|---|
| q, high (pywecsim + SWAN) | 0.986 | 0.984 | 0.989 | 0.980 |
| q, high (Zou et al.) | 0.98 | 0.96 | 0.92 | 0.98 |
| q, linear potential flow (converged BEM) | 0.990 | 0.987 | 0.988 | 0.987 |
| q, mid (pywecsim / Zou) | 0.87 / 0.86 | 0.87 / 0.83 | 0.87 / 0.79 | 0.86 / 0.85 |
| array power, high [MW] (pywecsim / Zou) | 0.25 / 0.21 | 2.59 / 2.02 | 0.43 / 0.39 | 0.72 / 0.57 |
| max Hs reduction, high [%] (pywecsim / Zou) | 9.1 / ~14 | 8.0 / ~14 | 4.9 / 12 | 11.4 / ~14 |

Our q is referred to the low-fidelity run (the same devices in the undisturbed sea with the same
phases), which removes finite-record noise; referred to six times one isolated device, as in the
paper, the high-fidelity values are 0.984, 0.971, 0.984, 0.975.

![Disturbance maps](../assets/arrays/disturbance_maps.png)

**Findings.**

* The SWAN-coupled q-factors agree with Zou et al. for SS1, SS2 and SS4 and with the independent
  linear potential-flow solution of the full array to within 0.007; Zou's 0.92 for the
  long-period SS3 is not reproduced by either. The attenuation-only "mid" model is reproduced
  closely (0.86-0.87).
* Per row, SWAN and the linear solution agree on the rear-row loss (-2.6 to -3.6 % vs -2.6 to
  -3.1 %). The linear front row gains 0.2-1.2 %, about half from interaction within the row and
  half from waves sent back by the second row; one-way coupling cannot represent it.
* Absolute array power is 11-28 % above Zou's, consistent with our device having no mooring
  and an assumed drag coefficient.
* **Power quality is an aggregation effect.** Summing six devices that see the same sea
  phase-shifted by their positions reduces the power CoV from 1.2-1.7 (one device × 6, Zou's
  low-fidelity definition) to 0.55-0.66, close to the 1/sqrt(6) of independent devices; the
  disturbed wave field changes it by less than 0.5 % (paired realisations).
* **Coupling convention.** With the paper's Kt normalisation and nominal 20 m obstacle lines
  (`--zou-convention`), some obstacles on the L/10 grids cross no grid line (SWAN then ignores
  them) and others act over 1.1-1.8 device widths: q changes by at most 0.009, but the maximum
  disturbance by up to 2.3 percentage points (7.2 vs 4.9 % in SS3) and the SS2 rear-row loss
  halves.
* Wakes on the coarse long-period grids start up to half a cell (≈15 m) off the device centre,
  the resolution limit of a 20 m obstacle on an L/10 grid.

## API

See [`wecsim.array`](../reference/array.md).
