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
[panel drag](bodies.md#panel-wise-viscous-drag) is used; mooring force times fairlead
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
intercepted power to within 3 % (the residual is sub-grid leakage around the obstacle ends,
independent of $K_t$), see `tests/test_array_swan.py`.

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
  wake (Hs ratio 0.93 vs 0.83 20 m behind an RM3 at Tp = 8.8 s) and misses the 2-4 %
  diffraction focusing the linear solution shows at the second row 240 m downstream,
  consistent with McNatt et al. (2020).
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
    float and spar this changes the absorbed-power spectrum by up to 16 % at low frequency
    (1.4 % in total); for arrays, inter-device coupling is what the SWAN approach approximates.

## API

See [`wecsim.array`](../reference/array.md).
