# Waves — `waveClass`

`waves = waveClass(type)` describes the incident wave field. It is a line-by-line port of WEC-Sim's
`waveClass.m` and `+internal/waveType.m`: the same types, properties, defaults, spectra, frequency
discretisation and elevation formulas. Results agree with MATLAB to round-off (~1e-15 relative);
only the summation order of the vectorised elevation loops differs.

=== "MATLAB (WEC-Sim)"

    ```matlab
    waves = waveClass('irregular');
    waves.height = 2.5;
    waves.period = 8;
    waves.spectrumType = 'JS';
    waves.gamma = 3.3;
    waves.phaseSeed = 1;
    waves.direction = [0 30];
    waves.spread = [0.7 0.3];
    ```

=== "Python (pywecsim)"

    ```python
    from wecsim import waveClass

    waves = waveClass("irregular")
    waves.height = 2.5
    waves.period = 8
    waves.spectrumType = "JS"
    waves.gamma = 3.3
    waves.phaseSeed = 1
    waves.direction = [0, 30]
    waves.spread = [0.7, 0.3]
    ```

## Wave types

| `type` | `typeNum` | Excitation | Radiation | Required inputs |
|---|:-:|---|---|---|
| `'noWave'` | 0 | none | constant coefficients at `waves.period` | `period` (selects the frequency of \(A(\omega), B(\omega)\)) |
| `'noWaveCIC'` | 1 | none | convolution / state space / FIR | – (decay tests) |
| `'regular'` | 10 | \(A\,[\Re X\cos\omega t - \Im X\sin\omega t]\) | constant coefficients | `height`, `period` |
| `'regularCIC'` | 11 | as `regular` | convolution / state space / FIR | `height`, `period` |
| `'irregular'` | 20 | sum over frequencies and directions | convolution / state space / FIR | `height` (Hs), `period` (Tp), `spectrumType` |
| `'spectrumImport'` | 21 | from an imported spectrum | convolution / state space / FIR | `spectrumFile` |
| `'spectrumImportFullDir'` | 35 | frequency-dependent directional spectrum | convolution / state space / FIR | `spectrumFile` (.mat), multi-direction BEM data |
| `'elevationImport'` | 40 | convolution of the imported \(\eta(t)\) with the excitation IRF | convolution / state space / FIR | `elevationFile` |

The ramp \(R(t) = \tfrac12\bigl(1-\cos(\pi t/T_r)\bigr)\) for \(t < T_r\) (`simu.rampTime`)
multiplies the excitation and the stored elevation `waves.waveAmpTime`.

## Nonlinear regular waves: Stokes 2nd–5th order (pywecsim extension)

ProteusDS offers Airy, Stokes 2nd- and Stokes 5th-order regular waves. pywecsim implements
Fenton's (1985) Stokes theory of **any order 1–5** and, as the high-accuracy option, the Fourier
stream-function solution of Rienecker & Fenton (1981):

```python
waves = waveClass('stokes')            # = 'regular' with waves.stokes = {} (5th order defaults)
waves.height, waves.period = 4.0, 8.0
waves.stokes = {'order': 5,            # 1..5
                'criterion': 1,        # 1: Eulerian mean current, 2: mass-transport velocity
                'current': 0.0}        # value of that current [m/s] along the wave direction
# or, for steep/long waves (any non-breaking steady wave):
waves.stokes = {'theory': 'fourier', 'nFourier': 24}
```

| option | default | meaning |
|---|---|---|
| `theory` | `'stokes'` | `'stokes'` (Fenton 1985) or `'fourier'` (stream function) |
| `order` | 5 | Stokes order 1–5 (order 1 is exactly the linear Airy wave) |
| `criterion` | 1 | mean-flow definition: 1 = Eulerian current \(c_E\) (Stokes' 1st definition), 2 = depth-averaged mass transport \(c_S\) (2nd definition; `current = 0` is a closed wave tank) |
| `current` | 0.0 | \(c_E\) or \(c_S\) [m/s]; Doppler-shifts the dispersion relation |
| `includeMeanFlow` | True | include the Eulerian mean flow \(c_E\) in the kinematics (do **not** also set `waves.current` to the same current) |
| `nFourier` | 24 | number of Fourier modes for `theory='fourier'` |
| `allowBreaking` | False | breaking limit \(H > 0.142\,L\tanh kd\) is an error unless True (then a warning), as ProteusDS' `$AllowExceedWaveBreakingLimit` |
| `warnings` | True | emit the validity warnings (Ursell number \(HL^2/d^3 > 30\), \(L/d > 10\), poorly convergent series) |

**What becomes nonlinear.** The wave elevation (`waveAmpTime`, markers, `waveElevationGrid`) and the
incident-wave kinematics/pressure used by Morison elements, panel drag (the kinematics are evaluated
up to the instantaneous Stokes surface instead of being held constant above \(z = 0\)), the
`windLoad` wet/dry split and the nonlinear Froude–Krylov force of `nonlinearHydro` (full Bernoulli
pressure on the instantaneous wetted panels minus the linear first-harmonic FK on the mean
panels). **The linear BEM excitation, radiation and wave power remain linear** (first harmonic of
amplitude `height/2` at `omega`, linear wavenumber in `waves.wavenumber`); the nonlinear wavenumber
is `waves.nonlinearWave.k`.

Truncation: at order \(N\) the elevation and potential keep \(\varepsilon^i, i \le N\)
(\(\varepsilon = kH/2\)); the wave speed keeps \(\varepsilon^p\) with \(p+1 \le N\), so orders 1–2
use the linear dispersion relation (as ProteusDS); the free-surface residuals are then
\(O(\varepsilon^{N+1})\). The wave object is also usable standalone:

```python
from wecsim.stokes import StokesWave, StreamFunctionWave
s = StokesWave(H=4.0, T=8.0, d=30.0, order=5)
u, dudt, eta = s.kinematics(points, t)        # (N,3), (N,3), (N,)
p = s.pressure(points, t, rho=1025.0)         # total gauge pressure
print(s.k, s.c, s.validity())
```

Validation: [Stokes waves parity note](../validation/parity/stokes_waves.md).

## Property reference

| Property | Default | Units | Description |
|---|---|---|---|
| `height` | – | m | Wave height (regular) or significant wave height Hs (irregular). |
| `period` | – | s | Wave period (regular) or peak period Tp (irregular). |
| `direction` | `[0]` | deg | Propagation direction(s), measured from +x towards +y. Must lie inside the BEM directions. |
| `spread` | `[1]` | – | Weight of each direction (should sum to 1). |
| `spectrumType` | `'NOT DEFINED'` | – | `'PM'` (Pierson–Moskowitz, IEC), `'JS'` (JONSWAP). `'BS'` raises an error as in WEC-Sim: use PM. |
| `gamma` | `None` | – | JONSWAP peak enhancement. If empty, the IEC rule is used: 5 for \(T_p/\sqrt{H_s}\le 3.6\), 1 above 5, otherwise \(e^{5.75-1.15\,T_p/\sqrt{H_s}}\). |
| `phaseSeed` | `0` | – | Random phase realisation (see [Random phases](#random-phases)). `0` is non-reproducible. |
| `bem.option` | `'EqualEnergy'` | – | Frequency discretisation: `'EqualEnergy'` or `'Traditional'` (`'Imported'`/`'ImportedFullDir'` are set automatically for import types). |
| `bem.count` | `500` (EqualEnergy) / `1000` (Traditional) | – | Number of wave frequencies. |
| `bem.range` | BEM frequencies | rad/s | `[min, max]` frequency range (clipped to the BEM data with a warning). Required when no hydro body exists. |
| `waterDepth` | from the `.h5` | m | Depth. Infinite BEM depth sets `deepWater = 1` and `waterDepth = 200` for visualisation. |
| `spectrumFile` | `'NOT DEFINED'` | – | Imported spectrum: text/`.mat` with columns `[f (Hz), S(f) (m²/Hz)(, phase (rad))]`, or a `.mat` struct (`frequencies`, `directions`, `spectrum`, `spread`) for `spectrumImportFullDir`. |
| `elevationFile` | `'NOT DEFINED'` | – | Imported elevation: columns `[t (s), η (m)]`. |
| `current` | `{option: 3, depth: 0, direction: 0, speed: 0}` | –, m, deg, m/s | Current for Morison elements: option 0 depth-independent, 1 1/7-power law, 2 linear, 3 none. General profiles, MoorDyn currents and wave–current interaction: [Currents](currents.md). |
| `marker` | `{location: None, size: 10, style: 1, graphicColor: [0.26, 0.96, 0.89]}` | m | Wave markers: `location` is an N×2 array of (x, y). Their elevations are stored in `waveAmpTimeViz`. |
| `viz` | `{numPointsX: 50, numPointsY: 50}` | – | Free-surface grid resolution for visualisation. |
| `rngMode` :material-language-python: | `'matlab-threefry'` | – | Random number generator for the phases: `'matlab-threefry'`, `'matlab-twister'`, `'numpy'`. |
| `phase` :material-language-python: (settable) | – | rad | Assign an `(Nfreq, Ndir)` array before the run to impose phases. |

Computed by `setup()` (read-only in WEC-Sim, plain attributes here): `omega`, `dOmega`,
`amplitude`, `spectrum`, `wavenumber`, `power`, `phase`, `waveAmpTime` (`[t, η(0,0,t)]`),
`waveAmpTimeViz`, `deepWater`, `typeNum`, `phaseMatlabExact` :material-language-python:.

## Spectra and frequency discretisation

- **PM (IEC):** \(S_f = \tfrac{5}{16} H_s^2 T_p^{-4} f^{-5} \exp\!\left[-\tfrac54 (T_p f)^{-4}\right]\),
  \(S(\omega) = S_f/2\pi\).
- **JONSWAP:** PM × \(C\,\gamma^{\exp[-(f-f_p)^2/(2\sigma^2 f_p^2)]}\) with
  \(C = 1-0.287\ln\gamma\), \(\sigma = 0.07\) below the peak and \(0.09\) above it.
- **EqualEnergy** (default) bins a 500 000-point spectrum into `bem.count` bins of equal energy.
  pywecsim reproduces WEC-Sim's binning index for index, including its off-by-one details, using
  a `searchsorted` instead of a scalar loop.
- **Traditional** uses `bem.count` uniformly spaced frequencies in `bem.range`.
- **Imported** uses the file's frequencies inside `bem.range`, with central-difference \(d\omega\).

The irregular elevation at the origin is
\(\eta(t) = R(t)\sum_j\sum_i \sqrt{2 S_i\, d\omega_i\, s_j}\cos(\omega_i t + \varphi_{ij})\).

## Random phases

WEC-Sim draws phases with
`RandStream('Threefry','Seed',1)`, `Substream = phaseSeed`, `phase = 2*pi*rand(Ndir, count)'`.
To reproduce stored WEC-Sim runs bit-for-bit, pywecsim needs **the same random numbers**, and
MATLAB's Threefry seeding is undocumented. The `matlab_rng` module therefore implements:

| Situation | Phases | `waves.phaseMatlabExact` |
|---|---|---|
| `phaseSeed = 1`, `rngMode = 'matlab-threefry'`, `Ndir × bem.count ≤ 500` (the common EqualEnergy, single-direction case) | **identical to MATLAB**: the first 500 draws of `rng(1,'threefry')`, recovered from WEC-Sim_Applications' `IrrYaw_org.mat` | `True` |
| any other `phaseSeed ≥ 1`, or more than 500 draws | deterministic Threefry-4x64-20 stream (assumed key/counter layout), statistically sound but **not** MATLAB-identical; a `MatlabRNGWarning` is issued | `False` |
| `rngMode = 'matlab-twister'` | `numpy.random.RandomState(phaseSeed)`, i.e. MATLAB's `rng(phaseSeed)` used by WEC-Sim ≤ v5 | `True` (for those versions) |
| `rngMode = 'numpy'` | `numpy.random.default_rng(phaseSeed)` | `False` |
| `phaseSeed = 0` | non-reproducible, like `rng('shuffle')` | `False` |
| `spectrumImport` file with a third (phase) column | phases from the file | `True` |
| `waves.phase` assigned by the user | your phases (shape `(Nfreq, Ndir)`) | `None` |

!!! tip "Comparing against a MATLAB run with other seeds"
    If you have the MATLAB `waves.phase` array (for example from a saved workspace), assign it:
    `waves.phase = matlab_phase`. The run is then deterministic and identical to MATLAB's. This
    is how the OSWEC directional-spread case was compared (see [Validation](../validation.md)).

## Directional waves

- **Directional spreading:** give several `direction`s with `spread` weights. Each
  direction gets its own phase column, and the BEM excitation is interpolated in direction
  (`interp2`, linear), so the `.h5` must contain those directions.
- **Full directional spectra** (`'spectrumImportFullDir'`): a `.mat` with
  `frequencies`, `directions`, `spectrum` and `spread` (frequency × direction). The excitation is
  summed over every (frequency, direction) bin (`irregExcFullDirF.m`). This needs BEM data
  covering the directions. See the
  [Full_Directional_Waves application](https://github.com/JesseRodriguez/pywecsim/tree/main/examples/applications/Full_Directional_Waves).

!!! note "Reproduced WEC-Sim behaviour"
    As in WEC-Sim, the full-directional *excitation* omits the \(d\theta\) factor that the
    *elevation* includes. The `directions` read from the file are converted to float; MATLAB
    keeps the file's integer class.

## Superposed sea states

Pass a list of wave objects to model several sea states at once (WEC-Sim's `waves(1)`,
`waves(2)`, ...). Their excitations add before the ramp:

```python
w1 = waveClass("irregular"); w1.height = 2.5; w1.period = 8;  w1.spectrumType = "PM"; w1.phaseSeed = 1
w2 = waveClass("irregular"); w2.height = 1.0; w2.period = 14; w2.spectrumType = "PM"; w2.phaseSeed = 2
w2.direction = [30]
output = wecSim(simu, [w1, w2], body, constraint, pto)
```

See the
[Multiple_Wave_Spectra application](https://github.com/JesseRodriguez/pywecsim/tree/main/examples/applications/Multiple_Wave_Spectra).

## Imported elevation

```python
waves = waveClass("elevationImport")
waves.elevationFile = "etaData.mat"     # columns [t, eta]
```

The excitation is the convolution of the ramped elevation with the excitation IRF
(`body.userDefinedExcitation`), so the `.h5` must contain `excitationIRF` data. As in WEC-Sim, the
force is ramped a second time inside the excitation block.

`elevationFile` may also be an in-memory `(n, 2)` array `[t, eta]` (pywecsim extension).

## Body-specific incident waves (pywecsim extension)

By default every body is driven by the global wave object, and the BEM excitation coefficients
(referenced to the global origin) carry the propagation to each body. A body can instead be
given its own incident wave, defined at a reference point of its own:

```python
w1 = waveClass("elevationImport")
w1.elevationFile = np.column_stack([t, eta_at_float1])   # e.g. a probe at the float centre
body[0].setIncidentWave(w1, reference=(x1, y1))          # global (x, y) where eta was measured
```

* Any wave type works except `spectrumImportFullDir`: `elevationImport`, `irregular`/
  `spectrumImport` (phases at the reference point), `regularCIC`, or `regular` with a `regular`
  global wave of the same frequency.
* The excitation coefficients `X(omega)` are re-referenced from the global origin to the
  reference point, `X exp(+i k (x cos(beta) + y sin(beta)))`, so the BEM propagation phase is
  removed. For `elevationImport` the excitation IRF is recomputed from these coefficients (the
  `excitationIRF` formula on the time/frequency grids of the `.h5`; the re-referenced
  coefficients are interpolated, since they are smooth in frequency). Checked against an
  independent BEM of the same body moved to the reference point (finite depth, 30° heading):
  the excitation agrees to ~1e-4 for spectral and imported-elevation waves.
* `reference=None` means the global origin: the wave object simply replaces the global one for that
  body.
* Scope: the linear excitation and mean drift. The global wave still sets the radiation treatment
  (`regular` vs convolution) and drives everything else (outputs, moorings, visualisation).
  Passive yaw, QTFs, nonlinear hydro, Morison elements and panel drag raise
  `NotImplementedError` with a body-specific wave. Each body needs its own wave object.
* With body-to-body interaction, the part of a body's excitation that comes from waves scattered by
  the other bodies is scaled with that body's incident wave too (a local-plane-wave approximation,
  exact for a uniform wave).

The frequency-domain counterpart is
`wecsim.array.linear.solve_response(arr, incident=a, incident_reference=r)`: complex incident
amplitude per device (shape `(N,)`, `(omega, N)` or `(omega, direction, N)`) at the device
points (default the device positions). `device_incident_phase(arr)` gives the amplitudes of the
uniform wave. The SWELL validation uses both
([section 3(f)](../validation/swell.md#f-per-device-incident-wave-sw-10)).

## Wave markers and plots

```python
waves.marker.location = [[10, 0], [20, 5]]   # (x, y) of each marker
# after the run:
waves.waveAmpTimeViz                          # [t, eta_marker1, eta_marker2, ...]
waves.plotElevation(); waves.plotSpectrum()
from wecsim.waves import plotElevation, plotSpectrum   # several wave objects at once
plotElevation([w1, w2])
eta = waves.waveElevationGrid(t, X, Y, it, g)          # free-surface grid (ParaView export)
```

## Standalone use

`waveClass` works without a simulation, for example to inspect a spectrum:

```python
import numpy as np
from wecsim import waveClass

w = waveClass("irregular"); w.height = 2; w.period = 9; w.spectrumType = "PM"; w.phaseSeed = 1
w.bem.range = [0.02, 5.2]; w.waterDepth = np.inf
t = np.arange(0, 600.01, 0.1)
w.checkInputs()
w.setup(None, None, rampTime=0, dt=0.1, maxIt=len(t) - 1, time=t, g=9.81, rho=1000)
print(w.omega.shape, w.phaseMatlabExact, w.waveAmpTime[:3])
```
