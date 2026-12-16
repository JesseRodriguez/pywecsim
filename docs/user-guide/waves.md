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
