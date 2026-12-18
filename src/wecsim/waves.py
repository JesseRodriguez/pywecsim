"""Wave environment: Python port of WEC-Sim's ``waveClass``.

Mirrors ``ref/WEC-Sim/source/objects/waveClass.m`` and ``+internal/waveType.m``:
identical property names and defaults, wave types, ``typeNum`` mapping, ``checkInputs``,
``setup(bemFreq, bemWaterDepth, rampTime, dt, maxIt, time, g, rho)``, PM / JONSWAP
spectra, ``bem.option`` = Traditional / EqualEnergy / Imported / ImportedFullDir,
directional spreading, wave markers, wave power, ``calculateElevation``,
``waveElevationGrid`` and the plotting helpers.

Differences from MATLAB (all intentional, numerically equivalent):

* The per-time-step elevation loops are vectorised (chunked over time).  Each term is
  evaluated exactly as in MATLAB (``cos(omega*t + phase)`` etc.), only the summation order
  differs, so results agree to round-off (~1e-15 relative).
* The EqualEnergy binning loop is reproduced index-for-index (including its off-by-one
  quirks) but uses ``searchsorted`` instead of walking the 500001-point grid one step at a
  time.  The cumulative spectrum is monotone, so the selected indices are identical.
* Random phases: see :mod:`wecsim.matlab_rng` and :attr:`waveClass.rngMode`.  The phases
  are MATLAB-identical for the common ``phaseSeed = 1`` / one direction / ``bem.count <=
  500`` case; otherwise reproducible but not MATLAB-identical (a warning is issued).
  Users can also supply phases directly by assigning ``waves.phase`` before ``setup``.
* Python-only additions: ``rngMode``, ``phaseMatlabExact``, ``stokes`` (nonlinear regular waves,
  see below).

Nonlinear regular waves (pywecsim / ProteusDS extension)
--------------------------------------------------------
``waveClass('stokes')`` (alias of ``'regular'`` with ``waves.stokes = {}``), or
``waves.stokes = dict(...)`` on a ``'regular'``/``'regularCIC'`` wave, selects Fenton's (1985)
Stokes theory of order 1..5 (or the Fourier stream-function solution, ``theory='fourier'``) for
the wave elevation (``waveAmpTime``, markers, ``waveElevationGrid``) and for the incident-wave
kinematics/pressure used by Morison elements, panel drag, wind-load wetting and the nonlinear
Froude-Krylov force (see :mod:`wecsim.stokes`).  Options (defaults in
:data:`wecsim.stokes.STOKES_DEFAULTS`): ``theory`` ('stokes'|'fourier'), ``order`` (1-5),
``criterion`` (1: Eulerian current, 2: mass transport), ``current`` [m/s], ``includeMeanFlow``,
``nFourier``, ``allowBreaking``, ``warnings``.  The linear BEM excitation, radiation and wave
power are unchanged (first harmonic of amplitude ``height/2`` at ``omega`` and the linear
wavenumber): only the forces computed from the incident-wave kinematics become nonlinear.
* ``fullDirectionalSpectrum.directions`` is converted to float (MATLAB keeps the file's
  integer class, which would round ``directions*pi/180`` in ``waveElevationGrid``).
"""
from __future__ import annotations

import enum
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from wecsim.bemio.wavenumber import calc_wave_number
from wecsim import matlab_rng

__all__ = ["waveClass", "waveType", "MStruct", "importdata", "matlab_colon"]


# ---------------------------------------------------------------------------------------
# small MATLAB-compat helpers
# ---------------------------------------------------------------------------------------
class waveType(str, enum.Enum):
    """Mirror of ``+internal/waveType.m``."""

    noWave = "noWave"
    noWaveCIC = "noWaveCIC"
    regular = "regular"
    regularCIC = "regularCIC"
    irregular = "irregular"
    spectrumImport = "spectrumImport"
    spectrumImportFullDir = "spectrumImportFullDir"
    elevationImport = "elevationImport"


_TYPE_NUM = {
    "noWave": 0,
    "noWaveCIC": 1,
    "regular": 10,
    "regularCIC": 11,
    "irregular": 20,
    "spectrumImport": 21,
    "spectrumImportFullDir": 35,
    "elevationImport": 40,
}


class MStruct(SimpleNamespace):
    """MATLAB-struct-like namespace: ``s.field`` and ``s['field']`` both work."""

    def __getitem__(self, k):
        return getattr(self, k)

    def __setitem__(self, k, v):
        setattr(self, k, v)

    def fieldnames(self) -> list[str]:
        return list(vars(self).keys())


def _isempty(x) -> bool:
    if x is None:
        return True
    if isinstance(x, str):
        return len(x) == 0
    return np.size(x) == 0


def matlab_colon(a: float, d: float, b: float) -> np.ndarray:
    """MATLAB ``a:d:b`` for doubles, following MathWorks' published ``colonop`` algorithm.

    The count is ``round((b-a)/d)`` reduced by one if that overshoots ``b`` by more than
    ``tol = 2*eps*max(|a|,|b|)``; the last element snaps to ``b`` when within ``tol``; the
    first half is ``a + k*d`` and the second half ``c - k*d`` (``c`` = last element), with the
    middle element ``(a+c)/2`` when the count of steps is even.
    """
    a, d, b = float(a), float(d), float(b)
    if d == 0 or (d > 0 and b < a) or (d < 0 and b > a) or not np.isfinite([a, d, b]).all():
        return np.zeros(0)
    tol = 2.0 * np.finfo(float).eps * max(abs(a), abs(b))
    sig = np.sign(d)
    n = int(np.round((b - a) / d))
    if sig * (a + n * d - b) > tol:
        n -= 1
    c = a + n * d
    if sig * (c - b) > -tol:
        c = b
    out = np.empty(n + 1)
    k = np.arange(n // 2 + 1, dtype=float)
    out[: k.size] = a + k * d
    out[n - k.astype(int)] = c - k * d
    if n % 2 == 0:
        out[n // 2] = (a + c) / 2.0
    return out


def _trapz(x, y) -> float:
    """MATLAB ``trapz(x,y)`` for vectors."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    return float(np.dot(np.diff(x), y[:-1] + y[1:]) / 2.0)


def _cumtrapz(x, y) -> np.ndarray:
    """MATLAB ``cumtrapz(x,y)`` for vectors."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    dt = np.diff(x) / 2.0
    return np.concatenate([[0.0], np.cumsum(dt * (y[:-1] + y[1:]))])


def _interp1_linear(xd, yd, xq) -> np.ndarray:
    """MATLAB ``interp1(x,y,xq)`` (linear, NaN outside the data range)."""
    xd = np.asarray(xd, float).ravel()
    yd = np.asarray(yd, float).ravel()
    xq = np.asarray(xq, float)
    out = np.interp(xq, xd, yd)
    out = np.where((xq < xd.min()) | (xq > xd.max()), np.nan, out)
    return out


def importdata(path):
    """Minimal ``importdata``: .mat with one variable -> that array (2-D as stored);
    .mat with several variables -> :class:`MStruct`; text -> numeric 2-D array."""
    if isinstance(path, np.ndarray):        # pywecsim: in-memory data (e.g. waves.elevationFile = [t, eta])
        return np.atleast_2d(np.asarray(path, float))
    path = Path(path)
    if path.suffix.lower() == ".mat":
        try:
            import scipy.io as sio

            d = sio.loadmat(str(path), squeeze_me=False, struct_as_record=False)
            vals = {k: v for k, v in d.items() if not k.startswith("__")}
        except NotImplementedError:  # v7.3 (HDF5)
            import h5py

            vals = {}
            with h5py.File(path, "r") as f:
                for k in f:
                    if not k.startswith("#"):
                        vals[k] = np.asarray(f[k]).T
        if len(vals) == 1:
            return np.asarray(next(iter(vals.values())))
        return MStruct(**{k: np.asarray(v) for k, v in vals.items()})
    try:
        return np.atleast_2d(np.loadtxt(path))
    except ValueError:
        return np.atleast_2d(np.genfromtxt(path, skip_header=1))


def _col(x) -> np.ndarray:
    return np.asarray(x, dtype=float).reshape(-1)


def _ramp(t: np.ndarray, rampTime: float) -> np.ndarray:
    t = np.asarray(t, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = (1 + np.cos(np.pi + np.pi * t / rampTime)) / 2
    r = np.where(t >= rampTime, 1.0, r)
    return r


_CHUNK_ELEMS = 4_000_000  # elements per vectorised block (memory bound)


def _sum_cos(t, omega, phase_plus, amp) -> np.ndarray:
    """eta(t_i) = sum_{w,d} amp[w,d] * cos(omega[w]*t_i + p1[w,d] + p2[w,d] ...).

    ``phase_plus`` is a tuple of (Nw, Nd) addends applied left-to-right, so the argument is
    rounded exactly like MATLAB's ``omega.*t - k*x + phase``.  Chunked over time.
    """
    t = np.asarray(t, float).ravel()
    omega = np.asarray(omega, float).reshape(-1, 1)
    nw, nd = amp.shape
    out = np.empty(t.size)
    step = max(1, _CHUNK_ELEMS // max(1, nw * nd))
    for s in range(0, t.size, step):
        tc = t[s:s + step]
        arg = omega[None, :, :] * tc[:, None, None]  # (nt, nw, 1)
        for p in phase_plus:
            arg = arg + p[None, :, :]
        out[s:s + step] = (amp[None, :, :] * np.cos(arg)).reshape(tc.size, -1).sum(axis=1)
    return out


# ---------------------------------------------------------------------------------------
# waveClass
# ---------------------------------------------------------------------------------------
class waveClass:
    """WEC-Sim ``waveClass`` (``source/objects/waveClass.m``).

    Example
    -------
    >>> waves = waveClass('irregular')
    >>> waves.height, waves.period, waves.spectrumType, waves.phaseSeed = 2.5, 8, 'PM', 1
    >>> waves.setup(bemFreq, 'infinite', rampTime=100, dt=0.1, maxIt=4000,
    ...             time=np.arange(4001)*0.1, g=9.81, rho=1000)
    """

    _RNG_MODES = ("matlab-threefry", "matlab-twister", "numpy")

    def __init__(self, type: str | waveType):
        # ---- input-file (public) properties, WEC-Sim defaults -------------------------
        self.bem = MStruct(option="EqualEnergy", count=None, frequency=None, range=None)
        self.current = MStruct(option=3, depth=0, direction=0, speed=0)
        self.direction = np.array([0.0])
        self.elevationFile = "NOT DEFINED"
        self.gamma = None
        self.height = None
        self.marker = MStruct(location=None, size=10, style=1, graphicColor=[0.26, 0.96, 0.89])
        self.period = None
        self.phaseSeed = 0
        self.spectrumFile = "NOT DEFINED"
        self.spectrumType = "NOT DEFINED"
        self.viz = MStruct(numPointsX=50, numPointsY=50)
        self.waterDepth = None
        self.spread = np.array([1.0])
        # ---- Python-only options -------------------------------------------------------
        #: 'matlab-threefry' (current WEC-Sim), 'matlab-twister' (WEC-Sim <= v5, rng(seed)),
        #: or 'numpy' (default_rng(phaseSeed)).
        self.rngMode = "matlab-threefry"
        #: True if the random phases drawn in setup() are known to be identical to MATLAB's.
        self.phaseMatlabExact = None
        #: Python-only (wecsim.currents): a CurrentProfile that replaces ``current`` everywhere
        #: (Morison elements, panel drag, MoorDyn lines with ``mooring.moorDynCurrent``).
        self.currentProfile = None
        #: Python-only: Doppler-shift the wave field by the current (absolute frequency omega
        #: fixed; omega = sigma(k) + k.U). See docs/user-guide/currents.md.
        self.waveCurrentInteraction = False
        #: reference current for the dispersion: 'surface' (ProteusDS), 'depthAverage',
        #: 'weighted' (Kirby & Chen 1989) or an explicit (speed, direction [deg]) pair.
        self.waveReferenceCurrent = "surface"
        #: BEM excitation coefficients evaluated at the absolute ('absolute', default) or the
        #: intrinsic ('intrinsic') frequency when waveCurrentInteraction is on.
        self.currentExcitation = "absolute"
        self.intrinsicOmega = None
        self.wavenumberNoCurrent = None
        self.currentBlocked = None
        # ---- internal (private-set in MATLAB) ------------------------------------------
        self.amplitude = None
        self.deepWater = None
        self.dOmega = 0
        self.dTheta = 0
        #: Python-only: include the direction-bin width dTheta in the full-directional
        #: excitation (physically consistent with the wave elevation). WEC-Sim's
        #: irregExcFullDirF.m omits it, over-scaling the force by sqrt(1/dTheta); the default
        #: False reproduces WEC-Sim. wecsim.array sets it to True.
        self.fullDirIncludeDTheta = False
        self.fullDirectionalSpectrum = MStruct(spectrum=None, spread=None, directions=None)
        self.omega = None
        self._phase = 0
        self._phaseUser = False
        self.power = None
        self.spectrum = None
        self.waveAmpTime = None
        self.waveAmpTimeViz = None
        self.wavenumber = None
        #: Python-only: nonlinear regular-wave options (None = linear Airy wave), see module docs
        self.stokes = None
        #: the nonlinear wave object built in setup (wecsim.stokes.StokesWave/StreamFunctionWave)
        self.nonlinearWave = None

        if isinstance(type, str) and type in ("stokes", "stokesCIC"):
            self.stokes = {}
            type = "regular" if type == "stokes" else "regularCIC"
        try:
            t = waveType(type.value if isinstance(type, waveType) else str(type))
        except ValueError:
            raise ValueError(
                f"Invalid wave type {type!r}; must be one of {[w.value for w in waveType]}"
            ) from None
        self.type = t.value
        self.typeNum = _TYPE_NUM[self.type]

    # ------------------------------------------------------------------ phase property
    @property
    def phase(self):
        """Wave phase [rad], shape (Nfreq, Ndir).  Assign before ``setup`` to override the
        random phases (Python-only feature)."""
        return self._phase

    @phase.setter
    def phase(self, value):
        self._phase = None if value is None else np.asarray(value, dtype=float)
        self._phaseUser = value is not None

    # ------------------------------------------------------------------ checkInputs
    def checkInputs(self):
        """Mirror of ``waveClass.checkInputs``: validates user inputs."""
        b = self.bem
        if b.option not in ("EqualEnergy", "Traditional"):
            raise ValueError("waves.bem.option must be 'EqualEnergy' or 'Traditional'")
        if not _isempty(b.count) and np.size(b.count) != 1:
            raise ValueError("waves.bem.count must be scalar or empty")
        c = self.current
        if c.option not in (0, 1, 2, 3):
            raise ValueError("waves.current.option must be 0, 1, 2 or 3")
        if np.any(np.asarray(c.depth) < 0):
            raise ValueError("waves.current.depth must be nonnegative")
        if np.any(np.abs(np.asarray(c.direction, float)) > 360):
            raise ValueError("waves.current.direction must be in [-360, 360]")
        if self.marker.style not in (1, 2, 3):
            raise ValueError("waves.marker.style must be 1, 2 or 3")
        d = np.atleast_1d(np.asarray(self.direction, float))
        if np.any(d < -360) or np.any(d > 360):
            raise ValueError("waves.direction must be in [-360, 360]")
        sp = np.atleast_1d(np.asarray(self.spread, float))
        if np.any(sp < 0) or np.any(sp > 1):
            raise ValueError("waves.spread must be in [0, 1]")
        if len(self.bem.fieldnames()) != 4:
            raise ValueError(
                '"waveClass.bem" structure must only include fields: "option", "count", "frequency", "range"'
            )
        if len(self.current.fieldnames()) != 4:
            raise ValueError(
                '"waveClass.current" structure must only include fields: "option", "depth", "direction", "speed"'
            )
        if self.type == "elevationImport":
            if isinstance(self.elevationFile, str) and self.elevationFile == "NOT DEFINED":
                raise ValueError('The "waves.elevationFile" must be defined when using the "elevationImport" wave type')
            if not _isempty(self.period) or not _isempty(self.height):
                warnings.warn('"waves.period" and "waves.height" are not used for "etaImport" wave types')
        if self.type in ("spectrumImport", "spectrumImportFullDir"):
            if self.spectrumFile == "NOT DEFINED":
                raise ValueError('The "wave.spectrumFile" must be defined when using the "spectrumImport" wave type')
            if not _isempty(self.period) or not _isempty(self.height):
                warnings.warn('"waves.period" and "waves.height" are not used for "spectrumImport" wave types')
        if not _isempty(self.marker.location) and np.ndim(self.marker.location) != 2:
            raise ValueError(
                "The coordinates of the visualization markers should have an ordinate (y-coordinate) and an abscissa (x-coordinate)"
            )
        if np.sum(sp) != 1:
            warnings.warn(
                "The wave spread should always sum to 1 to preserve spectrum/energy accuracy UNLESS you are using fullDirection"
            )
        if self.type == "noWave" and _isempty(self.period):
            raise ValueError('"waves.period" must be defined for the hydrodynamic data period when using the "noWave" wave type')
        if self.type == "noWaveCIC" and not _isempty(self.period):
            warnings.warn('"waves.period" is not used for the hydrodynamic data period when using the "noWaveCIC" wave type')
        if self.type in ("regular", "regularCIC"):
            if _isempty(self.period) or _isempty(self.height):
                raise ValueError('"waves.period" and "waves.height" need to be defined for "regular" and "regularCIC" wave types')
            if self.spectrumType != "NOT DEFINED":
                warnings.warn('"waves.spectrumType" is not used for the "regular" and "regularCIC" wave types')
        if self.type == "irregular":
            if self.spectrumType == "NOT DEFINED":
                raise ValueError('"waves.spectrumType" needs to be defined for "irregular" wave types')
            if _isempty(self.period) or _isempty(self.height):
                raise ValueError('"waves.period" and "waves.height" need to be defined for "irregular" wave types')
        if self.rngMode not in self._RNG_MODES:
            raise ValueError(f"waves.rngMode must be one of {self._RNG_MODES}")
        if self.stokes is not None:
            from wecsim.stokes import STOKES_DEFAULTS
            if self.type not in ("regular", "regularCIC"):
                raise ValueError('"waves.stokes" (nonlinear regular waves) requires the "regular" or "regularCIC" wave type')
            if not isinstance(self.stokes, dict):
                raise ValueError('"waves.stokes" must be a dict (or None)')
            bad = set(self.stokes) - set(STOKES_DEFAULTS)
            if bad:
                raise ValueError(f'unknown "waves.stokes" option(s) {sorted(bad)}; valid: {sorted(STOKES_DEFAULTS)}')

    # ------------------------------------------------------------------ setup
    def setup(self, bemFreq, bemWaterDepth, rampTime, dt, maxIt, time, g, rho):
        """Mirror of ``waveClass.setup``: computes all wave properties for the wave type."""
        time = np.asarray(time, dtype=float).ravel()
        self.direction = np.atleast_1d(np.asarray(self.direction, float)).ravel()
        self.spread = np.atleast_1d(np.asarray(self.spread, float)).ravel()
        self._checkMarker()
        self.bem.frequency = None if _isempty(bemFreq) else _col(bemFreq)
        if _isempty(self.bem.range) and _isempty(self.bem.frequency):
            raise ValueError("Must define frequency range in waves.bem.range when zero hydro bodies are used (no .h5 file).")
        elif _isempty(self.bem.range):
            self.bem.range = self.bem.frequency.copy()
        elif not _isempty(self.bem.frequency):
            rng_ = np.array(self.bem.range, dtype=float).ravel()
            fmin, fmax = np.min(self.bem.frequency), np.max(self.bem.frequency)
            if rng_[0] < fmin or rng_[0] > fmax:
                warnings.warn("Min frequency range outside BEM data, min frequency set to min BEM frequency")
                rng_[0] = fmin
            if rng_[1] < fmin or rng_[1] > fmax:
                warnings.warn("Max frequency range outside BEM data, max frequency set to max BEM frequency")
                rng_[1] = fmax
            self.bem.range = rng_
        self.bem.range = np.asarray(self.bem.range, dtype=float).ravel()

        self._setWaterDepth(bemWaterDepth)

        if self.type in ("noWave", "noWaveCIC", "regular", "regularCIC"):
            if _isempty(self.omega) and _isempty(self.period):
                self.omega = float(np.min(self.bem.range))
                self.period = 2 * np.pi / self.omega
            elif _isempty(self.omega):
                self.omega = 2 * np.pi / float(self.period)
            else:
                self.period = 2 * np.pi / float(self.omega)
            if self.type in ("noWave", "noWaveCIC"):
                self.height = 0
            self.amplitude = float(self.height) / 2
            self.wavenumber = float(calc_wave_number(self.omega, self.waterDepth, g, self.deepWater))
            self.nonlinearWave = None
            if self.stokes is not None and self.type in ("regular", "regularCIC"):
                from wecsim.stokes import make_nonlinear_wave
                depth = np.inf if self.deepWater == 1 else float(self.waterDepth)
                self.nonlinearWave = make_nonlinear_wave(self.stokes, float(self.height), float(self.period),
                                                         depth, g, float(np.atleast_1d(self.direction)[0]))
            if self.type in ("noWave", "noWaveCIC"):
                self._waveElevNowave(time)
            else:
                self._waveElevReg(rampTime, time)
                self._wavePowerReg(g, rho)

        elif self.type in ("irregular", "spectrumImport", "spectrumImportFullDir"):
            if self.type == "spectrumImport":
                self.height = 0
                self.period = 0
                self.bem.option = "Imported"
                self.spectrumType = "spectrumImport"
            elif self.type == "spectrumImportFullDir":
                self.height = 0
                self.period = 0
                self.bem.option = "ImportedFullDir"
                self.spectrumType = "spectrumImportFullDir"
            minFrequency = float(np.min(self.bem.range))
            maxFrequency = float(np.max(self.bem.range))
            opt = self.bem.option
            if opt == "Traditional":
                if _isempty(self.bem.count):
                    self.bem.count = 1000
                cnt = int(self.bem.count)
                self.omega = matlab_colon(minFrequency, (maxFrequency - minFrequency) / (cnt - 1), maxFrequency)
                self.dOmega = np.ones(cnt) * (maxFrequency - minFrequency) / (cnt - 1)
            elif opt == "EqualEnergy":
                bemCount_interp = 500000
                self.omega = matlab_colon(minFrequency, (maxFrequency - minFrequency) / bemCount_interp, maxFrequency)
                self.dOmega = float(np.mean(np.diff(self.omega)))
                if _isempty(self.bem.count):
                    self.bem.count = 500
            elif opt in ("Imported", "ImportedFullDir"):
                data = importdata(self.spectrumFile)
                rmin, rmax = minFrequency, maxFrequency
                if opt == "Imported":
                    freqData = np.asarray(data, float)[:, 0]
                else:
                    freqData = _col(data.frequencies)
                freqLoc = (freqData >= rmin / 2 / np.pi) & (freqData <= rmax / 2 / np.pi)
                self.omega = freqData[freqLoc] * 2 * np.pi
                if opt == "ImportedFullDir":
                    dirs = _col(data.directions)
                    self.fullDirectionalSpectrum.directions = dirs
                    self.fullDirectionalSpectrum.spectrum = _col(data.spectrum)[freqLoc]
                    self.fullDirectionalSpectrum.spread = np.asarray(data.spread, float)[freqLoc, :]
                self.bem.count = len(self.omega)
                w = self.omega
                dO = np.empty(len(w))
                dO[0] = w[1] - w[0]
                dO[1:-1] = (w[2:] - w[:-2]) / 2
                dO[-1] = w[-1] - w[-2]
                self.dOmega = dO
                if opt == "ImportedFullDir":
                    dirs = self.fullDirectionalSpectrum.directions
                    dT = np.empty(len(dirs))
                    dT[0] = np.deg2rad(dirs[1] - dirs[0])
                    dT[1:-1] = np.deg2rad((dirs[2:] - dirs[:-2]) / 2)
                    dT[-1] = np.deg2rad(dirs[-1] - dirs[-2])
                    self.dTheta = dT
            else:
                raise ValueError(f"Unknown waves.bem.option {opt!r}")
            self._setWavePhase()
            self._irregWaveSpectrum(g, rho)
            self.wavenumber = calc_wave_number(self.omega, self.waterDepth, g, self.deepWater)
            if opt == "ImportedFullDir":
                self._waveElevFullDir(rampTime, time, self.dOmega)
            else:
                self._waveElevIrreg(rampTime, time, self.dOmega)

        elif self.type == "elevationImport":
            data = importdata(self.elevationFile)
            self._waveElevUser(rampTime, maxIt, np.asarray(data, float), time)

        if self.waveCurrentInteraction:
            self._applyWaveCurrentInteraction(rampTime, time, g)

    # ------------------------------------------------------------------ wave-current interaction
    def _applyWaveCurrentInteraction(self, rampTime, time, g):
        """Python-only: replace ``wavenumber`` by the Doppler-shifted wavenumber of each component
        (absolute frequency ``omega`` kept), store ``intrinsicOmega`` (sigma) and zero the
        amplitude of components blocked by an opposing current. ``power`` is left at the
        no-current value."""
        from wecsim import currents as _cur
        if self.type not in ("regular", "regularCIC", "irregular", "spectrumImport"):
            raise NotImplementedError("waveCurrentInteraction supports regular/irregular/spectrumImport waves "
                                      f"(got {self.type!r})")
        dirs = np.atleast_1d(np.asarray(self.direction, float))
        if dirs.size != 1:
            raise NotImplementedError("waveCurrentInteraction requires a single wave direction "
                                      "(the Doppler wavenumber depends on the direction)")
        if self.currentExcitation not in ("absolute", "intrinsic"):
            raise ValueError("waves.currentExcitation must be 'absolute' or 'intrinsic'")
        h = np.inf if self.deepWater == 1 else float(self.waterDepth)
        prof = self.currentProfile
        if prof is None:
            prof = _cur.CurrentProfile.from_wecsim(self.current)
        elif np.isfinite(h):
            prof = prof.with_water_depth(h)
        w = np.atleast_1d(np.asarray(self.omega, float)).ravel()
        U = _cur.reference_current(prof, float(dirs[0]), h, omega=w, mode=self.waveReferenceCurrent, g=g)
        k, sigma, blocked = _cur.doppler_wavenumber(w, U, h, g)
        self.wavenumberNoCurrent = self.wavenumber
        if blocked.any():
            warnings.warn(f"waveCurrentInteraction: {int(blocked.sum())} of {blocked.size} wave component(s) "
                          "are blocked by the opposing current (no propagating solution); their amplitude is set to 0")
            k = np.where(blocked, np.asarray(self.wavenumberNoCurrent, float).ravel() * np.ones_like(w), k)
            sigma = np.where(blocked, w, sigma)
        self.currentBlocked = blocked
        regular = self.type in ("regular", "regularCIC")
        if regular:
            self.wavenumber = float(k[0])
            self.intrinsicOmega = float(sigma[0])
            if blocked[0]:
                self.amplitude = 0.0
                self.height = 0.0
            self._waveElevReg(rampTime, time)
        else:
            self.wavenumber = k
            self.intrinsicOmega = sigma
            if blocked.any():
                self.amplitude = np.where(blocked, 0.0, np.asarray(self.amplitude, float).ravel())
            self._waveElevIrreg(rampTime, time, self.dOmega)

    # ------------------------------------------------------------------ info / elevation
    def listInfo(self):
        """Print wave information (``waveClass.listInfo``)."""
        print("\nWave Environment: ")
        t = self.type
        if t == "noWave":
            print("\tWave Type                            = No Wave (Constant Hydrodynamic Coefficients)")
            print(f"\tHydro Data Wave Period, period (sec)    \t= {self.period:G}")
        elif t == "regular":
            print("\tWave Type                            = Regular Waves (Constant Hydrodynamic Coefficients)")
            print(f"\tWave Height, height (m)                   = {self.height:G}")
            print(f"\tWave Period, period (sec)                 = {self.period:G}")
        elif t == "noWaveCIC":
            print("\tWave Type                            = No Wave (Convolution Integral Calculation)")
        elif t == "regularCIC":
            print("\tWave Type                            = Regular Waves (Convolution Integral Calculation)")
            print(f"\tWave Height, height (m)                   = {self.height:G}")
            print(f"\tWave Period, period (sec)                 = {self.period:G}")
        elif t == "irregular":
            if self.phaseSeed == 0:
                print("\tWave Type                            = Irregular Waves (Arbitrary Random Phase)")
            else:
                print("\tWave Type                            = Irregular Waves (Predefined Random Phase)")
            self._printWaveSpectrumType()
            print(f"\tSignificant Wave Height, Hs      (m) = {self.height:G}")
            print(f"\tPeak Wave Period, Tp           (sec) = {self.period:G}")
        elif t == "spectrumImport":
            if np.asarray(importdata(self.spectrumFile)).shape[1] == 3:
                print("\tWave Type                            = Irregular waves with imported wave spectrum (Imported Phase)")
            elif self.phaseSeed == 0:
                print("\tWave Type                            = Irregular waves with imported wave spectrum (Random Phase)")
            else:
                print("\tWave Type                            = Irregular waves with imported wave spectrum (Seeded Phase)")
            self._printWaveSpectrumType()
        elif t == "elevationImport":
            print("\tWave Type                           = Waves with imported wave elevation time-history")
            print(f"\tWave Elevation Time-Series File    \t= {self.elevationFile}  ")
        nw = getattr(self, "nonlinearWave", None)
        if nw is not None:
            name = (f"Stokes order {nw.order} (Fenton 1985)" if hasattr(nw, "order")
                    else f"Fourier stream function, N = {nw.N}")
            print(f"\tNonlinear kinematics                 = {name}, criterion {nw.criterion}, "
                  f"L = {nw.wavelength:G} m, c = {nw.c:G} m/s")

    def calculateElevation(self, rampTime, timeseries):
        """Recompute ``waveAmpTime`` on ``timeseries`` (used by postProcessWecSim)."""
        timeseries = np.asarray(timeseries, float).ravel()
        if self.type in ("noWave", "noWaveCIC"):
            self._waveElevNowave(timeseries)
        elif self.type in ("regular", "regularCIC"):
            self._waveElevReg(rampTime, timeseries)
        elif self.type in ("irregular", "spectrumImport"):
            self._waveElevIrreg(rampTime, timeseries, self.dOmega)
        elif self.type == "spectrumImportFullDir":
            self._waveElevFullDir(rampTime, timeseries, self.dOmega)
        # elevationImport: computed in setup only

    def waveElevationGrid(self, t, X, Y, it, g):
        """Wave elevation on a grid at time ``t`` (``waveClass.waveElevationGrid``)."""
        X = np.asarray(X, float)
        Y = np.asarray(Y, float)
        t = float(t)
        typ = self.type
        if typ in ("noWave", "noWaveCIC"):
            return np.zeros(X.shape)
        if typ in ("regular", "regularCIC"):
            if self.nonlinearWave is not None:
                return self.nonlinearWave.elevation(X, Y, t)
            d = float(np.atleast_1d(self.direction)[0])
            Xt = X * np.cos(d * np.pi / 180) + Y * np.sin(d * np.pi / 180)
            return self.amplitude * np.cos(-1 * self.wavenumber * Xt + self.omega * t)
        if typ in ("irregular", "spectrumImport", "spectrumImportFullDir"):
            full = typ == "spectrumImportFullDir"
            dirs = self.fullDirectionalSpectrum.directions if full else self.direction
            dirs = np.atleast_1d(np.asarray(dirs, float))
            w = _col(self.omega)
            k = _col(self.wavenumber)
            dO = np.broadcast_to(_col(self.dOmega) if np.size(self.dOmega) > 1 else float(self.dOmega), w.shape)
            ph = np.asarray(self.phase, float).reshape(len(w), -1)
            Z = np.zeros(X.shape)
            Xf = X.ravel()
            Yf = Y.ravel()
            for idir, dd in enumerate(dirs):
                Xt = Xf * np.cos(dd * np.pi / 180) + Yf * np.sin(dd * np.pi / 180)
                if full:
                    a = np.sqrt(np.asarray(self.amplitude)[:, idir] * dO * np.asarray(self.dTheta)[idir])
                else:
                    a = np.sqrt(_col(self.amplitude) * self.spread[idir] * dO)
                step = max(1, _CHUNK_ELEMS // max(1, Xt.size))
                acc = np.zeros(Xt.size)
                for s in range(0, len(w), step):
                    sl = slice(s, s + step)
                    arg = -1 * k[sl, None] * Xt[None, :] + w[sl, None] * t + ph[sl, idir, None]
                    acc += (a[sl, None] * np.cos(arg)).sum(axis=0)
                Z = Z + acc.reshape(X.shape)
            return Z
        if typ == "elevationImport":
            if it == 1:
                warnings.warn("Paraview wave surface discretization for qualitative purposes only.")
            WaveEle = self.waveAmpTime[:, 1]
            TimeWaveEle = self.waveAmpTime[:, 0]
            L = len(TimeWaveEle)
            Fs = 1 / (TimeWaveEle[1] - TimeWaveEle[0])
            YY = np.fft.fft(WaveEle)
            P2 = np.abs(YY / L)
            nh = int(np.floor(L / 2 + 0.5))  # MATLAB round()
            P1 = P2[: nh + 1].copy()
            P1[1:-1] = 2 * P1[1:-1]
            ff = Fs * np.arange(nh + 1) / L
            PhasesEtaImp1 = np.angle(YY / L)[: nh + 1]
            kWaveEle = (2 * np.pi * ff) ** 2 / g
            d = float(np.atleast_1d(self.direction)[0])
            Xt = (X * np.cos(d * np.pi / 180) + Y * np.sin(d * np.pi / 180)).ravel()
            Zint = np.zeros(Xt.size)
            step = max(1, _CHUNK_ELEMS // max(1, Xt.size))
            for s in range(1, len(ff), step):
                sl = slice(s, min(s + step, len(ff)))
                arg = -1 * kWaveEle[sl, None] * Xt[None, :] + 2 * np.pi * ff[sl, None] * t + PhasesEtaImp1[sl, None]
                Zint += (P1[sl, None] * np.cos(arg)).sum(axis=0)
            return Zint.reshape(X.shape)
        raise ValueError(typ)

    def plotElevation(self, rampTime=None, ax=None):
        """Plot wave elevation time history (``waveClass.plotElevation``)."""
        return plotElevation([self], rampTime, ax=ax)

    def plotSpectrum(self, ax=None):
        """Plot the wave spectrum (``waveClass.plotSpectrum``)."""
        return plotSpectrum([self], ax=ax)

    # ------------------------------------------------------------------ protected
    def _checkMarker(self):
        loc = self.marker.location
        if not _isempty(loc):
            loc = np.atleast_2d(np.asarray(loc, float))
            if loc.shape[1] != 2:
                raise ValueError(
                    "The coordinates of the visualization markers should have an ordinate (y-coordinate) and an abscissa (x-coordinate)"
                )
            self.marker.location = loc

    def _setWavePhase(self):
        """``waveClass.setWavePhase``: phase (Nfreq, Ndir)."""
        opt = self.bem.option
        cnt = int(self.bem.count)
        if opt in ("EqualEnergy", "Traditional"):
            shape = (len(self.direction), cnt)
        elif opt == "Imported":
            shape = (1, cnt)
        else:  # ImportedFullDir
            shape = (len(self.fullDirectionalSpectrum.directions), cnt)

        if self._phaseUser:
            ph = np.asarray(self._phase, float)
            if ph.ndim == 1:
                ph = ph[:, None]
            if ph.shape != (shape[1], shape[0]):
                raise ValueError(
                    f"user-supplied waves.phase has shape {ph.shape}, expected {(shape[1], shape[0])} (Nfreq, Ndir)"
                )
            self._phase = ph
            self.phaseMatlabExact = None
            return

        if opt == "Imported":
            data = np.asarray(importdata(self.spectrumFile), float)
            if data.shape[1] == 3:
                freqData = data[:, 0]
                freqLoc = (freqData >= np.min(self.bem.range) / 2 / np.pi) & (freqData <= np.max(self.bem.range) / 2 / np.pi)
                self._phase = data[freqLoc, 2].reshape(-1, 1)
                self.phaseMatlabExact = True
                return

        stream = matlab_rng.make_stream(self.rngMode, int(self.phaseSeed))
        if isinstance(stream, matlab_rng.MatlabThreefryStream):
            self.phaseMatlabExact = stream.is_exact(int(np.prod(shape)))
        elif isinstance(stream, matlab_rng.MatlabTwisterStream):
            self.phaseMatlabExact = True  # for WEC-Sim versions using rng(phaseSeed)
        else:
            self.phaseMatlabExact = False
        self._phase = (2 * np.pi * stream.rand(*shape)).T  # (count, Ndir)

    def _setWaterDepth(self, bemWaterDepth):
        # normalise h5py / MATLAB representations ('infinite' as bytes, 1x1 arrays ...)
        if isinstance(bemWaterDepth, np.ndarray) and bemWaterDepth.size == 1:
            bemWaterDepth = bemWaterDepth.ravel()[0]
        if isinstance(bemWaterDepth, (bytes, np.bytes_)):
            bemWaterDepth = bemWaterDepth.decode()
        if _isempty(self.waterDepth):
            if _isempty(bemWaterDepth):
                raise ValueError("Must define water depth in waves.waterDepth when zero hydro bodies (no .h5 file).")
            if (isinstance(bemWaterDepth, str) and bemWaterDepth.strip() == "infinite") or (
                not isinstance(bemWaterDepth, str) and np.isinf(float(bemWaterDepth))
            ):
                self.deepWater = 1
                self.waterDepth = 200
                print('\tInfinite water depth specified in BEM and "waves.waterDepth" not specified in input file.')
                print("Set water depth to 200m for visualization.")
            else:
                self.deepWater = 0
                self.waterDepth = float(bemWaterDepth)
        else:
            if not _isempty(bemWaterDepth):
                warnings.warn(
                    "Because water depth is specified in the wecSimInputFile, the water depth from the BEM data is ignored"
                )
            if np.isinf(float(self.waterDepth)):
                self.deepWater = 1
                self.waterDepth = 200
            else:
                self.deepWater = 0

    def _waveElevNowave(self, timeseries):
        timeseries = np.asarray(timeseries, float).ravel()
        self.waveAmpTime = np.zeros((len(timeseries), 2))
        self.waveAmpTime[:, 0] = timeseries
        if not _isempty(self.marker.location):
            n = np.atleast_2d(self.marker.location).shape[0]
            self.waveAmpTimeViz = np.zeros((len(timeseries), n + 1))
            self.waveAmpTimeViz[:, 0] = timeseries

    def _waveElevReg(self, rampTime, timeseries):
        timeseries = np.asarray(timeseries, float).ravel()
        r = _ramp(timeseries, rampTime)
        self.waveAmpTime = np.zeros((len(timeseries), 2))
        self.waveAmpTime[:, 0] = timeseries
        nw = self.nonlinearWave
        if nw is not None:
            self.waveAmpTime[:, 1] = r * nw.elevation(0.0, 0.0, timeseries)
        else:
            self.waveAmpTime[:, 1] = r * (self.amplitude * np.cos(self.omega * timeseries))
        self._checkMarker()
        if not _isempty(self.marker.location):
            loc = self.marker.location
            d = float(np.atleast_1d(self.direction)[0])
            self.waveAmpTimeViz = np.zeros((len(timeseries), loc.shape[0] + 1))
            self.waveAmpTimeViz[:, 0] = timeseries
            for j in range(loc.shape[0]):
                if nw is not None:
                    self.waveAmpTimeViz[:, j + 1] = r * nw.elevation(loc[j, 0], loc[j, 1], timeseries)
                    continue
                self.waveAmpTimeViz[:, j + 1] = r * self.amplitude * np.cos(
                    self.omega * timeseries
                    - self.wavenumber * (loc[j, 0] * np.cos(d * np.pi / 180) + loc[j, 1] * np.sin(d * np.pi / 180))
                )

    def _wavePowerReg(self, g, rho):
        A, k, h = self.amplitude, self.wavenumber, self.waterDepth
        with np.errstate(over="ignore"):
            self._wavePowerRegImpl(A, k, h, g, rho)

    def _wavePowerRegImpl(self, A, k, h, g, rho):
        if self.deepWater == 1:
            self.power = 1 / (8 * np.pi) * rho * g ** 2 * A ** 2 * self.period
        else:
            self.power = rho * g * A ** 2 / 4 * np.sqrt(g / k * np.tanh(k * h)) * (1 + 2 * k * h / np.sinh(2 * k * h))

    def _irregWaveSpectrum(self, g, rho):
        """``waveClass.irregWaveSpectrum``: spectrum, power, EqualEnergy binning, amplitude."""
        frequency = self.omega / (2 * np.pi)
        Tp = self.period
        Hs = self.height
        st = self.spectrumType
        if st in ("PM", "JS"):
            Tp = float(Tp)
            Hs = float(Hs)
            bPM = (5 / 4) * (1 / Tp) ** 4
            aPM = bPM * (Hs / 2) ** 2
            with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
                fSpectrum = aPM * frequency ** (-5) * np.exp(-bPM * frequency ** (-4))
            if st == "JS":
                fp = 1 / Tp
                siga, sigb = 0.07, 0.09
                lind = frequency <= fp
                hind = frequency > fp
                gammaAlpha = np.zeros(frequency.shape)
                if _isempty(self.gamma):
                    TpsqrtHs = Tp / np.sqrt(Hs)
                    if TpsqrtHs <= 3.6:
                        self.gamma = 5
                    elif TpsqrtHs > 5:
                        self.gamma = 1
                    else:
                        self.gamma = float(np.exp(5.75 - 1.15 * TpsqrtHs))
                gam = float(self.gamma)
                gammaAlpha[lind] = gam ** np.exp(-((frequency[lind] - fp) ** 2) / (2 * siga ** 2 * fp ** 2))
                gammaAlpha[hind] = gam ** np.exp(-((frequency[hind] - fp) ** 2) / (2 * sigb ** 2 * fp ** 2))
                C = 1 - 0.287 * np.log(gam)
                fSpectrum = C * fSpectrum * gammaAlpha
            self.spectrum = fSpectrum / (2 * np.pi)
        elif st == "spectrumImport":
            data = np.asarray(importdata(self.spectrumFile), float)
            freqData = data[:, 0]
            S_data = data[:, 1]
            freqLoc = (freqData >= np.min(self.bem.range) / 2 / np.pi) & (freqData <= np.max(self.bem.range) / 2 / np.pi)
            fSpectrum = S_data[freqLoc]
            self.spectrum = fSpectrum / (2 * np.pi)
            print('\t"spectrumImport" uses the number of imported wave frequencies (not "Traditional" or "EqualEnergy")')
        elif st == "spectrumImportFullDir":
            fd = frequency
            freqLoc = (fd >= np.min(self.bem.range) / 2 / np.pi) & (fd <= np.max(self.bem.range) / 2 / np.pi)
            fSpectrum = self.fullDirectionalSpectrum.spread[freqLoc, :] * self.fullDirectionalSpectrum.spectrum[freqLoc, None]
            self.spectrum = fSpectrum / (2 * np.pi)
            print('\t"spectrumImportFullDir" uses the number of imported wave frequencies (not "Traditional" or "EqualEnergy")')
        elif st == "BS":
            raise ValueError(
                "Following IEC Standard, our Bretschneider Sprectrum (BS) option is exactly how the "
                "Pierson-Moskowitz (PM) Spectrum is defined. Please use PM instead"
            )
        else:
            raise ValueError(f"Unknown waves.spectrumType {st!r}")

        # Power per unit wave crest (on the full / fine frequency grid)
        self.wavenumber = calc_wave_number(self.omega, self.waterDepth, g, self.deepWater)
        k = self.wavenumber
        h = self.waterDepth
        dO = self.dOmega if np.ndim(self.dOmega) == 0 else np.asarray(self.dOmega, float)
        w = self.omega
        if np.ndim(fSpectrum) == 2:
            k2, w2 = k[:, None], w[:, None]
            dO2 = dO[:, None] if np.ndim(dO) else dO
        else:
            k2, w2, dO2 = k, w, dO
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            self._irregPower(fSpectrum, k2, w2, dO2, h, g, rho)
        if np.ndim(self.power) == 0:
            self.power = float(self.power)

        if self.bem.option == "EqualEnergy":
            wn = self._equalEnergyBins(frequency, fSpectrum, int(self.bem.count))
            idx = np.asarray(wn[1:-1]) - 1  # wn(2:end-1), 1-based -> 0-based
            self.omega = 2 * np.pi * frequency[idx]
            self.dOmega = np.concatenate([[self.omega[0] - 2 * np.pi * frequency[wn[0] - 1]], np.diff(self.omega)])
            self.spectrum = self.spectrum[idx]
        self.amplitude = 2 * self.spectrum

    def _irregPower(self, fSpectrum, k2, w2, dO2, h, g, rho):
        if self.deepWater == 1:
            self.power = np.sum(1 / 2 * rho * g ** 2 * fSpectrum / (2 * np.pi) * dO2 / w2, axis=0)
        else:
            self.power = np.sum(
                (1 / 2) * rho * g * fSpectrum / (2 * np.pi) * dO2
                * np.sqrt(g / k2 * np.tanh(k2 * h)) * (1 + 2 * k2 * h / np.sinh(2 * k2 * h)),
                axis=0,
            )

    @staticmethod
    def _equalEnergyBins(frequency, fSpectrum, count) -> list[int]:
        """Exact port of the EqualEnergy ``while`` loop; returns MATLAB 1-based ``wn``.

        MATLAB::

            numBins = count+1; a_targ = m0/numBins; SfInt = cumtrapz(f, S); wn(1) = 1;
            for kk = 1:numBins
                jj = 1; tmpa{kk}(1) = 0;
                while tmpa{kk}(jj)-kk*a_targ < 0
                    tmpa{kk}(jj+1) = SfInt(wn(kk)+jj); jj = jj+1;
                    if wn(kk)+jj >= length(S), break, end
                end
                [~, wna(kk)] = min(abs(tmpa{kk}-kk*a_targ));
                wn(kk+1) = wna(kk)+wn(kk);
            end

        After ``m`` iterations ``tmpa = [0, SfInt(w+1..w+m)]``; the loop stops at the
        smallest ``m >= 1`` with ``SfInt(w+m) >= T`` or ``w+m+1 >= N``.
        """
        m0 = _trapz(frequency, np.abs(fSpectrum))
        numBins = count + 1
        a_targ = m0 / numBins
        S = _cumtrapz(frequency, fSpectrum)
        N = len(fSpectrum)
        monotone = bool(np.all(np.diff(S) >= 0))
        wn = [1]
        for kk in range(1, numBins + 1):
            w = wn[-1]
            T = kk * a_targ
            m_break = max(1, N - 1 - w)
            if monotone:
                q = max(w, int(np.searchsorted(S, T, side="left")))
                m_cond = q - w + 1
            else:  # generic scan
                tail = S[w:w + m_break] - T >= 0
                m_cond = int(np.argmax(tail)) + 1 if tail.any() else N
            m = min(m_cond, m_break)
            if w + m > N:
                raise IndexError("EqualEnergy binning ran past the end of the spectrum (MATLAB would error)")
            tmpa = np.concatenate([[0.0], S[w:w + m]])
            wna = int(np.argmin(np.abs(tmpa - T))) + 1
            wn.append(wna + w)
        return wn

    def _markerPhaseTerm(self, k, dirs):
        """List of (Nw,Ndir) arrays ``-k*(x cos(dir) + y sin(dir))`` per marker."""
        loc = self.marker.location
        out = []
        for j in range(loc.shape[0]):
            out.append(-(k[:, None] * (loc[j, 0] * np.cos(dirs * np.pi / 180) + loc[j, 1] * np.sin(dirs * np.pi / 180))[None, :]))
        return out

    def _waveElevIrreg(self, rampTime, timeseries, df):
        timeseries = np.asarray(timeseries, float).ravel()
        r = _ramp(timeseries, rampTime)
        nt = len(timeseries)
        self.waveAmpTime = np.zeros((nt, 2))
        self.waveAmpTime[:, 0] = timeseries
        self._checkMarker()
        w = _col(self.omega)
        amp = _col(self.amplitude)
        ph = np.asarray(self.phase, float).reshape(len(w), -1)
        # tmp = sqrt(amplitude.*df*spread) == sqrt((amplitude.*df) * spread)  (outer product)
        adf = amp * (_col(df) if np.size(df) > 1 else float(np.asarray(df).ravel()[0]))
        tmp = np.sqrt(adf[:, None] * self.spread[None, :])
        if ph.shape[1] != tmp.shape[1]:  # 'Imported' random phase has one column
            ph = np.broadcast_to(ph, tmp.shape)
        self.waveAmpTime[:, 1] = r * _sum_cos(timeseries, w, (ph,), tmp)
        if not _isempty(self.marker.location):
            loc = self.marker.location
            self.waveAmpTimeViz = np.zeros((nt, loc.shape[0] + 1))
            self.waveAmpTimeViz[:, 0] = timeseries
            k = _col(self.wavenumber)
            for j, kx in enumerate(self._markerPhaseTerm(k, self.direction)):
                self.waveAmpTimeViz[:, j + 1] = r * _sum_cos(timeseries, w, (kx, ph), tmp)

    def _waveElevFullDir(self, rampTime, timeseries, df):
        timeseries = np.asarray(timeseries, float).ravel()
        r = _ramp(timeseries, rampTime)
        nt = len(timeseries)
        self.waveAmpTime = np.zeros((nt, 2))
        self.waveAmpTime[:, 0] = timeseries
        self._checkMarker()
        w = _col(self.omega)
        tmp = np.sqrt(np.asarray(self.amplitude, float) * _col(df)[:, None] * _col(self.dTheta)[None, :])
        ph = np.asarray(self.phase, float)
        self.waveAmpTime[:, 1] = r * _sum_cos(timeseries, w, (ph,), tmp)
        if not _isempty(self.marker.location):
            loc = self.marker.location
            self.waveAmpTimeViz = np.zeros((nt, loc.shape[0] + 1))
            self.waveAmpTimeViz[:, 0] = timeseries
            k = _col(self.wavenumber)
            dirs = _col(self.fullDirectionalSpectrum.directions)
            for j, kx in enumerate(self._markerPhaseTerm(k, dirs)):
                self.waveAmpTimeViz[:, j + 1] = r * _sum_cos(timeseries, w, (kx, ph), tmp)

    def _waveElevUser(self, rampTime, maxIt, data, time):
        time = np.asarray(time, float).ravel()
        r = _ramp(time, rampTime)
        if maxIt is not None and len(time) != int(maxIt) + 1:
            raise ValueError("len(time) must equal maxIt+1 for elevationImport (as in WEC-Sim)")
        self.waveAmpTime = np.zeros((len(time), 2))
        self.waveAmpTime[:, 0] = time
        self.waveAmpTime[:, 1] = r * _interp1_linear(data[:, 0], data[:, 1], time)
        if not _isempty(self.marker.location):
            warnings.warn("Cannot use wave gauges or visualization markers with eta import. Gauges and markers removed.")
            self.marker.location = None

    def _printWaveSpectrumType(self):
        if self.spectrumType == "JS":
            print("\tSpectrum Type                        = JONSWAP ")
        elif self.spectrumType == "PM":
            print("\tSpectrum Type                        = Pierson-Moskowitz  ")
        elif self.spectrumType == "spectrumImport":
            print("\tSpectrum Type                        = Imported Spectrum ")

    def __repr__(self) -> str:
        return f"waveClass({self.type!r})"


# ---------------------------------------------------------------------------------------
# plotting (MATLAB methods accept waveClass arrays -> here lists)
# ---------------------------------------------------------------------------------------
def plotElevation(waves, rampTime=None, ax=None):
    """Sum and plot ``waveAmpTime`` of one or more waves (``waveClass.plotElevation``)."""
    import matplotlib.pyplot as plt

    waves = list(waves) if isinstance(waves, (list, tuple)) else [waves]
    s = np.zeros(waves[0].waveAmpTime.shape[0])
    for w in waves:
        s = s + w.waveAmpTime[:, 1]
    if ax is None:
        fig, ax = plt.subplots()
    else:
        fig = ax.figure
    ax.plot(waves[0].waveAmpTime[:, 0], s)
    ax.set_title("Wave Surfave Elevation")
    if rampTime is not None:
        y = waves[0].waveAmpTime[:, 1]
        ax.plot([rampTime, rampTime], [1.5 * np.min(y), 1.5 * np.max(y)], color="k")
        ax.set_title(f"Wave Surface Elevation, Ramp Time {rampTime:g} (s)")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Elevation (m)")
    return fig


def plotSpectrum(waves, ax=None):
    """Plot spectra and peak frequency of one or more waves (``waveClass.plotSpectrum``)."""
    import matplotlib.pyplot as plt

    waves = list(waves) if isinstance(waves, (list, tuple)) else [waves]
    if ax is None:
        fig, ax = plt.subplots()
    else:
        fig = ax.figure
    for i, w in enumerate(waves, start=1):
        S = np.asarray(w.spectrum, float)
        S = S.sum(axis=1) if S.ndim == 2 else S
        I = int(np.argmax(np.abs(S)))
        wp = w.omega[I]
        ax.plot(w.omega, S, "s-", label=f"waves({i}) spectrum")
        ax.plot([wp, wp], [0, np.abs(S[I])], "--", label=f"waves({i}) peak period")
    ax.legend()
    ax.set_xlim(0, np.max(waves[0].omega))
    ax.set_xlabel("Frequency (rad/s)")
    ax.set_ylabel("Spectrum (m^2-s/rad)")
    ax.set_title("Wave Spectra")
    return fig
