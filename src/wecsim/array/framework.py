r"""Row-by-row coupling of pywecsim and SWAN for WEC arrays (after Zou et al., 2024).

The three array models of Zou et al. (*Renew. Energy* 229:120719, Table 4):

``low``
    No array effect: every device sees the undisturbed incident sea.
``mid``
    Wave attenuation only: a device directly behind another sees the incident spectrum
    multiplied by :math:`K_t^2(f,\theta)` of the device in front (no propagation/recovery).
``high``
    The disturbed wave field is propagated with SWAN: the devices of row 1 are simulated in the
    time domain, converted to SWAN obstacles with :math:`K_t(f,\theta)` from their intercepted
    power, SWAN propagates the disturbed spectrum to row 2, and so on.

All devices of a run share one random-phase realisation, shifted by each device's position
(:math:`\phi - k(x\cos\theta + y\sin\theta)`, Zou et al. Eq. 3), so the array power time series
contains the phase differences that produce power smoothing.

Power quality metrics (Zou et al. Eqs. 28-29): peak-to-average ratio, average power gradient,
coefficient of variation and the q-factor.
"""
from __future__ import annotations

import os
import tempfile
import time as _time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from . import spectral as sp
from .swan import (SwanBoundary, SwanCase, SwanGrid, SwanObstacle, SwanSpectralGrid,
                   effective_width, obstacle_line, on_grid_line, snap_obstacle,
                   width_corrected_kt)

__all__ = ["DirectionalSpectrum", "Device", "DeviceRun", "ArrayStudy", "ArrayResult",
           "power_quality", "pm_spectrum", "jonswap_spectrum", "make_multidirectional_h5"]


# ---------------------------------------------------------------------------------------------
# spectra
# ---------------------------------------------------------------------------------------------
def pm_spectrum(f, hs, tp):
    """Pierson-Moskowitz variance density [m²/Hz] (Zou et al. Eq. 5 written in Hz)."""
    f = np.asarray(f, float)
    fp = 1.0 / tp
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        S = 5.0 / 16.0 * hs ** 2 * fp ** 4 * f ** -5.0 * np.exp(-1.25 * (fp / f) ** 4)
    return np.where(f > 0, S, 0.0)


def jonswap_spectrum(f, hs, tp, gamma=3.3):
    """JONSWAP variance density [m²/Hz], rescaled to the requested ``hs``."""
    f = np.asarray(f, float)
    fp = 1.0 / tp
    sig = np.where(f <= fp, 0.07, 0.09)
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        r = np.exp(-((f - fp) ** 2) / (2 * sig ** 2 * fp ** 2))
    S = pm_spectrum(f, hs, tp) * gamma ** r
    ff = np.linspace(fp / 10, fp * 10, 20000)
    m0 = np.trapezoid(pm_spectrum(ff, hs, tp) * gamma ** np.exp(-((ff - fp) ** 2) /
                      (2 * np.where(ff <= fp, 0.07, 0.09) ** 2 * fp ** 2)), ff)
    return S * (hs ** 2 / 16) / m0


@dataclass
class DirectionalSpectrum:
    """A discretised directional variance spectrum ``S(f, theta)`` [m²/Hz/rad].

    ``f`` [Hz] (nf,), ``theta`` [deg, travel-to, CCW from +x] (nd,), ``S`` (nf, nd).
    """
    f: np.ndarray
    theta: np.ndarray
    S: np.ndarray

    @property
    def df(self):
        return np.gradient(self.f) if self.f.size > 1 else np.ones(1)

    @property
    def dtheta(self):
        """Direction bin widths [rad] (uniform grids; full circle if one direction)."""
        if self.theta.size == 1:
            return np.array([1.0])
        return np.deg2rad(np.abs(np.gradient(self.theta)))

    @property
    def omni(self):
        """1-D spectrum [m²/Hz]."""
        return (self.S * self.dtheta[None, :]).sum(axis=1)

    @property
    def hs(self) -> float:
        return float(4 * np.sqrt(np.sum(self.S * self.df[:, None] * self.dtheta[None, :])))

    @property
    def mean_direction(self) -> float:
        w = (self.S * self.df[:, None] * self.dtheta[None, :]).sum(axis=0)
        a = np.deg2rad(self.theta)
        return float(np.rad2deg(np.arctan2((w * np.sin(a)).sum(), (w * np.cos(a)).sum())))

    @classmethod
    def parametric(cls, hs, tp, direction=0.0, spread_power=2.0, shape="PM", gamma=3.3,
                   f=None, theta=None):
        """PM/JONSWAP spectrum with ``cos^s`` spreading about ``direction``."""
        f = np.linspace(0.02, 0.5, 200) if f is None else np.asarray(f, float)
        theta = np.arange(-87.5, 90, 5.0) + direction if theta is None else np.asarray(theta, float)
        S1 = pm_spectrum(f, hs, tp) if shape.upper() == "PM" else jonswap_spectrum(f, hs, tp, gamma)
        if theta.size == 1:
            D = np.ones(1)
        else:
            D = sp.cos2_spreading(theta, direction, spread_power)
            D = D / np.sum(D * np.deg2rad(np.abs(np.gradient(theta))))
        return cls(f, theta, S1[:, None] * D[None, :])

    @classmethod
    def from_swan(cls, result, name: str, index: int = 0):
        f, th, S = result.spectrum(name, index)
        return cls(np.asarray(f), np.asarray(th), np.nan_to_num(np.asarray(S)))

    def resample(self, f=None, theta=None) -> "DirectionalSpectrum":
        """Linear interpolation onto new frequencies/directions (directions wrap at 360°)."""
        f = self.f if f is None else np.asarray(f, float)
        theta = self.theta if theta is None else np.asarray(theta, float)
        S1 = np.array([np.interp(f, self.f, self.S[:, j], left=0, right=0) for j in range(self.theta.size)]).T
        if theta is self.theta:
            return DirectionalSpectrum(f, theta, S1)
        src = np.mod(self.theta, 360)
        o = np.argsort(src)
        src = src[o]
        S1 = S1[:, o]
        srcx = np.concatenate([src - 360, src, src + 360])
        S3 = np.concatenate([S1, S1, S1], axis=1)
        out = np.array([np.interp(np.mod(theta, 360), srcx, S3[i]) for i in range(f.size)])
        return DirectionalSpectrum(f, theta, out)

    def flux(self, fc, depth=np.inf, rho=1025.0, g=9.81, theta_bins=None):
        """Energy flux per bin of the SWAN frequency centres ``fc`` and per direction [W/m],
        shape (nbin, nd)."""
        St = self.S * self.dtheta[None, :]
        return sp.incident_power_flux(fc, self.f, St, depth, rho, g)

    def attenuate(self, kt) -> "DirectionalSpectrum":
        """``S * kt**2`` (``kt`` broadcastable to (nf, nd))."""
        return DirectionalSpectrum(self.f, self.theta, self.S * np.asarray(kt, float) ** 2)

    def write_fulldir_mat(self, path) -> Path:
        """Write a WEC-Sim ``spectrumImportFullDir`` .mat (frequencies [Hz], directions [deg],
        spectrum [m²/Hz], spread [1/rad])."""
        import scipy.io as sio

        om = self.omni
        with np.errstate(divide="ignore", invalid="ignore"):
            spread = np.where(om[:, None] > 0, self.S / om[:, None], 1.0 / (self.dtheta.sum()))
        sio.savemat(str(path), dict(frequencies=self.f[:, None], directions=self.theta[None, :],
                                    spectrum=om[:, None], spread=spread))
        return Path(path)

    def single_summation(self, quantiles) -> "DirectionalSpectrum":
        """One direction per frequency ("single-summation" discretisation).

        For frequency ``k`` the direction bin is the ``quantiles[k]`` quantile of
        ``S(f_k, theta)``, and it carries the full omnidirectional density, so every frequency
        component is a single plane wave.  Unlike the double summation (all directions at every
        frequency), this gives a spatially homogeneous, ergodic sea: with frequencies on the FFT
        grid of the record, the mean energy is the same at every location.  Sharing the
        ``quantiles`` (and phases) between devices keeps their wave fields coherent.
        """
        u = np.asarray(quantiles, float).ravel()
        if u.size != self.f.size:
            raise ValueError("need one quantile per frequency")
        dth = self.dtheta
        W = self.S * dth[None, :]
        cdf = np.cumsum(W, axis=1)
        tot = cdf[:, -1]
        S = np.zeros_like(self.S)
        for k in range(self.f.size):
            if tot[k] <= 0:
                continue
            j = min(int(np.searchsorted(cdf[k] / tot[k], u[k], side="right")), self.theta.size - 1)
            S[k, j] = tot[k] / dth[j]
        return DirectionalSpectrum(self.f, self.theta, S)

    def to_waves(self, path, phase=None):
        """A pywecsim ``waveClass('spectrumImportFullDir')`` for this spectrum."""
        from ..waves import waveClass

        self.write_fulldir_mat(path)
        w = waveClass("spectrumImportFullDir")
        w.spectrumFile = str(path)
        w.fullDirIncludeDTheta = True       # physical scaling (see waveClass docs)
        if phase is not None:
            w.phase = phase
        return w


def make_multidirectional_h5(src_h5, out_h5, directions=None):
    """Write a copy of a BEMIO ``.h5`` with excitation at ``directions`` (default -180..180 in
    5° steps) generated by axisymmetric rotation (see :func:`wecsim.bemio.rotate_axisymmetric`)."""
    from ..bemio.h5io import read_h5_to_struct, write_bemio_h5
    from ..bemio.symmetry import rotate_axisymmetric
    import contextlib
    import io

    directions = np.arange(-180, 180.1, 5.0) if directions is None else directions
    with contextlib.redirect_stdout(io.StringIO()):
        h = read_h5_to_struct(src_h5)
        h = rotate_axisymmetric(h, directions)
        write_bemio_h5(h, out_h5)
    return Path(out_h5)


# ---------------------------------------------------------------------------------------------
# devices
# ---------------------------------------------------------------------------------------------
@dataclass
class DeviceRun:
    """One time-domain simulation of one device."""
    position: tuple
    spectrum: DirectionalSpectrum
    output: object
    intercepted: sp.InterceptedPower
    time: np.ndarray
    power: np.ndarray          # absorbed PTO power time series [W] (positive = absorbed)
    window: np.ndarray         # boolean mask of the analysis window
    wall_time: float = 0.0
    rho: float = 1000.0        # water density of the device simulation [kg/m^3]

    @property
    def mean_power(self) -> float:
        return float(np.mean(self.power[self.window]))


@dataclass
class Device:
    """A WEC type for array studies.

    ``builder(waves) -> dict`` returns the keyword arguments of :func:`wecsim.wecSim` (``simu``,
    ``body``, ``constraint``, ``pto``, ``mooring``, ``plugins`` ...) for the given ``waves``; the
    hydrodynamic data must contain the wave headings in the directional spectra (see
    :func:`make_multidirectional_h5`).  ``width`` is the SWAN obstacle length [m] (the device's
    cross-wave width, used for the relative capture width).
    """
    builder: Callable
    width: float
    name: str = "wec"
    ptos: object = "all"
    drag: object = "all"
    mooring: object = "all"
    #: simulation timing (overrides the builder's ``simu``): ramp, analysis window and step.
    #: Wave components are placed on the analysis window's FFT frequencies (k / analysis_time),
    #: so the frequency-resolved intercepted power is exact per component (no leakage).
    ramp_time: float = 100.0
    analysis_time: float = 600.0
    dt: float = 0.1

    def simulate(self, spectrum: DirectionalSpectrum, position=(0.0, 0.0), base_phase=None,
                 depth=np.inf, g=9.81, workdir=None, quantiles=None, phase=None) -> DeviceRun:
        """Run the device in ``spectrum`` at ``position``.  ``base_phase`` (nf, nd) are the
        phases at the origin (shifted by ``-k.x``); ``quantiles`` (nf,) select one direction per
        frequency (:meth:`DirectionalSpectrum.single_summation`), else all directions are used.
        ``phase`` (nf, nd), if given, are the phases to use as they are (already referred to
        ``position``); it overrides ``base_phase``."""
        from ..run import wecSim

        wd = Path(workdir or tempfile.mkdtemp(prefix="pywecsim_dev_"))
        wd.mkdir(parents=True, exist_ok=True)
        if phase is not None:
            phase = np.asarray(phase, float)
        elif base_phase is not None:
            k = sp.wavenumber(2 * np.pi * spectrum.f, depth, g)
            a = np.deg2rad(spectrum.theta)
            x, y = position
            phase = base_phase - k[:, None] * (x * np.cos(a)[None, :] + y * np.sin(a)[None, :])
        tag = f"{self.name}_{position[0]:.1f}_{position[1]:.1f}".replace("-", "m")
        wave_spec = spectrum.single_summation(quantiles) if quantiles is not None else spectrum
        waves = wave_spec.to_waves(wd / f"spec_{tag}.mat", phase=phase)
        kw = self.builder(waves)
        kw.setdefault("waves", waves)
        simu = kw["simu"]
        simu.rampTime = self.ramp_time
        simu.endTime = self.ramp_time + self.analysis_time
        simu.dt = self.dt
        t0 = _time.time()
        out = wecSim(**kw)
        wall = _time.time() - t0
        t = np.asarray(out.ptos[0].time if out.ptos else out.bodies[0].time).ravel()
        t_start = float(self.ramp_time)
        t_end = t_start + self.analysis_time - 0.5 * self.dt        # half-open window
        win = (t >= t_start - 1e-9) & (t <= t_end)
        P = np.zeros_like(t)
        sel = range(len(out.ptos)) if self.ptos == "all" else (self.ptos or [])
        for i in sel:
            P += -np.sum(np.asarray(out.ptos[i].powerInternalMechanics, float), axis=1)
        icp = sp.intercepted_power(out, ptos=self.ptos, drag=self.drag, mooring=self.mooring,
                                   t_start=t_start, t_end=t_end)
        rho = float(getattr(simu, "rho", 1000.0))
        return DeviceRun(tuple(position), spectrum, out, icp, t, P, win, wall, rho)


# ---------------------------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------------------------
def power_quality(t, P) -> dict:
    """Zou et al. Eq. 28: peak-to-average ratio, average power gradient [W/s], coefficient of
    variation (all over the samples given)."""
    t = np.asarray(t, float)
    P = np.asarray(P, float)
    mean = float(np.mean(P))
    return dict(mean=mean,
                P2A=float(np.max(np.abs(P)) / mean) if mean else np.nan,
                APG=float(np.mean(np.abs(np.gradient(P, t)))),
                CoV=float(np.std(P) / mean) if mean else np.nan)


# ---------------------------------------------------------------------------------------------
# the array study
# ---------------------------------------------------------------------------------------------
@dataclass
class ArrayResult:
    model: str
    runs: list
    spectra: list
    obstacles: list = field(default_factory=list)
    swan: object = None            # final SWAN result with all obstacles (high fidelity)
    swan_free: object = None       # SWAN result without obstacles
    kt: list = field(default_factory=list)
    wall_time: float = 0.0

    @property
    def device_power(self) -> np.ndarray:
        return np.array([r.mean_power for r in self.runs])

    @property
    def array_power(self) -> float:
        return float(self.device_power.sum())

    def array_power_series(self):
        r0 = self.runs[0]
        P = np.sum([r.power for r in self.runs], axis=0)
        return r0.time[r0.window], P[r0.window]

    def quality(self) -> dict:
        return power_quality(*self.array_power_series())

    def disturbance(self):
        """Percentage reduction of Hs relative to the obstacle-free SWAN run (x, y, %)."""
        if self.swan is None or self.swan_free is None:
            raise ValueError("disturbance map needs the high-fidelity model")
        with np.errstate(divide="ignore", invalid="ignore"):
            d = 100.0 * (1 - self.swan.hs / self.swan_free.hs)
        return self.swan.case.grid.x, self.swan.case.grid.y, d


@dataclass
class ArrayStudy:
    """A WEC array in one sea state, evaluated with the low/mid/high-fidelity models.

    Parameters
    ----------
    device : Device
    positions : (N, 2) device positions [m] (SWAN/global frame).
    hs, tp, direction, spread_power, shape : incident sea state (``direction`` travel-to, deg).
    depth : uniform water depth [m] for SWAN and wave kinematics.
    grid : SwanGrid (default: a domain around the array, ``dx`` = 10 m).
    spectral : SwanSpectralGrid.
    device_frequencies : frequencies [Hz] for the time-domain wave components (default: the
        FFT frequencies ``k / device.analysis_time`` in [0.03, 0.5] Hz).
    device_directions : directions [deg] for the time-domain components (default: SWAN
        direction centres within ±90° of the mean direction).
    kt_method : ``'proportional'`` or ``'cos2'`` (see :func:`wecsim.array.spectral.transmission_2d`).
    energy_conserving : bool
        Default True: Kt is normalised by the flux *crossing* the obstacle line and corrected for
        SWAN's discretised obstacle width, so that SWAN removes exactly the intercepted power
        (verified in ``tests/test_array_swan.py``).  False reproduces the Luczko/Zou convention
        (omnidirectional flux, nominal width).
    directional_method : ``'single'`` (default) gives each wave frequency one direction drawn
        from the directional distribution (homogeneous sea: the mean energy is the same at every
        device); ``'double'`` uses every direction at every frequency, which produces a fixed
        spatial interference pattern -- device mean powers in the *same* undisturbed sea then
        differ by tens of percent depending on position.
    seed : random-phase seed shared by all devices.
    rho : water density for SWAN [kg/m^3]. The incident flux used for ``Kt`` always uses the
        density of the device simulation (``simu.rho``, 1000 in WEC-Sim's examples), so that the
        relative capture width compares powers computed with the same density.
    dx : grid spacing of the automatic SWAN grid [m]; default one tenth of the peak wavelength.
        SWAN's phase-decoupled diffraction becomes unstable on grids much finer than the
        wavelength (we observed Hs blowing up to tens of metres for Tp = 16 s at dx = 10-20 m,
        stable for dx between L/12 and L/6).  The grid is offset so that devices sit mid-cell
        (obstacles on grid lines are ambiguous in SWAN).
    """
    device: Device
    positions: np.ndarray
    hs: float
    tp: float
    direction: float = 0.0
    spread_power: float = 2.0
    shape: str = "PM"
    depth: float = 70.0
    grid: SwanGrid | None = None
    spectral: SwanSpectralGrid = field(default_factory=lambda: SwanSpectralGrid(0.03, 0.5, 36, 72))
    device_frequencies: np.ndarray | None = None
    device_directions: np.ndarray | None = None
    kt_method: str = "proportional"
    energy_conserving: bool = True
    directional_method: str = "single"
    seed: int = 1
    dx: float | None = None
    rho: float | None = None
    g: float = 9.81
    row_tol: float = 1.0
    workdir: str | None = None
    swan_options: dict = field(default_factory=dict)
    verbose: bool = True

    def __post_init__(self):
        self.positions = np.atleast_2d(np.asarray(self.positions, float))
        if self.dx is None:
            Lp = 2 * np.pi / sp.wavenumber(2 * np.pi / self.tp, self.depth, self.g)[0]
            self.dx = float(Lp / 10.0)
        if self.grid is None:
            dx = float(self.dx)
            pmin = self.positions.min(axis=0)
            pmax = self.positions.max(axis=0)
            nlo = np.ceil(300.0 / dx)
            lo = pmin - (nlo + 0.5) * dx                     # devices at cell centres
            hi = pmax + 600.0
            nx = int(np.ceil((hi[0] - lo[0]) / dx))
            ny = int(np.ceil((hi[1] - lo[1]) / dx))
            self.grid = SwanGrid(float(lo[0]), float(lo[1]), nx * dx, ny * dx, nx, ny)
        if self.device_frequencies is None:
            T = float(self.device.analysis_time)
            self.device_frequencies = np.arange(np.ceil(0.03 * T), np.floor(0.5 * T) + 1) / T
        if self.device_directions is None:
            th = self.spectral.directions
            d = (th - self.direction + 180) % 360 - 180
            m = np.abs(d) < 90
            self.device_directions = np.sort(self.direction + d[m])
        self.workdir = Path(self.workdir or tempfile.mkdtemp(prefix="pywecsim_array_"))
        self.workdir.mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng(self.seed)
        self.base_phase = 2 * np.pi * rng.random((len(self.device_frequencies), len(self.device_directions)))
        self.base_quantiles = rng.random(len(self.device_frequencies))
        # single summation: the direction each frequency takes in the *incident* sea; it fixes
        # the phase of that frequency at every position, also when a disturbed spectrum maps
        # the same quantile to another direction (paired realisations across models)
        inc = self.incident().single_summation(self.base_quantiles)
        self.reference_direction = np.array([self.device_directions[int(np.argmax(row))] if row.max() > 0
                                             else self.direction for row in inc.S])
        self._jref = np.array([int(np.argmax(row)) for row in inc.S])
        self._cache: dict = {}

    # ---------------------------------------------------------------------------------------
    @property
    def rows(self) -> list:
        """Device indices grouped into rows along the wave direction (upwave first)."""
        a = np.deg2rad(self.direction)
        s = self.positions @ np.array([np.cos(a), np.sin(a)])
        order = np.argsort(s, kind="stable")
        rows, cur, ref = [], [], None
        for i in order:
            if ref is None or abs(s[i] - ref) <= self.row_tol:
                cur.append(int(i)); ref = s[i] if ref is None else ref
            else:
                rows.append(cur); cur = [int(i)]; ref = s[i]
        rows.append(cur)
        return rows

    def incident(self) -> DirectionalSpectrum:
        return DirectionalSpectrum.parametric(self.hs, self.tp, self.direction, self.spread_power,
                                              self.shape, f=self.device_frequencies,
                                              theta=self.device_directions)

    def _log(self, msg):
        if self.verbose:
            print(f"[array] {msg}", flush=True)

    def _swan_case(self, obstacles, points=None) -> SwanCase:
        b = SwanBoundary(hs=self.hs, period=self.tp, direction=self.direction,
                         spread_power=self.spread_power, shape=self.shape)
        return SwanCase(self.grid, self.spectral, depth=self.depth, boundary=b,
                        obstacles=list(obstacles), points=points or {},
                        rho=1025.0 if self.rho is None else self.rho, g=self.g,
                        **self.swan_options)

    def _phase(self, i):
        """Phases (nf, nd) at device ``i``.  Single summation: one phase per frequency, that of
        the incident-sea component (``reference_direction``) propagated to the device, assigned
        to every direction bin, so the realisation at a device does not depend on which direction
        a (disturbed) spectrum assigns to the frequency.  Double summation: ``base_phase``
        shifted by ``-k.x`` per direction."""
        x, y = self.positions[i]
        k = sp.wavenumber(2 * np.pi * self.device_frequencies, self.depth, self.g)
        if self.directional_method == "single":
            a = np.deg2rad(self.reference_direction)
            ph = self.base_phase[np.arange(len(k)), self._jref] - k * (x * np.cos(a) + y * np.sin(a))
            return np.repeat(ph[:, None], len(self.device_directions), axis=1)
        a = np.deg2rad(self.device_directions)
        return self.base_phase - k[:, None] * (x * np.cos(a)[None, :] + y * np.sin(a)[None, :])

    def _simulate(self, i, spec: DirectionalSpectrum) -> DeviceRun:
        spec = spec.resample(self.device_frequencies, self.device_directions)
        q = self.base_quantiles if self.directional_method == "single" else None
        run = self.device.simulate(spec, tuple(self.positions[i]), None, self.depth,
                                   self.g, workdir=self.workdir / "devices", quantiles=q,
                                   phase=self._phase(i))
        self._log(f"device {i} at {tuple(self.positions[i])}: Hs_in = {spec.hs:.2f} m, "
                  f"P = {run.mean_power / 1e3:.1f} kW, P_icp = {run.intercepted.total_mean / 1e3:.1f} kW "
                  f"({run.wall_time:.1f} s)")
        return run

    def transmission(self, run: DeviceRun, crossing: bool | None = None):
        """``Kt(f, theta)`` on the SWAN grid for a device run (shape (msc+1, ndir)).

        ``crossing`` (default: ``energy_conserving``) normalises by the flux crossing a line
        obstacle (for SWAN); ``False`` by the omnidirectional flux, which is right when the whole
        spectrum is multiplied by ``Kt**2`` (the mid-fidelity model)."""
        crossing = self.energy_conserving if crossing is None else crossing
        fc = self.spectral.frequencies
        th = self.spectral.directions
        P = run.intercepted.binned(fc)
        if not np.all(np.isfinite(P)):
            raise RuntimeError(f"device at {run.position}: the time-domain simulation diverged "
                               "(non-finite intercepted power); check the hydrodynamic data "
                               "(e.g. negative radiation damping) and the time step")
        # incident flux per SWAN frequency bin and SWAN direction bin: the device directions are
        # (by construction) a subset of the SWAN direction centres
        Jdev = run.spectrum.flux(fc, self.depth, run.rho, self.g)        # (nfc, nd_dev)
        J = np.zeros((fc.size, th.size))
        for jd, td in enumerate(run.spectrum.theta):
            k = int(np.argmin(np.abs((th - td + 180) % 360 - 180)))
            J[:, k] += Jdev[:, jd]
        return sp.transmission_2d(P, J, self.device.width, th, method=self.kt_method,
                                  theta_p_deg=self.direction,
                                  normal_deg=self.direction if crossing else None)

    def obstacle(self, i, kt) -> SwanObstacle:
        """SWAN obstacle for device ``i`` (width-corrected when ``energy_conserving``)."""
        line = obstacle_line(*self.positions[i], self.device.width, self.direction)
        if self.energy_conserving:
            line = snap_obstacle(self.grid, line)
            if on_grid_line(self.grid, line):
                raise ValueError(f"device {i} lies on a SWAN grid line; offset the grid by half a cell")
            weff = effective_width(self.grid, line)
            kt = width_corrected_kt(kt, self.device.width, weff)
        return SwanObstacle(line, kt, name=f"wec{i}")

    # ---------------------------------------------------------------------------------------
    def run_low(self) -> ArrayResult:
        if "low" in self._cache:
            return self._cache["low"]
        t0 = _time.time()
        inc = self.incident()
        runs = [self._simulate(i, inc) for i in range(len(self.positions))]
        self._cache["low"] = ArrayResult("low", runs, [inc] * len(runs), wall_time=_time.time() - t0)
        return self._cache["low"]

    def isolated(self) -> DeviceRun:
        """Single device at the origin of the phase field in the incident sea (q-factor ref.)."""
        if "isolated" not in self._cache:
            self._cache["isolated"] = self._simulate(int(self.rows[0][0]), self.incident())
        return self._cache["isolated"]

    def run_mid(self) -> ArrayResult:
        """Attenuation only: each device sees the incident spectrum attenuated by the Kt² of
        the devices directly upwave of it (within half a device width across the wave)."""
        t0 = _time.time()
        inc = self.incident()
        a = np.deg2rad(self.direction)
        e_cross = np.array([-np.sin(a), np.cos(a)])
        n = len(self.positions)
        runs: list = [None] * n
        spectra: list = [None] * n
        kts: list = [None] * n
        th_dev = self.device_directions
        fc = self.spectral.frequencies
        rows = self.rows
        for r, row in enumerate(rows):
            for i in row:
                spec = inc
                for r_prev in rows[:r]:
                    for j in r_prev:
                        if abs((self.positions[i] - self.positions[j]) @ e_cross) < 0.5 * self.device.width:
                            kt = kts[j]                     # (nfc, ndir_swan) -> device grid
                            kt_dev = DirectionalSpectrum(fc, self.spectral.directions, kt).resample(
                                spec.f, th_dev).S
                            spec = spec.attenuate(np.clip(kt_dev, 0, 1))
                spectra[i] = spec
                runs[i] = self._simulate(i, spec)
                kts[i] = self.transmission(runs[i], crossing=False)   # spectrum attenuation
        return ArrayResult("mid", runs, spectra, kt=kts, wall_time=_time.time() - t0)

    def run_high(self) -> ArrayResult:
        """SWAN-coupled model (row by row)."""
        t0 = _time.time()
        n = len(self.positions)
        runs: list = [None] * n
        spectra: list = [None] * n
        kts: list = [None] * n
        obstacles: list = []
        pts = {"dev": self.positions}
        free = self._swan_case([], pts).run(self.workdir / "swan_free", keep=True)
        hs_free = free.tables["dev"][:, 2]
        if not np.all(np.abs(hs_free / self.hs - 1) < 0.05):
            raise RuntimeError(f"SWAN obstacle-free run gives Hs {np.round(hs_free, 3)} at the devices "
                               f"for an incident Hs of {self.hs}: the SWAN solution is not converged "
                               f"or unstable (grid dx = {self.grid.dx:.1f} m; SWAN diffraction needs "
                               f"dx of order L/10)")
        hs_max = float(np.nanmax(free.hs))
        if hs_max > 1.2 * self.hs:
            raise RuntimeError(f"SWAN obstacle-free run reaches Hs = {hs_max:.2f} m somewhere in the "
                               f"domain for an incident Hs of {self.hs}: SWAN's diffraction is "
                               f"unstable on this grid (dx = {self.grid.dx:.1f} m; use dx ~ L/10)")
        self._log(f"SWAN (no obstacles): Hs at devices {np.round(free.tables['dev'][:, 2], 3)}")
        current = free
        for r, row in enumerate(self.rows):
            if r > 0:
                current = self._swan_case(obstacles, pts).run(self.workdir / f"swan_row{r}", keep=True)
                self._log(f"SWAN row {r}: Hs at devices {np.round(current.tables['dev'][:, 2], 3)}")
            for i in row:
                spec = DirectionalSpectrum.from_swan(current, "dev", i)
                spectra[i] = spec
                runs[i] = self._simulate(i, spec)
                kts[i] = self.transmission(runs[i])
                obstacles.append(self.obstacle(i, kts[i]))
        final = self._swan_case(obstacles, pts).run(self.workdir / "swan_final", keep=True)
        return ArrayResult("high", runs, spectra, obstacles=obstacles, swan=final, swan_free=free,
                           kt=kts, wall_time=_time.time() - t0)

    def q_factor(self, result: ArrayResult, reference: str = "low") -> float:
        """Array power over the power of the same devices in isolation (Zou et al. Eq. 29).

        ``reference='low'`` (default) divides by the low-fidelity run -- every device in the
        undisturbed sea with *its own* position-shifted phases -- which removes the
        realisation-to-realisation scatter of finite records from the ratio.
        ``reference='isolated'`` uses ``N`` times one isolated device, as in the paper."""
        if reference == "low":
            return result.array_power / self.run_low().array_power
        return result.array_power / (len(self.positions) * self.isolated().mean_power)
