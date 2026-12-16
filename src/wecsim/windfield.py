"""Environmental wind field for wind loads on floating bodies (ProteusDS-style; pywecsim extension).

:class:`windFieldClass` describes a horizontally uniform wind with

* a **mean profile** ``U(z)`` (height ``z`` above the mean water level):

  - ``'uniform'``: ``U(z) = U_ref``
  - ``'log'``:     ``U(z) = U_ref ln(z/z0) / ln(z_ref/z0)``  (neutral logarithmic law; identical to
    ProteusDS Eq. 3.21 with kappa = (k_a / ln(H/z0))^2)
  - ``'power'``:   ``U(z) = U_ref (z/z_ref)^alpha``
  - ``'npd'``:     ``U(z) = U_ref (1 + C ln(z/10))``, ``C = 5.73e-2 sqrt(1 + 0.148 U_ref)``
    (Frøya/NPD 1-hour mean profile, DNV-RP-C205; requires ``refHeight = 10``)

* optional **turbulence** (gusts) as a single-point longitudinal time series at the reference height,
  synthesised by superposing ``nFreq`` random-phase harmonics with amplitudes
  ``sqrt(2 S(f_i) df)`` (the method ProteusDS uses for its wind spectra).  The gust is applied with the
  profile shape: ``U(z, t) = [U_ref + u'(t)] * U(z)/U_ref`` (ProteusDS Eqs. 3.21-3.23).  Spectra:

  - ``'kaimal'``: IEC 61400-1 Ed. 3 (2005), Annex B, longitudinal component:
    ``S(f) = 4 sigma^2 (L/U) / (1 + 6 f L/U)^(5/3)``, ``L = 8.1 Lambda``,
    ``Lambda = 0.7 min(z_ref, 60 m)``, ``sigma = I U_ref`` (Kaimal et al. 1972 spectral form,
    doi:10.1002/qj.49709841707).
  - ``'api'``: API RP 2A-WSD wind spectrum ``S(f) = sigma^2 / (f_p (1 + 1.5 f/f_p)^(5/3))``,
    ``f_p = 0.025 U_ref / z_ref``, ``sigma = I U_ref`` with ``I = 0.15 (z/20)^-0.125`` (z <= 20 m)
    or ``0.15 (z/20)^-0.275`` (z > 20 m) unless ``turbulenceIntensity`` is given.
  - ``'ochi-shin'``: Ochi & Shin (1988), as ProteusDS Eq. 3.15 (uses ``z0``).
  - ``'froya'``: Frøya/NPD spectrum (ProteusDS Eq. 3.19, DNV-RP-C205), ``U_ref`` = 1-hour mean at 10 m.
  - a callable ``S(f)`` [m^2/s^2/Hz].

  Frequencies are ``nFreq`` bins of width ``df`` on ``[fMin, fMax]`` with the component frequency
  drawn uniformly inside each bin (avoids exact periodicity, as ProteusDS) and phases uniform on
  ``[0, 2 pi)`` from ``numpy.random.default_rng(seed)``.

``direction`` [deg] is the direction the wind blows *towards*, measured like ``waves.direction``
(from +x towards +y).  ProteusDS' ``$WindHeading`` uses the same "towards" sense from north.

The wind velocity is ramped with ``simu.rampTime`` when used by the wind-load plugin (``ramp=True``).
"""
from __future__ import annotations

import math

import numpy as np

__all__ = ["windFieldClass", "kaimal_psd", "api_psd", "ochi_shin_psd", "froya_psd"]


# ------------------------------------------------------------------------------------------------
# spectra (one-sided, m^2/s^2/Hz)
# ------------------------------------------------------------------------------------------------
def kaimal_psd(f, U, sigma, z):
    """IEC 61400-1 Ed. 3 Kaimal longitudinal spectrum: 4 sigma^2 (L/U) / (1 + 6 f L/U)^(5/3)."""
    L = 8.1 * 0.7 * min(float(z), 60.0)
    a = L / U
    f = np.asarray(f, float)
    return 4 * sigma ** 2 * a / (1 + 6 * f * a) ** (5.0 / 3.0)


def api_intensity(z):
    """API RP 2A-WSD turbulence intensity I(z) (z in m)."""
    zs = 20.0
    return 0.15 * (z / zs) ** (-0.125) if z <= zs else 0.15 * (z / zs) ** (-0.275)


def api_psd(f, U, sigma, z):
    """API RP 2A-WSD spectrum sigma^2 / (f_p (1 + 1.5 f/f_p)^(5/3)), f_p = 0.025 U/z."""
    fp = 0.025 * U / z
    f = np.asarray(f, float)
    return sigma ** 2 / (fp * (1 + 1.5 * f / fp) ** (5.0 / 3.0))


def ochi_shin_psd(f, U10, z, z0):
    """Ochi & Shin (1988) spectrum as in the ProteusDS 2015 manual (Eqs. 3.15-3.18)."""
    kappa = (0.4 / math.log(10.0 / z0)) ** 2
    ustar2 = kappa * U10 ** 2
    Uz = U10 * math.log(z / z0) / math.log(10.0 / z0)
    f = np.asarray(f, float)
    fs = f * z / Uz
    with np.errstate(divide="ignore", invalid="ignore"):
        fsS = np.where(fs <= 0.003, 583 * fs,
                       np.where(fs <= 0.1, 420 * fs ** 0.70 / (1 + fs ** 0.35) ** 11.5,
                                838 * fs / (1 + fs ** 0.35) ** 11.5))
        S = np.where(f > 0, fsS * ustar2 / f, 0.0)
    return S


def froya_psd(f, U0, z):
    """Frøya/NPD spectrum (ProteusDS Eqs. 3.19-3.20; DNV-RP-C205); U0 = 1-hour mean at 10 m."""
    n = 0.468
    f = np.asarray(f, float)
    ft = 172 * f * (z / 10) ** (2.0 / 3.0) * (U0 / 10) ** (-0.75)
    return 320 * (U0 / 10) ** 2 * (z / 10) ** 0.45 / (1 + ft ** n) ** (5.0 / (3 * n))


# ------------------------------------------------------------------------------------------------
class windFieldClass:
    """Horizontally uniform wind field (mean profile + optional single-point turbulence).

    Example
    -------
    >>> wind = windFieldClass(speed=15.0, direction=30.0, profile='power', alpha=0.11,
    ...                       spectrum='kaimal', turbulenceIntensity=0.12, seed=3)
    >>> body.windLoad = {'wind': wind, 'cd': [1.2, 1.2, 1.2]}
    """

    PROFILES = ("uniform", "log", "power", "npd")
    SPECTRA = (None, "none", "kaimal", "api", "ochi-shin", "froya")

    def __init__(self, speed=0.0, direction=0.0, refHeight=10.0, profile="uniform", z0=0.001, alpha=0.11,
                 spectrum=None, turbulenceIntensity=None, nFreq=2000, fMin=0.001, fMax=1.0, seed=1,
                 rho=1.225, zMin=0.5, ramp=True):
        self.speed = float(speed)
        self.direction = float(direction)
        self.refHeight = float(refHeight)
        self.profile = str(profile).lower()
        self.z0 = float(z0)
        self.alpha = float(alpha)
        self.spectrum = spectrum.lower() if isinstance(spectrum, str) else spectrum
        self.turbulenceIntensity = turbulenceIntensity
        self.nFreq, self.fMin, self.fMax, self.seed = int(nFreq), float(fMin), float(fMax), seed
        self.rho = float(rho)
        self.zMin = float(zMin)
        self.ramp = bool(ramp)
        self._comp = None
        self.check()

    # ---------------------------------------------------------------------------------------
    def check(self):
        if self.profile not in self.PROFILES:
            raise ValueError(f"wind profile must be one of {self.PROFILES}")
        if not (callable(self.spectrum) or self.spectrum in self.SPECTRA):
            raise ValueError(f"wind spectrum must be one of {self.SPECTRA[2:]}, None or a callable S(f)")
        if self.profile == "log" and not (0 < self.z0 < self.refHeight):
            raise ValueError("log wind profile needs 0 < z0 < refHeight")
        if self.profile == "npd" and abs(self.refHeight - 10.0) > 1e-12:
            raise ValueError("the NPD wind profile is defined for refHeight = 10 m")
        if self.zMin <= 0:
            raise ValueError("zMin must be > 0")
        if self.turbulent and self.spectrum in ("kaimal",) and self.turbulenceIntensity is None:
            raise ValueError("Kaimal spectrum needs turbulenceIntensity")
        if self.turbulent and not (0 < self.fMin < self.fMax and self.nFreq > 0):
            raise ValueError("wind spectrum discretisation needs 0 < fMin < fMax and nFreq > 0")

    @property
    def turbulent(self):
        return self.spectrum not in (None, "none")

    @property
    def unit(self):
        b = np.deg2rad(self.direction)
        return np.array([np.cos(b), np.sin(b), 0.0])

    # ---------------------------------------------------------------------------------------
    def profile_factor(self, z):
        """U(z)/U_ref (z clipped to ``zMin``)."""
        z = np.maximum(np.asarray(z, float), self.zMin)
        zr = self.refHeight
        p = self.profile
        if p == "uniform":
            return np.ones_like(z)
        if p == "log":
            return np.log(z / self.z0) / math.log(zr / self.z0)
        if p == "power":
            return (z / zr) ** self.alpha
        C = 5.73e-2 * math.sqrt(1 + 0.148 * self.speed)
        return 1 + C * np.log(z / 10.0)

    def mean_speed(self, z):
        """Mean wind speed U(z) [m/s]."""
        return self.speed * self.profile_factor(z)

    @property
    def sigma(self):
        """Standard deviation of the longitudinal turbulence at the reference height (Kaimal/API)."""
        I = self.turbulenceIntensity
        if I is None and self.spectrum == "api":
            I = api_intensity(self.refHeight)
        return None if I is None else float(I) * self.speed

    def psd(self, f):
        """One-sided target spectrum S(f) [m^2/s^2/Hz] of u'(t) at the reference height."""
        U, z, s = self.speed, self.refHeight, self.spectrum
        if callable(s):
            return np.asarray(s(np.asarray(f, float)), float)
        if s == "kaimal":
            return kaimal_psd(f, U, self.sigma, z)
        if s == "api":
            return api_psd(f, U, self.sigma, z)
        if s == "ochi-shin":
            return ochi_shin_psd(f, U, z, self.z0)
        if s == "froya":
            return froya_psd(f, U, z)
        return np.zeros_like(np.asarray(f, float))

    # ---------------------------------------------------------------------------------------
    def setup(self):
        """Draw the random frequencies/phases of the turbulence components (idempotent)."""
        if not self.turbulent:
            self._comp = (np.zeros(0), np.zeros(0), np.zeros(0))
            return self
        rng = np.random.default_rng(self.seed)
        df = (self.fMax - self.fMin) / self.nFreq
        f = self.fMin + (np.arange(self.nFreq) + rng.random(self.nFreq)) * df
        ph = 2 * np.pi * rng.random(self.nFreq)
        amp = np.sqrt(2 * self.psd(f) * df)
        self._comp = (2 * np.pi * f, amp, ph)
        self.df = df
        return self

    @property
    def components(self):
        if self._comp is None:
            self.setup()
        return self._comp

    def band_variance(self):
        """Variance of the synthesised gust (sum of a_i^2/2)."""
        _, a, _ = self.components
        return float(0.5 * np.sum(a * a))

    def gust(self, t):
        """Longitudinal turbulence u'(t) [m/s] at the reference height (scalar or array t)."""
        w, a, ph = self.components
        t = np.asarray(t, float)
        if w.size == 0:
            return np.zeros_like(t)
        if t.ndim == 0:
            return float(np.dot(a, np.cos(w * float(t) + ph)))
        out = np.empty(t.size)
        step = max(1, 2_000_000 // max(1, w.size))
        tf = t.ravel()
        for s in range(0, tf.size, step):
            out[s:s + step] = np.cos(np.multiply.outer(tf[s:s + step], w) + ph) @ a
        return out.reshape(t.shape)

    def speed_ref(self, t):
        """Wind speed at the reference height U_ref + u'(t)."""
        return self.speed + self.gust(t)

    def velocity(self, points, t, ramp_factor=1.0):
        """Wind velocity (N,3) [m/s] at World points (N,3) at time t."""
        pts = np.asarray(points, float).reshape(-1, 3)
        s = (self.speed + self.gust(t)) * self.profile_factor(pts[:, 2]) * ramp_factor
        return s[:, None] * self.unit[None, :]

    def __repr__(self):
        return (f"windFieldClass(speed={self.speed}, direction={self.direction}, profile={self.profile!r}, "
                f"spectrum={self.spectrum!r})")
