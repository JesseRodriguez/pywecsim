"""Ocean currents and wave–current interaction (Python-only extension; ProteusDS parity).

WEC-Sim's ``waves.current`` struct (option 0 uniform / 1 1/7-power law / 2 linear / 3 none) is
kept unchanged. This module adds

* :class:`CurrentProfile` — a horizontally uniform current ``U(z, t)`` with the ProteusDS profile
  types: uniform, surface/bottom step, linear shear, power law, custom depth table
  (``$CurrentCustomProfileData``) and time-varying custom profile (``$CurrentCustomProfileFile``).
  Assign it to ``waves.currentProfile``; it then replaces ``waves.current`` everywhere a current is
  needed (Morison elements, panel drag, MoorDyn lines via :func:`write_moordyn_current`).
  :func:`current_velocity` is the single evaluation function used by all consumers.
* :func:`doppler_wavenumber` — the Doppler-shifted linear dispersion relation for a wave on a
  depth-uniform current (Peregrine 1976, Jonsson 1990)::

      omega = sigma(k) + k U cos(theta_w - theta_c),     sigma(k)^2 = g k tanh(k h)

  where ``omega`` is the absolute (fixed-frame) frequency given by the user (``waves.period`` or
  the spectrum frequencies), ``sigma`` the intrinsic (current-relative) frequency, including the
  wave-blocking limit for opposing currents.
* :func:`reference_current` — the representative uniform current used in the dispersion relation
  (``'surface'`` as ProteusDS, ``'depthAverage'``, ``'weighted'`` = the Skop (1987) / Kirby & Chen
  (1989) weighted depth average, or an explicit ``(speed, direction)``).
* :func:`write_moordyn_current` — writes MoorDyn v2 ``current_profile.txt`` /
  ``current_profile_dynamic.txt`` and a copy of the MoorDyn input file with the ``Currents``
  option set, so MoorDyn's line drag uses the same current as the rest of pywecsim.

Conventions: World axes, z up, z = 0 at the still-water level; "depth" is positive downwards
(``depth = -z``). Directions are the direction the current flows *towards*, in degrees
counter-clockwise from +x (WEC-Sim convention: ``U = speed [cos(dir), sin(dir), 0]``). Velocities
are linearly interpolated in depth and time *component-wise* (u_x, u_y), clamped to the end
values outside the tabulated range (ProteusDS acceptance tests AT145/AT150 behaviour).
"""
from __future__ import annotations

import copy
import os
import shutil
import warnings
from pathlib import Path

import numpy as np

__all__ = ["CurrentProfile", "current_velocity", "doppler_wavenumber", "intrinsic_dispersion",
           "reference_current", "linear_shear_wavenumber", "write_moordyn_current",
           "active_current"]


def _ramp(t, rampTime):
    if not rampTime or t >= rampTime:
        return 1.0
    return float((1 + np.cos(np.pi + np.pi * t / rampTime)) / 2)


def _trapz(y, x):
    """Trapezoidal integral of y (n, m) over x (n,) along axis 0 (numpy-version independent)."""
    dx = np.diff(x)[:, None]
    return (dx * (y[1:] + y[:-1])).sum(0) / 2


def _unit(direction_deg):
    d = np.deg2rad(np.asarray(direction_deg, float))
    return np.cos(d), np.sin(d)


class CurrentProfile:
    """Horizontally uniform, optionally time-varying current ``U(z, t)``.

    Build with one of the constructors (:meth:`uniform`, :meth:`step`, :meth:`linear`,
    :meth:`power_law`, :meth:`table`, :meth:`time_table`, :meth:`from_proteusds_file`,
    :meth:`from_wecsim`) and assign to ``waves.currentProfile``.

    ``ramp`` (default True) multiplies the velocity by WEC-Sim's cosine ramp over
    ``simu.rampTime`` (as ``waves.current``); set False for time-varying profiles that already
    start from the desired state.
    """

    _KINDS = ("none", "uniform", "surfaceStep", "bottomStep", "linear", "power", "table", "wecsim")

    def __init__(self, kind="none", speed=0.0, direction=0.0, depth=None, exponent=1 / 7,
                 depths=None, ux=None, uy=None, times=None, ramp=True, wecsim_option=None,
                 layer_fraction=1.0):
        if kind not in self._KINDS:
            raise ValueError(f"CurrentProfile kind must be one of {self._KINDS}, got {kind!r}")
        self.kind = kind
        self.speed = float(speed)
        self.direction = float(direction)
        self.depth = None if depth is None else float(depth)
        self.exponent = float(exponent)
        self.layer_fraction = float(layer_fraction)
        if not 0 < self.layer_fraction <= 1:
            raise ValueError("layer_fraction must be in (0, 1]")
        self.ramp = bool(ramp)
        self.wecsim_option = wecsim_option
        # table data: depths (nz,) ascending; ux, uy (nt, nz); times (nt,) or None
        self.depths = None if depths is None else np.asarray(depths, float)
        self.ux = None if ux is None else np.atleast_2d(np.asarray(ux, float))
        self.uy = None if uy is None else np.atleast_2d(np.asarray(uy, float))
        self.times = None if times is None else np.asarray(times, float).ravel()
        if kind in ("surfaceStep", "bottomStep") and self.depth is None:
            raise ValueError(f"CurrentProfile {kind!r} needs 'depth'")
        if kind == "table":
            if self.depths is None or self.ux is None:
                raise ValueError("table CurrentProfile needs depths and ux/uy")
            if np.any(np.diff(self.depths) < 0):
                raise ValueError("CurrentProfile table depths must be non-decreasing")
            nt = 1 if self.times is None else self.times.size
            if self.ux.shape != (nt, self.depths.size) or self.uy.shape != self.ux.shape:
                raise ValueError(f"table velocities must have shape (ntimes, ndepths) = {(nt, self.depths.size)}")
            if self.times is not None and np.any(np.diff(self.times) <= 0):
                raise ValueError("CurrentProfile times must be strictly increasing")

    # ------------------------------------------------------------------ constructors
    @classmethod
    def none(cls):
        return cls("none")

    @classmethod
    def uniform(cls, speed, direction=0.0, ramp=True):
        """Depth-uniform current (ProteusDS ``$CurrentProfile 1``)."""
        return cls("uniform", speed, direction, ramp=ramp)

    @classmethod
    def step(cls, speed, direction=0.0, step_depth=0.0, where="surface", ramp=True):
        """Step current (ProteusDS 2 / 3). ``where='surface'``: ``speed`` above ``step_depth``
        and zero below (``$SurfaceCurrentStepDepth``); ``'bottom'``: zero above ``step_depth`` and
        ``speed`` below (``$BottomCurrentStepDepth``)."""
        kind = {"surface": "surfaceStep", "bottom": "bottomStep"}[where]
        return cls(kind, speed, direction, depth=step_depth, ramp=ramp)

    @classmethod
    def linear(cls, speed, direction=0.0, depth=None, ramp=True):
        """Linear shear: ``speed`` at the surface, zero at ``depth`` (default: the water depth,
        ProteusDS ``$CurrentProfile 4``) and zero below."""
        return cls("linear", speed, direction, depth=depth, ramp=ramp)

    @classmethod
    def power_law(cls, speed, direction=0.0, depth=None, exponent=1 / 7, percent_depth=100.0, ramp=True):
        """Power law (ProteusDS ``$CurrentProfile 8``): zero at ``depth`` (default: the water
        depth), ``speed`` at height ``percent_depth``% of ``depth`` above it and constant above::

            U(d) = speed * min(1, (depth - d) / (p depth))^exponent,   d < depth;  0 below

        With ``percent_depth=100`` and ``exponent=1/7`` this is WEC-Sim's option 1."""
        return cls("power", speed, direction, depth=depth, exponent=exponent, ramp=ramp,
                   layer_fraction=percent_depth / 100.0)

    @classmethod
    def table(cls, data, ramp=True):
        """Custom depth profile (ProteusDS ``$CurrentCustomProfileData``): rows
        ``[depth (m, positive down), speed (m/s), heading (deg)]``. Linear interpolation of the
        velocity vector between rows; clamped outside."""
        d = np.atleast_2d(np.asarray(data, float))
        if d.shape[1] == 2:
            d = np.c_[d, np.zeros(d.shape[0])]
        o = np.argsort(d[:, 0], kind="stable")
        d = d[o]
        cx, cy = _unit(d[:, 2])
        return cls("table", depths=d[:, 0], ux=(d[:, 1] * cx)[None, :], uy=(d[:, 1] * cy)[None, :], ramp=ramp)

    @classmethod
    def time_table(cls, data, ramp=False):
        """Time-varying custom profile (ProteusDS ``$CurrentProfile 9``): rows
        ``[time (s), depth (m), speed (m/s), heading (deg)]``; rows with the same time define the
        profile at that time. Each profile is interpolated onto the union of all depths, then the
        velocity is interpolated linearly in time (clamped before the first / after the last
        time)."""
        d = np.atleast_2d(np.asarray(data, float))
        if d.shape[1] != 4:
            raise ValueError("time_table rows must be [time, depth, speed, heading]")
        times = np.unique(d[:, 0])
        depths = np.unique(d[:, 1])
        ux = np.zeros((times.size, depths.size))
        uy = np.zeros_like(ux)
        for i, t in enumerate(times):
            r = d[d[:, 0] == t]
            r = r[np.argsort(r[:, 1], kind="stable")]
            cx, cy = _unit(r[:, 3])
            ux[i] = np.interp(depths, r[:, 1], r[:, 2] * cx)
            uy[i] = np.interp(depths, r[:, 1], r[:, 2] * cy)
        return cls("table", depths=depths, ux=ux, uy=uy, times=times, ramp=ramp)

    @classmethod
    def from_proteusds_file(cls, path, ramp=False):
        """Read a ProteusDS ``$CurrentCustomProfileFile`` (whitespace-delimited rows
        ``time depth speed heading``; lines starting with ``#``/``%``/``//`` are ignored)."""
        rows = []
        for ln in Path(path).read_text().splitlines():
            s = ln.strip()
            if not s or s[0] in "#%" or s.startswith("//"):
                continue
            try:
                rows.append([float(v) for v in s.split()[:4]])
            except ValueError:
                continue  # header line
        return cls.time_table(np.array(rows), ramp=ramp)

    @classmethod
    def from_wecsim(cls, current):
        """Wrap a WEC-Sim ``waves.current`` struct / ``(speed, direction, depth, option)`` tuple.
        Evaluation is identical to WEC-Sim's ``current_velocity`` (incl. its quirks)."""
        if isinstance(current, tuple):
            cs, cdir, cdep, copt = current
        else:
            cs, cdir, cdep, copt = (float(current["speed"]), float(current["direction"]),
                                    float(current["depth"]), int(current["option"]))
        if int(copt) == 3:
            return cls("none")
        return cls("wecsim", cs, cdir, depth=cdep, wecsim_option=int(copt))

    # ------------------------------------------------------------------ evaluation
    @property
    def is_none(self):
        if self.kind == "none":
            return True
        if self.kind == "table":
            return not (np.any(self.ux) or np.any(self.uy))
        return self.speed == 0.0

    @property
    def time_varying(self):
        return self.kind == "table" and self.times is not None and self.times.size > 1

    def speed_profile(self, depth):
        """Signed speed along ``self.direction`` at ``depth`` (analytic kinds only)."""
        dep = np.asarray(depth, float)
        cs = self.speed
        D = self.depth
        if self.kind == "uniform":
            return np.full(dep.shape, cs)
        if self.kind == "surfaceStep":
            return np.where(dep <= D, cs, 0.0)
        if self.kind == "bottomStep":
            return np.where(dep > D, cs, 0.0)
        if self.kind in ("linear", "power"):
            if D is None or not np.isfinite(D) or D <= 0:
                raise ValueError("linear/power-law CurrentProfile needs a positive finite 'depth' "
                                 "(set it explicitly or let setup() default it to the water depth)")
            if self.kind == "linear":
                return np.where(dep < D, cs * (1 - dep / D), 0.0)
            rel = np.minimum(1.0, (D - dep) / (self.layer_fraction * D))
            return np.where(dep < D, cs * np.abs(rel) ** self.exponent, 0.0)
        if self.kind == "wecsim":
            # identical to WEC-Sim / core.advanced.current_velocity (pz = -depth)
            pz = -dep
            cdep, copt = D, self.wecsim_option
            with np.errstate(divide="ignore", invalid="ignore"):
                rel = 1 + pz / cdep if cdep else np.full(pz.shape, np.inf)
                if copt == 0:
                    return np.full(pz.shape, cs)
                if copt == 1:
                    return np.where(pz > -cdep, cs * np.abs(rel) ** (1 / 7), 0.0)
                if copt == 2:
                    return np.where(pz > -cdep, cs * rel, 0.0)
            return np.zeros(pz.shape)
        return np.zeros(dep.shape)

    def velocity(self, z, t=0.0, apply_ramp_time=None):
        """Current velocity (N,3) at elevations ``z`` (N,) [m, z up] and time ``t``.

        The WEC-Sim ramp is applied when ``apply_ramp_time`` (= ``simu.rampTime``) is given and
        ``self.ramp`` is True.
        """
        z = np.atleast_1d(np.asarray(z, float))
        n = z.shape[0]
        out = np.zeros((n, 3))
        if self.kind == "none":
            return out
        dep = -z
        rr = _ramp(t, apply_ramp_time) if (apply_ramp_time is not None and self.ramp) else 1.0
        if self.kind == "table":
            ux, uy = self._table_at(t)
            out[:, 0] = np.interp(dep, self.depths, ux) * rr
            out[:, 1] = np.interp(dep, self.depths, uy) * rr
            return out
        # same operation order as WEC-Sim's current_velocity (bit-identical for kind 'wecsim')
        s = self.speed_profile(dep)
        d = np.deg2rad(self.direction)
        return (s * rr)[:, None] * np.array([np.cos(d), np.sin(d), 0.0])[None, :]

    def _table_at(self, t):
        if self.times is None or self.times.size == 1:
            return self.ux[0], self.uy[0]
        tt = self.times
        if t <= tt[0]:
            return self.ux[0], self.uy[0]
        if t >= tt[-1]:
            return self.ux[-1], self.uy[-1]
        i = int(np.searchsorted(tt, t, side="right"))
        f = (t - tt[i - 1]) / (tt[i] - tt[i - 1])
        return (1 - f) * self.ux[i - 1] + f * self.ux[i], (1 - f) * self.uy[i - 1] + f * self.uy[i]

    def with_water_depth(self, h):
        """Copy with ``depth`` defaulted to the water depth ``h`` for linear/power profiles."""
        if self.kind in ("linear", "power") and self.depth is None:
            c = copy.copy(self)
            c.depth = float(h)
            return c
        return self

    # ------------------------------------------------------------------ integrals
    def _zgrid(self, h, n=2001):
        """Quadrature grid on [-h, 0] including the profile's breakpoints (exact for tables)."""
        zs = list(np.linspace(-h, 0.0, n))
        if self.kind == "table":
            zs += list(-self.depths[(self.depths > 0) & (self.depths < h)])
        elif self.depth is not None and 0 < self.depth < h:
            zs += [-self.depth * (1 + 1e-12), -self.depth * (1 - 1e-12)]
        return np.unique(np.array(zs))

    def surface_velocity(self, t=0.0):
        return self.velocity([0.0], t)[0, :2]

    def depth_average(self, h, t=0.0):
        """Depth-averaged horizontal velocity (2,) over [-h, 0]."""
        if not np.isfinite(h):
            raise ValueError("depth average needs a finite water depth")
        z = self._zgrid(h)
        u = self.velocity(z, t)[:, :2]
        return _trapz(u, z) / h

    def weighted_average(self, k, h, t=0.0):
        """Wavenumber-weighted current (2,): ``2k/sinh(2kh) int_{-h}^0 U(z) cosh(2k(z+h)) dz``
        (``2k int U e^{2kz} dz`` in deep water); Skop (1987), Kirby & Chen (1989) Eq. 3.14."""
        k = float(k)
        deep = (not np.isfinite(h)) or k * h > 20
        hq = min(h, 25.0 / k) if deep else h
        z = self._zgrid(hq)
        u = self.velocity(z, t)[:, :2]
        w = 2 * k * np.exp(2 * k * z) if deep else 2 * k * np.cosh(2 * k * (z + h)) / np.sinh(2 * k * h)
        return _trapz(u * w[:, None], z)


def active_current(wv):
    """The current object to use for a :class:`~wecsim.waves.waveClass`: ``waves.currentProfile``
    if set, else the WEC-Sim ``(speed, direction, depth, option)`` tuple of ``waves.current``."""
    prof = getattr(wv, "currentProfile", None)
    if prof is not None:
        h = wv.waterDepth
        h = float(h) if h is not None and not isinstance(h, str) else np.inf
        return prof.with_water_depth(h) if np.isfinite(h) else prof
    cur = wv.current
    return (float(cur["speed"]), float(cur["direction"]), float(cur["depth"]), int(cur["option"]))


def current_velocity(pz, t, current, rampTime):
    """Ramped current velocity (N,3) at elevations ``pz`` (N,), World axes.

    ``current`` is a :class:`CurrentProfile` or WEC-Sim's ``(speed, direction [deg], depth,
    option)`` tuple (option 0 uniform, 1 1/7-power law, 2 linear, 3 none). This is the single
    function every current consumer calls (``core.advanced`` re-exports it).
    """
    if isinstance(current, CurrentProfile):
        return current.velocity(pz, t, apply_ramp_time=rampTime)
    from .core.hydro import ramp
    cs, cdir, cdep, copt = current
    pz = np.asarray(pz, float)
    ne = pz.shape[0]
    with np.errstate(divide="ignore", invalid="ignore"):
        rel = 1 + pz / cdep if cdep else np.full(ne, np.inf)
        if copt == 0:
            usp = np.full(ne, float(cs))
        elif copt == 1:
            usp = np.where(pz > -cdep, cs * np.abs(rel) ** (1 / 7), 0.0)
        elif copt == 2:
            usp = np.where(pz > -cdep, cs * rel, 0.0)
        else:
            usp = np.zeros(ne)
    rr = ramp(t, rampTime)
    return (usp * rr)[:, None] * np.array([np.cos(np.deg2rad(cdir)), np.sin(np.deg2rad(cdir)), 0.0])[None, :]


# ==========================================================================================
# Wave–current interaction
# ==========================================================================================
def intrinsic_dispersion(k, h, g=9.81):
    """Intrinsic frequency sigma(k) = sqrt(g k tanh(k h)) (``h = inf``: deep water)."""
    k = np.asarray(k, float)
    if not np.isfinite(h):
        return np.sqrt(g * k)
    return np.sqrt(g * k * np.tanh(k * h))


def _group_velocity(k, h, g):
    if not np.isfinite(h):
        return 0.5 * np.sqrt(g / k)
    s = np.sqrt(g * k * np.tanh(k * h))
    kh = k * h
    return 0.5 * s / k * (1 + 2 * kh / np.sinh(2 * kh)) if kh < 350 else 0.5 * s / k


def _brent(f, a, b, tol=1e-14, maxiter=200):
    from scipy.optimize import brentq
    return brentq(f, a, b, xtol=tol * max(1.0, abs(b)), rtol=4 * np.finfo(float).eps, maxiter=maxiter)


def doppler_wavenumber(omega, U, h=np.inf, g=9.81):
    """Wavenumber of a linear wave of absolute frequency ``omega`` on a uniform current.

    Solves ``omega = sigma(k) + k U``, ``sigma = sqrt(g k tanh(k h))``, for the root that
    reduces to the no-current wavenumber as ``U -> 0`` (Peregrine 1976 §2; Jonsson 1990).
    ``U`` is the current component along the wave propagation direction (scalar or one value per
    frequency; negative = opposing). For opposing currents the root exists only up to the
    blocking point where the intrinsic group velocity equals ``-U`` (deep water:
    ``U omega / g = -1/4``); beyond it the wave cannot propagate against the current.

    Returns ``(k, sigma, blocked)``: arrays shaped like ``omega``; blocked components have
    ``k = sigma = nan``.
    """
    om = np.atleast_1d(np.asarray(omega, float))
    Ua = np.broadcast_to(np.asarray(U, float), om.shape)
    k = np.full(om.shape, np.nan)
    blocked = np.zeros(om.shape, bool)
    finite_h = np.isfinite(h)
    for i, (w, u) in enumerate(zip(om.ravel(), Ua.ravel())):
        if w <= 0:
            k.flat[i] = 0.0
            continue
        F = lambda kk: float(intrinsic_dispersion(kk, h, g)) + kk * u - w  # noqa: E731
        if not finite_h and u != 0:
            # closed form: sqrt(k) = (-sqrt(g) + sqrt(g + 4 U w)) / (2U)
            disc = g + 4 * u * w
            if disc < 0:
                blocked.flat[i] = True
                continue
            s = 2 * w / (np.sqrt(g) + np.sqrt(disc))      # rationalised (no cancellation)
            k.flat[i] = s * s
            continue
        k0 = w * w / g if not finite_h else _k0_finite(w, h, g)
        if u >= 0:
            # F increasing (cg > 0, U >= 0); F(0) = -w < 0, F(k0) = k0 U >= 0
            k.flat[i] = k0 if u == 0 else _brent(F, 0.0, k0)
        else:
            if finite_h and -u >= np.sqrt(g * h):
                blocked.flat[i] = True
                continue
            # blocking wavenumber: cg(kb) = -U (cg decreasing in k)
            hi = max(k0, 1.0)
            while _group_velocity(hi, h, g) > -u:
                hi *= 2
            kb = _brent(lambda kk: _group_velocity(kk, h, g) + u, 1e-12 * hi, hi)
            if F(kb) < 0:
                blocked.flat[i] = True
                continue
            k.flat[i] = _brent(F, 0.0, kb) if F(kb) > 0 else kb
    sigma = om - k * Ua
    return k, sigma, blocked


def _k0_finite(w, h, g):
    from .bemio.wavenumber import calc_wave_number
    return float(calc_wave_number(w, h, g, 0))


def linear_shear_wavenumber(omega, U0, shear, h, g=9.81):
    """Exact linear dispersion for a current with constant vorticity, ``U(z) = U0 + shear z``
    (z up, ``U0`` = surface speed along the wave direction): ``sigma^2 = (g k - shear sigma)
    tanh(k h)``, ``sigma = omega - k U0`` (Thompson 1949; Peregrine 1976 §3a). Used to validate
    the ``'weighted'`` reference-current approximation. Returns ``k`` (nan if no root found)."""
    om = np.atleast_1d(np.asarray(omega, float))
    out = np.full(om.shape, np.nan)
    for i, w in enumerate(om):
        def F(kk):
            s = w - kk * U0
            return s * s + shear * s * np.tanh(kk * h) - g * kk * np.tanh(kk * h)
        k0 = _k0_finite(w, h, g)
        lo, hi = 1e-9, k0
        # expand bracket until sign change (root continuously connected to k0)
        for _ in range(200):
            if F(lo) * F(hi) < 0:
                break
            hi *= 1.5
        else:
            continue
        out[i] = _brent(F, lo, hi)
    return out


def reference_current(profile, wave_direction, h, omega=None, mode="surface", t=0.0, g=9.81,
                      iterations=8):
    """Representative uniform current along ``wave_direction`` for the Doppler dispersion.

    ``mode``: ``'surface'`` (ProteusDS: surface velocity of uniform / linear-shear profiles),
    ``'depthAverage'``, ``'weighted'`` (per frequency, Kirby & Chen 1989; iterated with the
    Doppler wavenumber), or an explicit ``(speed, direction)`` pair (ProteusDS
    ``$WaveReferenceCurrentSpeed`` / ``$WaveReferenceCurrentHeading``). Returns the along-wave
    component(s) ``U_par`` (scalar or per-frequency array for ``'weighted'``).
    """
    e = np.array(_unit(wave_direction))
    if isinstance(mode, (tuple, list, np.ndarray)):
        spd, cdir = float(mode[0]), float(mode[1])
        return spd * float(e @ np.array(_unit(cdir)))
    if isinstance(profile, tuple):
        profile = CurrentProfile.from_wecsim(profile)
    if mode == "surface":
        return float(profile.surface_velocity(t) @ e)
    if mode == "depthAverage":
        return float(profile.depth_average(h, t) @ e)
    if mode == "weighted":
        om = np.atleast_1d(np.asarray(omega, float))
        U = np.full(om.shape, float(profile.surface_velocity(t) @ e))
        for _ in range(iterations):
            k, _, bl = doppler_wavenumber(om, U, h, g)
            Un = np.array([float(profile.weighted_average(kk, h, t) @ e) if np.isfinite(kk) else U[j]
                           for j, kk in enumerate(k)])
            if np.allclose(Un, U, rtol=0, atol=1e-12):
                break
            U = Un
        return U
    raise ValueError(f"unknown reference-current mode {mode!r}")


# ==========================================================================================
# MoorDyn
# ==========================================================================================
_STEP_EPS = 1e-6  # m: half-width used to represent step discontinuities in MoorDyn tables


def _moordyn_z_grid(profile, h, nz=41):
    """Ascending z grid on [-h, 0] for MoorDyn tables (keeps step/table breakpoints sharp)."""
    zs = set(np.round(np.linspace(-h, 0.0, nz), 9))
    if profile.kind == "table":
        zs |= set(-profile.depths[(profile.depths >= 0) & (profile.depths <= h)])
    elif profile.kind in ("surfaceStep", "bottomStep", "linear", "power", "wecsim") and profile.depth is not None:
        D = profile.depth
        if 0 < D < h:
            zs |= {-D - _STEP_EPS, -D + _STEP_EPS, -D}
    return np.array(sorted(zs))


def write_moordyn_current(profile, input_file, out_dir, water_depth, t_end=None, rampTime=0.0,
                          t0=0.0, dt_table=None, nz=41):
    """Prepare a MoorDyn v2 run directory in which MoorDyn applies ``profile`` to its lines.

    Copies ``input_file`` into ``out_dir`` with the ``Currents`` option set (1 = steady grid,
    ``current_profile.txt``; 2 = dynamic grid, ``current_profile_dynamic.txt``) and writes the
    profile file next to it (MoorDyn reads it from the input file's folder). A dynamic table is
    used when the profile varies in time or is ramped (``rampTime > 0`` and ``profile.ramp``);
    it is sampled uniformly from MoorDyn time 0 (= simulation time ``t0``) to past ``t_end``
    because MoorDyn wraps the time index periodically beyond the last row.

    MoorDyn interpolates linearly in z and clamps outside the table; it adds the current to the
    relative velocity in its Morison line/rod/point drag. Returns the path of the copied input
    file (MoorDyn then writes its ``.out`` files into ``out_dir``).
    """
    if isinstance(profile, tuple):
        profile = CurrentProfile.from_wecsim(profile)
    h = float(water_depth)
    if profile.kind in ("linear", "power") and profile.depth is None:
        profile = profile.with_water_depth(h)
    os.makedirs(out_dir, exist_ok=True)
    src = Path(input_file).resolve()
    dst = Path(out_dir).resolve() / src.name
    z = _moordyn_z_grid(profile, h, nz)
    ramped = profile.ramp and rampTime and rampTime > 0
    dynamic = profile.time_varying or ramped
    if dynamic:
        if t_end is None:
            raise ValueError("write_moordyn_current: t_end is required for a ramped/time-varying current")
        T = float(t_end) - float(t0)
        if dt_table is None:
            dt_table = min(0.5, rampTime / 50 if ramped else 0.5)
            if profile.time_varying:
                dt_table = min(dt_table, float(np.min(np.diff(profile.times))) / 4)
        n = int(np.ceil((T + 2.0) / dt_table)) + 2
        tt = np.arange(n) * dt_table
        lines = ["MoorDyn dynamic current profile written by pywecsim (wecsim.currents)",
                 "Rows: time  ux(z_1..z_n)  uy(z_1..z_n)  uz(z_1..z_n)",
                 "World axes, z up, z = 0 at SWL; MoorDyn time 0 = simulation time %g s" % t0,
                 "z (m):"]
        lines.append(" ".join(f"{v:.9g}" for v in z))
        lines.append("time  ux...  uy...  uz...")
        for ti in tt:
            u = profile.velocity(z, ti + t0, apply_ramp_time=rampTime if ramped else None)
            lines.append(" ".join([f"{ti:.9g}"] + [f"{v:.9g}" for v in u[:, 0]] + [f"{v:.9g}" for v in u[:, 1]]
                                  + ["0"] * z.size))
        fname, mode = "current_profile_dynamic.txt", 2
    else:
        u = profile.velocity(z, t0)
        lines = ["MoorDyn steady current profile written by pywecsim (wecsim.currents)",
                 "z (m)   ux (m/s)   uy (m/s)   uz (m/s)   [World axes, z up]",
                 "---"]
        lines += [f"{zi:.9g} {a:.9g} {b:.9g} 0" for zi, a, b in zip(z, u[:, 0], u[:, 1])]
        fname, mode = "current_profile.txt", 1
    (dst.parent / fname).write_text("\n".join(lines) + "\n")
    if src != dst:
        shutil.copyfile(src, dst)
    _set_moordyn_option(dst, "Currents", str(mode))
    return str(dst)


def _set_moordyn_option(path, name, value):
    """Set (or add) a MoorDyn v2 option line ``value name`` in the OPTIONS section."""
    path = Path(path)
    lines = path.read_text().splitlines()
    in_opt, opt_end, found = False, None, False
    for i, ln in enumerate(lines):
        s = ln.strip()
        if s.startswith("---"):
            if in_opt:
                opt_end = i
                in_opt = False
            if "OPTION" in s.upper():
                in_opt = True
            continue
        if in_opt:
            parts = s.split()
            if len(parts) >= 2 and parts[1].lower() == name.lower():
                lines[i] = f"{value:<10s} {name}"
                found = True
    if not found:
        if opt_end is None:
            raise ValueError(f"{path}: no OPTIONS section found (MoorDyn v2 input file required)")
        lines.insert(opt_end, f"{value:<10s} {name}")
    if any(ln.strip().split()[1:2] == ["WaveKin"] and ln.strip().split()[0] not in ("0",)
           for ln in lines if len(ln.split()) >= 2):
        warnings.warn("MoorDyn input sets WaveKin != 0; currents are combined with MoorDyn's own "
                      "wave kinematics (UnifyCurrentGrid rules apply)")
    path.write_text("\n".join(lines) + "\n")
