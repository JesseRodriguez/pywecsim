"""Hydrodynamic coefficient laws for Morison elements and panel drag.

ProteusDS (DSA) scales drag/added-mass coefficients with the Reynolds number
(``FluidCoefficientReynolds``), the Keulegan-Carpenter number (``FluidCoefficientKC``) and the
dimensionless gap to the seabed (``FluidCoefficientSeabedProximity``); see the ProteusDS 2015
manual, App. A.3.3.6-A.3.3.11. This module provides the same capability for pywecsim's
:class:`~wecsim.core.advanced.MorisonPlugin` and :class:`~wecsim.core.advanced.PanelDragPlugin`.

Configuration (``body.morisonElement['coefficients']`` or ``body.panelDrag['coefficients']``)::

    {
      "D": 0.5,                  # characteristic diameter / width [m] (scalar or one per element)
      "nu": 1.0e-6,              # kinematic viscosity [m^2/s]
      "cd": {"re": LAW, "kc": LAW, "seabed": LAW},   # any subset
      "ca": {"kc": LAW, "seabed": LAW},              # Morison elements only
      "kc": {"method": "running" | "instantaneous" | "sea_state" | "fixed", "value": None, "window": None},
      "seabed_z": None,          # seabed elevation [m]; default -waves.waterDepth
      "axes": None,              # body-frame axes the laws act on (option 1 / panel drag), e.g. [1, 1, 0]
    }

``LAW`` is a built-in name (see :data:`BUILTIN_LAWS`; ``"heave_plate:<dataset>"`` selects a
published heave-plate Cd(KC) / Ca(KC) curve of :mod:`wecsim.core.heave_plate`), an (n, 2) array ``[[x, y], ...]``
(interpreted, like ProteusDS, as *scaling factors* applied to the base coefficient, linear
interpolation, clamped at the ends) or a dict ``{"table": [[x, y], ...], "mode": "factor" |
"absolute", "interp": "linear" | "log", "quantity": "cd" | "ca" | "cm"}``. ``mode='absolute'``
replaces the base coefficient by the tabulated value (at most one absolute law per coefficient;
the other laws then multiply it); ``quantity='cm'`` marks an inertia-coefficient table (Cm =
1 + Ca) that is converted to Ca. ``interp='log'`` interpolates in log10(x).

Dimensionless numbers (per element / panel):

* ``Re = |u_rel,perp| D / nu`` -- instantaneous, from the relative velocity component in the
  plane of the law (option 2: normal to the element axis; option 1 / panel drag: the ``axes``).
* ``KC = U_m T / D`` with, by default (``method='running'``), the online estimate
  ``U_m = sqrt(2) sigma_u`` and ``T = 2 pi sigma_u / sigma_a`` where ``sigma_u^2`` and
  ``sigma_a^2`` are exponentially weighted running means (time constant ``window``) of
  ``|u_rel,perp|^2`` and ``|du_rel,perp/dt|^2`` (the latter from finite differences between major
  time steps). ``method='instantaneous'`` uses the running moments only for the frequency
  ``w = sigma_a / sigma_u`` and evaluates the current velocity envelope
  ``U = sqrt(|u|^2 + |du/dt|^2 / w^2)``, ``KC = 2 pi U / (w D)`` (for a narrow-band relative flow
  this is the KC of the current oscillation cycle, i.e. ``2 pi a / D`` with the instantaneous
  amplitude ``a``). For a sinusoidal relative flow ``U cos(w t)`` this gives exactly ``U_m = U``,
  ``T = 2 pi / w``, i.e. ``KC = 2 sqrt(2) pi sigma_u^2 / (sigma_a D)``. The running means start
  from the ``sea_state`` estimate (same formula with the spectral moments of the undisturbed
  incident-wave velocity at the element, body assumed fixed, plus the current). ``window``
  defaults to 3 wave periods (``waves.period``; 20 s for ``noWave``). ``method='sea_state'``
  keeps the initial estimate; ``method='fixed'`` uses the user's ``value``. A steady flow
  (``sigma_a = 0``) gives ``KC = inf`` (the last table value is used).
* ``gap/D`` -- Morison elements: (z_element - D/2 - seabed_z)/D (gap below the cylinder);
  panels: (z_panel - seabed_z)/D.
"""
from __future__ import annotations

import numpy as np

# ==========================================================================================
# Reference data
# ==========================================================================================
#: Keulegan & Carpenter (1958), J. Res. Natl. Bur. Stand. 60(5):423-440, doi:10.6028/jres.060.043,
#: Table 3 (cylinders): columns run, Cm, Cd, U_m T/D, U_m D/nu [x 1e2]. Transcribed from the scanned
#: NIST PDF (page 432). The row printed "43" in the right half of Table 3 is run 34 (Table 1 lists
#: run 34 with D = 0.75 in, U_m = 70.7 cm/s; run 43 is a plate run in Table 4).
KC1958_CYLINDERS = np.array([
    [1, 1.11, 1.24, 9.9, 293], [2, 1.44, 1.14, 8.2, 239], [3, 1.49, 1.32, 7.6, 225],
    [4, 1.70, 1.13, 6.7, 196], [5, 1.88, 1.00, 5.7, 169], [6, 1.95, 0.91, 5.2, 152],
    [7, 2.05, 1.23, 4.3, 125], [8, 2.10, 1.01, 3.6, 106], [9, 2.14, 0.70, 2.7, 81],
    [10, 0.74, 1.69, 10.8, 229], [11, 1.14, 1.61, 8.9, 189], [12, 1.71, 1.36, 6.8, 143],
    [13, 2.02, 1.15, 4.3, 90], [14, 2.06, 1.12, 3.4, 71], [15, 0.72, 1.73, 17.0, 230],
    [16, 0.70, 1.98, 14.5, 196], [17, 0.83, 2.18, 11.2, 152], [18, 1.50, 1.89, 7.8, 108],
    [19, 1.10, 1.97, 9.6, 132], [20, 1.02, 1.30, 29.0, 231], [21, 1.02, 1.49, 23.6, 188],
    [22, 0.85, 1.73, 18.2, 145], [23, 0.74, 2.15, 14.0, 112], [24, 0.87, 2.21, 10.6, 84],
    [25, 1.24, 1.15, 41.1, 218], [26, 1.27, 1.23, 35.6, 206], [27, 1.40, 1.46, 28.6, 152],
    [28, 1.26, 1.52, 23.3, 138], [29, 0.87, 1.75, 17.7, 105],
    [30, 1.66, 1.09, 58.6, 227], [31, 1.70, 1.29, 47.9, 185], [32, 1.68, 1.40, 37.0, 143],
    [33, 1.64, 1.49, 29.4, 114], [34, 1.82, 1.10, 77.0, 167], [35, 1.61, 1.19, 69.5, 151],
    [36, 1.63, 1.42, 58.3, 127], [37, 1.64, 1.45, 49.3, 107], [38, 1.84, 1.50, 41.5, 90],
    [39, 2.54, 1.07, 119.9, 116], [40, 2.35, 1.29, 95.8, 93], [41, 2.15, 1.42, 78.5, 76],
    [78, 0.82, 1.99, 12.9, 127], [79, 0.84, 2.08, 11.2, 111], [80, 1.41, 2.06, 8.3, 82],
    [81, 1.78, 1.75, 6.7, 67], [82, 0.80, 2.05, 15.6, 109], [83, 0.78, 2.28, 13.7, 96],
    [84, 0.87, 2.36, 11.0, 77], [85, 1.46, 2.18, 7.9, 56], [86, 2.52, 1.18, 108.4, 85],
    [87, 2.60, 1.31, 89.5, 71], [88, 2.32, 1.43, 72.9, 57], [89, 2.26, 1.54, 53.2, 42],
    [90, 1.82, 1.28, 58.8, 83], [91, 1.81, 1.38, 54.0, 76], [92, 1.81, 1.42, 50.1, 71],
    [93, 1.76, 1.54, 44.7, 63],
])

#: Keulegan & Carpenter (1958), Table 4 (flat plates, D = plate width), same columns.
KC1958_PLATES = np.array([
    [42, 1.94, 8.75, 3.8, 114], [43, 1.74, 8.81, 3.5, 103], [44, 1.56, 9.76, 2.7, 80],
    [45, 1.51, 10.21, 2.2, 65], [46, 1.35, 11.55, 1.7, 52], [47, 2.28, 5.50, 6.1, 128],
    [48, 2.12, 7.06, 5.2, 109], [49, 2.00, 8.01, 4.2, 90], [50, 1.91, 8.64, 3.4, 71],
    [51, 1.57, 11.44, 2.1, 45], [52, 2.22, 5.21, 8.8, 128], [53, 2.44, 5.48, 7.7, 112],
    [54, 2.42, 6.31, 6.6, 95], [55, 2.17, 7.25, 5.3, 77], [56, 2.16, 8.04, 4.1, 59],
    [57, 0.95, 4.11, 16.3, 127], [58, 1.07, 4.28, 13.6, 106], [59, 2.08, 4.61, 10.3, 80],
    [60, 2.51, 5.15, 7.5, 58], [61, 2.14, 3.25, 24.2, 142], [62, 1.07, 3.94, 19.3, 113],
    [63, 1.43, 4.09, 14.3, 84], [64, 2.25, 4.43, 10.5, 62], [65, 2.45, 3.13, 33.6, 131],
    [66, 2.10, 3.55, 28.2, 110], [67, 2.01, 3.68, 22.4, 87], [68, 1.56, 4.38, 15.4, 60],
    [69, 3.17, 2.43, 62.2, 138], [70, 2.88, 2.86, 51.2, 113], [71, 2.89, 3.06, 41.1, 91],
    [72, 2.71, 3.36, 29.9, 66], [73, 4.96, 1.81, 118.2, 114], [74, 4.09, 2.03, 104.0, 101],
    [75, 4.00, 2.32, 88.3, 85], [76, 3.58, 2.45, 74.0, 72], [77, 3.70, 2.59, 58.6, 57],
])

#: ProteusDS 2015 manual, App. A.3.3.6, default ``$CDcRe`` table (Re, Cd scaling factor) used for
#: net filaments ("typical variation in cylinder drag coefficient with Reynolds number", Fig. 7.16).
PROTEUSDS_CDRE = np.array([
    [0.1, 55.64], [0.3, 23.92], [1.0, 9.83], [5.0, 3.46], [20.0, 2.03], [100.0, 1.5],
    [500.0, 1.28], [5000.0, 1.16], [50000.0, 1.12], [250000.0, 1.11], [400000.0, 0.62],
    [550000.0, 0.24], [2e6, 0.39], [1e7, 0.4],
])

#: log(KC) Gaussian-kernel bandwidth of the smoothed Keulegan-Carpenter curves
KC_SMOOTH_BANDWIDTH = 0.15


def kernel_smooth_log(x, y, xq, h=KC_SMOOTH_BANDWIDTH):
    """Nadaraya-Watson Gaussian kernel regression of y(x) in ln(x) with bandwidth ``h``."""
    lx, lq = np.log(np.asarray(x, float)), np.log(np.asarray(xq, float))
    w = np.exp(-0.5 * ((lq[:, None] - lx[None, :]) / h) ** 2)
    return (w @ np.asarray(y, float)) / w.sum(1)


def kc1958_curve(data, n=40, h=KC_SMOOTH_BANDWIDTH):
    """Smoothed (KC, Cm, Cd) curve from a Keulegan-Carpenter data table (n log-spaced knots).

    The built-in laws ``kc1958_cylinder`` / ``kc1958_plate`` are exactly this reduction of the
    published run data (no hand-picked numbers): knots log-spaced over the measured KC range,
    Gaussian kernel regression in ln(KC) with bandwidth :data:`KC_SMOOTH_BANDWIDTH`.
    """
    kc = data[:, 3]
    knots = np.geomspace(kc.min(), kc.max(), n)
    return knots, kernel_smooth_log(kc, data[:, 1], knots, h), kernel_smooth_log(kc, data[:, 2], knots, h)


def _builtin(name):
    if name in ("kc1958_cylinder_cd", "kc1958_cylinder_cm", "kc1958_plate_cd", "kc1958_plate_cm"):
        data = KC1958_CYLINDERS if "cylinder" in name else KC1958_PLATES
        k, cm, cd = kc1958_curve(data)
        if name.endswith("_cd"):
            return dict(table=np.c_[k, cd], mode="absolute", interp="log", quantity="cd", var="kc")
        return dict(table=np.c_[k, cm], mode="absolute", interp="log", quantity="cm", var="kc")
    if name == "proteusds_cylinder_re":
        return dict(table=PROTEUSDS_CDRE.copy(), mode="factor", interp="log", quantity="cd", var="re")
    raise KeyError(name)


#: Built-in laws. ``'kc1958_cylinder'`` / ``'kc1958_plate'`` resolve to the Cd or Cm (-> Ca) curve
#: depending on whether they are given for ``cd`` or ``ca``.
BUILTIN_LAWS = {
    "kc1958_cylinder": "Keulegan & Carpenter (1958) cylinders, smoothed Table 3: absolute Cd / Cm(KC)",
    "kc1958_plate": "Keulegan & Carpenter (1958) flat plates, smoothed Table 4: absolute Cd / Cm(KC)",
    "proteusds_cylinder_re": "ProteusDS 2015 default $CDcRe cylinder Cd scaling vs Re (log interp.)",
    "heave_plate:<dataset>": "published heave-plate Cd(KC) / Ca(KC) (wecsim.core.heave_plate.HEAVE_PLATE_DATA, "
                             "absolute, log interp., power-law extrapolation to KC 0.05)",
}


def resolve_law(spec, coef, var):
    """Normalise a law specification to dict(table (n,2), mode, interp, quantity)."""
    if isinstance(spec, str) and spec.startswith("heave_plate:"):
        from .heave_plate import heave_plate_law
        if var != "kc":
            raise ValueError(f"built-in law {spec!r} is a function of 'kc', not {var!r}")
        return heave_plate_law(spec.split(":", 1)[1], "cd" if coef == "cd" else "ca")
    if isinstance(spec, str):
        name = spec
        if name in ("kc1958_cylinder", "kc1958_plate"):
            name = f"{name}_{'cd' if coef == 'cd' else 'cm'}"
        try:
            law = _builtin(name)
        except KeyError:
            raise ValueError(f"unknown built-in coefficient law {spec!r}; available: {sorted(BUILTIN_LAWS)}")
        if law["var"] != var:
            raise ValueError(f"built-in law {spec!r} is a function of {law['var']!r}, not {var!r}")
        return law
    if isinstance(spec, dict):
        law = dict(mode="factor", interp="linear", quantity=coef)
        law.update(spec)
        law["table"] = np.asarray(law["table"], float)
    else:
        law = dict(table=np.asarray(spec, float), mode="factor", interp="linear", quantity=coef)
    tab = law["table"]
    if tab.ndim != 2 or tab.shape[1] != 2 or tab.shape[0] < 1:
        raise ValueError(f"coefficient table for {coef}({var}) must be (n, 2), got {tab.shape}")
    order = np.argsort(tab[:, 0], kind="stable")
    law["table"] = tab[order]
    if law["mode"] not in ("factor", "absolute"):
        raise ValueError("coefficient law 'mode' must be 'factor' or 'absolute'")
    if law["interp"] not in ("linear", "log"):
        raise ValueError("coefficient law 'interp' must be 'linear' or 'log'")
    if law["quantity"] == "cm" and coef != "ca":
        raise ValueError("quantity='cm' is only valid for the added-mass ('ca') laws")
    if law["interp"] == "log" and np.any(law["table"][:, 0] <= 0):
        raise ValueError("interp='log' needs positive abscissae")
    return law


def eval_law(law, x):
    """Interpolate a resolved law at x (array), clamped at the table ends (x = inf -> last value)."""
    tab = law["table"]
    x = np.asarray(x, float)
    if law["interp"] == "log":
        with np.errstate(divide="ignore"):
            xx = np.log10(np.maximum(x, 1e-300))
        xt = np.log10(tab[:, 0])
    else:
        xx, xt = x, tab[:, 0]
    xx = np.where(np.isposinf(xx), xt[-1], xx)
    y = np.interp(xx, xt, tab[:, 1])
    if law["quantity"] == "cm":
        y = y - 1.0
    return y


def combine(base, laws, values):
    """Apply laws (list of (law, x)) to ``base`` (n,) -> coefficient (n,)."""
    out = np.array(base, float, copy=True)
    absolute = [(lw, x) for lw, x in zip(laws, values) if lw["mode"] == "absolute"]
    if len(absolute) > 1:
        raise ValueError("at most one 'absolute' law per coefficient")
    if absolute:
        out = np.broadcast_to(eval_law(absolute[0][0], absolute[0][1]), out.shape).astype(float)
    for lw, x in zip(laws, values):
        if lw["mode"] == "factor":
            out = out * eval_law(lw, x)
    return out


# ==========================================================================================
# KC estimation
# ==========================================================================================
def kc_from_moments(su2, sa2, D):
    """KC = U_m T / D with U_m = sqrt(2 su2), T = 2 pi sqrt(su2 / sa2)."""
    su2 = np.asarray(su2, float)
    sa2 = np.asarray(sa2, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        kc = 2.0 * np.sqrt(2.0) * np.pi * su2 / (np.sqrt(sa2) * D)
    kc = np.where(sa2 > 0, kc, np.where(su2 > 0, np.inf, 0.0))
    return kc


def kc_instantaneous(u2, a2, su2, sa2, D):
    """KC of the current cycle: U = sqrt(u^2 + a^2 / w^2) with w^2 = sa2 / su2 (running moments),
    KC = 2 pi U / (w D).  Falls back to :func:`kc_from_moments` where the moments are degenerate."""
    u2, a2, su2, sa2 = (np.asarray(x, float) for x in (u2, a2, su2, sa2))
    with np.errstate(divide="ignore", invalid="ignore"):
        w2 = sa2 / su2
        U = np.sqrt(u2 + a2 / w2)
        kc = 2.0 * np.pi * U / (np.sqrt(w2) * D)
    ok = (su2 > 0) & (sa2 > 0) & np.isfinite(kc)
    return np.where(ok, kc, kc_from_moments(su2, sa2, D))


def sea_state_moments(pos, P, kind, wave, current, g):
    """Spectral moments (sigma_u^2, sigma_a^2) of the undisturbed relative flow at fixed points.

    ``pos`` (n,3) World points, ``P`` (n,3,3) World projector onto the plane of the law. Linear
    wave components are summed incoherently (mean square = half amplitude squared, horizontal and
    vertical parts in quadrature); the current adds |P u_c|^2 to sigma_u^2 (no acceleration).
    """
    from .advanced import current_velocity
    n = pos.shape[0]
    su2 = np.zeros(n)
    sa2 = np.zeros(n)
    z = np.minimum(pos[:, 2], 0.0)
    if kind in ("regular", "irregular", "fullDir"):
        h = wave["h"]
        w = np.atleast_1d(np.asarray(wave["w"], float))
        k = np.atleast_1d(np.asarray(wave["k"], float))
        dirs = np.atleast_1d(np.asarray(wave["dir"], float))
        for a, d in enumerate(dirs):
            if kind == "regular":
                if a > 0:
                    break
                amp = np.atleast_1d(float(wave["A"]))
            elif "A2d" in wave:
                amp = np.sqrt(wave["A2d"][:, a] * wave["dw"] * wave["dTheta"][a])
            else:
                amp = np.sqrt(wave["spread"][a] * np.asarray(wave["A"], float) * wave["dw"])
            kh = k * h
            kz = k[None, :] * z[:, None]
            deep = (kh > np.pi)[None, :]
            with np.errstate(over="ignore", invalid="ignore"):
                ch = np.where(deep, np.exp(kz), np.cosh(kz + kh[None, :]) / np.cosh(kh)[None, :])
                cv = np.where(deep, np.exp(kz), np.sinh(kz + kh[None, :]) / np.cosh(kh)[None, :])
            b = np.deg2rad(d)
            eh = np.array([np.cos(b), np.sin(b), 0.0])
            ph2 = np.einsum("nij,j->ni", P, eh)
            pz2 = P[:, :, 2]
            fh = np.einsum("ni,ni->n", ph2, ph2)[:, None]
            fv = np.einsum("ni,ni->n", pz2, pz2)[:, None]
            c = (amp * g * k / w)[None, :] ** 2 * 0.5 * (ch ** 2 * fh + cv ** 2 * fv)     # (n, nw)
            su2 += c.sum(1)
            sa2 += (c * w[None, :] ** 2).sum(1)
    uc = current_velocity(pos[:, 2], 1e30, current, 0.0)
    puc = np.einsum("nij,nj->ni", P, uc)
    su2 += np.einsum("ni,ni->n", puc, puc)
    return su2, sa2


class KCEstimator:
    """Per-point running estimate of KC (see module docstring)."""

    def __init__(self, D, method="running", value=None, window=20.0, su2=None, sa2=None):
        self.D = np.asarray(D, float)
        self.method = method
        self.value = value
        self.window = float(window)
        self.su2 = None if su2 is None else np.array(su2, float)
        self.sa2 = None if sa2 is None else np.array(sa2, float)
        self._prev = None            # (t, dv)
        self._last_u2 = None         # |u|^2 and |du/dt|^2 at the last major step (instantaneous)
        self._last_a2 = None

    def update(self, t, dv):
        """Feed the relative velocity (n,3), already projected, at a major step time ``t``."""
        if self.method not in ("running", "instantaneous"):
            return
        dv = np.asarray(dv, float)
        if self.su2 is None:
            self.su2 = np.einsum("ij,ij->i", dv, dv)
            self.sa2 = np.zeros(dv.shape[0])
        if self._prev is not None:
            dt = t - self._prev[0]
            if dt > 0:
                da = (dv - self._prev[1]) / dt
                alpha = 1.0 - np.exp(-dt / self.window)
                u2, a2 = np.einsum("ij,ij->i", dv, dv), np.einsum("ij,ij->i", da, da)
                self.su2 = self.su2 + alpha * (u2 - self.su2)
                self.sa2 = self.sa2 + alpha * (a2 - self.sa2)
                um = 0.5 * (dv + self._prev[1])          # velocity at the time of the difference quotient
                self._last_u2, self._last_a2 = np.einsum("ij,ij->i", um, um), a2
        self._prev = (t, dv.copy())

    def kc(self, n):
        if self.method == "fixed":
            return np.broadcast_to(np.asarray(self.value, float), (n,)).astype(float)
        if self.su2 is None:
            return np.zeros(n)
        if self.method == "instantaneous" and self._last_u2 is not None:
            return np.broadcast_to(kc_instantaneous(self._last_u2, self._last_a2, self.su2, self.sa2, self.D), (n,))
        return np.broadcast_to(kc_from_moments(self.su2, self.sa2, self.D), (n,))


# ==========================================================================================
# Coefficient model
# ==========================================================================================
class CoefficientModel:
    """Re / KC / seabed-gap dependent Cd and Ca for n points (elements or panels).

    Built from the ``coefficients`` dict (module docstring). ``n`` = number of points, ``D``
    broadcast to (n,). ``kc_init`` is an optional callable returning the sea-state moments
    (su2, sa2) used to start/keep the KC estimate.
    """

    VARS = ("re", "kc", "seabed")

    def __init__(self, cfg, n, waterDepth=None, wave_period=None, allow_ca=True, kc_init=None):
        cfg = dict(cfg or {})
        unknown = set(cfg) - {"D", "nu", "cd", "ca", "kc", "seabed_z", "axes"}
        if unknown:
            raise ValueError(f"unknown 'coefficients' keys: {sorted(unknown)}")
        if cfg.get("D") is None:
            raise ValueError("'coefficients' needs the characteristic diameter 'D' [m]")
        self.n = n
        self.D = np.broadcast_to(np.asarray(cfg["D"], float).ravel(), (n,)).astype(float) \
            if np.size(cfg["D"]) in (1, n) else None
        if self.D is None:
            raise ValueError(f"'coefficients'['D'] must be a scalar or have {n} entries")
        if np.any(self.D <= 0):
            raise ValueError("'coefficients'['D'] must be positive")
        self.nu = float(cfg.get("nu", 1.0e-6))
        self.laws = {}
        for coef in ("cd", "ca"):
            spec = cfg.get(coef) or {}
            if spec and coef == "ca" and not allow_ca:
                raise ValueError("added-mass ('ca') laws are not available for panel drag")
            bad = set(spec) - set(self.VARS)
            if bad:
                raise ValueError(f"'coefficients'['{coef}'] keys must be among {self.VARS}, got {sorted(bad)}")
            self.laws[coef] = {v: resolve_law(s, coef, v) for v, s in spec.items() if s is not None}
            if coef == "ca" and "re" in self.laws[coef]:
                raise ValueError("Reynolds-number laws are only supported for 'cd'")
            if sum(lw["mode"] == "absolute" for lw in self.laws[coef].values()) > 1:
                raise ValueError(f"at most one 'absolute' law for '{coef}'")
        self.axes = None if cfg.get("axes") is None else np.asarray(cfg["axes"], float).ravel()
        uses = {v for c in self.laws.values() for v in c}
        self.uses = uses
        # seabed
        self.seabed_z = None
        if "seabed" in uses:
            sz = cfg.get("seabed_z")
            if sz is None:
                if waterDepth is None or not np.isfinite(waterDepth):
                    raise ValueError("seabed-proximity laws need a finite waves.waterDepth or 'seabed_z'")
                sz = -float(waterDepth)
            self.seabed_z = float(sz)
        # KC
        kcfg = dict(method="running", value=None, window=None)
        kcfg.update(cfg.get("kc") or {})
        if kcfg["method"] not in ("running", "instantaneous", "sea_state", "fixed"):
            raise ValueError("'coefficients'['kc']['method'] must be 'running', 'instantaneous', 'sea_state' or 'fixed'")
        if kcfg["method"] == "fixed" and kcfg["value"] is None:
            raise ValueError("kc method 'fixed' needs 'value'")
        window = kcfg["window"]
        if window is None:
            window = 3.0 * wave_period if wave_period else 20.0
        self.kc_est = None
        if "kc" in uses:
            su2 = sa2 = None
            if kcfg["method"] != "fixed" and kc_init is not None:
                su2, sa2 = kc_init()
            self.kc_est = KCEstimator(self.D, kcfg["method"], kcfg["value"], window, su2, sa2)

    @property
    def active(self):
        return bool(self.uses)

    def numbers(self, dv_perp, z_gap=None):
        """Dimensionless numbers dict for the current state (dv_perp (n,3) projected rel. velocity)."""
        out = {}
        if "re" in self.uses:
            out["re"] = np.sqrt(np.einsum("ij,ij->i", dv_perp, dv_perp)) * self.D / self.nu
        if "kc" in self.uses:
            out["kc"] = self.kc_est.kc(self.n)
        if "seabed" in self.uses:
            out["seabed"] = (np.asarray(z_gap, float) - self.seabed_z) / self.D
        return out

    def apply(self, coef, base, nums):
        """Coefficient ``coef`` ('cd'|'ca') for every point; ``base`` (n,) base values."""
        laws = self.laws.get(coef) or {}
        if not laws:
            return np.asarray(base, float)
        items = list(laws.items())
        return combine(base, [lw for _, lw in items], [nums[v] for v, _ in items])
