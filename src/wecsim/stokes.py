"""Nonlinear regular waves: Fenton (1985) Stokes theory up to fifth order and a Fourier
stream-function solution (Rienecker & Fenton 1981) used as the high-accuracy reference.

Stokes theory (:class:`StokesWave`)
-----------------------------------
Fenton, J. D. (1985) "A fifth-order Stokes theory for steady waves", J. Waterway, Port, Coastal
and Ocean Eng. 111(2):216-234, doi:10.1061/(ASCE)0733-950X(1985)111:2(216).  The expansion
parameter is the actual steepness ``eps = k H / 2`` and the depth scale the actual mean depth, so
only one nonlinear equation (the dispersion relation, Fenton Eq. 23 or 26) has to be solved for
``k``.  The coefficients A_ij, B_ij, C_i, D_i, E_i are those of Fenton's Table 1 (checked against
his Table 2, column 4, in ``tests/test_stokes_waves.py``).  Skjelbreia & Hendrickson (1960) is the
historical fifth-order theory; Fenton (1985) shows it is wrong at fifth order (sign of one term
of the wave speed), so it is *not* used here.

Coordinates follow pywecsim: ``z`` is measured upwards from the mean water level, the wave travels
in direction ``beta`` and the phase is ``theta = k (x cos(beta) + y sin(beta)) - omega t``, so that
at order 1 the elevation, velocity and acceleration are identical to the linear (Airy) regular-wave
kinematics of :func:`wecsim.core.advanced.wave_kinematics`.

Truncation at order ``N`` (1..5):

* elevation and velocity potential: all terms ``eps**i`` with ``i <= N`` (Fenton Eqs. 12, 14);
* mean fluid speed ``ubar`` (Fenton Eq. 13; hence the dispersion relation for criterion 1): terms
  ``eps**p`` with ``p + 1 <= N``.  ``ubar`` multiplies the O(eps) oscillation in the boundary
  conditions, so the speed correction is a third-order effect: orders 1 and 2 use the linear
  dispersion relation (as ProteusDS: "the same dispersion relationship is used for both Airy and
  Stokes 2nd order"), orders 3-4 include ``eps^2 C2`` and order 5 ``eps^4 C4``;
* volume-flux terms ``D2, D4`` (Fenton Eq. 15; the wave-induced mass transport, which enters the
  criterion-2 dispersion relation and the Eulerian return flow): ``p <= N`` (they are O(eps^2)
  mean velocities, so a second-order wave in a closed tank carries its return current);
* pressure: Bernoulli in the frame moving with the wave (Fenton Eq. 29) written as
  ``p/rho = R' - g Y + ubar u' - (u'^2 + v^2)/2`` with ``R' = R - ubar^2/2``,
  ``k R'/g = kd + eps^2 (E2 - C0 C2) + eps^4 (E4 - C0 C4 - C2^2/2)`` truncated at ``p <= N``
  (``u'`` = oscillatory horizontal velocity, ``Y`` elevation above the bed).

With these rules the free-surface boundary-condition residuals are O(eps^(N+1)) (checked in the
tests, and for N = 5 reproducing the error orders of Fenton's Table 3).

Mean-flow ("current") criterion (Fenton 1985, cases 3 and 4):

* ``criterion=1`` (Stokes' first definition): the Eulerian mean current ``cE`` = ``current``;
  ``c = cE + ubar``.
* ``criterion=2`` (Stokes' second definition): the depth-averaged mass-transport velocity
  ``cS`` = ``current``; ``c = cS + Q/d``.  ``current = 0`` is the closed-wave-tank condition (the
  Eulerian return flow ``cE = c - ubar < 0`` is then part of the kinematics).

Fourier stream-function solution (:class:`StreamFunctionWave`)
---------------------------------------------------------------
Rienecker, M. M. & Fenton, J. D. (1981) "A Fourier approximation method for steady water waves",
J. Fluid Mech. 104:119-137, doi:10.1017/S0022112081002851, in the form of Fenton (1988) "The
numerical solution of steady water wave problems", Computers & Geosciences 14(3):357-368,
doi:10.1016/0098-3004(88)90066-0: N Fourier modes, collocation at N+1 surface points over half a
wavelength, Newton iteration with the wave height stepped up from linear theory.  It is exact to
round-off for any non-breaking steady wave (no small-steepness or Ursell restriction), so it serves
as the independent numerical reference for the Stokes expansion, and can itself be used as the
regular-wave kinematics (``waves.stokes = {'theory': 'fourier', 'nFourier': N}``).
"""
from __future__ import annotations

import math
import warnings

import numpy as np

__all__ = ["StokesWave", "StreamFunctionWave", "fenton_coefficients", "make_nonlinear_wave",
           "STOKES_DEFAULTS"]

#: defaults of ``waveClass.stokes`` (see :mod:`wecsim.waves`)
STOKES_DEFAULTS = {"theory": "stokes", "order": 5, "criterion": 1, "current": 0.0,
                   "includeMeanFlow": True, "nFourier": 24, "allowBreaking": False, "warnings": True}

_KD_CAP = 25.0       # coefficient evaluation: S = sech(2kd) < 1e-21 beyond this (deep-water limit)


# ------------------------------------------------------------------------------------------------
# Fenton (1985) Table 1
# ------------------------------------------------------------------------------------------------
def fenton_coefficients(kd):
    """Dimensionless coefficients of Fenton (1985), Table 1, as a dict (keys 'A11', ..., 'E4').

    ``kd`` may be ``inf`` (deep-water limit, Table 2 column 2).  For kd > 25 the deep-water limit
    is used (S = sech 2kd underflows); the A_ij are also returned normalised as
    ``a_ij = A_ij cosh(j kd)`` (keys ``'a11'`` ...), which stay finite in deep water.
    """
    kd = float(kd)
    kde = min(kd, _KD_CAP)
    S = 1.0 / math.cosh(2 * kde)
    sh = math.sinh(kde)
    th = math.tanh(kde)
    cth = 1.0 / th
    s1 = 1 - S
    c = {}
    c["A11"] = 1 / sh
    c["A22"] = 3 * S ** 2 / (2 * s1 ** 2)
    c["A31"] = (-4 - 20 * S + 10 * S ** 2 - 13 * S ** 3) / (8 * sh * s1 ** 3)
    c["A33"] = (-2 * S ** 2 + 11 * S ** 3) / (8 * sh * s1 ** 3)
    c["A42"] = (12 * S - 14 * S ** 2 - 264 * S ** 3 - 45 * S ** 4 - 13 * S ** 5) / (24 * s1 ** 5)
    c["A44"] = (10 * S ** 3 - 174 * S ** 4 + 291 * S ** 5 + 278 * S ** 6) / (48 * (3 + 2 * S) * s1 ** 5)
    c["A51"] = (-1184 + 32 * S + 13232 * S ** 2 + 21712 * S ** 3 + 20940 * S ** 4 + 12554 * S ** 5
                - 500 * S ** 6 - 3341 * S ** 7 - 670 * S ** 8) / (64 * sh * (3 + 2 * S) * (4 + S) * s1 ** 6)
    c["A53"] = (4 * S + 105 * S ** 2 + 198 * S ** 3 - 1376 * S ** 4 - 1302 * S ** 5 - 117 * S ** 6
                + 58 * S ** 7) / (32 * sh * (3 + 2 * S) * s1 ** 6)
    c["A55"] = (-6 * S ** 3 + 272 * S ** 4 - 1552 * S ** 5 + 852 * S ** 6 + 2029 * S ** 7
                + 430 * S ** 8) / (64 * sh * (3 + 2 * S) * (4 + S) * s1 ** 6)
    c["B22"] = cth * (1 + 2 * S) / (2 * s1)
    c["B31"] = -3 * (1 + 3 * S + 3 * S ** 2 + 2 * S ** 3) / (8 * s1 ** 3)
    c["B42"] = cth * (6 - 26 * S - 182 * S ** 2 - 204 * S ** 3 - 25 * S ** 4 + 26 * S ** 5) / (6 * (3 + 2 * S) * s1 ** 4)
    c["B44"] = cth * (24 + 92 * S + 122 * S ** 2 + 66 * S ** 3 + 67 * S ** 4 + 34 * S ** 5) / (24 * (3 + 2 * S) * s1 ** 4)
    c["B53"] = 9 * (132 + 17 * S - 2216 * S ** 2 - 5897 * S ** 3 - 6292 * S ** 4 - 2687 * S ** 5
                    + 194 * S ** 6 + 467 * S ** 7 + 82 * S ** 8) / (128 * (3 + 2 * S) * (4 + S) * s1 ** 6)
    c["B55"] = 5 * (300 + 1579 * S + 3176 * S ** 2 + 2949 * S ** 3 + 1188 * S ** 4 + 675 * S ** 5
                    + 1326 * S ** 6 + 827 * S ** 7 + 130 * S ** 8) / (384 * (3 + 2 * S) * (4 + S) * s1 ** 6)
    c["C0"] = math.sqrt(th)
    c["C2"] = math.sqrt(th) * (2 + 7 * S ** 2) / (4 * s1 ** 2)
    c["C4"] = math.sqrt(th) * (4 + 32 * S - 116 * S ** 2 - 400 * S ** 3 - 71 * S ** 4 + 146 * S ** 5) / (32 * s1 ** 5)
    c["D2"] = -math.sqrt(cth) / 2
    c["D4"] = math.sqrt(cth) * (2 + 4 * S + S ** 2 + 2 * S ** 3) / (8 * s1 ** 3)
    c["E2"] = th * (2 + 2 * S + 5 * S ** 2) / (4 * s1 ** 2)
    c["E4"] = th * (8 + 12 * S - 152 * S ** 2 - 308 * S ** 3 - 42 * S ** 4 + 77 * S ** 5) / (32 * s1 ** 5)
    for key in ("A11", "A22", "A31", "A33", "A42", "A44", "A51", "A53", "A55"):
        j = int(key[2])
        c["a" + key[1:]] = c[key] * math.cosh(j * kde)
    return c


# (i, j) index pairs of the A_ij / B_ij present in Fenton's solution
_AIJ = [(1, 1), (2, 2), (3, 1), (3, 3), (4, 2), (4, 4), (5, 1), (5, 3), (5, 5)]


def _hyp_ratio(j, k, Y, d):
    """cosh(j k Y)/cosh(j k d) and sinh(j k Y)/cosh(j k d) for Y (elevation above the bed), stable
    for large j k d (d may be inf: exp(j k (Y - d)) with Y - d = z)."""
    z = Y - d
    if not np.isfinite(d):
        e = np.exp(j * k * z)
        return e, e
    e1 = np.exp(j * k * z)                          # exp(jk(Y-d))
    e2 = np.exp(-j * k * (Y + d))                   # exp(-jk(Y+d))
    den = 1.0 + math.exp(-2 * j * k * d)
    return (e1 + e2) / den, (e1 - e2) / den


class _RegularNonlinearWave:
    """Common interface (elevation / kinematics / pressure) of the nonlinear regular waves."""

    H: float
    T: float
    d: float
    k: float
    c: float
    omega: float
    direction: float = 0.0

    def _phase(self, x, y, t):
        b = np.deg2rad(self.direction)
        return self.k * (np.asarray(x, float) * np.cos(b) + np.asarray(y, float) * np.sin(b)) - self.omega * t

    @property
    def wavelength(self):
        return 2 * np.pi / self.k

    def kinematics(self, pos, t, ramp=1.0, include_mean=None):
        """Fluid velocity ``u`` (N,3), local acceleration ``du/dt`` (N,3) and the elevation ``eta``
        (N,) at points ``pos`` (N,3) (World, z up from the mean water level) at time ``t``.

        ``ramp`` scales the wave (oscillatory part and mean flow).  The Eulerian mean current
        ``cE`` is included when ``include_mean`` (default: ``self.includeMeanFlow``).  Points above
        the instantaneous surface are evaluated by the (analytic) series as given; callers mask.
        """
        pos = np.asarray(pos, float).reshape(-1, 3)
        th = self._phase(pos[:, 0], pos[:, 1], t)
        uh, w, duh, dw = self._velocity2d(th, pos[:, 2])
        inc = self.includeMeanFlow if include_mean is None else include_mean
        b = np.deg2rad(self.direction)
        uh = ramp * (uh + (self.cE if inc else 0.0))
        cb, sb = np.cos(b), np.sin(b)
        u = np.stack([uh * cb, uh * sb, ramp * w], 1)
        a = ramp * np.stack([duh * cb, duh * sb, dw], 1)
        return u, a, ramp * self._eta(th)

    def elevation(self, x, y, t, ramp=1.0):
        """Free-surface elevation above the mean water level."""
        return ramp * self._eta(self._phase(x, y, t))

    def pressure(self, pos, t, rho, g=None, ramp=1.0):
        """Total pressure (Pa, gauge) at points ``pos`` (N,3): hydrostatic ``-rho g z`` plus the ramped
        wave (dynamic) part.  Not masked above the free surface."""
        pos = np.asarray(pos, float).reshape(-1, 3)
        g = self.g if g is None else g
        return -rho * g * pos[:, 2] + ramp * self.dynamic_pressure(pos, t, rho)

    def dynamic_pressure(self, pos, t, rho):
        """``p + rho g z`` (Pa) from Bernoulli in the frame moving with the wave (Fenton 1985 Eq. 29)."""
        pos = np.asarray(pos, float).reshape(-1, 3)
        th = self._phase(pos[:, 0], pos[:, 1], t)
        up, w, _, _ = self._velocity2d(th, pos[:, 2])
        return rho * (self._Rp + self._ubar_p * up - 0.5 * (up * up + w * w))

    def surface_residuals(self, n=64):
        """Free-surface boundary-condition residuals over one wavelength in the frame moving with the
        wave, dimensionless: returns ``(theta, r_kin, r_dyn)`` with
        ``r_kin = [w - (u' - ubar) d eta/dx] / sqrt(g/k)`` (kinematic) and
        ``r_dyn = [((u' - ubar)^2 + w^2)/2 + g eta - (R - g d)] k / g`` (dynamic/Bernoulli),
        ``eta`` above the mean water level."""
        th = np.arange(n) * 2 * np.pi / n
        eta = self._eta(th)
        detadth = self._deta(th)
        up, w, _, _ = self._velocity2d(th, eta)
        ub = self._ubar_p
        uu = up - ub
        sk = math.sqrt(self.g / self.k)
        r_kin = (w - uu * detadth * self.k) / sk
        r_dyn = (0.5 * (uu * uu + w * w) + self.g * eta - (self._Rp + 0.5 * ub * ub)) * self.k / self.g
        return th, r_kin, r_dyn


# ------------------------------------------------------------------------------------------------
class StokesWave(_RegularNonlinearWave):
    """Fenton (1985) Stokes wave of order 1..5 in finite (or infinite) depth.

    Parameters
    ----------
    H, T : wave height [m] and (absolute, Doppler-shifted) period [s].
    d : mean water depth [m] (``inf`` for deep water).
    order : 1..5.
    current, criterion : mean-flow specification (see module docstring).
    direction : propagation direction [deg].
    k : optional wavenumber; if given ``T`` is ignored for the dispersion solve and the wave speed
        follows from the criterion (``T = 2 pi / (k c)``).
    """

    def __init__(self, H, T=None, d=np.inf, order=5, g=9.81, current=0.0, criterion=1, direction=0.0,
                 k=None, includeMeanFlow=True):
        self.H, self.d, self.g = float(H), float(d), float(g)
        self.order = int(order)
        if self.order not in (1, 2, 3, 4, 5):
            raise ValueError("Stokes order must be 1..5")
        self.criterion = int(criterion)
        if self.criterion not in (1, 2):
            raise ValueError("Stokes current criterion must be 1 (Eulerian current) or 2 (mass transport)")
        self.current = float(current)
        self.direction = float(direction)
        self.includeMeanFlow = bool(includeMeanFlow)
        if k is None:
            if T is None:
                raise ValueError("StokesWave needs the period T or the wavenumber k")
            self.T = float(T)
            self.omega = 2 * np.pi / self.T
            self.k = self._solve_k()
        else:
            self.k = float(k)
        self._finish()
        if k is not None:
            self.T = 2 * np.pi / (self.k * self.c)
        self.omega = 2 * np.pi / self.T

    # ---- truncation helpers
    def _inc_speed(self, p):           # ubar, Q: eps**p included when p + 1 <= N
        return p + 1 <= self.order

    def _inc(self, p):                 # elevation, potential, Bernoulli constant
        return p <= self.order

    def _speed_terms(self, k):
        """(ubar, Q/d) [m/s] for wavenumber k."""
        kd = k * self.d
        cf = fenton_coefficients(kd)
        e = k * self.H / 2
        sg = math.sqrt(self.g / k)
        ub = cf["C0"] + (e ** 2 * cf["C2"] if self._inc_speed(2) else 0.0) + (e ** 4 * cf["C4"] if self._inc_speed(4) else 0.0)
        ub *= sg
        if np.isfinite(kd):
            qd = ub + sg * ((e ** 2 * cf["D2"] if self._inc(2) else 0.0)
                            + (e ** 4 * cf["D4"] if self._inc(4) else 0.0)) / kd
        else:
            qd = ub
        return ub, qd

    def _celerity(self, k):
        ub, qd = self._speed_terms(k)
        return self.current + (ub if self.criterion == 1 else qd)

    def _solve_k(self):
        from scipy.optimize import brentq
        w = 2 * np.pi / self.T
        f = lambda k: w / k - self._celerity(k)     # noqa: E731
        # bracket around the deep-water linear value
        k0 = w * w / self.g
        if np.isfinite(self.d):
            k0 = max(k0, w / math.sqrt(self.g * self.d))
        lo, hi = k0 * 1e-3, k0 * 1e3
        ks = np.geomspace(lo, hi, 400)
        fs = np.array([f(k) for k in ks])
        idx = np.nonzero(np.sign(fs[:-1]) * np.sign(fs[1:]) < 0)[0]
        if idx.size == 0:
            raise ValueError("Stokes dispersion relation has no solution (opposing current too strong?)")
        # several roots are possible with currents; take the one closest to the linear no-current k
        kl = _linear_k(w, self.d, self.g)
        cand = [brentq(f, ks[i], ks[i + 1], xtol=1e-14, rtol=1e-14, maxiter=200) for i in idx]
        return float(min(cand, key=lambda k: abs(math.log(k / kl))))

    def _finish(self):
        k = self.k
        self.kd = k * self.d
        self.eps = k * self.H / 2
        self.coef = cf = fenton_coefficients(self.kd)
        self.ubar, qd = self._speed_terms(k)
        self.c = self._celerity(k)
        self.Q = qd * self.d if np.isfinite(self.d) else np.inf
        self.cE = self.c - self.ubar                          # Eulerian mean current
        self.cS = self.c - qd if np.isfinite(self.d) else self.cE   # mass-transport velocity
        e, g = self.eps, self.g
        Rp = 0.0
        if self._inc(2):
            Rp += e ** 2 * (cf["E2"] - cf["C0"] * cf["C2"])
        if self._inc(4):
            Rp += e ** 4 * (cf["E4"] - cf["C0"] * cf["C4"] - 0.5 * cf["C2"] ** 2)
        self._Rp = g / k * Rp                                 # R' - g d
        self._ubar_p = self.ubar
        N = self.order
        # elevation as Fourier series k*eta' = sum_j e_j cos(j theta)
        B = cf
        ej = np.zeros(6)
        terms = {1: [(1, 1.0)], 2: [(2, B["B22"])], 3: [(1, B["B31"]), (3, -B["B31"])],
                 4: [(2, B["B42"]), (4, B["B44"])],
                 5: [(1, -(B["B53"] + B["B55"])), (3, B["B53"]), (5, B["B55"])]}
        for i in range(1, N + 1):
            for j, v in terms[i]:
                ej[j] += e ** i * v
        self._etaj = ej / k
        # velocity Fourier amplitudes: u' = sqrt(g/k) C0 sum_j j a_j [cosh(jkY)/cosh(jkd)] cos(j theta)
        aj = np.zeros(6)
        for (i, j) in _AIJ:
            if i <= N:
                aj[j] += e ** i * cf["a%d%d" % (i, j)]
        self._velj = math.sqrt(g / k) * cf["C0"] * aj * np.arange(6)     # includes the factor j

    # ---- evaluation
    def _eta(self, th):
        th = np.asarray(th, float)
        return sum(self._etaj[j] * np.cos(j * th) for j in range(1, 6) if self._etaj[j] != 0.0) + 0.0 * th

    def _deta(self, th):
        """d eta / d theta."""
        th = np.asarray(th, float)
        return sum(-j * self._etaj[j] * np.sin(j * th) for j in range(1, 6) if self._etaj[j] != 0.0) + 0.0 * th

    def _velocity2d(self, th, z):
        """(u', w, du'/dt, dw/dt) at phase ``th`` and elevation ``z`` above the MWL."""
        th = np.asarray(th, float)
        Y = np.asarray(z, float) + (self.d if np.isfinite(self.d) else 0.0)
        u = np.zeros(np.broadcast(th, Y).shape); w = np.zeros_like(u)
        du = np.zeros_like(u); dw = np.zeros_like(u)
        for j in range(1, 6):
            vj = self._velj[j]
            if vj == 0.0:
                continue
            if np.isfinite(self.d):
                ch, sh = _hyp_ratio(j, self.k, Y, self.d)
            else:
                ch = sh = np.exp(j * self.k * np.asarray(z, float))
            cj, sj = np.cos(j * th), np.sin(j * th)
            u += vj * ch * cj
            w += vj * sh * sj
            du += j * self.omega * vj * ch * sj
            dw -= j * self.omega * vj * sh * cj
        return u, w, du, dw

    def psi_residual(self, n=64):
        """Kinematic condition in Fenton's form (his Eq. 3): ``(psi(x, eta) + Q) k^(3/2) / g^(1/2)``
        on ``n`` points over one wavelength (finite depth only); ``Q`` truncated consistently
        (``Q_N = ubar_N d + sqrt(g/k^3) sum_{p<=N} eps^p D_p``)."""
        if not np.isfinite(self.d):
            raise ValueError("psi_residual needs a finite depth")
        th = np.arange(n) * 2 * np.pi / n
        eta = self._eta(th)
        Y = eta + self.d
        psi = -self.ubar * Y
        for j in range(1, 6):
            vj = self._velj[j]
            if vj != 0.0:
                _, sh = _hyp_ratio(j, self.k, Y, self.d)
                psi = psi + vj / (j * self.k) * sh * np.cos(j * th)
        cf, e, k, g = self.coef, self.eps, self.k, self.g
        Q = self.ubar * self.d + math.sqrt(g / k ** 3) * ((e ** 2 * cf["D2"] if self._inc(2) else 0.0)
                                                          + (e ** 4 * cf["D4"] if self._inc(4) else 0.0))
        return th, (psi + Q) * k ** 1.5 / math.sqrt(g)

    # ---- diagnostics
    def validity(self):
        """List of validity warnings (strings), ProteusDS-style (breaking limit, Ursell number,
        relative wavelength, series convergence)."""
        out = []
        L = self.wavelength
        kd = self.kd
        thd = math.tanh(kd) if np.isfinite(kd) else 1.0
        Hb = 0.142 * L * thd                                     # Miche (1944) breaking limit
        if self.H > Hb:
            out.append(f"wave height H={self.H:g} m exceeds the breaking limit 0.142 L tanh(kd) = {Hb:.4g} m")
        if np.isfinite(self.d):
            Ur = self.H * L ** 2 / self.d ** 3
            if Ur > 30:
                out.append(f"Ursell number H L^2/d^3 = {Ur:.3g} > 30: shallow-water (cnoidal) regime, "
                           "Stokes expansion not valid; consider theory='fourier'")
            if L / self.d > 10:
                out.append(f"L/d = {L / self.d:.3g} > 10: Fenton (1985) finds the Stokes theory inaccurate "
                           "for waves longer than ten depths; consider theory='fourier'")
        # convergence of the elevation series: highest-order contribution vs first order
        cf = self.coef
        e = self.eps
        mags = {2: abs(cf["B22"]) * e, 3: 2 * abs(cf["B31"]) * e ** 2,
                4: (abs(cf["B42"]) + abs(cf["B44"])) * e ** 3,
                5: (abs(cf["B53"] + cf["B55"]) + abs(cf["B53"]) + abs(cf["B55"])) * e ** 4}
        if self.order >= 2 and mags[self.order] > 0.2:
            out.append(f"order-{self.order} elevation term is {mags[self.order]:.2g} of the first-order term "
                       "(series poorly convergent)")
        return out


def _linear_k(w, d, g):
    from wecsim.bemio.wavenumber import calc_wave_number
    if not np.isfinite(d):
        return w * w / g
    return float(calc_wave_number(w, d, g, 0))


# ------------------------------------------------------------------------------------------------
class StreamFunctionWave(_RegularNonlinearWave):
    """Fourier stream-function steady wave (Rienecker & Fenton 1981; Fenton 1988).

    Solves the full nonlinear steady problem with ``N`` Fourier modes for height ``H``, absolute
    period ``T`` and depth ``d`` (finite) with the mean-flow ``criterion``/``current`` of
    :class:`StokesWave`.  The wave height is stepped up from linear theory in ``nsteps`` steps.
    """

    def __init__(self, H, T, d, N=24, g=9.81, current=0.0, criterion=1, direction=0.0, nsteps=None,
                 includeMeanFlow=True, tol=1e-14):
        if not np.isfinite(d):
            raise ValueError("StreamFunctionWave needs a finite depth (use a large depth for deep water)")
        self.H, self.T, self.d, self.g, self.N = float(H), float(T), float(d), float(g), int(N)
        self.current, self.criterion = float(current), int(criterion)
        self.direction = float(direction)
        self.includeMeanFlow = bool(includeMeanFlow)
        self.omega = 2 * np.pi / self.T
        self._solve(nsteps, tol)

    # ---- dimensionless residual (d = g = 1)
    def _unpack(self, z):
        N = self.N
        k = z[0]
        eta = z[1:N + 2]
        B = z[N + 2:2 * N + 2]
        ub, Q, R, c = z[2 * N + 2:2 * N + 6]
        return k, eta, B, ub, Q, R, c

    def _residual(self, z, Hd, wd, cur):
        N = self.N
        k, eta, B, ub, Q, R, c = self._unpack(z)
        m = np.arange(N + 1)
        j = np.arange(1, N + 1)
        ang = np.outer(m, j) * np.pi / N                    # (N+1, N)
        CH, SH = _hyp_matrix(j, k, eta)                      # (N+1, N) cosh(jk eta)/cosh(jk), sinh/cosh
        cosj, sinj = np.cos(ang), np.sin(ang)
        psi = -ub * eta + (SH * cosj) @ B + Q
        u = -ub + (j * k * CH * cosj) @ B
        w = (j * k * SH * sinj) @ B
        dyn = 0.5 * (u * u + w * w) + eta - R
        mean = (0.5 * eta[0] + eta[1:-1].sum() + 0.5 * eta[-1]) / N - 1.0
        hgt = eta[0] - eta[-1] - Hd
        disp = k * c - wd
        crit = (c - ub - cur) if self.criterion == 1 else (c - Q - cur)
        return np.concatenate([psi, dyn, [mean, hgt, disp, crit]])

    def _newton(self, z, args, tol, maxit=60):
        """Newton iteration with a forward-difference Jacobian; returns (z, max |residual|)."""
        z = np.array(z, float)
        f = self._residual(z, *args)
        res = np.abs(f).max()
        n = z.size
        for _ in range(maxit):
            if res < tol:
                break
            J = np.empty((n, n))
            for i in range(n):
                h = 1e-7 * max(1.0, abs(z[i]))
                zp = z.copy(); zp[i] += h
                J[:, i] = (self._residual(zp, *args) - f) / h
            try:
                dz = np.linalg.solve(J, -f)
            except np.linalg.LinAlgError:
                dz = np.linalg.lstsq(J, -f, rcond=None)[0]
            lam = 1.0
            for _ls in range(20):                       # simple backtracking
                zt = z + lam * dz
                ft = self._residual(zt, *args)
                rt = np.abs(ft).max()
                if np.isfinite(rt) and rt < res * (1 - 1e-4 * lam) or rt < tol:
                    break
                lam *= 0.5
            if not (np.isfinite(rt) and rt < res):
                break
            z, f, res = zt, ft, rt
        return z, res

    def _solve(self, nsteps, tol):
        d, g, N = self.d, self.g, self.N
        Hd = self.H / d
        wd = self.omega * math.sqrt(d / g)
        cur = self.current / math.sqrt(g * d)
        # linear first guess (Doppler-shifted dispersion)
        sw = StokesWave(min(Hd, 1e-3), 2 * np.pi / wd, 1.0, order=1, g=1.0, current=cur, criterion=1)
        k = sw.k
        ub = math.sqrt(math.tanh(k) / k)
        c = wd / k
        m = np.arange(N + 1)
        if nsteps is None:
            nsteps = max(2, int(math.ceil(Hd / (0.142 * 2 * np.pi / k * math.tanh(k)) * 12)))
        z = np.zeros(2 * N + 6)
        z[0] = k
        h0 = Hd / nsteps
        z[1:N + 2] = 1 + 0.5 * h0 * np.cos(m * np.pi / N)
        z[N + 2] = 0.5 * h0 * ub / math.tanh(k)
        z[2 * N + 2:] = [ub, ub, 0.5 * ub * ub + 1.0, c]
        prev = None
        for s in range(1, nsteps + 1):
            hs = Hd * s / nsteps
            guess = z if prev is None else 2 * z - prev
            zn, res = self._newton(guess, (hs, wd, cur), tol)
            if res > 1e-10:
                zn, res = self._newton(z, (hs, wd, cur), tol)
            if res > 1e-10:
                raise RuntimeError(f"stream-function solution did not converge (H/d={hs:.4g}, residual {res:.2e})")
            prev, z = z, zn
        self.residual_max = res
        k, eta, B, ub, Q, R, c = self._unpack(z)
        sv, sl = math.sqrt(g * d), d
        self.k = k / sl
        self.kd = k
        self.eps = self.k * self.H / 2
        self.c = c * sv
        self.ubar = ub * sv
        self.Q = Q * sv * sl
        self.R = R * g * d
        self.cE = self.c - self.ubar
        self.cS = self.c - self.Q / d
        self._B = B * sv * sl                       # dimensional stream-function coefficients
        self._etanodes = (eta - 1.0) * d
        # elevation cosine series (DCT-I through the N+1 nodes, exact interpolation)
        jj = np.arange(N + 1)
        wts = np.ones(N + 1); wts[0] = wts[-1] = 0.5
        Ej = (2.0 / N) * (np.cos(np.outer(jj, m) * np.pi / N) @ (wts * self._etanodes))
        Ej[0] *= 0.5; Ej[-1] *= 0.5
        self._Ej = Ej
        self._Rp = self.R - 0.5 * self.ubar ** 2 - g * d
        self._ubar_p = self.ubar
        self.T = 2 * np.pi / (self.k * self.c)

    def _eta(self, th):
        th = np.asarray(th, float)
        j = np.arange(self.N + 1)
        return np.cos(np.multiply.outer(th, j)) @ self._Ej

    def _deta(self, th):
        th = np.asarray(th, float)
        j = np.arange(self.N + 1)
        return -(np.sin(np.multiply.outer(th, j)) * j) @ self._Ej

    def _velocity2d(self, th, z):
        th = np.asarray(th, float)
        z = np.asarray(z, float)
        shp = np.broadcast(th, z).shape
        thf = np.broadcast_to(th, shp).ravel()
        Y = np.broadcast_to(z, shp).ravel() + self.d
        j = np.arange(1, self.N + 1)
        CH, SH = _hyp_matrix(j, self.k * self.d, Y / self.d)
        ang = np.multiply.outer(thf, j)
        cj, sj = np.cos(ang), np.sin(ang)
        kb = j * self.k * self._B
        u = (CH * cj) @ kb
        w = (SH * sj) @ kb
        du = (CH * sj) @ (j * self.omega * kb)
        dw = -(SH * cj) @ (j * self.omega * kb)
        return u.reshape(shp), w.reshape(shp), du.reshape(shp), dw.reshape(shp)


def _hyp_matrix(j, kd, eta):
    """cosh(j kd eta)/cosh(j kd), sinh(j kd eta)/cosh(j kd) for eta = Y/d (vector) -> (len(eta), len(j))."""
    eta = np.atleast_1d(np.asarray(eta, float))
    a = np.multiply.outer(eta - 1.0, j * kd)        # jk(Y-d)
    b = -np.multiply.outer(eta + 1.0, j * kd)       # -jk(Y+d)
    with np.errstate(over="ignore", under="ignore"):
        e1, e2 = np.exp(a), np.exp(b)
        den = 1.0 + np.exp(-2.0 * j * kd)
    return (e1 + e2) / den, (e1 - e2) / den


# ------------------------------------------------------------------------------------------------
def make_nonlinear_wave(cfg, H, T, depth, g, direction=0.0):
    """Build the nonlinear regular wave of ``waveClass.stokes`` (dict merged with STOKES_DEFAULTS)."""
    c = dict(STOKES_DEFAULTS)
    c.update(cfg or {})
    theory = str(c["theory"]).lower()
    if theory == "stokes":
        wv = StokesWave(H, T, depth, order=c["order"], g=g, current=c["current"], criterion=c["criterion"],
                        direction=direction, includeMeanFlow=c["includeMeanFlow"])
        msgs = wv.validity()
        if any("breaking" in m for m in msgs) and not c["allowBreaking"]:
            raise ValueError("Stokes wave: " + "; ".join(m for m in msgs if "breaking" in m)
                             + " (set waves.stokes['allowBreaking'] = True to override)")
    elif theory == "fourier":
        d = float(depth)
        wv = StreamFunctionWave(H, T, d, N=c["nFourier"], g=g, current=c["current"], criterion=c["criterion"],
                                direction=direction, includeMeanFlow=c["includeMeanFlow"])
        msgs = []
    else:
        raise ValueError("waves.stokes['theory'] must be 'stokes' or 'fourier'")
    if c["warnings"]:
        for m in msgs:
            warnings.warn("Stokes wave validity: " + m)
    wv.messages = msgs
    return wv
