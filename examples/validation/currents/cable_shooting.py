"""Independent static solution of an extensible cable in a (sheared) current — shooting method.

Used to validate MoorDyn-with-current in pywecsim (``validate_currents.py``). It shares no code
with ``wecsim`` or MoorDyn: the cable equilibrium is integrated along the *unstretched* arc
length s from the anchor (s = 0) to the fairlead (s = L)::

    dr/ds = (1 + |T|/EA) T/|T|,           dT/ds = -f(s)
    f = (0, 0, -w) + 1/2 rho d [ Cdn |u_n| u_n + pi Cdt |u_t| u_t ],   u = U(z(s)) (line at rest)

with w the submerged weight per unstretched length and u_n, u_t the current components normal /
tangential to the cable (the per-unit-unstretched-length drag definition of MoorDyn v2,
Hall 2015 / MoorDyn docs). The unknown anchor tension vector T(0) is found by Newton (scipy
``least_squares``) so that r(L) hits the fairlead. Seabed contact and bending are not modelled
(the validation geometry keeps the line suspended). Classical background: the towed/current-loaded
cable problem (Pode 1951, DTMB Rep. 687; Irvine 1981, *Cable Structures*).
"""
from __future__ import annotations

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares


def solve_cable(anchor, fairlead, L, w, EA, d, rho, Cdn, Cdt, current, T0_guess=None, n_out=401):
    """Return dict(s, r (n,3), T (n,3), Tmag (n,), T0, res) for current(z) -> (3,) velocity."""
    anchor = np.asarray(anchor, float)
    fairlead = np.asarray(fairlead, float)

    def rhs(s, y):
        r, T = y[:3], y[3:]
        Tm = np.linalg.norm(T)
        t = T / Tm
        u = np.asarray(current(r[2]), float)
        ut = (u @ t) * t
        un = u - ut
        f = np.array([0.0, 0.0, -w]) + 0.5 * rho * d * (Cdn * np.linalg.norm(un) * un
                                                       + np.pi * Cdt * np.linalg.norm(ut) * ut)
        return np.concatenate([(1 + Tm / EA) * t, -f])

    def shoot(T0, dense=False):
        sol = solve_ivp(rhs, (0.0, L), np.concatenate([anchor, T0]), method="DOP853", rtol=1e-11,
                        atol=1e-9, dense_output=dense)
        return sol

    def resid(T0):
        return shoot(T0).y[:3, -1] - fairlead

    if T0_guess is None:
        c = fairlead - anchor
        T0_guess = np.array([c[0], c[1], 0.0]) / max(np.hypot(c[0], c[1]), 1e-9) * w * L * 0.5
        T0_guess[2] = 0.1 * w * L
    res = least_squares(resid, T0_guess, xtol=1e-14, ftol=1e-14, gtol=1e-14, method="lm")
    sol = shoot(res.x, dense=True)
    s = np.linspace(0.0, L, n_out)
    Y = sol.sol(s)
    return dict(s=s, r=Y[:3].T, T=Y[3:].T, Tmag=np.linalg.norm(Y[3:], axis=0), T0=res.x,
                res=float(np.abs(resid(res.x)).max()), sol=sol)


def elastic_catenary_check(H, V, w, EA, L):
    """Closed-form elastic catenary (Irvine 1981, Eq. 2.24): horizontal / vertical span of a line
    with anchor tension components (H, V) — used as a solver self-check for U = 0."""
    s = L
    x = H * s / EA + H / w * (np.arcsinh((V + w * s) / H) - np.arcsinh(V / H))
    z = w * s * s / (2 * EA) + V * s / EA + H / w * (np.sqrt(1 + ((V + w * s) / H) ** 2) - np.sqrt(1 + (V / H) ** 2))
    return x, z
