"""Closed-form cable/beam solutions used to verify seabed friction and bending stiffness.

* :func:`cantilever_elastica` -- large-deflection (inextensible Euler-Bernoulli elastica)
  cantilever under a vertical (non-follower) tip load, exact solution in elliptic integrals (the
  classical problem tabulated by Mattiasson 1981, IJNME 17:145-153, doi:10.1002/nme.1620170113;
  computed here independently), plus the deflected shape by integrating the elastica ODE.
* :func:`cantilever_small_deflection` -- linear Euler-Bernoulli tip / distributed load shapes.
* :func:`grounded_catenary` -- elastic catenary partly resting on a seabed with Coulomb friction
  (the quasi-static mooring line model of Jonkman 2007, NREL/TP-500-41958, also used by FAST/MAP
  and WEC-Sim's ``nonLinearStaticMooring.m``): fairlead excursions, anchor tension and the
  tension distribution along the grounded part.
"""
from __future__ import annotations

import math

import numpy as np


# ------------------------------------------------------------------------------------------
# elastica
# ------------------------------------------------------------------------------------------
def cantilever_elastica(alpha):
    """Cantilever (clamped horizontally at s = 0, length L) under a vertical tip load P,
    ``alpha = P L^2 / EI``. Exact elliptic-integral solution.

    With phi(s) the slope angle (phi(0) = 0, tip angle phi0) the elastica EI phi'' = -P cos(phi)
    integrates once to EI phi'^2 / 2 = P (sin phi0 - sin phi). The substitution
    1 + sin(phi) = 2 k^2 sin^2(psi), k^2 = (1 + sin phi0) / 2, gives::

        sqrt(alpha)  = K(k) - F(psi1, k),                 sin(psi1) = 1 / (k sqrt(2))
        x_tip / L    = sqrt(2 sin(phi0) / alpha)
        y_tip / L    = 1 - 2 (E(k) - E(psi1, k)) / sqrt(alpha)   (vertical deflection)

    Returns ``dict(phi0, k, x_tip, y_tip, u_tip)`` with lengths normalised by L
    (``u_tip = 1 - x_tip`` is the horizontal tip displacement).
    """
    from scipy.optimize import brentq
    from scipy.special import ellipe, ellipeinc, ellipk, ellipkinc
    if alpha <= 0:
        return {"phi0": 0.0, "k": math.sqrt(0.5), "x_tip": 1.0, "y_tip": 0.0, "u_tip": 0.0}

    def parts(phi0):
        m = (1 + math.sin(phi0)) / 2
        psi1 = math.asin(min(1.0, 1 / math.sqrt(2 * m)))
        return m, psi1

    def resid(phi0):
        m, psi1 = parts(phi0)
        return ellipk(m) - ellipkinc(psi1, m) - math.sqrt(alpha)

    phi0 = brentq(resid, 1e-14, math.pi / 2 - 1e-14, xtol=1e-15, rtol=1e-15)
    m, psi1 = parts(phi0)
    x = math.sqrt(2 * math.sin(phi0) / alpha)
    y = 1 - 2 * (ellipe(m) - ellipeinc(psi1, m)) / math.sqrt(alpha)
    return {"phi0": phi0, "k": math.sqrt(m), "x_tip": x, "y_tip": y, "u_tip": 1 - x}


def cantilever_elastica_shape(alpha, n=201):
    """Deflected shape (x(s), y(s), phi(s)) / L of :func:`cantilever_elastica` at ``n`` equally
    spaced arc-length stations, by integrating x' = cos phi, y' = sin phi,
    phi' = sqrt(2 alpha (sin phi0 - sin phi)) from the exact tip angle (rtol 1e-11).
    ``y`` is the downward deflection."""
    from scipy.integrate import solve_ivp
    sol0 = cantilever_elastica(alpha)
    phi0 = sol0["phi0"]
    # integrate the first-order system phi'' = -alpha cos(phi), phi(0)=0, phi'(0)=sqrt(2 alpha sin phi0)
    s = np.linspace(0, 1, n)
    rhs = lambda _, u: [math.cos(u[2]), math.sin(u[2]), u[3], -alpha * math.cos(u[2])]  # noqa: E731
    r = solve_ivp(rhs, (0, 1), [0, 0, 0, math.sqrt(2 * alpha * math.sin(phi0))], t_eval=s,
                  rtol=1e-12, atol=1e-13, method="DOP853")
    return s, r.y[0], r.y[1], r.y[2]


def cantilever_small_deflection(x, L, EI, P=0.0, q=0.0):
    """Linear Euler-Bernoulli cantilever deflection (downward positive) at ``x`` for a tip load
    ``P`` and a uniform load ``q`` per unit length."""
    x = np.asarray(x, float)
    return P * x ** 2 * (3 * L - x) / (6 * EI) + q * x ** 2 * (6 * L ** 2 - 4 * L * x + x ** 2) / (24 * EI)


# ------------------------------------------------------------------------------------------
# grounded elastic catenary with seabed friction (Jonkman 2007)
# ------------------------------------------------------------------------------------------
def grounded_catenary(H, V, L, w, EA, CB):
    """Elastic catenary with the anchor end on a flat seabed, fairlead tensions ``H`` (horizontal)
    and ``V`` (vertical), unstretched length ``L``, submerged weight ``w`` [N/m], axial stiffness
    ``EA`` and seabed friction coefficient ``CB`` (requires a grounded part, ``V < w L``).

    Grounded length L_B = L - V/w. The horizontal tension on the seabed decreases linearly from H
    at the touchdown point by CB w per unit length until it reaches zero (Coulomb friction fully
    mobilised towards the anchor)::

        T(s) = max(H - CB w (L_B - s), 0),  0 <= s <= L_B (s from the anchor)
        H_A  = max(H - CB w L_B, 0),  V_A = 0
        x_F  = L_B + H/w asinh(V/H) + H L / EA
               + CB w / (2 EA) [ -L_B^2 + (L_B - H/(CB w)) max(L_B - H/(CB w), 0) ]
        z_F  = H/w (sqrt(1 + (V/H)^2) - 1) + V^2 / (2 EA w)

    These are Eqs. (2-37a,b) (excursions), (2-38) (L_B), (2-42) (anchor tension) and (2-46)
    (effective tension on the seabed) of Jonkman (2007), NREL/TP-500-41958, doi:10.2172/921803.

    Returns ``dict(LB, x_F, z_F, H_A, tension(s))``.
    """
    LB = L - V / w
    if LB <= 0:
        raise ValueError("grounded_catenary: no line on the seabed (V >= w L)")
    lam = LB - H / (CB * w) if CB > 0 else -np.inf
    x = LB + H / w * math.asinh(V / H) + H * L / EA
    if CB > 0:
        x += CB * w / (2 * EA) * (-LB ** 2 + lam * max(lam, 0.0))
    z = H / w * (math.sqrt(1 + (V / H) ** 2) - 1) + V ** 2 / (2 * EA * w)
    HA = max(H - CB * w * LB, 0.0)

    def tension(s):
        s = np.asarray(s, float)
        return np.maximum(H - CB * w * (LB - s), 0.0)

    return {"LB": LB, "x_F": x, "z_F": z, "H_A": HA, "tension": tension}


def solve_grounded_catenary(xF, zF, L, w, EA, CB, HV0=None):
    """Fairlead tensions (H, V) such that :func:`grounded_catenary` reaches the fairlead
    excursions ``(xF, zF)`` relative to the anchor. Returns ``(H, V, dict)``."""
    from scipy.optimize import fsolve
    if HV0 is None:
        HV0 = (max(w * zF, 1.0), w * zF * 1.2)

    def f(hv):
        H, V = abs(hv[0]) + 1e-9, hv[1]
        V = min(V, w * L * (1 - 1e-9))
        r = grounded_catenary(H, V, L, w, EA, CB)
        return [r["x_F"] - xF, r["z_F"] - zF]

    hv = fsolve(f, HV0, xtol=1e-13)
    H, V = abs(hv[0]), hv[1]
    return H, V, grounded_catenary(H, V, L, w, EA, CB)
