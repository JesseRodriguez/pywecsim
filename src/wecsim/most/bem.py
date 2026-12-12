"""Blade-element-momentum aerodynamics of MOST (numba-accelerated, line-by-line ports).

* :func:`bem_blade_loads` == MATLAB Function block ``MOST_Lib/Wind turbine/Aerodynamics + Control/
  Aeroloads/BEM/BEM`` (``aeroLoadsType = 1``): per-blade root loads ``F_aero_r_bl (6x3)`` from the
  turbulent wind field, the hub states (no tilt), azimuth, rotor speed and blade pitch.
* :func:`bem_rotor_steady` == local function ``BEM`` of ``mostData/windTurbine/control/
  Steady_States_*.m`` / ``Controller_*.m`` / ``aeroloads/AeroLoads_*.m`` (uniform wind, rigid
  rotor, loads summed in the hub frame).
* :func:`relative_wind` == MATLAB Function ``Calc Relative Wind`` used by the look-up-table
  aero model (``aeroLoadsType = 0``).

MATLAB semantics kept: ``interp1`` (linear, NaN outside), ``interp3`` (trilinear, NaN outside),
the induction-factor carry-over between blade nodes, the bisection ``Root_find`` and the NaN
patching of the load distribution.
"""
from __future__ import annotations

import math

import numpy as np

try:  # pragma: no cover - numba is optional but strongly recommended
    from numba import njit
except Exception:  # pragma: no cover
    def njit(*a, **k):
        if a and callable(a[0]):
            return a[0]
        return lambda f: f

__all__ = ["BEMData", "bem_blade_loads", "bem_rotor_steady", "relative_wind", "make_bem_data", "bem_blade_2d"]


# ------------------------------------------------------------------------------------------------
@njit(cache=True, error_model="numpy")
def _interp1(xg, yg, x):
    """MATLAB interp1(xg, yg, x) linear; NaN outside [xg0, xgN] or for NaN x."""
    n = xg.size
    if not (x >= xg[0] and x <= xg[n - 1]):
        return np.nan
    lo, hi = 0, n - 1
    while hi - lo > 1:
        mid = (lo + hi) >> 1
        if xg[mid] <= x:
            lo = mid
        else:
            hi = mid
    x0, x1 = xg[lo], xg[hi]
    if x == x1:
        return yg[hi]
    return yg[lo] + (x - x0) / (x1 - x0) * (yg[hi] - yg[lo])


@njit(cache=True, error_model="numpy")
def _bracket(g, x):
    """Index i and weight w with g[i] <= x <= g[i+1]; i = -1 if outside (NaN result)."""
    n = g.size
    if not (x >= g[0] and x <= g[n - 1]):
        return -1, 0.0
    if n == 1:
        return 0, 0.0
    lo, hi = 0, n - 1
    while hi - lo > 1:
        mid = (lo + hi) >> 1
        if g[mid] <= x:
            lo = mid
        else:
            hi = mid
    return lo, (x - g[lo]) / (g[hi] - g[lo])


@njit(cache=True, error_model="numpy")
def _interp3(X, Y, Z, V, x, y, z, k):
    """interp3(Ydiscr, Xdiscr, Zdiscr, wind(:,:,:,k), y, x, z): trilinear on V[ix,iy,iz,k]."""
    ix, wx = _bracket(X, x)
    iy, wy = _bracket(Y, y)
    iz, wz = _bracket(Z, z)
    if ix < 0 or iy < 0 or iz < 0:
        return np.nan
    jx = min(ix + 1, X.size - 1)
    jy = min(iy + 1, Y.size - 1)
    jz = min(iz + 1, Z.size - 1)
    c00 = V[ix, iy, iz, k] * (1 - wx) + V[jx, iy, iz, k] * wx
    c10 = V[ix, jy, iz, k] * (1 - wx) + V[jx, jy, iz, k] * wx
    c01 = V[ix, iy, jz, k] * (1 - wx) + V[jx, iy, jz, k] * wx
    c11 = V[ix, jy, jz, k] * (1 - wx) + V[jx, jy, jz, k] * wx
    c0 = c00 * (1 - wy) + c10 * wy
    c1 = c01 * (1 - wy) + c11 * wy
    return c0 * (1 - wz) + c1 * wz


@njit(cache=True, error_model="numpy")
def _Rx(p):
    c, s = math.cos(p), math.sin(p)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


@njit(cache=True, error_model="numpy")
def _Ry(p):
    c, s = math.cos(p), math.sin(p)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


@njit(cache=True, error_model="numpy")
def _Rz(p):
    c, s = math.cos(p), math.sin(p)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


@njit(cache=True, error_model="numpy")
def _coeffs(af, afi, node, alfa):
    j = afi[node] - 1
    a = af[:, 0, j]
    return _interp1(a, af[:, 1, j], alfa), _interp1(a, af[:, 2, j], alfa), _interp1(a, af[:, 3, j], alfa)


@njit(cache=True, error_model="numpy")
def _lossF(phi, r, R0, R1):
    Ftip = 2 / math.pi * math.acos(math.exp(-1.5 * (R1 - r) / r / abs(math.sin(phi + 1e-5))))
    Fhub = 2 / math.pi * math.acos(math.exp(-1.5 * (r - R0) / r / abs(math.sin(phi + 1e-5))))
    return Ftip * Fhub


@njit(cache=True, error_model="numpy")
def _R(phi, U, blpitch, omega, s, node, twist, af, afi, r, R0, R1):
    alfa = (phi - blpitch) * 180 / math.pi - twist[node]
    CL, CD, _ = _coeffs(af, afi, node, alfa)
    Cn = CL * math.cos(phi) + CD * math.sin(phi)
    Ct = CL * math.sin(phi) - CD * math.cos(phi)
    F = _lossF(phi, r[node], R0, R1)
    k = s * Cn / 4 / F / math.sin(phi) ** 2
    kt = s * Ct / 4 / F / math.sin(phi) / math.cos(phi)
    if k <= 2 / 3:
        a = k / (1 + k)
    else:
        g1 = 2 * F * k - (10 / 9 - F)
        g2 = 2 * F * k - F * (4 / 3 - F)
        g3 = 2 * F * k - (25 / 9 - 2 * F) + 1e-6
        a = (g1 - math.sqrt(g2)) / g3 if g2 >= 0 else np.nan
    at = kt / (1 - kt)
    return math.sin(phi) / (1 - a) - math.cos(phi) / (omega * r[node] / U * (1 + at))


@njit(cache=True, error_model="numpy")
def _Rpb(phi, U, blpitch, omega, s, node, twist, af, afi, r, R0, R1):
    alfa = (phi - blpitch) * 180 / math.pi - twist[node]
    CL, CD, _ = _coeffs(af, afi, node, alfa)
    Cn = CL * math.cos(phi) + CD * math.sin(phi)
    Ct = CL * math.sin(phi) - CD * math.cos(phi)
    F = _lossF(phi, r[node], R0, R1)
    k = s * Cn / 4 / F / math.sin(phi) ** 2
    kt = s * Ct / 4 / F / math.sin(phi) / math.cos(phi)
    return math.sin(phi) * (1 - k) - math.cos(phi) / (omega * r[node] / U) * (1 - kt)


@njit(cache=True, error_model="numpy")
def _root_find(which, a, b, U, blpitch, omega, s, node, twist, af, afi, r, R0, R1, tol2, maxit2, ftol2):
    if which == 0:
        fa = _R(a, U, blpitch, omega, s, node, twist, af, afi, r, R0, R1)
        fb = _R(b, U, blpitch, omega, s, node, twist, af, afi, r, R0, R1)
    else:
        fa = _Rpb(a, U, blpitch, omega, s, node, twist, af, afi, r, R0, R1)
        fb = _Rpb(b, U, blpitch, omega, s, node, twist, af, afi, r, R0, R1)
    it = 0
    sm = b
    while abs((b - a) / a) > tol2 and it < maxit2 and abs(fb) > ftol2:
        it += 1
        sm = (a + b) / 2
        if which == 0:
            fs = _R(sm, U, blpitch, omega, s, node, twist, af, afi, r, R0, R1)
        else:
            fs = _Rpb(sm, U, blpitch, omega, s, node, twist, af, afi, r, R0, R1)
        if fa * fs < 0:
            b = sm
            fb = fs
        else:
            a = sm
            fa = fs
    return sm


@njit(cache=True, error_model="numpy")
def _node_loads(vx, vy, blpitch, omega, node, a, at, twist, chord, af, afi, r, R0, R1, rho,
                tol, maxit, tol2, maxit2, ftol2, epsr, vyV=np.nan):
    """Induction iteration + fallback root search for one blade node.

    Returns (pn, pt, pm, a, at) with the load per unit length [Cn, Ct, CM*c]*0.5*rho*c*Vrel^2.
    """
    VXoverVY = vx / vy
    if math.isnan(vyV):      # tangential speed used in Vrel (differs only in AeroLoads_*.m)
        vyV = vy
    s = 3 * chord[node] / 2 / math.pi / r[node]
    i = 1
    eps = 1.0
    Cn = 0.0
    Ct = 0.0
    CM = 0.0
    while eps > tol and i <= maxit:
        phi_i = math.atan((1 - a) / (1 + at) * VXoverVY)
        alfa = (phi_i - blpitch) * 180 / math.pi - twist[node]
        CL, CD, CM = _coeffs(af, afi, node, alfa)
        Cn = CL * math.cos(phi_i) + CD * math.sin(phi_i)
        Ct = CL * math.sin(phi_i) - CD * math.cos(phi_i)
        F = _lossF(phi_i, r[node], R0, R1)
        k = s * Cn / 4 / F / math.sin(phi_i) ** 2
        kt = s * Ct / 4 / F / math.sin(phi_i) / math.cos(phi_i)
        if phi_i > 0 and k <= 2 / 3:
            a = k / (1 + k)
        elif phi_i > 0 and k > 2 / 3:
            g1 = 2 * F * k - (10 / 9 - F)
            g2 = 2 * F * k - F * (4 / 3 - F)
            g3 = 2 * F * k - (25 / 9 - 2 * F)
            a = (g1 - math.sqrt(g2)) / g3 if g2 >= 0 else np.nan
        elif phi_i < 0 and k > 1:
            a = k / (k - 1)
        elif k <= 1 and phi_i < 0:
            a = 0.0
        at = kt / (1 - kt)
        phi_f = math.atan((1 - a) / (1 + at) * VXoverVY)
        i += 1
        eps = abs((phi_i - phi_f) / phi_i)
    if i > maxit or a == 0:
        U = vx
        if _R(epsr, U, blpitch, omega, s, node, twist, af, afi, r, R0, R1) * \
                _R(math.pi / 2 - epsr, U, blpitch, omega, s, node, twist, af, afi, r, R0, R1) < 0:
            phi = _root_find(0, epsr, math.pi / 2, U, blpitch, omega, s, node, twist, af, afi, r, R0, R1,
                             tol2, maxit2, ftol2)
        elif _Rpb(-math.pi / 4, U, blpitch, omega, s, node, twist, af, afi, r, R0, R1) * \
                _Rpb(-epsr, U, blpitch, omega, s, node, twist, af, afi, r, R0, R1) < 0:
            phi = _root_find(1, -math.pi / 4, -epsr, U, blpitch, omega, s, node, twist, af, afi, r, R0, R1,
                             tol2, maxit2, ftol2)
        else:
            phi = _root_find(0, math.pi / 2 + epsr, math.pi - epsr, U, blpitch, omega, s, node, twist, af,
                             afi, r, R0, R1, tol2, maxit2, ftol2)
        alfa = (phi - blpitch) * 180 / math.pi - twist[node]
        CL, CD, CM = _coeffs(af, afi, node, alfa)
        Cn = CL * math.cos(phi) + CD * math.sin(phi)
        Ct = CL * math.sin(phi) - CD * math.cos(phi)
        F = _lossF(phi, r[node], R0, R1)
        kt = s * Ct / 4 / F / math.sin(phi) / math.cos(phi)
        at = kt / (1 - kt)
        Vrel2 = (vyV * (1 + at) / math.cos(phi)) ** 2
    else:
        Vrel2 = (vx * (1 - a)) ** 2 + (vyV * (1 + at)) ** 2
    q = 0.5 * rho * chord[node] * Vrel2
    pn, pt, pm = q * Cn, q * Ct, q * CM * chord[node]
    if math.isnan(a) or math.isnan(at):
        a = 0.0
        at = 0.0
    return pn, pt, pm, a, at


@njit(cache=True, error_model="numpy")
def _fill_nan(p):
    """Remove NaN: linear interpolation over [0; p; 0] (index abscissa) per column."""
    n = p.shape[0]
    for c in range(p.shape[1]):
        has = False
        for i in range(n):
            if math.isnan(p[i, c]):
                has = True
                break
        if not has:
            continue
        ty = np.zeros(n + 2)
        ty[1:n + 1] = p[:, c]
        xs = np.empty(n + 2)
        ys = np.empty(n + 2)
        m = 0
        for i in range(n + 2):
            if not math.isnan(ty[i]):
                xs[m] = i
                ys[m] = ty[i]
                m += 1
        for i in range(1, n + 1):
            if math.isnan(ty[i]):
                # interp1 over the valid points (endpoints are 0 -> always bracketed)
                j = 0
                while xs[j + 1] < i:
                    j += 1
                w = (i - xs[j]) / (xs[j + 1] - xs[j])
                p[i - 1, c] = ys[j] + w * (ys[j + 1] - ys[j])
    return p


# ------------------------------------------------------------------------------------------------
@njit(cache=True, error_model="numpy")
def _bem_blades(WX, WY, WZ, W, q, blpitch, Rtilt, Rprecone, cosprec, twist, chord, crvang, swpac,
                crvac, r, rint, af, afi, R0, R1, rho, tol, maxit, tol2, maxit2, ftol2, epsr):
    nn = r.size
    F = np.zeros((6, 3))
    R_02hu = _Rx(q[3]) @ _Ry(q[4]) @ _Rz(q[5]) @ Rtilt
    w_rot = q[9:12] + R_02hu @ np.array([q[13], 0.0, 0.0])
    p0 = q[0:3]
    v0 = q[6:9]
    for bl in range(3):
        R_root = R_02hu @ _Rx(q[12] + 2 * math.pi / 3 * bl) @ Rprecone
        a = 0.0
        at = 0.0
        pntm = np.zeros((nn, 3))
        for node in range(nn):
            ca, sa = math.cos(crvang[node]), math.sin(crvang[node])
            R_node = R_root @ np.array([[ca, 0.0, sa], [0.0, 1.0, 0.0], [-sa, 0.0, ca]])
            rn = p0 + R_root @ np.array([crvac[node], swpac[node], r[node]])
            d = rn - p0
            vn = v0 + np.array([w_rot[1] * d[2] - w_rot[2] * d[1], w_rot[2] * d[0] - w_rot[0] * d[2],
                                w_rot[0] * d[1] - w_rot[1] * d[0]])
            vw = np.array([_interp3(WX, WY, WZ, W, rn[0], rn[1], rn[2], 0),
                           _interp3(WX, WY, WZ, W, rn[0], rn[1], rn[2], 1),
                           _interp3(WX, WY, WZ, W, rn[0], rn[1], rn[2], 2)])
            vrel = R_node.T @ (vw - vn)
            pn, pt, pm, a, at = _node_loads(vrel[0], vrel[1], blpitch, q[13], node, a, at, twist, chord, af,
                                            afi, r, R0, R1, rho, tol, maxit, tol2, maxit2, ftol2, epsr)
            pntm[node, 0] = pn
            pntm[node, 1] = pt
            pntm[node, 2] = pm
        pntm = _fill_nan(pntm)
        f0 = f1 = f2 = f3 = f4 = f5 = 0.0
        for n in range(nn):
            c, s_ = math.cos(crvang[n]), math.sin(crvang[n])
            pn, pt, pm = pntm[n, 0], pntm[n, 1], pntm[n, 2]
            f0 += rint[n] * pn * c
            f1 += -rint[n] * pt
            f2 += rint[n] * pn * (-s_)
            f3 += rint[n] * (pt * (r[n] - R0) * cosprec + pm * s_ + pn * (-s_) * swpac[n])
            f4 += rint[n] * (pn * (r[n] - R0))
            f5 += rint[n] * (pm * c - pn * c * swpac[n] - pt * crvac[n])
        F[0, bl] = f0; F[1, bl] = f1; F[2, bl] = f2
        F[3, bl] = f3; F[4, bl] = f4; F[5, bl] = f5
    return F


@njit(cache=True, error_model="numpy")
def _bem_steady(wind, omega, blpitch, Rtilt, Rprecone, cosprec, rhub, twist, chord, crvang, swpac, crvac,
                r, rint, af, afi, R0, R1, rho, tol, maxit, tol2, maxit2, ftol2, epsr):
    nn = r.size
    F = np.zeros(6)
    w_rot = Rtilt @ np.array([omega, 0.0, 0.0])
    for bl in range(3):
        R_h2bl = _Rx(2 * math.pi / 3 * bl) @ Rprecone
        R_root = Rtilt @ R_h2bl
        a = 0.0
        at = 0.0
        pntm = np.zeros((nn, 3))
        for node in range(nn):
            ca, sa = math.cos(crvang[node]), math.sin(crvang[node])
            R_node = R_root @ np.array([[ca, 0.0, sa], [0.0, 1.0, 0.0], [-sa, 0.0, ca]])
            d = R_root @ np.array([crvac[node], swpac[node], r[node]])
            vn = np.array([w_rot[1] * d[2] - w_rot[2] * d[1], w_rot[2] * d[0] - w_rot[0] * d[2],
                           w_rot[0] * d[1] - w_rot[1] * d[0]])
            vrel = R_node.T @ (np.array([wind, 0.0, 0.0]) - vn)
            pn, pt, pm, a, at = _node_loads(vrel[0], vrel[1], blpitch, omega, node, a, at, twist, chord, af,
                                            afi, r, R0, R1, rho, tol, maxit, tol2, maxit2, ftol2, epsr)
            pntm[node, 0] = pn
            pntm[node, 1] = pt
            pntm[node, 2] = pm
        pntm = _fill_nan(pntm)
        fa = np.zeros(3)
        fb = np.zeros(3)
        for n in range(nn):
            c, s_ = math.cos(crvang[n]), math.sin(crvang[n])
            pn, pt, pm = pntm[n, 0], pntm[n, 1], pntm[n, 2]
            fa[0] += rint[n] * pn * c
            fa[1] += -rint[n] * pt
            fa[2] += rint[n] * pn * (-s_)
            fb[0] += rint[n] * (pt * r[n] * cosprec + pm * s_ + pn * (-s_) * swpac[n])
            fb[1] += rint[n] * (pn * r[n])
            fb[2] += rint[n] * (pm * c - pn * c * swpac[n] - pt * crvac[n])
        F[0:3] += R_h2bl @ fa
        F[3:6] += R_h2bl @ fb
    return F


# ------------------------------------------------------------------------------------------------
class BEMData(dict):
    """Attribute-access dict holding the BEM struct (``windTurbine.BEMstruct`` / ``BEM_data``)."""

    __getattr__ = dict.__getitem__

    def __setattr__(self, k, v):
        self[k] = v


def make_bem_data(bladedata, precone, tiltangle, *, rho_air=1.225, root_tol_rel=1 / 40, maxit=15,
                  func_tol2=1e-3, root_tol_rel2=1 / 40, maxit2=50, eps=1e-6, idx=None, **extra):
    """Mid-segment blade discretisation exactly as ``createBEMstruct`` / the ``BEM_data`` blocks.

    ``idx`` (0-based node indices) implements windTurbineClass's node decimation; default all nodes.
    """
    bd = bladedata
    g = lambda k: np.asarray(bd[k] if isinstance(bd, dict) else getattr(bd, k), float)  # noqa: E731
    radius, twist, chord = g("radius").ravel(), g("twist").ravel(), g("chord").ravel()
    n = twist.size
    idx = np.arange(n) if idx is None else np.asarray(idx, int)
    mid = lambda v: 0.5 * (v[idx[:-1]] + v[idx[1:]])  # noqa: E731
    af = np.asarray(bd["airfoil"] if isinstance(bd, dict) else bd.airfoil, float)
    if af.ndim == 2:
        af = af[:, :, None]
    afi = np.asarray(bd["airfoil_index"] if isinstance(bd, dict) else bd.airfoil_index).ravel().astype(np.int64)
    c, s = math.cos(math.radians(tiltangle)), math.sin(math.radians(tiltangle))
    cp, sp = math.cos(math.radians(-precone)), math.sin(math.radians(-precone))
    d = BEMData(
        rho_air=float(rho_air),
        RhubRblade=np.array([radius[0], radius[-1]]),
        twist=mid(twist), chord=mid(chord),
        BlCrvAng=np.pi / 180 * mid(g("BlCrvAng").ravel()),
        BlSwpAC=mid(g("BlSwpAC").ravel()), BlCrvAC=mid(g("BlCrvAC").ravel()),
        r=mid(radius), r_int=radius[idx[1:]] - radius[idx[:-1]],
        airfoil=np.ascontiguousarray(af), airfoil_index=np.ascontiguousarray(afi[idx[:-1]]),
        cos_precone=cp, precone=float(precone),
        Ry_tilt=np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]),
        Ry_precone=np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]]),
        root_tol_rel=float(root_tol_rel), maxit=int(maxit), func_tol2=float(func_tol2),
        root_tol_rel2=float(root_tol_rel2), maxit2=int(maxit2), eps=float(eps))
    d.update(extra)
    return d


def _args(d):
    return (d["twist"], d["chord"], d["BlCrvAng"], d["BlSwpAC"], d["BlCrvAC"], d["r"], d["r_int"],
            d["airfoil"], d["airfoil_index"], float(d["RhubRblade"][0]), float(d["RhubRblade"][1]),
            float(d["rho_air"]), float(d["root_tol_rel"]), int(d["maxit"]), float(d["root_tol_rel2"]),
            int(d["maxit2"]), float(d["func_tol2"]), float(d["eps"]))


def bem_blade_loads(field, X, Y, Z, q, bladepitch, d):
    """Simulink BEM block: ``F_aero_r_bl`` (6x3) for ``q`` = [hub states (12), azimuth, omega]."""
    tw, ch, ca, sw, cr, r, ri, af, afi, R0, R1, rho, tol, mi, tol2, mi2, ft2, ep = _args(d)
    return _bem_blades(X, Y, Z, field, np.asarray(q, float), float(bladepitch), d["Ry_tilt"], d["Ry_precone"],
                       float(d["cos_precone"]), tw, ch, ca, sw, cr, r, ri, af, afi, R0, R1, rho, tol, mi,
                       tol2, mi2, ft2, ep)


def bem_rotor_steady(wind, omega, bladepitch, d):
    """Pre-processing BEM (uniform wind ``wind`` along x): rotor loads F_aero (6,) in the hub frame."""
    tw, ch, ca, sw, cr, r, ri, af, afi, R0, R1, rho, tol, mi, tol2, mi2, ft2, ep = _args(d)
    return _bem_steady(float(wind), float(omega), float(bladepitch), d["Ry_tilt"], d["Ry_precone"],
                       math.cos(math.radians(d["precone"])), d.get("WT_r_hub", np.zeros(3)), tw, ch, ca,
                       sw, cr, r, ri, af, afi, R0, R1, rho, tol, mi, tol2, mi2, ft2, ep)


@njit(cache=True, error_model="numpy")
def _bem_2d(vrel, omega, blpitch, cosprec, twist, chord, crvang, swpac, crvac, r, rint, af, afi, R0, R1, rho,
            tol, maxit, tol2, maxit2, ftol2, epsr):
    nn = r.size
    a = 0.0
    at = 0.0
    pntm = np.zeros((nn, 3))
    for node in range(nn):
        pn, pt, pm, a, at = _node_loads(vrel, omega * r[node] * cosprec, blpitch, omega, node, a, at, twist,
                                        chord, af, afi, r, R0, R1, rho, tol, maxit, tol2, maxit2, ftol2, epsr,
                                        omega * r[node])
        pntm[node, 0] = pn
        pntm[node, 1] = pt
        pntm[node, 2] = pm
    pntm = _fill_nan(pntm)
    F = np.zeros(6)
    for n in range(nn):
        c, s_ = math.cos(crvang[n]), math.sin(crvang[n])
        pn, pt, pm = pntm[n, 0], pntm[n, 1], pntm[n, 2]
        F[0] += rint[n] * pn * c
        F[1] += -rint[n] * pt
        F[2] += rint[n] * pn * (-s_)
        F[3] += rint[n] * (pt * (r[n] - R0) * cosprec + pm * s_ + pn * (-s_) * swpac[n])
        F[4] += rint[n] * (pn * (r[n] - R0))
        F[5] += rint[n] * (pm * c - pn * c * swpac[n] - pt * crvac[n])
    return F


def bem_blade_2d(v_wind_rel, omega, bladepitch, d):
    """``AeroLoads_*.m`` BEM: root loads (6,) of one blade for an axial relative wind ``v_wind_rel``."""
    tw, ch, ca, sw, cr, r, ri, af, afi, R0, R1, rho, tol, mi, tol2, mi2, ft2, ep = _args(d)
    return _bem_2d(float(v_wind_rel), float(omega), float(bladepitch), math.cos(math.radians(d["precone"])),
                   tw, ch, ca, sw, cr, r, ri, af, afi, R0, R1, rho, tol, mi, tol2, mi2, ft2, ep)


@njit(cache=True, error_model="numpy")
def _rel_wind(WX, WY, WZ, W, q, tilt, precone, discr, crvac, swpac, crvang):
    out = np.zeros(3)
    R_02hu = _Rx(q[3]) @ _Ry(q[4]) @ _Rz(q[5]) @ _Ry(tilt)
    w_rot = q[9:12] + R_02hu @ np.array([q[13], 0.0, 0.0])
    p0 = q[0:3]
    for bl in range(3):
        R_root = R_02hu @ _Rx(q[12] + 2 * math.pi / 3 * bl) @ _Ry(precone)
        for node in range(discr.size):
            ca, sa = math.cos(crvang[node]), math.sin(crvang[node])
            R_node = R_root @ np.array([[ca, 0.0, sa], [0.0, 1.0, 0.0], [-sa, 0.0, ca]])
            rn = p0 + R_root @ np.array([crvac[node], swpac[node], discr[node]])
            d = rn - p0
            vn = q[6:9] + np.array([w_rot[1] * d[2] - w_rot[2] * d[1], w_rot[2] * d[0] - w_rot[0] * d[2],
                                    w_rot[0] * d[1] - w_rot[1] * d[0]])
            vw = np.array([_interp3(WX, WY, WZ, W, rn[0], rn[1], rn[2], 0),
                           _interp3(WX, WY, WZ, W, rn[0], rn[1], rn[2], 1),
                           _interp3(WX, WY, WZ, W, rn[0], rn[1], rn[2], 2)])
            out[bl] += R_node[:, 0] @ (vw - vn)
        out[bl] /= discr.size
    return out


def relative_wind(field, X, Y, Z, q, tilt, precone, bladeDiscr, BlCrvAC, BlSwpAC, BlCrvAng):
    """``Calc Relative Wind`` (LUT aero model): blade-averaged axial relative wind per blade (3,)."""
    f = lambda v: np.ascontiguousarray(np.asarray(v, float).ravel())  # noqa: E731
    return _rel_wind(X, Y, Z, field, np.asarray(q, float), float(tilt), float(precone), f(bladeDiscr),
                     f(BlCrvAC), f(BlSwpAC), f(BlCrvAng))
