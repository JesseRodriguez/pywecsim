"""numba version of the quasi-static catenary mooring used by the MOST application.

Same algorithm as :mod:`wecsim.mooring.nlstatic` (``nonLinearStaticMooring.m`` with the exact
MATLAB ``fminsearch`` port), compiled with numba: the MOST case solves three catenaries with
``fminsearch`` at every RK stage, which dominates the pure-Python run time. :class:`NLStaticAccelerator`
is a plugin that swaps the solve routine of every ``NonlinearStaticMooringModel`` in a model.
"""
from __future__ import annotations

import math
import types

import numpy as np

from ..core.solver import ForcePlugin
from .bem import njit

__all__ = ["fminsearch_hv", "nl_static_mooring", "NLStaticAccelerator"]


@njit(cache=True, error_model="numpy")
def _calc_hv(H, V, h, r, L, w, EA, CB):
    LB = L - V / w
    if LB > 0:
        g = LB - H / CB / w
        lam = g if g > 0 else 0.0
        x = LB + H / w * math.asinh(w * (L - LB) / H) + H * L / EA + CB * w / 2 / EA * (g * lam - LB ** 2)
        z = H / w * (math.sqrt(1 + (w * (L - LB) / H) ** 2) - 1) + w * (L - LB) ** 2 / 2 / EA
    else:
        Va = V - w * L
        x = H / w * (math.asinh((Va + w * L) / H) - math.asinh(Va / H)) + H * L / EA
        z = H / w * (math.sqrt(1 + ((Va + w * L) / H) ** 2) - math.sqrt(1 + (Va / H) ** 2)) \
            + (Va * L + w * L ** 2 / 2) / EA
    return math.sqrt((x - r) ** 2 + (z - h) ** 2)


@njit(cache=True)
def _sort3(v, fv):
    # stable sort of 3 entries by fv, NaN last (MATLAB sort)
    idx = np.array([0, 1, 2])
    for i in range(1, 3):
        j = i
        while j > 0:
            a, b = fv[idx[j - 1]], fv[idx[j]]
            an, bn = math.isnan(a), math.isnan(b)
            if (an and not bn) or ((not an) and (not bn) and a > b):
                tmp = idx[j - 1]; idx[j - 1] = idx[j]; idx[j] = tmp
                j -= 1
            else:
                break
    return v[idx].copy(), fv[idx].copy()


@njit(cache=True, error_model="numpy")
def fminsearch_hv(h, r, H0, V0, L, w, EA, CB, maxiter, tolf, tolx):
    """MATLAB ``fminsearch`` (n = 2) on the catenary closure error. Returns (H, V)."""
    n = 2
    maxfun = 200 * n
    rho, chi, psi, sigma = 1.0, 2.0, 0.5, 0.5
    v = np.empty((3, 2))
    fv = np.empty(3)
    v[0, 0] = H0; v[0, 1] = V0
    fv[0] = _calc_hv(H0, V0, h, r, L, w, EA, CB)
    for j in range(n):
        v[j + 1, 0] = H0; v[j + 1, 1] = V0
        y = v[j + 1, j]
        v[j + 1, j] = (1.0 + 0.05) * y if y != 0 else 0.00025
        fv[j + 1] = _calc_hv(v[j + 1, 0], v[j + 1, 1], h, r, L, w, EA, CB)
    v, fv = _sort3(v, fv)
    itercount = 1
    fe = n + 1
    while fe < maxfun and itercount < maxiter:
        df = max(abs(fv[0] - fv[1]), abs(fv[0] - fv[2]))
        dx = 0.0
        for k in range(1, 3):
            for i in range(2):
                dx = max(dx, abs(v[k, i] - v[0, i]))
        e0 = 10 * np.spacing(abs(fv[0]))
        e1 = 10 * np.spacing(abs(max(v[0, 0], v[0, 1])))
        if df <= max(tolf, e0) and dx <= max(tolx, e1):
            break
        xb0 = (v[0, 0] + v[1, 0]) / n
        xb1 = (v[0, 1] + v[1, 1]) / n
        w0, w1 = v[2, 0], v[2, 1]
        xr0 = (1 + rho) * xb0 - rho * w0
        xr1 = (1 + rho) * xb1 - rho * w1
        fxr = _calc_hv(xr0, xr1, h, r, L, w, EA, CB)
        fe += 1
        shrink = False
        if fxr < fv[0]:
            xe0 = (1 + rho * chi) * xb0 - rho * chi * w0
            xe1 = (1 + rho * chi) * xb1 - rho * chi * w1
            fxe = _calc_hv(xe0, xe1, h, r, L, w, EA, CB)
            fe += 1
            if fxe < fxr:
                v[2, 0] = xe0; v[2, 1] = xe1; fv[2] = fxe
            else:
                v[2, 0] = xr0; v[2, 1] = xr1; fv[2] = fxr
        elif fxr < fv[1]:
            v[2, 0] = xr0; v[2, 1] = xr1; fv[2] = fxr
        else:
            if fxr < fv[2]:
                xc0 = (1 + psi * rho) * xb0 - psi * rho * w0
                xc1 = (1 + psi * rho) * xb1 - psi * rho * w1
                fxc = _calc_hv(xc0, xc1, h, r, L, w, EA, CB)
                fe += 1
                if fxc <= fxr:
                    v[2, 0] = xc0; v[2, 1] = xc1; fv[2] = fxc
                else:
                    shrink = True
            else:
                xcc0 = (1 - psi) * xb0 + psi * w0
                xcc1 = (1 - psi) * xb1 + psi * w1
                fxcc = _calc_hv(xcc0, xcc1, h, r, L, w, EA, CB)
                fe += 1
                if fxcc < fv[2]:
                    v[2, 0] = xcc0; v[2, 1] = xcc1; fv[2] = fxcc
                else:
                    shrink = True
            if shrink:
                for k in range(1, 3):
                    for i in range(2):
                        v[k, i] = v[0, i] + sigma * (v[k, i] - v[0, i])
                    fv[k] = _calc_hv(v[k, 0], v[k, 1], h, r, L, w, EA, CB)
                fe += n
        v, fv = _sort3(v, fv)
        itercount += 1
    return v[0, 0], v[0, 1]


@njit(cache=True, error_model="numpy")
def nl_static_mooring(disp, HV_in, nodes, L, w, EA, CB, maxiter, tolf, tolx):
    """``nonLinearStaticMooring.m``: (F_mooring (6,), HV_out (nLines, 2))."""
    nL = HV_in.shape[0]
    F_m = np.zeros(6)
    HV = np.zeros((nL, 2))
    rx, ry, rz = disp[3], disp[4], disp[5]
    crx, srx, cry, sry, crz, srz = math.cos(rx), math.sin(rx), math.cos(ry), math.sin(ry), math.cos(rz), math.sin(rz)
    R = np.array([[cry * crz, srx * sry * crz - crx * srz, crx * sry * crz + srx * srz],
                  [cry * srz, srx * sry * srz + crx * crz, crx * sry * srz - srx * crz],
                  [-sry, srx * cry, crx * cry]])
    for m in range(nL):
        fair = R @ np.ascontiguousarray(nodes[:, 2 * m])
        DX = nodes[:, 2 * m + 1] - (fair + disp[:3])
        h = abs(DX[2])
        r = math.hypot(DX[0], DX[1])
        H, V = fminsearch_hv(h, r, HV_in[m, 0], HV_in[m, 1], L, w, EA, CB, maxiter, tolf, tolx)
        HV[m, 0] = H
        HV[m, 1] = V
        alpha = math.atan(DX[1] / DX[0]) + (math.pi if DX[0] < 0 else 0.0)
        F = np.array([H * math.cos(alpha), H * math.sin(alpha), -V])
        F_m[0:3] += F
        F_m[3] += fair[1] * F[2] - fair[2] * F[1]
        F_m[4] += fair[2] * F[0] - fair[0] * F[2]
        F_m[5] += fair[0] * F[1] - fair[1] * F[0]
    return F_m, HV


def _fast_solve(self, pose):
    d = self.data
    o = d["fminsearch_options"]
    disp = np.asarray(pose, float) - self.ref
    return nl_static_mooring(np.ascontiguousarray(disp), np.ascontiguousarray(np.asarray(self.HV_mem, float)),
                             np.ascontiguousarray(np.asarray(d["nodes"], float)), float(d["L"]), float(d["w"]),
                             float(d["EA"]), float(d["CB"]), int(o["MaxIter"]), float(o["TolFun"]),
                             float(o["TolX"]))


class NLStaticAccelerator(ForcePlugin):
    """Swap every ``NonlinearStaticMooringModel._solve`` of the model for the numba version."""

    def setup(self, model):
        from ..mooring.nlstatic import NonlinearStaticMooringModel
        self.patched = 0
        for _, _, mm in model.mooring_models:
            if isinstance(mm, NonlinearStaticMooringModel) and mm._opt.__name__ == "fminsearch":
                mm._solve = types.MethodType(_fast_solve, mm)
                self.patched += 1
