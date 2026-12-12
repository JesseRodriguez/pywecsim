"""Nonlinear quasi-static catenary mooring (``MooringNLStatic`` block).

Mirrors ``source/functions/simulink/model/nonLinearStaticMooring.m`` and
``mooringClass.nonlinearStaticSetup``. The Simulink block feeds ``disp - [location 0 0 0]`` and a
``Memory`` block (initial condition ``nonlinearStaticData.HV0``) that holds the previous major
step's per-line fairlead [H V] solution, which warm-starts ``fminsearch``.
"""
from __future__ import annotations

import math

import numpy as np

from .base import MooringModel


# ------------------------------------------------------------------------------------------------
# MATLAB fminsearch (Nelder-Mead, Lagarias et al.) — exact port
# ------------------------------------------------------------------------------------------------

def _eps(x):
    return float(np.spacing(abs(x)))


def fminsearch(fun, x0, MaxIter=None, TolFun=1e-4, TolX=1e-4, MaxFunEvals=None):
    """Port of MATLAB ``fminsearch`` (R2013+ algorithm, default coefficients, same initial simplex
    and stopping tests). Returns ``(x, fval, iterations, funcCount)``."""
    x0 = [float(v) for v in np.ravel(x0)]
    n = len(x0)
    maxfun = 200 * n if MaxFunEvals is None else MaxFunEvals
    maxiter = 200 * n if MaxIter is None else MaxIter
    rho, chi, psi, sigma = 1.0, 2.0, 0.5, 0.5

    def f(x):
        val = float(fun(np.array(x)))
        return val

    def sort(v, fv):
        # MATLAB sort: stable, NaN last
        order = sorted(range(len(fv)), key=lambda i: (math.isnan(fv[i]), fv[i] if not math.isnan(fv[i]) else 0.0))
        return [v[i] for i in order], [fv[i] for i in order]

    v = [list(x0)]
    fv = [f(x0)]
    for j in range(n):
        y = list(x0)
        y[j] = (1.0 + 0.05) * y[j] if y[j] != 0 else 0.00025
        v.append(y)
        fv.append(f(y))
    v, fv = sort(v, fv)
    itercount = 1
    func_evals = n + 1
    while func_evals < maxfun and itercount < maxiter:
        if (max(abs(fv[0] - fv[k]) for k in range(1, n + 1)) <= max(TolFun, 10 * _eps(fv[0]))
                and max(abs(v[k][i] - v[0][i]) for k in range(1, n + 1) for i in range(n))
                <= max(TolX, 10 * _eps(max(v[0])))):
            break
        xbar = [sum(v[k][i] for k in range(n)) / n for i in range(n)]
        vw = v[n]
        xr = [(1 + rho) * xbar[i] - rho * vw[i] for i in range(n)]
        fxr = f(xr)
        func_evals += 1
        shrink = False
        if fxr < fv[0]:
            xe = [(1 + rho * chi) * xbar[i] - rho * chi * vw[i] for i in range(n)]
            fxe = f(xe)
            func_evals += 1
            if fxe < fxr:
                v[n], fv[n] = xe, fxe
            else:
                v[n], fv[n] = xr, fxr
        elif fxr < fv[n - 1]:
            v[n], fv[n] = xr, fxr
        else:
            if fxr < fv[n]:
                xc = [(1 + psi * rho) * xbar[i] - psi * rho * vw[i] for i in range(n)]
                fxc = f(xc)
                func_evals += 1
                if fxc <= fxr:
                    v[n], fv[n] = xc, fxc
                else:
                    shrink = True
            else:
                xcc = [(1 - psi) * xbar[i] + psi * vw[i] for i in range(n)]
                fxcc = f(xcc)
                func_evals += 1
                if fxcc < fv[n]:
                    v[n], fv[n] = xcc, fxcc
                else:
                    shrink = True
            if shrink:
                for k in range(1, n + 1):
                    v[k] = [v[0][i] + sigma * (v[k][i] - v[0][i]) for i in range(n)]
                    fv[k] = f(v[k])
                func_evals += n
        v, fv = sort(v, fv)
        itercount += 1
    return np.array(v[0]), fv[0], itercount, func_evals


def fminsearch_scipy(fun, x0, MaxIter=None, TolFun=1e-4, TolX=1e-4, MaxFunEvals=None):
    """Same as :func:`fminsearch` via ``scipy.optimize.minimize(method='Nelder-Mead')`` with
    MATLAB's initial simplex and absolute tolerances."""
    from scipy.optimize import minimize
    x0 = np.asarray(x0, float).ravel()
    n = x0.size
    sim = [x0.copy()]
    for j in range(n):
        y = x0.copy()
        y[j] = 1.05 * y[j] if y[j] != 0 else 0.00025
        sim.append(y)
    res = minimize(fun, x0, method="Nelder-Mead",
                   options={"maxiter": 200 * n if MaxIter is None else MaxIter,
                            "maxfev": 200 * n if MaxFunEvals is None else MaxFunEvals,
                            "xatol": TolX, "fatol": TolFun, "initial_simplex": np.array(sim)})
    return res.x, float(res.fun), int(res.nit), int(res.nfev)


# ------------------------------------------------------------------------------------------------
# nonLinearStaticMooring.m
# ------------------------------------------------------------------------------------------------

def Rzyx(rz, ry, rx):
    crx, srx, cry, sry, crz, srz = math.cos(rx), math.sin(rx), math.cos(ry), math.sin(ry), math.cos(rz), math.sin(rz)
    return np.array([
        [cry * crz, srx * sry * crz - crx * srz, crx * sry * crz + srx * srz],
        [cry * srz, srx * sry * srz + crx * crz, crx * sry * srz - srx * crz],
        [-sry, srx * cry, crx * cry]])


def calculateHV(HV, h, r, data):
    """Catenary closure error for fairlead forces ``HV = [H, V]`` (``calculateHV``)."""
    H, V = float(HV[0]), float(HV[1])
    L, w, EA, CB = data["L"], data["w"], data["EA"], data["CB"]
    with np.errstate(all="ignore"):
        LB = L - V / w
        if LB > 0:  # line touches the seabed
            g = LB - H / CB / w
            lam = g if g > 0 else 0.0
            x = LB + H / w * np.arcsinh(w * (L - LB) / H) + H * L / EA + CB * w / 2 / EA * (g * lam - LB ** 2)
            z = H / w * (np.sqrt(1 + (w * (L - LB) / H) ** 2) - 1) + w * (L - LB) ** 2 / 2 / EA
        else:  # fully suspended
            Va = V - w * L
            x = H / w * (np.arcsinh((Va + w * L) / H) - np.arcsinh(Va / H)) + H * L / EA
            z = H / w * (np.sqrt(1 + ((Va + w * L) / H) ** 2) - np.sqrt(1 + (Va / H) ** 2)) + (Va * L + w * L ** 2 / 2) / EA
        return float(np.sqrt((x - r) ** 2 + (z - h) ** 2))


def nonLinearStaticMooring(disp, HV_in, data, optimizer=None):
    """Returns ``(F_mooring (6,), HV_out (nLines, 2))``. ``data`` is a set-up
    ``nonlinearStaticData`` dict (see :func:`nonlinearStaticSetup`)."""
    opt = fminsearch if optimizer is None else optimizer
    o = data["fminsearch_options"]
    disp = np.asarray(disp, float).ravel()
    HV_in = np.atleast_2d(np.asarray(HV_in, float))
    nL = int(data["nLines"])
    nodes = data["nodes"]
    F_m = np.zeros(6)
    HV_out = np.zeros((nL, 2))
    R = Rzyx(disp[5], disp[4], disp[3])
    for m in range(nL):
        fair = R @ nodes[:, 2 * m]
        DX = nodes[:, 2 * m + 1] - (fair + disp[:3])
        h = abs(DX[2])
        r = math.hypot(DX[0], DX[1])
        HV_out[m], *_ = opt(lambda HV: calculateHV(HV, h, r, data), HV_in[m],
                            MaxIter=o["MaxIter"], TolFun=o["TolFun"], TolX=o["TolX"])
        with np.errstate(all="ignore"):
            alpha = np.arctan(DX[1] / DX[0]) + np.pi * (DX[0] < 0)
        F = np.array([HV_out[m, 0] * np.cos(alpha), HV_out[m, 0] * np.sin(alpha), -HV_out[m, 1]])
        F_m += np.concatenate([F, np.cross(fair, F)])
    return F_m, HV_out


def nonlinearStaticSetup(nonlinearStaticData: dict, rho: float, gravity: float, depth: float,
                         optimizer=None) -> dict:
    """``mooringClass.nonlinearStaticSetup`` — returns the augmented data dict (fminsearch options,
    beta, submerged weight ``w``, nodes replicated/rotated per line, ``HV0`` at zero displacement)."""
    d = dict(nonlinearStaticData)
    nL = int(d["nLines"])
    d["fminsearch_options"] = {"MaxIter": int(d["MaxIter"]), "TolFun": float(d["TolFun"]), "TolX": float(d["TolX"])}
    d["beta"] = np.linspace(0, 360 * (1 - 1 / nL), nL)
    d["w"] = (d["linearMassAir"] - math.pi * d["d"] ** 2 / 4 * rho) * gravity
    nodes = np.array(d["nodes"], float).reshape(3, 2)
    nodes[nodes == -np.inf] = -depth
    nodes = np.tile(nodes, (1, nL))
    for i in range(1, nL):
        b = math.radians(d["beta"][i])
        Rz = np.array([[math.cos(b), -math.sin(b), 0], [math.sin(b), math.cos(b), 0], [0, 0, 1]])
        nodes[:, 2 * i:2 * i + 2] = Rz @ nodes[:, 2 * i:2 * i + 2]
    d["nodes"] = nodes
    HV0_try = np.atleast_2d(np.asarray(d["HV0_try"], float))
    if HV0_try.shape[0] != nL:
        HV0_try = np.broadcast_to(HV0_try[0], (nL, 2))
    _, d["HV0"] = nonLinearStaticMooring(np.zeros(6), HV0_try, d, optimizer)
    d["_setup"] = True
    return d


class NonlinearStaticMooringModel(MooringModel):
    """``MooringNLStatic`` block. ``force`` re-solves the catenaries at the current pose starting
    from the Memory-held ``HV`` (MATLAB Function block runs at every minor step); ``major_update``
    advances the Memory (``HV_mem <- HV_out(t_k)``). Initial Memory value = ``HV0``.

    Parameters: ``optimizer`` = ``'matlab'`` (exact fminsearch port, default, fast) or ``'scipy'``.
    """

    blockName = "MooringNLStatic"

    def __init__(self, mooring, simu, waves=None, optimizer="matlab", depth=None):
        super().__init__(mooring, simu, waves)
        self._opt = fminsearch_scipy if optimizer == "scipy" else fminsearch
        data = mooring.nonlinearStaticData
        if not data.get("_setup", False):
            if depth is None:
                depth = getattr(waves, "waterDepth", None) if waves is not None else None
            if depth is None or not np.isfinite(depth):
                if np.any(np.asarray(data["nodes"], float) == -np.inf):
                    raise ValueError("NonlinearStaticMooring: water depth needed (pass waves with "
                                     "waterDepth or depth=) to resolve -inf anchor depths")
                depth = 0.0
            data = nonlinearStaticSetup(data, simu.rho, simu.gravity, float(depth), self._opt)
            mooring.nonlinearStaticData = data
        self.data = data
        self.ref = self.reference_offset()
        self.HV_mem = np.array(data["HV0"], float)
        self._HV_last = self.HV_mem.copy()

    def initialize(self, t0, pose0):
        self.HV_mem = np.array(self.data["HV0"], float)

    def _solve(self, pose):
        return nonLinearStaticMooring(np.asarray(pose, float) - self.ref, self.HV_mem, self.data, self._opt)

    def force(self, t, pose, vel):
        return self._solve(pose)[0]

    def major_update(self, t, pose, vel):
        F, HV = self._solve(pose)
        self._record(t, pose, vel, F)
        self.HV_mem = HV
        self._last["HV"] = HV.copy()
