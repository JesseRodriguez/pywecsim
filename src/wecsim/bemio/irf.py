"""radiationIRF.m and excitationIRF.m."""
from __future__ import annotations

import numpy as np

from ._util import interp1_linear, isempty, matlab_linspace, matlab_trapz
from .hydrodata import HydroData

__all__ = ["radiation_irf", "excitation_irf"]


def _defaults(hydro, tEnd, nDt, nDw, wMin, wMax):
    tEnd = 100.0 if isempty(tEnd) else float(tEnd)
    nDt = 1001 if isempty(nDt) else int(nDt)
    nDw = 1001 if isempty(nDw) else int(nDw)
    wMin = float(np.min(hydro.w)) if isempty(wMin) else float(wMin)
    wMax = float(np.max(hydro.w)) if isempty(wMax) else float(wMax)
    return tEnd, nDt, nDw, wMin, wMax


def radiation_irf(hydro: HydroData, tEnd=None, nDt=None, nDw=None, wMin=None, wMax=None) -> HydroData:
    """Normalised radiation impulse-response function; mirror of ``radiationIRF.m``.

    ``K_ij(t) = (2/pi) * trapz(w, B_ij(w) * cos(w t) * w)`` on ``t = linspace(0,tEnd,nDt)``,
    ``w = linspace(wMin,wMax,nDw)`` (B linearly interpolated). Defaults (``None``) as in MATLAB:
    tEnd=100, nDt=1001, nDw=1001, wMin/wMax = BEM range.

    For non-WAMIT data (or if ``Ainf`` is missing) ``Ainf`` is recomputed exactly as BEMIO does:
    the mean over ``k = 1..Nf`` of ``A(w_k) + 1/w_k * trapz(t, K .* sin(w_k t))`` where – as in
    the MATLAB code – ``w_k`` are the first ``Nf`` points of the *interpolated* grid.
    Modifies ``hydro`` in place and returns it.
    """
    print("Calculating radiation IRFs...")
    tEnd, nDt, nDw, wMin, wMax = _defaults(hydro, tEnd, nDt, nDw, wMin, wMax)
    t = matlab_linspace(0, tEnd, nDt)
    w = matlab_linspace(wMin, wMax, nDw)
    nd = int(np.sum(hydro.dof))

    kern = np.cos(w[None, :] * t[:, None]) * w[None, :]  # cos(w.*t(:)).*w  (Nt x Nw)
    dw = np.diff(w)
    B = np.asarray(hydro.B, dtype=float)
    Bi = interp1_linear(hydro.w, B[:nd, :nd, :], w)  # (nd, nd, Nw)
    K = np.full((nd, nd, t.size), np.nan)
    for i in range(nd):
        for j in range(nd):
            Y = Bi[i, j][None, :] * kern
            K[i, j, :] = (2 / np.pi) * (((Y[:, :-1] + Y[:, 1:]) @ dw) / 2.0)
    hydro.ra_K = K

    if isempty(hydro.Ainf) or hydro.code != "WAMIT":
        Ai = interp1_linear(hydro.w, np.asarray(hydro.A, dtype=float)[:nd, :nd, :], w)
        nf = len(hydro.w)
        S = np.sin(w[:nf, None] * t[None, :])  # sin(w(k).*t.') for k = 1..Nf
        Ainf = np.zeros((nd, nd)) if isempty(hydro.Ainf) else np.array(hydro.Ainf, dtype=float, copy=True)
        if Ainf.shape[0] < nd or Ainf.shape[1] < nd:
            big = np.zeros((max(nd, Ainf.shape[0]), max(nd, Ainf.shape[1])))
            big[: Ainf.shape[0], : Ainf.shape[1]] = Ainf
            Ainf = big
        for i in range(nd):
            for j in range(nd):
                tmp = Ai[i, j, :nf] + (1.0 / w[:nf]) * matlab_trapz(t, K[i, j][None, :] * S, axis=-1)
                Ainf[i, j] = np.mean(tmp)
        hydro.Ainf = Ainf

    hydro.ra_t = t
    hydro.ra_w = w
    return hydro


def excitation_irf(hydro: HydroData, tEnd=None, nDt=None, nDw=None, wMin=None, wMax=None) -> HydroData:
    """Normalised excitation impulse-response function; mirror of ``excitationIRF.m``.

    ``K_e(t) = (1/pi) * trapz(w, Re cos(w t) - Im sin(w t))`` on ``t = linspace(-tEnd,tEnd,nDt)``.
    """
    print("Calculating excitation IRFs...")
    tEnd, nDt, nDw, wMin, wMax = _defaults(hydro, tEnd, nDt, nDw, wMin, wMax)
    t = matlab_linspace(-tEnd, tEnd, nDt)
    w = matlab_linspace(wMin, wMax, nDw)
    nd = int(np.sum(hydro.dof))
    C = np.cos(w[None, :] * t[:, None])
    S = np.sin(w[None, :] * t[:, None])
    dw = np.diff(w)
    re = interp1_linear(hydro.w, np.asarray(hydro.ex_re, dtype=float)[:nd], w)
    im = interp1_linear(hydro.w, np.asarray(hydro.ex_im, dtype=float)[:nd], w)
    K = np.zeros((nd, int(hydro.Nh), t.size))
    for i in range(nd):
        for j in range(int(hydro.Nh)):
            Y = re[i, j][None, :] * C - im[i, j][None, :] * S
            K[i, j, :] = (1 / np.pi) * (((Y[:, :-1] + Y[:, 1:]) @ dw) / 2.0)
    hydro.ex_K = K
    hydro.ex_t = t
    hydro.ex_w = w
    return hydro
