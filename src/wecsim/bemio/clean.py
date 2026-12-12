"""cleanBEM.m – remove spikes (irregular frequencies), negative damping, and low-pass filter BEM
coefficients. Includes faithful emulations of MATLAB ``findpeaks`` (Threshold,
MinPeakProminence, MinPeakDistance) and ``filtfilt``."""
from __future__ import annotations

import numpy as np
from scipy.signal import filtfilt as _sp_filtfilt
from scipy.signal import peak_prominences

from ._util import Struct
from .hydrodata import HydroData

__all__ = ["clean_bem", "default_despike", "matlab_findpeaks", "matlab_filtfilt"]


def default_despike() -> Struct:
    """Default ``despike`` structure of cleanBEM.m."""
    return Struct(
        negThresh=1e-3, N=5, appFilt=1,
        B=Struct(Threshold=2e-4, Prominence=2e-4, MinPeakDistance=3),
        A=Struct(Threshold=1e-3, Prominence=1e-3, MinPeakDistance=3),
        ExRe=Struct(Threshold=1e-3, Prominence=1e-3, MinPeakDistance=3),
        ExIm=Struct(Threshold=1e-3, Prominence=1e-3, MinPeakDistance=3),
        Filter=Struct(b=0.02008336556421123561544384017452102853 * np.array([1.0, 2.0, 1.0]),
                      a=np.array([1, -1.561018075800718163392843962355982512236,
                                  0.641351538057563175243558362126350402832])),
    )


def matlab_findpeaks(y: np.ndarray, MinPeakProminence: float = 0.0, Threshold: float = 0.0,
                     MinPeakDistance: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """MATLAB ``[pks, locs] = findpeaks(y, ...)`` with sample-index x (locs returned 0-based).

    Order of operations as in MATLAB: local maxima (first sample of flat peaks), Threshold,
    prominence, then MinPeakDistance (largest peaks kept first, neighbours within ``+-Pd``
    removed), result in ascending location order.
    """
    y = np.asarray(y, dtype=float).ravel()
    yt = np.concatenate([[np.nan], y, [np.nan]])
    fin = ~np.isnan(yt)
    neq = np.concatenate([[0], 1 + np.nonzero((yt[:-1] != yt[1:]) & (fin[:-1] | fin[1:]))[0]])
    itemp = neq
    with np.errstate(invalid="ignore"):
        s = np.sign(np.diff(yt[itemp]))
        imax = 1 + np.nonzero(np.diff(s) < 0)[0]
    ipk = itemp[imax] - 1
    if ipk.size and Threshold > 0:
        base = np.maximum(y[ipk - 1], y[ipk + 1])
        ipk = ipk[y[ipk] - base >= Threshold]
    if ipk.size and MinPeakProminence > 0:
        prom = peak_prominences(y, ipk)[0]
        ipk = ipk[prom >= MinPeakProminence]
    if ipk.size and MinPeakDistance > 0:
        pks = y[ipk]
        sort_idx = np.argsort(-pks, kind="stable")
        locs_t = ipk[sort_idx].astype(float)
        idel = np.zeros(locs_t.size, dtype=bool)
        for i in range(locs_t.size):
            if not idel[i]:
                idel |= (locs_t >= locs_t[i] - MinPeakDistance) & (locs_t <= locs_t[i] + MinPeakDistance)
                idel[i] = False
        ipk = ipk[np.sort(sort_idx[~idel])]
    return y[ipk], ipk


def matlab_filtfilt(b, a, x) -> np.ndarray:
    """MATLAB ``filtfilt`` (odd reflection of length ``3*(nfilt-1)``, steady-state initial
    conditions) – equals scipy's filtfilt with ``padlen = 3*(nfilt-1)``."""
    nfilt = max(len(b), len(a))
    return _sp_filtfilt(b, a, np.asarray(x, dtype=float), padtype="odd", padlen=3 * (nfilt - 1))


def _interp_extrap(x, y, xi):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    xi = np.asarray(xi, float)
    idx = np.clip(np.searchsorted(x, xi, side="right") - 1, 0, x.size - 2)
    return y[idx] + (xi - x[idx]) * (y[idx + 1] - y[idx]) / (x[idx + 1] - x[idx])


def _peak_smoothing(data, w, d: Struct, n: int) -> np.ndarray:
    w = np.asarray(w, float).ravel().copy()
    data = np.asarray(data, float).ravel().copy()
    for it in range(1, n + 1):
        peaks, locs = matlab_findpeaks(data, d.Prominence, d.Threshold, d.MinPeakDistance)
        peaksN, locsN = matlab_findpeaks(-data, d.Prominence, d.Threshold, d.MinPeakDistance)
        L = data.size
        keep = ~((locs == L - 1) | (locs == 0))
        locs, peaks = locs[keep], peaks[keep]
        keepN = ~((locsN == L - 1) | (locsN == 0))
        locsN, peaksN = locsN[keepN], peaksN[keepN]
        dataLog, dataLogN = [], []
        for k in range(locs.size):
            hits = np.nonzero(np.abs(locsN - locs[k]) < (2 + it - 1))[0]
            if hits.size:
                hidx = hits[0]
                dataLog.append(k)
                dataLogN.append(hidx)
                rep = np.mean([peaks[k], -1.0 * peaksN[hidx]])
                data[locs[k]] = rep
                data[locsN[hidx]] = rep
        locs = np.delete(locs, dataLog)
        locsN = np.delete(locsN, np.unique(dataLogN).astype(int))
        allLocs = np.concatenate([locs, locsN]).astype(int)
        peakFreq = w[allLocs]
        data = np.delete(data, allLocs)
        w = np.delete(w, allLocs)
        smoothed = _interp_extrap(w, data, peakFreq)
        w = np.concatenate([w, peakFreq])
        data = np.concatenate([data, smoothed])
        order = np.argsort(w, kind="stable")
        w, data = w[order], data[order]
    return data


def clean_bem(hydro: HydroData, despike: Struct | None = None) -> HydroData:
    """Mirror of ``cleanBEM(hydro, despike)``; returns a cleaned copy.

    Removes IRF/state-space fields, zeroes negative diagonal damping below
    ``-negThresh*max(B_kk)``, de-spikes ``A``, ``B`` and the first-heading excitation with
    ``findpeaks``-based peak averaging, optionally low-pass filters with ``filtfilt`` and
    recomputes magnitudes/phases. ``hydro.file`` gets the suffix ``_clean``.
    """
    d = default_despike() if despike is None else despike
    h = hydro.copy()
    h.file = f"{h.file}_clean"
    for name in ("ex_K", "ex_t", "ex_w", "ra_K", "ra_t", "ra_w", "ss_A", "ss_B", "ss_C", "ss_D",
                 "ss_K", "ss_conv", "ss_R2", "ss_O"):
        setattr(h, name, None)
    h.A = np.array(h.A, dtype=float, copy=True)
    h.B = np.array(h.B, dtype=float, copy=True)
    h.ex_re = np.array(h.ex_re, dtype=float, copy=True)
    h.ex_im = np.array(h.ex_im, dtype=float, copy=True)
    for k in range(h.B.shape[0]):
        bmax = np.max(h.B[k, k, :])
        mask = h.B[k, k, :] < -d.negThresh * bmax
        h.B[k, k, mask] = 0.0
    row, col = h.A.shape[:2]
    for k in range(row):
        for kk in range(col):
            h.A[k, kk, :] = _peak_smoothing(h.A[k, kk, :], h.w, d.A, d.N)
            h.B[k, kk, :] = _peak_smoothing(h.B[k, kk, :], h.w, d.B, d.N)
        h.ex_re[k, 0, :] = _peak_smoothing(h.ex_re[k, 0, :], h.w, d.ExRe, d.N)
        h.ex_im[k, 0, :] = _peak_smoothing(h.ex_im[k, 0, :], h.w, d.ExIm, d.N)
    if d.appFilt == 1:
        b, a = d.Filter.b, d.Filter.a
        for k in range(row):
            for kk in range(col):
                h.A[k, kk, :] = matlab_filtfilt(b, a, h.A[k, kk, :])
                h.B[k, kk, :] = matlab_filtfilt(b, a, h.B[k, kk, :])
            h.ex_re[k, 0, :] = matlab_filtfilt(b, a, h.ex_re[k, 0, :])
            h.ex_im[k, 0, :] = matlab_filtfilt(b, a, h.ex_im[k, 0, :])
    h.ex_ma = (h.ex_re**2 + h.ex_im**2) ** 0.5
    h.ex_ph = np.angle(h.ex_re + 1j * h.ex_im)
    if h.sc_re is not None:
        h.sc_ma = (h.sc_re**2 + h.sc_im**2) ** 0.5
        h.sc_ph = np.angle(h.sc_re + 1j * h.sc_im)
    if h.fk_re is not None:
        h.fk_ma = (h.fk_re**2 + h.fk_im**2) ** 0.5
        h.fk_ph = np.angle(h.fk_re + 1j * h.fk_im)
    return h
