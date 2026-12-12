"""Second-order (QTF) wave excitation pre-processing: ``bodyClass.qtfExcitation`` (WEC-Sim v7.1).

Produces ``body.hydroForce.hf<iH>.QTF`` with ``time``, ``fSlowVaryingForces`` and
``fFastVaryingForces`` (arrays ``(len(time), dof)``). The time base is hard coded to 0.1 s
spacing regardless of ``simu.dt``, as in WEC-Sim (spec 2.3.8); the run-time lookup
(``secondOrderExt.m``) is nearest-sample, see :class:`wecsim.core.advanced.QTFPlugin`.

Faithfully reproduced quirks:

* ``conj(x)'`` in MATLAB is the *plain* transpose, i.e. the second half of the spectra is the
  un-conjugated mirror; the MATLAB ``ifft(...,'symmetric')`` ignores it anyway except for the
  Nyquist bin, which therefore takes the value of bin ``N/2``.
* the QTF matrices are linearly interpolated with ``griddata`` (Delaunay); scipy's Delaunay may
  split the rectangular cells along the other diagonal than MATLAB's for non-planar cells.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
from scipy.interpolate import griddata


def _field(s, k):
    return s[k] if isinstance(s, dict) else getattr(s, k)


def _sym_ifft(X, N):
    """MATLAB ``ifft(X, 'symmetric')`` for a length-N column."""
    return np.fft.irfft(X[: N // 2 + 1], n=N)


def _griddata_mesh(xc, Z, xq):
    """MATLAB ``griddata(xc, xc, Z, Xq, Yq)`` (linear) with Xq, Yq = meshgrid(xq, xq)."""
    Xc, Yc = np.meshgrid(xc, xc)
    pts = np.c_[Xc.ravel(), Yc.ravel()]
    Xq, Yq = np.meshgrid(xq, xq)
    out = griddata(pts, Z.ravel(), (Xq, Yq), method="linear")
    return out


def qtf_excitation(body, wavesList, iH: int = 1):
    """Mirror of ``bodyClass.qtfExcitation(obj, wavesObj, iH)``; stores ``hf.QTF``."""
    hf = body._hf(iH)
    hd = body._hd(iH)
    wl = wavesList if isinstance(wavesList, (list, tuple)) else [wavesList]
    wat = np.asarray(wl[0].waveAmpTime, float)
    eta = wat[:, 1].copy()
    for w in wl[1:]:
        eta = eta + np.asarray(w.waveAmpTime, float)[:, 1]
    tvec = wat[:, 0]
    fMax = 1.0 / (tvec[1] - tvec[0])
    ampFreq = np.fft.fft(eta)
    N = ampFreq.size
    if N % 2 == 1:
        N += 1
        ampFreq = np.append(ampFreq, 0.0)
    f = fMax / 2 * np.linspace(0, 1, N // 2)
    time = np.arange(N) * 0.1                          # hard-coded 0.1 s time base
    omegaFine = np.zeros(N)
    omegaFine[: N // 2] = 2 * np.pi * f
    omegaFine[N // 2 + 1:] = omegaFine[N // 2 - 2::-1][: N - N // 2 - 1]   # symmetric (index N/2+1 -> 0)
    Q = hd.hydro_coeffs.excitation.QTFs
    Sum, Diff = _field(Q, "Sum"), _field(Q, "Diff")
    omegaC = 2 * np.pi / np.asarray(_field(Sum[0], "PER_i"), float).ravel()
    n = omegaC.size
    dof = body.dof
    qsum = np.zeros((n, n, dof), complex)
    qdiff = np.zeros((n, n, dof), complex)
    for i in range(dof):
        s = np.asarray(_field(Sum[i], "Re_F_ij"), float) + 1j * np.asarray(_field(Sum[i], "Im_F_ij"), float)
        d = np.asarray(_field(Diff[i], "Re_F_ij"), float) + 1j * np.asarray(_field(Diff[i], "Im_F_ij"), float)
        qsum[:, :, i] = s.reshape((n, n), order="F")
        qdiff[:, :, i] = d.reshape((n, n), order="F")
    omegaMax = omegaC.max()
    indexMax = int(np.argmin(np.abs(omegaFine - 2 * omegaMax * 1.25))) + 1   # MATLAB 1-based count
    timeIdx = int(np.argmin(np.abs(time - tvec[-1]))) + 1
    omegaFineExt = omegaFine.copy()
    ampFreqExt = ampFreq.copy()
    omegaFine = omegaFine[:indexMax]
    ampF = ampFreq[:indexMax]

    def extend(q):
        e = np.zeros((n + 2, n + 2, dof), complex)
        e[1:-1, 1:-1] = q
        e[:, -1] = e[:, -2]
        e[-1, :] = e[-2, :]
        return e

    dExt, sExt = extend(qdiff), extend(qsum)
    omegaCx = np.concatenate([[0.0], omegaC, [omegaFineExt.max()]])
    nOm = omegaFine.size
    slow = np.zeros((timeIdx, dof))
    fast = np.zeros((timeIdx, dof))
    if body.QTFs > 0:
        for k in range(dof):
            if body.QTFs == 1:
                D = _griddata_mesh(omegaCx, dExt[:, :, k], omegaFine)
                tmp = np.real(np.sum(ampF * np.conj(ampF) * np.diag(D)))
                fMean = 2.0 / N ** 2 * tmp * 2 * np.ones(N)
                Hu = np.zeros(N, complex)
                for nu in range(1, nOm):
                    l = np.arange(0, nOm - nu)
                    Hu[nu] += 2 * np.sum(ampF[l + nu] * np.conj(ampF[l]) * D[l + nu, l])
                Hu[N // 2:] = Hu[N // 2 - 1::-1][: N - N // 2]
                fSlowD = 2 * _sym_ifft(Hu / N, N)
                slow[:, k] = fSlowD[:timeIdx] + fMean[:timeIdx]
            elif body.QTFs == 2:
                order = np.argsort(omegaCx)
                dd = np.real(np.diag(dExt[:, :, k]))[order]
                diffDiag = np.interp(omegaFineExt, omegaCx[order], dd, left=np.nan, right=np.nan)
                Lp = np.zeros(N, complex); Ln = np.zeros(N, complex)
                h = N // 2
                Lp[:h] = ampFreqExt[:h] * np.sqrt(np.maximum(diffDiag[:h], 0))
                Ln[:h] = ampFreqExt[:h] * np.sqrt(-np.minimum(diffDiag[:h], 0))
                fN = np.abs(2 * np.fft.ifft(Lp)) ** 2 - np.abs(2 * np.fft.ifft(Ln)) ** 2
                slow[:, k] = fN[:timeIdx]
            # ---- fast (sum-frequency) component
            Sg = _griddata_mesh(omegaCx, sExt[:, :, k], omegaFine)
            tmp = np.zeros(N, complex)
            idx = np.arange(0, 2 * nOm, 2)
            tmp[idx[idx < N]] = (ampF * ampF * np.diag(Sg))[: np.sum(idx < N)]
            tmp[N // 2:] = tmp[N // 2 - 1::-1][: N - N // 2]
            fDiag = _sym_ifft(tmp / N, N)
            tmp = np.zeros(max(N, 2 * nOm + 1), complex)
            for nu in range(2, nOm + 2):                       # 1-based nu
                l = np.arange(1, (nu - 1) // 2 + 1)
                if l.size:
                    tmp[nu - 1] += 2 * np.sum(ampF[l - 1] * ampF[nu - l - 1] * Sg[l - 1, nu - l - 1])
            for nu in range(nOm + 2, 2 * nOm + 1):
                l = np.arange(nu - nOm, (nu - 1) // 2 + 1)
                if l.size:
                    tmp[nu - 1] += 2 * np.sum(ampF[l - 1] * ampF[nu - l - 1] * Sg[l - 1, nu - l - 1])
            tmp = tmp[:N]
            tmp[N // 2:] = tmp[N // 2 - 1::-1][: N - N // 2]
            fOff = 2 * _sym_ifft(tmp / N, N)
            fast[:, k] = fDiag[:timeIdx] + fOff[:timeIdx]
    hf.QTF = SimpleNamespace(time=time[:timeIdx], fSlowVaryingForces=slow, fFastVaryingForces=fast)
    return hf.QTF
