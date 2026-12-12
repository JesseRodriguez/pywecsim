"""radiationIRFSS.m – state-space realisation of the radiation IRF (Hankel SVD / Kung's method
followed by a bilinear (Tustin) discrete-to-continuous transformation)."""
from __future__ import annotations

import numpy as np
import scipy.linalg as sla

from ._util import isempty
from .hydrodata import HydroData

__all__ = ["radiation_irf_ss", "realize_irf_ss"]


def _svd(h: np.ndarray):
    """``[u,s,v] = svd(h)``.

    LAPACK's divide-and-conquer driver (``gesdd``) is used because it reproduces the singular
    vector signs stored in MATLAB-generated BEMIO files far more often than ``gesvd`` (checked on
    rm3.h5: 5 of 120 realisations differ in the sign of some state vs. 60 with gesvd) and is ~7x
    faster. Singular-vector signs are LAPACK-implementation dependent; a sign flip of state ``k``
    is a similarity transform ``S A S, S B, C S`` (``S = diag(+-1)``) and leaves the realised
    IRF (``ss_K``), ``D``, ``R2``, order and convergence flag unchanged.
    """
    u, s, vt = sla.svd(h, full_matrices=True, lapack_driver="gesdd")
    return u, s, vt.T


def realize_irf_ss(K: np.ndarray, dt: float, Omax: int = 10, R2t: float = 0.95):
    """Realise one IRF ``K`` (length Nt, uniform step ``dt``) exactly as the inner loop of
    ``radiationIRFSS.m``.

    Returns ``None`` when ``norm(K - mean(K)) == 0`` (MATLAB skips such entries), otherwise a
    dict with ``A (O,O)``, ``B (O,)``, ``C (O,)``, ``D``, ``K_ss (Nt,)``, ``conv`` (1 = R^2
    threshold reached, 2 = maximum order reached), ``R2`` and ``O``.
    """
    K = np.asarray(K, dtype=float)
    nt = K.size
    R2i = np.linalg.norm(K - np.mean(K))
    if R2i == 0.0:
        return None
    y = dt * K
    c = y[1:]
    h = sla.hankel(c)  # zeros below the anti-diagonal, like MATLAB hankel(c)
    u, svh, v = _svd(h)
    tk = dt * np.arange(nt)
    O = 2
    while True:
        u1 = u[0:nt - 2, 0:O]
        v1 = v[0:nt - 2, 0:O]
        u2 = u[1:nt - 1, 0:O]
        sqs = np.sqrt(svh[0:O])
        ubar = u1.T @ u2
        a = ubar * np.outer(1.0 / sqs, sqs)
        b = v1[0, :] * sqs
        cc0 = u1[0, :] * sqs
        d = y[0]
        I = np.eye(O)
        iidd = np.linalg.inv(dt / 2 * (I + a))
        ac = (a - I) @ iidd
        bc = dt * (iidd @ b)
        cc = cc0 @ iidd
        dc = d - dt / 2 * ((cc0 @ iidd) @ b)
        # ss_K(k) = cc*expm(ac*dt*(k-1))*bc ; batched Pade expm (Higham, as MATLAB's expm)
        E = sla.expm(ac[None, :, :] * tk[:, None, None])
        Kss = np.einsum("i,kij,j->k", cc, E, bc)
        R2 = 1 - (np.linalg.norm(K - Kss) / R2i) ** 2
        if R2 >= R2t:
            status = 1
            break
        elif O == Omax:
            status = 2
            break
        else:
            O += 1
    return dict(A=ac, B=bc, C=cc, D=dc, K_ss=Kss, conv=status, R2=R2, O=O)


def radiation_irf_ss(hydro: HydroData, Omax=None, R2t=None) -> HydroData:
    """State-space realisation of ``hydro.ra_K``; mirror of ``radiationIRFSS(hydro,Omax,R2t)``.

    For each (i,j): build the Hankel matrix of ``dt*K(2:end)``, SVD it, and increase the order
    ``O`` from 2 until ``R^2 = 1 - (|K - K_ss| / |K - mean(K)|)^2 >= R2t`` (default 0.95) or
    ``O == Omax`` (default 10). Stores ``ss_A (nd,nd,Omax,Omax)``, ``ss_B (nd,nd,Omax,1)``,
    ``ss_C (nd,nd,1,Omax)``, ``ss_D``, ``ss_K``, ``ss_conv``, ``ss_R2`` and ``ss_O``.
    Must be called after :func:`radiation_irf`.
    """
    print("Calculating state space radiation IRFs...")
    Omax = 10 if isempty(Omax) else int(Omax)
    R2t = 0.95 if isempty(R2t) else float(R2t)
    t = np.asarray(hydro.ra_t, dtype=float)
    dt = t[1] - t[0]
    nd = int(np.sum(hydro.dof))
    hydro.ss_A = np.zeros((nd, nd, Omax, Omax))
    hydro.ss_B = np.zeros((nd, nd, Omax, 1))
    hydro.ss_C = np.zeros((nd, nd, 1, Omax))
    hydro.ss_D = np.zeros((nd, nd))
    hydro.ss_K = np.zeros((nd, nd, t.size))
    hydro.ss_conv = np.zeros((nd, nd))
    hydro.ss_R2 = np.zeros((nd, nd))
    hydro.ss_O = np.zeros((nd, nd))
    for i in range(nd):
        for j in range(nd):
            r = realize_irf_ss(hydro.ra_K[i, j, :], dt, Omax, R2t)
            if r is None:
                continue
            O = r["O"]
            hydro.ss_A[i, j, :O, :O] = r["A"]
            hydro.ss_B[i, j, :O, 0] = r["B"]
            hydro.ss_C[i, j, 0, :O] = r["C"]
            hydro.ss_D[i, j] = r["D"]
            hydro.ss_K[i, j, :] = r["K_ss"]
            hydro.ss_conv[i, j] = r["conv"]
            hydro.ss_R2[i, j] = r["R2"]
            hydro.ss_O[i, j] = O
    return hydro
