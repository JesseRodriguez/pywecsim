"""combineBEM.m – combine several single-run hydro structures into one hydrodynamic system."""
from __future__ import annotations

from typing import Sequence

import numpy as np

from .hydrodata import HydroData
from .normalize import add_default_plot_vars

__all__ = ["combine_bem"]

_CAT1 = ("ex_im", "ex_ma", "ex_ph", "ex_re", "fk_im", "fk_ma", "fk_ph", "fk_re",
         "sc_im", "sc_ma", "sc_ph", "sc_re")


def combine_bem(hydros: Sequence[HydroData] | HydroData) -> HydroData:
    """Mirror of ``combineBEM(hydro)`` for a list of hydro structs.

    All inputs must share water depth, headings and periods (tolerance 1e-2). Bodies, hydrostatics
    and excitation are concatenated; ``A``, ``B``, ``Ainf`` (and ``gbm``) are assembled
    block-diagonally (no hydrodynamic interaction between the inputs). As in BEMIO, ``g`` is set
    to 9.807, ``rho`` to 1000, and ``code``/``file`` are the concatenation of the inputs'.
    A single struct is returned unchanged (apart from the default plot variables).
    """
    print("Combining multiple BEM results...")
    if isinstance(hydros, HydroData):
        hydros = [hydros]
    hydros = list(hydros)
    n = len(hydros)
    tol = 1e-2
    if n == 1:
        return add_default_plot_vars(hydros[0])
    for i in range(1, n):
        a, b = hydros[i], hydros[i - 1]
        with np.errstate(invalid="ignore"):
            dh = np.abs(np.float64(a.h) - np.float64(b.h))  # inf - inf = NaN -> no error (MATLAB)
        if dh > tol:
            raise ValueError("Error: Inconsistent water depth")
        ta, tb = np.atleast_1d(a.theta), np.atleast_1d(b.theta)
        if ta.shape != tb.shape or np.max(np.abs(np.sort(ta) - np.sort(tb))) > tol:
            raise ValueError("Error: Inconsistent wave headings")
        Ta, Tb = np.atleast_1d(a.T), np.atleast_1d(b.T)
        if Ta.shape != Tb.shape or np.max(np.abs(np.sort(Ta) - np.sort(Tb))) > tol:
            raise ValueError("Error: Inconsistent wave frequencies")

    h0 = hydros[0]
    out = HydroData()
    out.theta = np.array(h0.theta, copy=True)
    out.code = "".join(str(x.code) for x in hydros)
    out.file = "".join(str(x.file) for x in hydros)
    out.g = 9.807
    out.h = h0.h
    out.Nb = 0
    out.Nf = h0.Nf
    out.Nh = h0.Nh
    out.rho = 1000.0
    out.T = np.array(h0.T, copy=True)
    out.w = np.array(h0.w, copy=True)
    out.body = []
    for x in hydros:
        out.body += list(x.body)
        out.Nb += int(x.Nb)
    out.Khs = np.concatenate([np.asarray(x.Khs).reshape(6, 6, -1) for x in hydros], axis=2)
    out.cb = np.concatenate([np.asarray(x.cb).reshape(3, -1) for x in hydros], axis=1)
    out.cg = np.concatenate([np.asarray(x.cg).reshape(3, -1) for x in hydros], axis=1)
    out.dof = np.concatenate([np.asarray(x.dof, dtype=int).ravel() for x in hydros])
    out.Vo = np.concatenate([np.asarray(x.Vo, dtype=float).ravel() for x in hydros])
    for name in _CAT1:
        setattr(out, name, np.concatenate([np.asarray(getattr(x, name)) for x in hydros], axis=0))
    nd = int(out.dof.sum())
    out.Ainf = np.zeros((nd, nd))
    out.A = np.zeros((nd, nd, int(out.Nf)))
    out.B = np.zeros((nd, nd, int(out.Nf)))
    any_gbm = any(x.gbm is not None for x in hydros)
    if any_gbm:
        out.gbm = np.zeros((nd, nd, 4))
    k = 0
    for x in hydros:
        j = int(np.sum(x.dof))
        s = slice(k, k + j)
        out.Ainf[s, s] = x.Ainf
        out.A[s, s, :] = x.A
        out.B[s, s, :] = x.B
        if any_gbm and x.gbm is not None:
            out.gbm[s, s, :] = x.gbm
        k += j
    return add_default_plot_vars(out)
