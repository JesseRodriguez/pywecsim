"""normalizeBEM.m and addDefaultPlotVars.m."""
from __future__ import annotations

import numpy as np

from .hydrodata import HydroData

__all__ = ["normalize_bem", "add_default_plot_vars"]

_SORT_FIELDS = ("A", "B", "ex_ma", "ex_ph", "ex_re", "ex_im", "sc_ma", "md_mc", "md_cs", "md_pi",
                "sc_ph", "sc_re", "sc_im", "fk_ma", "fk_ph", "fk_re", "fk_im")


def normalize_bem(hydro: HydroData) -> HydroData:
    """Mirror of ``normalizeBEM.m``.

    Sorts all frequency-dependent data by ascending ``w`` (if needed) and, for every code other
    than WAMIT, normalises: ``Khs/(rho g)``, ``A/rho``, ``Ainf = A(:,:,end)``, ``B/(rho w)``, and
    excitation/scattering/FK/mean-drift ``/(rho g)`` (phases untouched). Modifies in place and
    returns ``hydro``.
    """
    w = np.asarray(hydro.w, dtype=float)
    if np.any(np.diff(w) < 0):  # issorted(...) == 0
        idx = np.argsort(w, kind="stable")
        hydro.w = w[idx]
        hydro.T = np.asarray(hydro.T)[idx]
        for name in _SORT_FIELDS:
            v = getattr(hydro, name)
            if v is not None:
                setattr(hydro, name, np.asarray(v)[:, :, idx])

    if hydro.code != "WAMIT":
        rg = float(hydro.g * hydro.rho)
        rho = float(hydro.rho)
        hydro.Khs = hydro.Khs / rg
        hydro.A = hydro.A / rho
        hydro.Ainf = hydro.A[:, :, -1].copy()  # overwritten by radiationIRF
        B = np.array(hydro.B, dtype=float, copy=True)
        for i in range(len(hydro.w)):
            B[:, :, i] = B[:, :, i] / float(hydro.rho * hydro.w[i])
        hydro.B = B
        for name in ("ex_ma", "ex_re", "ex_im", "md_mc", "md_cs", "md_pi",
                     "sc_ma", "sc_re", "sc_im", "fk_ma", "fk_re", "fk_im"):
            v = getattr(hydro, name)
            if v is not None:
                setattr(hydro, name, v / rg)
    return hydro


def add_default_plot_vars(hydro: HydroData) -> HydroData:
    """Mirror of ``addDefaultPlotVars.m`` (1-based dof/body numbers, as in MATLAB)."""
    hydro.plotDofs = np.array([[1, 1], [3, 3], [5, 5]])
    hydro.plotBodies = np.arange(1, int(hydro.Nb) + 1)
    hydro.plotDirections = 1
    return hydro
