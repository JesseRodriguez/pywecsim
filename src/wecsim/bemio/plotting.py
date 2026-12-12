"""matplotlib equivalents of plotBEMIO.m and its helpers (plotAddedMass.m, plotRadiationDamping.m,
plotRadiationIRF.m, plotExcitationMagnitude.m, plotExcitationPhase.m, plotExcitationIRF.m).

Each function draws one figure with a subplot per ``hydro.plotDofs`` row and one line per
(hydro struct, body in ``hydro.plotBodies``), like formatPlot.m. Figures are returned (and saved
as PNG when ``save=True``, using BEMIO's file names).
"""
from __future__ import annotations

import numpy as np

from .hydrodata import HydroData

__all__ = ["plot_bemio", "plot_added_mass", "plot_radiation_damping", "plot_radiation_irf",
           "plot_excitation_magnitude", "plot_excitation_phase", "plot_excitation_irf"]

_DOF = ["Surge", "Sway", "Heave", "Roll", "Pitch", "Yaw"]


def _dof_name(i: int, j: int) -> str:
    """getDofNames.m (1-based dofs)."""
    nm = lambda k: _DOF[k - 1] if k < 7 else f"gbm{k - 6}"
    return nm(i) if i == j else f"{nm(i)}-{nm(j)}"


def _figure(hydros, title, xlabel, ylabel_fmt, getter, fname, save):
    import matplotlib.pyplot as plt

    pd = np.atleast_2d(hydros[0].plotDofs)
    fig, axes = plt.subplots(1, pd.shape[0], figsize=(4.5 * pd.shape[0], 4), squeeze=False)
    for iH, h in enumerate(hydros):
        dof = np.asarray(h.dof, dtype=int)
        for iB in np.atleast_1d(h.plotBodies):
            a = int(dof[:iB].sum() - dof[iB - 1])
            for r, (d1, d2) in enumerate(np.atleast_2d(h.plotDofs)):
                x, y = getter(h, a + int(d1) - 1, a + int(d2) - 1)
                axes[0, r].plot(x, y, label=f"hydro_{iH + 1}.{h.body[iB - 1]}")
    for r, (d1, d2) in enumerate(pd):
        ax = axes[0, r]
        ax.set_title(_dof_name(int(d1), int(d2)))
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel_fmt.format(int(d1), int(d2)))
        ax.grid(True)
    axes[0, -1].legend(fontsize="small")
    fig.suptitle(title)
    fig.tight_layout()
    if save:
        fig.savefig(fname)
    return fig


def _dirs(h):
    return int(np.atleast_1d(h.plotDirections)[0]) - 1


def plot_added_mass(*hydros: HydroData, save: bool = False):
    return _figure(hydros, "Normalized Added Mass  A(w)/rho", "w (rad/s)", "A_{{{},{}}}(w)",
                   lambda h, i, j: (h.w, h.A[i, j, :]), "Added_Mass.png", save)


def plot_radiation_damping(*hydros: HydroData, save: bool = False):
    return _figure(hydros, "Normalized Radiation Damping  B(w)/(rho w)", "w (rad/s)", "B_{{{},{}}}(w)",
                   lambda h, i, j: (h.w, h.B[i, j, :]), "Radiation_Damping.png", save)


def plot_radiation_irf(*hydros: HydroData, save: bool = False):
    return _figure(hydros, "Normalized Radiation IRF  K_r(t)/rho", "t (s)", "K_{{{},{}}}(t)",
                   lambda h, i, j: (h.ra_t, h.ra_K[i, j, :]), "Radiation_IRFs.png", save)


def plot_excitation_magnitude(*hydros: HydroData, save: bool = False):
    return _figure(hydros, "Normalized Excitation Force Magnitude |X(w)|/(rho g)", "w (rad/s)", "|X_{{{}}}(w)|",
                   lambda h, i, j: (h.w, h.ex_ma[i, _dirs(h), :]), "Excitation_Magnitude.png", save)


def plot_excitation_phase(*hydros: HydroData, save: bool = False):
    return _figure(hydros, "Excitation Force Phase", "w (rad/s)", "phase X_{{{}}} (rad)",
                   lambda h, i, j: (h.w, h.ex_ph[i, _dirs(h), :]), "Excitation_Phase.png", save)


def plot_excitation_irf(*hydros: HydroData, save: bool = False):
    return _figure(hydros, "Normalized Excitation IRF  K_e(t)/(rho g)", "t (s)", "K_{{{}}}(t)",
                   lambda h, i, j: (h.ex_t, h.ex_K[i, _dirs(h), :]), "Excitation_IRFs.png", save)


def plot_bemio(*hydros: HydroData, save: bool = False):
    """plotBEMIO.m: all six standard figures (IRF figures only if the IRFs were computed)."""
    if not hydros:
        raise ValueError("No hydro data passed. Include one or more hydro structures.")
    figs = [plot_added_mass(*hydros, save=save), plot_radiation_damping(*hydros, save=save)]
    if all(h.ra_K is not None for h in hydros):
        figs.append(plot_radiation_irf(*hydros, save=save))
    figs += [plot_excitation_magnitude(*hydros, save=save), plot_excitation_phase(*hydros, save=save)]
    if all(h.ex_K is not None for h in hydros):
        figs.append(plot_excitation_irf(*hydros, save=save))
    return figs
