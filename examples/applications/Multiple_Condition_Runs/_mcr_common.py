"""Shared driver for the four Multiple_Condition_Runs sub-cases (RM3_MCROPT*/run.py).

``run_mcr(sub)`` is ``cd <sub>; wecSimMCR`` from TestMultipleConditionRuns.m: the unmodified
``wecSimInputFile.m`` is reloaded for every case, the MCR table is built exactly like
wecSimMCR.m (``waves.height x waves.period x pto(1).damping``, ``simu.mcrExcelFile`` or
``simu.mcrMatFile``), and :func:`user_defined_functions_mcr` mirrors userDefinedFunctionsMCR.m.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "applications")))
from _common import app_dir  # noqa: E402

from wecsim.mcr import wecSimMCR  # noqa: E402

APP = "Multiple_Condition_Runs"


def user_defined_functions_mcr(imcr, mcr, output, model):
    """userDefinedFunctionsMCR.m: ``mcr.Avgpower(imcr) = mean(powerInternalMechanics(2000:end,3))``
    (MATLAB 1-based row 2000 = t >= 199.9 s; WEC-Sim sign: negative = absorbed) and
    ``mcr.CPTO(imcr) = pto(1).damping``. Also keeps the (decimated) wave elevation and float
    heave used by the SeaState plot."""
    p = output["ptos"][0]
    pim = np.asarray(p["powerInternalMechanics"])
    b = output["bodies"][0]
    w = output["wave"]
    pto = model["pto"][0] if isinstance(model["pto"], list) else model["pto"]
    return {
        "Avgpower": float(np.mean(pim[1999:, 2])),
        "CPTO": float(np.atleast_1d(pto.damping)[0]),
        "time": np.asarray(b["time"])[::5],
        "heave": np.asarray(b["position"])[::5, 2],
        "wave_time": np.asarray(w["time"])[::5],
        "elevation": np.asarray(w["elevation"])[::5],
    }


def run_mcr(sub: str, short: bool = False):
    """Run all MCR cases of ``Multiple_Condition_Runs/<sub>``; returns (mcr dict, results)."""
    case_dir = app_dir(f"{APP}/{sub}")
    overrides = {"simu.endTime": 210.0} if short else None   # > 199.9 s so 2000:end is non-empty
    res = wecSimMCR(str(case_dir), summary=None, overrides=overrides,
                    userDefinedFunctionsMCR=user_defined_functions_mcr)
    header = list(res[0]["case"].keys())
    cases = np.array([list(r["case"].values()) for r in res], dtype=object)
    mcr = {"header": header, "cases": cases,
           "Avgpower": np.array([r["user"]["Avgpower"] for r in res]),
           "CPTO": np.array([r["user"]["CPTO"] for r in res])}
    return mcr, res


def check_power_matrix(mcr):
    """Physical sanity of the 2x2x2 (H x T x C) RM3 power matrix."""
    P = mcr["Avgpower"]
    c = mcr["cases"].astype(float)
    assert mcr["header"] == ["waves.height", "waves.period", "pto(1).damping", "pto(1).stiffness"]
    assert np.allclose(c[:, 0], [1.5, 1.5, 2.5, 2.5] * 2) and np.allclose(c[:, 1], [6, 8] * 4)
    assert np.allclose(c[:, 2], [1.2e6] * 4 + [2.4e6] * 4) and np.allclose(mcr["CPTO"], c[:, 2])
    assert np.all(np.isfinite(P)) and np.all(P < 0), P      # WEC-Sim sign: absorbed power < 0
    # linear regular-wave model: P ~ H^2 at fixed T and C
    ratio = P[[2, 3, 6, 7]] / P[[0, 1, 4, 5]]
    assert np.allclose(ratio, (2.5 / 1.5) ** 2, rtol=0.03), ratio
    return ratio


def plot_power_matrices(mcr, run_file, outdir=None, show=False):
    """The two power-matrix figures of userDefinedFunctionsMCR.m (one per PTO damping).

    Matrix layout as in MATLAB ``[P(2) P(4); P(1) P(3)]``: columns = wave height 1.5 / 2.5 m,
    rows = period 8 / 6 s (the MATLAB script swaps the axis labels; here they are correct)."""
    import matplotlib.pyplot as plt

    from _common import savefig

    P = mcr["Avgpower"]
    c = mcr["cases"].astype(float)
    paths = []
    for k, (i0, name) in enumerate([(0, "power_matrix_C1"), (4, "power_matrix_C2")]):
        mat = np.array([[P[i0 + 1], P[i0 + 3]], [P[i0], P[i0 + 2]]]) / 1e3
        fig, ax = plt.subplots(figsize=(5, 4))
        im = ax.imshow(mat, cmap="viridis", vmin=P.min() / 1e3, vmax=P.max() / 1e3)
        mid = np.mean(im.get_clim())
        for (i, j), v in np.ndenumerate(mat):
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", color="w" if v < mid else "k")
        fig.colorbar(im, ax=ax, label="mean powerInternalMechanics(:,3) [kW]")
        ax.set_xticks([0, 1], ["1.5", "2.5"])
        ax.set_yticks([0, 1], ["8", "6"])
        ax.set_xlabel("Wave height [m]")
        ax.set_ylabel("Wave period [s]")
        ax.set_title(f"Power Matrix for Damping = {c[i0, 2]:.0f} [N/m/s]")
        paths.append(savefig(fig, run_file, name, outdir, show))
    return paths
