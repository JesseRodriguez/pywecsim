"""Multiple_Condition_Runs/RM3_MCROPT3_SeaState: MCR over imported sea states.

``mcrExample.mat`` holds ``mcr.header = {'waves.spectrumFile','simu.solver'}`` and three cases
``spectrumData{1,2,3}.mat`` (``spectrumImport`` waves, 3-column files [f(Hz) S(m^2/Hz) phase],
i.e. imported phases: the three sea states share the same phases). Port of
``cd RM3_MCROPT3_SeaState; wecSimMCR`` + userDefinedFunctionsMCR.m (see ../_mcr_common.py).
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "applications")))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import app_dir, cli, savefig  # noqa: E402
from _mcr_common import APP, run_mcr  # noqa: E402

SUB = "RM3_MCROPT3_SeaState"


def _spectrum_hs(fname):
    from scipy.io import loadmat
    d = loadmat(app_dir(f"{APP}/{SUB}") / fname)["spectrumData"]
    d = d[d[:, 0] > 0]
    return 4.0 * np.sqrt(np.trapezoid(d[:, 1], d[:, 0]))


def main(short=False, outdir=None, show=False) -> dict:
    import matplotlib.pyplot as plt

    mcr, res = run_mcr(SUB, short=short)
    assert mcr["header"] == ["waves.spectrumFile", "simu.solver"]
    files = [str(f) for f in mcr["cases"][:, 0]]
    assert files == ["spectrumData1.mat", "spectrumData2.mat", "spectrumData3.mat"]
    P = mcr["Avgpower"]
    assert np.all(np.isfinite(P)) and np.all(P < 0), P

    out = {}
    hs_sim, hs_file, heave_std = [], [], []
    for i, r in enumerate(res, start=1):
        u = r["user"]
        m = u["wave_time"] >= 100.0                          # after the ramp
        hs_sim.append(4.0 * np.std(u["elevation"][m]))
        hs_file.append(_spectrum_hs(files[i - 1]))
        heave_std.append(np.std(u["heave"][u["time"] >= 100.0]))
        out[f"Avgpower_SS{i}"] = float(P[i - 1])
        out[f"Hs_sim_SS{i}"] = float(hs_sim[-1])
        out[f"Hs_file_SS{i}"] = float(hs_file[-1])
    hs_sim, hs_file, heave_std = map(np.array, (hs_sim, hs_file, heave_std))
    # The spectrum files have the same Tp (13.8 s) and phases but decreasing energy:
    # Hs = 3.29 / 3.03 / 2.45 m (the MATLAB plot title "SS1<SS2<SS3" is only a label).
    # Heave response and absorbed power must follow the same ordering.
    assert np.all(np.diff(hs_file) < 0) and np.all(np.diff(hs_sim) < 0), (hs_file, hs_sim)
    assert np.all(np.diff(heave_std) < 0) and np.all(np.diff(-P) < 0), (heave_std, P)
    # elevation Hs consistent with the imported spectrum (finite record -> some tolerance)
    assert np.allclose(hs_sim, hs_file, rtol=0.1), (hs_sim, hs_file)
    # same imported phases -> the three elevation records are strongly correlated
    e = [r["user"]["elevation"] for r in res]
    corr = min(np.corrcoef(e[0], e[k])[0, 1] for k in (1, 2))
    assert corr > 0.8, corr
    out["min_elevation_correlation"] = float(corr)

    # userDefinedFunctionsMCR.m figure
    fig, ax = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    for i, (r, col) in enumerate(zip(res, ["b", "k", "c"]), start=1):
        u = r["user"]
        ax[0].plot(u["wave_time"], u["elevation"], color=col, lw=0.8, label=f"SS{i}")
        ax[1].plot(u["time"], u["heave"], color=col, lw=0.8, label=f"SS{i}")
    ax[0].set_ylabel("Wave Surface Elevation [m]")
    ax[1].set_ylabel("Float Heave Response [m]")
    ax[1].set_xlabel("Time [s]")
    ax[0].set_title("MCR for RM3 with 3 Sea States and same phase "
                    f"(Hs = {hs_file[0]:.2f} / {hs_file[1]:.2f} / {hs_file[2]:.2f} m)")
    for a in ax:
        a.legend(loc="upper left", ncol=3)
        a.grid(alpha=0.3)
    savefig(fig, __file__, "sea_states", outdir, show)
    return out


if __name__ == "__main__":
    cli(main)
