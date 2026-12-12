"""Mooring/MooringMatrix: RM3 moored with a linear 6x6 mooring matrix (surge stiffness 1e5 N/m).

``waves = elevationImport`` (etaData.mat), dt = 0.01 s; the Mooring Matrix block connects the
spar/plate (body 2) to the world: F = -K (x - x0) - C v - preTension.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "applications")))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import cli, load_case, run_case, savefig  # noqa: E402
from _mooring_common import check_common, check_elevation, udf_plots  # noqa: E402

APP = "Mooring/MooringMatrix"


def main(short=False, outdir=None, show=False) -> dict:
    import matplotlib.pyplot as plt

    case = load_case(APP)
    moor = case["mooring"][0]
    K = np.asarray(moor.matrix["stiffness"], float)
    assert K[0, 0] == 1e5 and np.count_nonzero(K) == 1
    out = run_case(case, end_time=60.0 if short else None)
    res = {"elevation_rel_err": check_elevation(case, out)}
    res.update(check_common(case, out))

    # mooring force == -K (x - x0) at the mooring reference point (on the spar, body 2)
    mo = out.mooring[0]
    t = np.asarray(mo["time"])
    x = np.asarray(mo["position"])
    f = np.asarray(mo["forceMooring"])
    f_exp = -(x - x[0]) @ K.T
    err = np.abs(f - f_exp).max() / max(np.abs(f_exp).max(), 1.0)
    assert err < 1e-6, err
    spar = np.asarray(out.bodies[1].position)
    # mooring point rigidly attached to the spar: x_m = x_cg + r sin(pitch), r = z_m0 - z_cg0
    r = x[0, 2] - spar[0, 2]
    assert np.allclose(x[:, 0] - x[0, 0], spar[:, 0] - spar[0, 0] + r * np.sin(spar[:, 4]), atol=1e-6)
    assert np.abs(f[:, 1:]).max() < 1e-6                  # only surge stiffness
    res.update(mooring_force_rel_err=float(err), max_surge_force_kN=float(np.abs(f[:, 0]).max() / 1e3),
               spar_surge_range=float(np.ptp(spar[:, 0])))

    udf_plots(case, out, __file__, outdir, show)
    fig, ax = plt.subplots(2, 1, figsize=(9, 5.5), sharex=True)
    ax[0].plot(t, spar[:, 0], "k")
    ax[0].set_ylabel("Spar surge [m]")
    ax[1].plot(t, f[:, 0] / 1e3, "b")
    ax[1].set_ylabel("Mooring surge force [kN]")
    ax[1].set_xlabel("Time (s)")
    for a in ax:
        a.grid(alpha=0.3)
    savefig(fig, __file__, "mooring_force", outdir, show)
    return res


if __name__ == "__main__":
    cli(main)
