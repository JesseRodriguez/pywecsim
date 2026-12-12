"""Mooring/MoorDyn: RM3 spar moored by 3 catenary chains + 3 buoys + 3 upper lines (MoorDyn).

``mooring(1).moorDyn = 1`` couples the spar (body 2) to MoorDyn (``Mooring/lines.txt``: 6 lines,
3 free buoys, 70 m depth) through the ``moordyn`` Python package (MoorDyn v2). MoorDyn writes
its ``*.out`` files next to the input file, so the input file is copied to a scratch work
directory first (the reference folder is never written). ``output.loadMoorDyn`` then reads the
fairlead tensions like WEC-Sim's postProcessWecSim.m.
"""
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "applications")))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import app_dir, cli, load_case, run_case, savefig  # noqa: E402
from _mooring_common import check_common, check_elevation, udf_plots  # noqa: E402

APP = "Mooring/MoorDyn"


def main(short=False, outdir=None, show=False) -> dict:
    import matplotlib.pyplot as plt

    case = load_case(APP)
    moor = case["mooring"][0]
    assert moor.moorDyn == 1 and moor.moorDynLines == 6
    src = Path(moor.moorDynInputFile)
    assert src.resolve() == (app_dir(APP) / "Mooring" / "lines.txt").resolve()
    with tempfile.TemporaryDirectory(prefix="moordyn_") as work:
        inp = Path(work) / "Mooring" / src.name
        inp.parent.mkdir()
        shutil.copy(src, inp)
        moor.moorDynInputFile = str(inp)
        out = run_case(case, end_time=60.0 if short else None)
        if not out.moorDyn:
            out.loadMoorDyn(moor.moorDynLines, str(inp), 1, 0)
    lines = out.moorDyn[0].Lines
    tl = np.asarray(lines["Time"])
    ten = {k: np.asarray(lines[f"FairTen{k}"]) for k in (4, 5, 6)}

    res = {"elevation_rel_err": check_elevation(case, out)}
    res.update(check_common(case, out))
    for k, v in ten.items():
        assert np.all(np.isfinite(v)) and v.min() > 0, k
    # head seas (+x) and a mooring symmetric about the x axis -> lines 5 and 6 identical
    sym = np.abs(ten[5] - ten[6]).max() / ten[5].max()
    assert sym < 1e-3, sym
    # the 0 deg line (4) sits on the wave-facing side -> different from 5/6 once the waves act
    m = tl >= case["simu"].rampTime
    assert np.abs(ten[4][m] - ten[5][m]).max() > 0.01 * ten[4][m].mean()
    spar = np.asarray(out.bodies[1].position)
    f = np.asarray(out.mooring[0]["forceMooring"])
    assert np.all(np.isfinite(f)) and np.abs(spar[:, 0]).max() < 5.0     # station keeping
    assert np.abs(f[:, 1]).max() < 1e-3 * np.abs(f[:, [0, 2]]).max() + 1e-6  # no sway force
    res.update(line_symmetry_rel=float(sym), fairten4_mean_kN=float(ten[4][m].mean() / 1e3),
               fairten5_mean_kN=float(ten[5][m].mean() / 1e3),
               fairten4_max_kN=float(ten[4].max() / 1e3), spar_surge_max=float(np.abs(spar[:, 0]).max()),
               mooring_fz_mean_kN=float(f[np.asarray(out.mooring[0]["time"]) >= case["simu"].rampTime, 2].mean() / 1e3))

    udf_plots(case, out, __file__, outdir, show)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(tl, ten[4], "-", label="FairTen 4")
    ax.plot(tl, ten[5], "--", label="FairTen 5")
    ax.plot(tl, ten[6], "-.", label="FairTen 6")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Fairlead Tension (N)")
    ax.legend()
    ax.grid(alpha=0.3)
    savefig(fig, __file__, "fairlead_tensions", outdir, show)
    return res


if __name__ == "__main__":
    cli(main)
