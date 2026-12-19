"""WP3 checks: is the nonlinear-hydrostatics result a property of the model or of the numerics?

    python examples/validation/triton/wp3_checks.py [--data DIR] [--max-dur 200] [--jobs 8]

All runs are WT16 (the steepest sea), first ``--max-dur`` seconds of the analysis window, PTO
friction and inertia on (``wp4``), with or without ``nonlinearHydro = 2``:

* **small amplitude**: the measured waves scaled by 0.05.  The nonlinear model must then reduce to
  the linear one; any difference is a mesh / static-balance inconsistency.
* **convergence at full amplitude**: the nonlinear model on the coarse (time-domain default),
  medium and fine watertight hull meshes (``model.CLOSED_MESHES``; 3, 4 and 16 panel rows in the
  freeboard), with the nonlinear forces held for 0.05 s (the earlier setting) or updated every
  time step (0.01 s; now the default of ``model.build_case``).  The small-amplitude runs separate
  the two as well: coarse mesh with the hold, coarse mesh without it, fine mesh without it.  WEC-Sim's wet/dry test is per panel centroid (no panel clipping), so the restoring
  force is a staircase in heave and pitch with a step set by the panel rows; refining the rows is
  how this script tests that artefact.

Output: ``docs/assets/triton/wp3_checks.json`` (std ratios against the measurement on the same
window, correlations, and nonlinear-vs-linear ratios for the small-amplitude runs).
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
REPO = HERE.parents[2]
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

import compare as C  # noqa: E402

WP4 = dict(C.WP4)
CASES = {
    # tag: options (relative to wp4)
    "chk_lin": dict(WP4),
    "chk_nl_coarse_h05": dict(WP4, nonlinear=2, float_mesh="coarse", nonlinear_dt=0.05),
    "chk_nl_coarse_h01": dict(WP4, nonlinear=2, float_mesh="coarse", nonlinear_dt=0.01),
    "chk_nl_medium_h01": dict(WP4, nonlinear=2, float_mesh="medium", nonlinear_dt=0.01),
    "chk_nl_fine_h01": dict(WP4, nonlinear=2, float_mesh="fine", nonlinear_dt=0.01),
    "chk_small_lin": dict(WP4, wave_scale=0.05),
    "chk_small_nl_coarse_h05": dict(WP4, nonlinear=2, float_mesh="coarse", nonlinear_dt=0.05, wave_scale=0.05),
    "chk_small_nl_coarse_h01": dict(WP4, nonlinear=2, float_mesh="coarse", nonlinear_dt=0.01, wave_scale=0.05),
    "chk_small_nl_fine_h01": dict(WP4, nonlinear=2, float_mesh="fine", nonlinear_dt=0.01, wave_scale=0.05),
}
KEYS = ("heave", "pitch", "surge", "payout_bow", "payout_port", "tension_bow")


def _job(args):
    tag, opts, max_dur, data = args
    return C.simulate("WT16", "base", data, max_dur=max_dur, opts_override=opts, tag=tag)


def sim_vs_sim(a, b):
    """Float heave / pitch and bow payout of run ``b`` relative to run ``a`` (std ratio, corr)."""
    import triton_params as tp
    p = json.loads((tp.ASSETS / "model_params.json").read_text())
    out = {}
    sa = dict(np.load(HERE / "_cache" / f"sim_WT16_{a}.npz"))
    sb = dict(np.load(HERE / "_cache" / f"sim_WT16_{b}.npz"))
    k = sa["t"] >= C.T_PRE
    fa = C.sim_on_flume(sa, p["float"]["cg"])[k]
    fb = C.sim_on_flume(sb, p["float"]["cg"])[k]
    for name, xa, xb in (("heave", fa[:, 2], fb[:, 2]), ("pitch", fa[:, 4], fb[:, 4]),
                         ("payout_bow", sa["s"][k, 0], sb["s"][k, 0])):
        xa, xb = xa - xa.mean(), xb - xb.mean()
        out[name] = dict(std_ratio=float(xb.std() / xa.std()), corr=float(np.corrcoef(xa, xb)[0, 1]))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", default=str(C.td.DEFAULT_DATA))
    ap.add_argument("--max-dur", type=float, default=200.0)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--out", default=str(REPO / "docs/assets/triton"))
    a = ap.parse_args()
    with ProcessPoolExecutor(max_workers=a.jobs) as ex:
        list(ex.map(_job, [(t, o, a.max_dur, a.data) for t, o in CASES.items()]))
    res = dict(run="WT16", max_dur=a.max_dur, cases={k: {q: str(v) for q, v in o.items()} for k, o in CASES.items()},
               vs_measured={}, small_amplitude={})
    for tag in CASES:
        if tag.startswith("chk_small"):
            continue
        r = C.compare_run("WT16", tag, a.data)[0]
        res["vs_measured"][tag] = {k: dict(std_ratio=r["channels"][k]["std_ratio"], corr=r["channels"][k]["corr"])
                                   for k in KEYS}
        res["vs_measured"][tag]["power"] = r["power"]["ratio_total"]
    for tag in ("chk_small_nl_coarse_h05", "chk_small_nl_coarse_h01", "chk_small_nl_fine_h01"):
        res["small_amplitude"][tag] = sim_vs_sim("chk_small_lin", tag)
    Path(a.out, "wp3_checks.json").write_text(json.dumps(res, indent=1))
    for tag, d in res["vs_measured"].items():
        print(f"{tag:22s}", {k: (round(v["std_ratio"], 3), round(v["corr"], 3)) if isinstance(v, dict) else round(v, 3)
                             for k, v in d.items()})
    for tag, d in res["small_amplitude"].items():
        print(tag, d)


if __name__ == "__main__":
    main()
