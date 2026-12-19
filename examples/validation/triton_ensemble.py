"""Uncertainty ensemble of the Triton models (1:30 floating + submerged, 1:20) with ``wecsim.ensemble``.

    python examples/validation/triton_ensemble.py [--n 20] [--max-dur 600] [--jobs 26] [--model wp1]
                                                  [--runs WT16 WT17 WT18 T15 T19 WT23 WT24]

A Latin hypercube over the inputs that the documents leave open (bounds in ``PARAMS_*``):

* heave-plate drag: the D5 curve (lower envelope / median / upper envelope, ``choice``) times a
  Reynolds / edge factor (log-uniform 0.7-1.4; it does not cover the factor-3 annulus / disc
  reference-area ambiguity);
* reaction-body added mass: factor 0.85-1.25 on the BEM value (D5: experiments 2.5-3.0, CFD
  2.3-2.5, BEM 2.35 on the displaced volume);
* float drag: factor 0.5-2 on the panel-drag coefficients;
* float inertia (roll, pitch, yaw together): 0.85-1.15 (1:30: drawing values), 0.8-1.2 (1:20:
  design targets);
* tendon stiffness: log-uniform 2-8 10^4 N/m (1:30), 2.5-10 10^4 N/m (1:20) (estimates);
* PTO friction: 0.8-1.2 times the identified values.

Each member runs every selected sea state with the same inputs, over the first ``--max-dur``
seconds of each analysis window (the measured statistics use the same window).  The submerged
runs are depth-matched from the three BEM depths of ``triton/submerged.py``.  The output is the
5-95 % band of each statistic and whether the measurement lies inside it
(``docs/assets/triton/ensemble.json``, ``ensemble.png``).  Nothing is fitted.

The band is the 5th-95th percentile (linear interpolation) of ``n`` members; with the default
n = 20 that is essentially the 2nd-19th order statistic, so a coverage count carries a sampling
noise of about one output.  Not covered: the drag reference area of the ring / plate (annulus or
full disc, a factor 3; see the ``wp1_disc`` sensitivity variant of ``compare.py`` / ``compare20.py``),
the alternative heave-plate datasets, the KC length (OD or ID) and the submerged static imbalance.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "triton"))
sys.path.insert(0, str(HERE / "triton_wep"))
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "src"))

import triton_common as tc  # noqa: E402,F401  (puts this checkout's src on sys.path)
from wecsim.ensemble import Ensemble, Param, band, coverage, save  # noqa: E402

LAWS = ("triton_d5_heave_lower", "triton_d5_heave", "triton_d5_heave_upper")
COMMON = [Param("law", dist="choice", values=LAWS), Param("cd_scale", 0.7, 1.4, "loguniform"),
          Param("ca_scale", 0.85, 1.25), Param("float_cd_scale", 0.5, 2.0, "loguniform"),
          Param("friction_scale", 0.8, 1.2), Param("inertia_scale_u", 0.0, 1.0), Param("kt_u", 0.0, 1.0)]
INERTIA = {"30": (0.85, 1.15), "20": (0.8, 1.2)}
KT = {"30": (2.0e4, 8.0e4), "20": (2.5e4, 1.0e5)}


def data20():
    """1:20 data directory: ``--data20`` (passed to the workers through ``TRITON_WEP_DATA``) or
    the default of ``triton_wep/wep20_data.py``."""
    import os
    import wep20_data as wd
    return os.environ.get("TRITON_WEP_DATA") or str(wd.DEFAULT_DATA)

CHANNELS30 = ("heave", "pitch", "surge", "payout_bow", "payout_port", "tension_bow", "tension_port", "mooring_bow")
CHANNELS20 = ("heave", "pitch", "surge", "payout_bow", "payout_port", "tension_bow", "tension_port", "mooring_1")
CHANNELS_SUB = ("pitch", "payout_bow", "payout_port", "tension_bow", "tension_port")
MODEL = {"wp1": dict(pto_friction=True, pto_inertia=True, kc=True, float_panel=True),
         "wp4": dict(pto_friction=True, pto_inertia=True, kc=False, float_panel=False)}


def _scale(u, lo, hi, log=False):
    return float(np.exp(np.log(lo) + u * (np.log(hi) - np.log(lo)))) if log else float(lo + u * (hi - lo))


def opts30(s, model):
    m = MODEL[model]
    o = dict(pto_friction=m["pto_friction"], pto_inertia=m["pto_inertia"], friction_scale=s["friction_scale"],
             ring_cd_scale=s["cd_scale"], float_cd_scale=s["float_cd_scale"],
             inertia_scale=(_scale(s["inertia_scale_u"], *INERTIA["30"]),) * 3,
             k_t=_scale(s["kt_u"], *KT["30"], log=True))
    if m["kc"]:
        o.update(ring_drag="kc", ring_law=s["law"], ring_ca_scale=s["ca_scale"])
    if m["float_panel"]:
        o.update(float_drag="panel")
    return o


def opts20(s, model):
    m = MODEL[model]
    o = dict(pto_friction=m["pto_friction"], pto_inertia=m["pto_inertia"], friction_scale=s["friction_scale"],
             plate_cd_scale=s["cd_scale"], float_cd_scale=s["float_cd_scale"],
             inertia_scale=(_scale(s["inertia_scale_u"], *INERTIA["20"]),) * 3,
             k_t=_scale(s["kt_u"], *KT["20"], log=True))
    if m["kc"]:
        o.update(plate_drag="kc", plate_law=s["law"], plate_ca_scale=s["ca_scale"])
    if m["float_panel"]:
        o.update(float_drag="panel")
    return o


def stats30(res):
    out = {f"{k}_std": res["channels"][k]["std_sim"] for k in CHANNELS30}
    out.update(power=res["power"]["sim_total"], max_tension=res["extremes"]["max_tension_sim"])
    return out


def meas30(res):
    out = {f"{k}_std": res["channels"][k]["std_meas"] for k in CHANNELS30}
    out.update(power=res["power"]["meas_total"], max_tension=res["extremes"]["max_tension_meas"])
    return out


def stats20(res, which="sim"):
    out = {f"{k}_std": res["channels"][k][f"std_{which}"] for k in CHANNELS20}
    out.update(power=res["power"][f"{which}_total"], max_tension=res["extremes"][f"max_tension_{which}"][0])
    return out


def stats_sub(res, which="sim"):
    out = {}
    for k in CHANNELS_SUB:
        if k in res["channels"]:
            out[f"{k}_std_wf"] = res["channels"][k][f"std_{which}_wf"]
    out.update(power=res["power"][f"{which}_total"], T_pp_bow=res["extremes"][f"T_pp_bow_{which}"],
               x_pp_bow=res["extremes"][f"x_pp_bow_{which}"])
    return out


# ------------------------------------------------------------------------------ member
def run_member(args):
    """One (member, run) job -> statistics dict."""
    i, s, run, model, max_dur = args
    label = f"ens{i:02d}_{model}"
    if run.startswith("WT") and run in ("WT16", "WT17", "WT18"):
        import compare as C
        C.simulate(run, "base", C.td.DEFAULT_DATA, opts_override=opts30(s, model), tag=label, max_dur=max_dur)
        return stats30(C.compare_run(run, label, C.td.DEFAULT_DATA)[0])
    if run.startswith("WT"):
        import submerged as S
        o = opts30(s, model)
        for d in S.DEPTHS:
            S.simulate(run, "wp4", d, S.td.DEFAULT_DATA, opts_override=o, label=label, max_dur=max_dur)
        return stats_sub(S.compare_sub(run, label, S.td.DEFAULT_DATA)[0])
    import compare20 as C2
    import pto20
    import wep20_data as wd
    t = int(run[1:])
    dx0 = json.loads((REPO / "docs/assets/triton_wep/comparison_baseline.json").read_text())["dx0"]
    w0 = pto20.WINDOW
    window = (w0[0], min(w0[1], w0[0] + max_dur)) if max_dur else w0
    C2.simulate(t, "base", data20(), dx0[wd.TEST_SEA[t]], window, tag="_" + label, opts_override=opts20(s, model))
    return stats20(C2.compare_run(t, "base", data20(), tag="_" + label)[0])


def measured(run, max_dur):
    """Measured statistics on the ensemble window (from member 0's comparison)."""
    label = "ens00"
    if run in ("WT16", "WT17", "WT18"):
        import compare as C
        return meas30(C.compare_run(run, f"{label}_{ARGS.model}", C.td.DEFAULT_DATA)[0])
    if run.startswith("WT"):
        import submerged as S
        return stats_sub(S.compare_sub(run, f"{label}_{ARGS.model}", S.td.DEFAULT_DATA)[0], "meas")
    import compare20 as C2
    return stats20(C2.compare_run(int(run[1:]), "base", data20(), tag=f"_{label}_{ARGS.model}")[0], "meas")


def figure(cov, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    runs = list(cov)
    fig, ax = plt.subplots(1, len(runs), figsize=(2.9 * len(runs), 4.2), squeeze=False)
    for c, rn in enumerate(runs):
        a = ax[0, c]
        keys = list(cov[rn])
        for k, key in enumerate(keys):
            d = cov[rn][key]
            m = d["measured"]
            a.plot([d["lo"] / m, d["hi"] / m], [k, k], "C0", lw=5, alpha=0.6, solid_capstyle="butt")
            a.plot(d["median"] / m, k, "C0|", ms=10)
            a.plot(1.0, k, "ko" if d["inside"] else "rx", ms=5)
        a.axvline(1, color="k", lw=0.6)
        a.set_yticks(range(len(keys)))
        a.set_yticklabels(keys, fontsize=7)
        a.set_xscale("log")
        from matplotlib.ticker import FixedLocator, NullFormatter, NullLocator, FormatStrFormatter
        lo, hi = a.get_xlim()
        ticks = [t for t in (0.25, 0.5, 1.0, 2.0, 4.0, 8.0) if lo <= t <= hi] or [1.0]
        a.xaxis.set_major_locator(FixedLocator(ticks))
        a.xaxis.set_major_formatter(FormatStrFormatter("%g"))
        a.xaxis.set_minor_locator(NullLocator())
        a.xaxis.set_minor_formatter(NullFormatter())
        a.set_title(rn, fontsize=9)
        a.grid(alpha=0.3)
        a.set_xlabel("model band / measured")
    fig.tight_layout()
    fig.savefig(Path(out) / "ensemble.png", dpi=105)


ARGS = None


def main():
    global ARGS
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--max-dur", type=float, default=600.0)
    ap.add_argument("--jobs", type=int, default=26)
    ap.add_argument("--model", default="wp1", choices=sorted(MODEL))
    ap.add_argument("--runs", nargs="+", default=["WT16", "WT17", "WT18", "T15", "T19", "WT23", "WT24"])
    ap.add_argument("--out", default=str(REPO / "docs/assets/triton"))
    ap.add_argument("--data20", default=None, help="1:20 data directory (default: wep20_data.DEFAULT_DATA)")
    ARGS = a = ap.parse_args()
    if a.data20:
        import os
        os.environ["TRITON_WEP_DATA"] = a.data20
    ens = Ensemble(COMMON, n=a.n, seed=a.seed)
    jobs = [(i, s, rn, a.model, a.max_dur) for i, s in enumerate(ens.samples) for rn in a.runs]
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=a.jobs) as ex:
        futs = [ex.submit(run_member, j) for j in jobs]
        res = []
        for j, f in zip(jobs, futs):
            try:
                res.append(f.result())
            except Exception as e:  # noqa: BLE001
                print("member failed", j[0], j[2], repr(e), flush=True)
                res.append(None)
            print("member", j[0], j[2], "done", flush=True)
    per_run = {rn: [res[k] for k, j in enumerate(jobs) if j[2] == rn] for rn in a.runs}
    cov = {rn: coverage(measured(rn, a.max_dur), per_run[rn], q=(5, 95)) for rn in a.runs}
    ens.results = [{rn: per_run[rn][i] for rn in a.runs} for i in range(len(ens.samples))]
    summary = {rn: dict(n_inside=sum(d["inside"] for d in cov[rn].values()), n=len(cov[rn])) for rn in a.runs}
    save(Path(a.out) / "ensemble.json", ens, extra=dict(model=a.model, max_dur=a.max_dur, runs=a.runs, coverage=cov,
                                                        summary=summary, bounds=dict(inertia=INERTIA, k_t=KT)))
    figure(cov, a.out)
    for rn in a.runs:
        print(rn, summary[rn], {k: ("in" if d["inside"] else f"{d['excess']:+.2f}") for k, d in cov[rn].items()})


if __name__ == "__main__":
    main()
