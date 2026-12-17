"""Headline numbers of docs/validation/swell.md, computed from the layer JSON files (so the text and
the tables cannot drift apart).  Writes ``docs/assets/swell/summary.json`` and prints it.

    python -I summary.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import swell_common as sc  # noqa: E402

ARRAYS = ["L1", "L2", "L3", "L4", "L5", "L6", "L7"]
SINGLE = ["L0", "L8"]
T_MID = ("RSS3_1", "RSS4_1", "RSS4_2", "RSS4_3")       # T = 1.0-1.2 s


def rng(v):
    v = np.asarray(v, float)
    return [round(float(np.nanmin(v)), 3), round(float(np.nanmax(v)), 3)]


def load(name):
    return json.loads((sc.ASSETS / name).read_text())


def main():
    out = {}
    a = load("layer_a.json")
    out["a"] = {
        "excitation_ratio_D1": rng([r["F_ratio"] for r in a["D1 (L0)"]["regular"]]),
        "excitation_ratio_D5": rng([r["F_ratio"] for r in a["D5 (L8)"]["regular"]]),
        "rao_ratio_identified_D1_regular": rng([r["rao_ratio"] for r in a["D1 (L0)"]["regular"]]),
        "rao_ratio_identified_D5_regular": rng([r["rao_ratio"] for r in a["D5 (L8)"]["regular"]]),
        "impedance_amp_err_identified_D1": {s: round(v["impedance_identified"]["median_amp_err"], 3)
                                            for s, v in a["D1 (L0)"]["white_noise"].items()},
        "impedance_bins_D1": {s: v["impedance_identified"]["n_bins"] for s, v in a["D1 (L0)"]["white_noise"].items()},
        "rao_amp_err_identified_D1": {s: round(v["rao_identified"]["median_amp_err"], 3)
                                      for s, v in a["D1 (L0)"]["white_noise"].items()},
        "rao_bins_D1": {s: v["rao_identified"]["n_bins"] for s, v in a["D1 (L0)"]["white_noise"].items()},
        "rao_level_cv_D1": round(a["D1 (L0)"]["wn_level_spread"]["rao_cv_median"], 3),
        "rao_level_cv_D5": round(a["D5 (L8)"]["wn_level_spread"]["rao_cv_median"], 3),
    }
    b = load("layer_b.json")["layouts"]
    bo = lambda L, s, k="nrmse": b[L]["regular"][s]["open (R=0)"][k]  # noqa: E731
    regs = [s.name for s in sc.REGULAR]
    out["b"] = {
        "arrays_T1.0-1.2": rng([bo(L, s) for L in ARRAYS for s in T_MID]),
        "arrays_all_periods": rng([bo(L, s) for L in ARRAYS for s in regs]),
        "arrays_T1.0-1.2_without_D5": rng([bo(L, s) for L in ARRAYS if L not in ("L5", "L7") for s in T_MID]),
        "single_all": rng([bo(L, s) for L in SINGLE for s in regs]),
        "single_rms_err": rng([bo(L, s, "rms_err") for L in SINGLE for s in regs]),
        "single_meas_rms": rng([b[L]["regular"][s]["meas_rms"] for L in SINGLE for s in regs]),
        "repeat_nrmse_RSS4_arrays": rng([b[L]["repeatability"]["RSS4"] for L in ARRAYS]),
        "repeat_nrmse_RSS2_arrays": rng([b[L]["repeatability"]["RSS2"] for L in ARRAYS]),
        "repeat_rms_single": rng([b[L]["repeatability"][k] for L in SINGLE for k in ("RSS2_rms", "RSS4_rms")]),
        "alignment_band_max_abs": round(max(abs(bo(L, s, "nrmse_alt_alignment") - bo(L, s)) for L in b for s in regs), 3),
        "alignment_band_arrays_T1.0-1.2": rng([bo(L, s, "nrmse_alt_alignment") for L in ARRAYS for s in T_MID]),
        "rigid_worse_cases": None,
    }
    c = load("layer_c.json")["layouts"]
    cm = lambda L, s, k="measured_motion", q="nrmse": c[L]["regular"][s][k][q]  # noqa: E731
    out["c"] = {
        "arrays_measured_motion_T1.0-1.2": rng([cm(L, s) for L in ARRAYS for s in T_MID]),
        "arrays_measured_motion_all_periods": rng([cm(L, s) for L in ARRAYS for s in regs]),
        "single_measured_motion_all": rng([cm(L, s) for L in SINGLE for s in regs]),
        "predicted_minus_measured_all": rng([cm(L, s, "predicted_motion") - cm(L, s) for L in c for s in regs]),
        "repeat_arrays": rng([c[L]["repeatability"][k] for L in ARRAYS for k in ("RSS2", "RSS4")]),
        "alignment_band_max_abs": round(max(abs(cm(L, s, q="nrmse_alt_alignment") - cm(L, s)) for L in c for s in regs), 3),
    }
    d = load("layer_d.json")["layouts"]
    rows = [(L, k, v) for L, x in d.items() for k, v in x["white_noise"].items()]
    eF = np.array([v["median_abs_err_qF"] for *_, v in rows])
    rF = np.array([v["median_repeat_qF"] for *_, v in rows])
    eT = np.array([v["median_abs_err_qT"] for *_, v in rows])
    rT = np.array([v["median_repeat_qT"] for *_, v in rows])
    out["d"] = {"cases": len(rows), "qF_err": rng(eF), "qF_repeat": rng(rF),
                "qF_cases_above_repeat": int(np.sum(eF > rF)), "qF_err_over_repeat": rng(eF / rF),
                "qF_measured_range": rng([q for *_, v in rows for q in v["qF_meas"]]),
                "qT_err": rng(eT), "qT_repeat": rng(rT), "qT_err_over_repeat": rng(eT / rT),
                "worst_qT": sorted(((round(v["median_abs_err_qT"], 3), f"{L} {k}") for L, k, v in rows), reverse=True)[:4]}
    e = load("layer_e.json")
    cases = {k: v for k, v in e["cases"].items() if not k.endswith("_lag")}
    by = {}
    for mode in ("UM", "P", "PI"):
        for sea in ("ISS1_1", "ISS2_1", "ISS3_1", "all"):
            sr, pr, cc = [], [], []
            for k, v in cases.items():
                if not k.endswith("_" + mode) or (sea != "all" and sea not in k):
                    continue
                sr += list(np.array(v["theta_std_model"], float) / np.array(v["theta_std_meas"], float))
                cc += list(v["theta_corr"])
                if mode != "UM":
                    pr += list(np.array(v["power_model"], float) / np.array(v["power_meas"], float))
            by[f"{mode}_{sea}"] = {"std_ratio": rng(sr), "std_ratio_median": round(float(np.nanmedian(sr)), 3),
                                   "corr": rng(cc)}
            if pr:
                by[f"{mode}_{sea}"].update(power_ratio=rng(pr), power_ratio_median=round(float(np.nanmedian(pr)), 3))
    q = e["power_ratio"]
    dq = np.concatenate([np.abs(np.array(v["q_model"]) - np.array(v["q_meas"])) for v in q.values()])
    q1 = np.concatenate([np.abs(np.array(v["q_meas"]) - 1) for v in q.values()])
    out["e"] = {"by_mode_sea": by, "q_P_err_median": round(float(np.median(dq)), 3),
                "q_P_err_p90": round(float(np.percentile(dq, 90)), 3),
                "q_P_measured_dev_median": round(float(np.median(q1)), 3),
                "q_P_measured_range": rng(np.concatenate([v["q_meas"] for v in q.values()])),
                "realisation_rel_diff": rng(list(e["realisation_scatter_theta_std"].values()))}
    w = load("walls.json")
    out["b"]["rigid_worse_cases"] = w["layer_b_tally"]
    sc.save_json(out, "summary.json")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
