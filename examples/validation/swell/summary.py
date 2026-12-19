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


def q_err(q, seas):
    v = [x for k, x in q.items() if any(f"_{sn}_" in k for sn in seas)]
    return round(float(np.median(np.concatenate([np.abs(np.array(x["q_model"]) - np.array(x["q_meas"])) for x in v]))), 3)


def layer_e_summary(e):
    """Layer (e) headline numbers (std/power ratios by mode and sea, Test-4 q_P error)."""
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
    return {"by_mode_sea": by, "q_P_err_median": round(float(np.median(dq)), 3),
            "q_P_err_p90": round(float(np.percentile(dq, 90)), 3),
            "q_P_measured_dev_median": round(float(np.median(q1)), 3),
            "q_P_measured_range": rng(np.concatenate([v["q_meas"] for v in q.values()])),
            "realisation_rel_diff": rng(list(e["realisation_scatter_theta_std"].values()))}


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
    out["e"] = layer_e_summary(e)
    # the published values before the ISS2-1 input (race) fix of the SW-10 work, kept for the record
    e0 = load("layer_e_before_input_fix.json")
    out["e_before_input_fix"] = {k: v for k, v in layer_e_summary(e0).items() if k != "realisation_rel_diff"}
    out["e_before_input_fix"]["by_subset_q_P_err_median"] = {
        "ISS2_1": q_err(e0["power_ratio"], ("ISS2_1",)), "clean_ISS1_ISS3": q_err(e0["power_ratio"], ("ISS1_1", "ISS3_1"))}
    out["e"]["by_subset_q_P_err_median"] = {
        "ISS2_1": q_err(e["power_ratio"], ("ISS2_1",)), "clean_ISS1_ISS3": q_err(e["power_ratio"], ("ISS1_1", "ISS3_1"))}
    chg = {}
    for k, c in e["cases"].items():
        c0 = e0["cases"][k]
        for q in ("theta_std_model", "power_model"):
            d = float(np.nanmax(np.abs(np.asarray(c[q], float) / np.asarray(c0[q], float) - 1)))
            grp = "ISS2_1" if "ISS2_1" in k else "other"
            chg[f"{q}_{grp}"] = max(chg.get(f"{q}_{grp}", 0.0), d)
    out["e"]["input_fix_max_rel_change"] = {k: float(f"{v:.2g}") for k, v in chg.items()}
    if (sc.ASSETS / "incident.json").exists():           # SW-10: per-device incident (incident.py)
        f = load("incident.json")
        nu = f["nonuniformity"]
        fe = {}
        for inc in ("uniform", "device"):
            cs = f["layer_e"][inc]["cases"]
            byf = {}
            for mode in ("UM", "P", "PI"):
                for sea in ("ISS1_1", "ISS2_1", "ISS3_1", "all"):
                    sr, pr, cc = [], [], []
                    for k, v in cs.items():
                        if not k.endswith("_" + mode) or (sea != "all" and sea not in k):
                            continue
                        sr += list(np.array(v["theta_std_model"], float) / np.array(v["theta_std_meas"], float))
                        cc += list(v["theta_corr"])
                        if mode != "UM":
                            pr += list(np.array(v["power_model"], float) / np.array(v["power_meas"], float))
                    byf[f"{mode}_{sea}"] = {"std_ratio": rng(sr), "std_ratio_median": round(float(np.nanmedian(sr)), 3),
                                            "corr": rng(cc)}
                    if pr:
                        byf[f"{mode}_{sea}"].update(power_ratio=rng(pr),
                                                    power_ratio_median=round(float(np.nanmedian(pr)), 3))
            qs = f["layer_e"][inc]["power_ratio_summary"]
            fe[inc] = {"by_mode_sea": byf, "q_P_err_median": round(qs["abs_err_median"], 3),
                       "q_P_err_p90": round(qs["abs_err_p90"], 3), "q_P_corr": round(qs["corr_model_meas"], 3)}
        L1 = {inc: {k: [round(x, 3) for x in f["layer_e"][inc]["power_ratio"][f"L1_{k}"]["q_model"]]
                    for k in ("ISS1_1_P", "ISS1_1_PI", "ISS2_1_P", "ISS3_1_P")} for inc in ("uniform", "device")}
        L1["measured"] = {k: [round(x, 3) for x in f["layer_e"]["uniform"]["power_ratio"][f"L1_{k}"]["q_meas"]]
                          for k in ("ISS1_1_P", "ISS1_1_PI", "ISS2_1_P", "ISS3_1_P")}
        out["f"] = {"centre_ratio_dev_median_max": [round(x, 3) for x in nu["centre_ratio_dev_median_max"]],
                    "realisation_change_median_max": [round(x, 3) for x in nu["realisation_change_median_max"]],
                    "half_spacing_change_median_max": [round(x, 3) for x in nu["half_spacing_change_median_max"]],
                    "regular_repeat_spread_median_max": [round(x, 3) for x in nu["regular_repeat_spread_median_max"]],
                    "ISS_centre_ratio": {sn: {k: round(v, 3) for k, v in nu["sea_states"][sn]["centre_ratio"].items()}
                                         for sn in ("ISS1_1", "ISS2_2", "ISS3_1")},
                    "uniform_vs_layer_e_max_rel_diff_theta_std": f["uniform_vs_layer_e_max_rel_diff_theta_std"],
                    "e": fe, "L1_q_P": L1,
                    "pairs": {k: (round(v, 3) if isinstance(v, float) else v) for k, v in f["pairs_summary"].items()},
                    "by_subset": {name: {k: ({kk: (round(vv, 3) if isinstance(vv, float) else vv) for kk, vv in v.items()}
                                             if isinstance(v, dict) else (round(v, 3) if isinstance(v, float) else v))
                                         for k, v in sub.items()} for name, sub in f["by_subset"].items()},
                    "d_qT": {k: (round(v, 3) if isinstance(v, float) else v) for k, v in f["layer_d"]["summary"].items()},
                    "d_qT_plane_phase": {k: (round(v, 3) if isinstance(v, float) else v)
                                         for k, v in f["layer_d_plane_phase"]["summary"].items()}}
    w = load("walls.json")
    out["b"]["rigid_worse_cases"] = w["layer_b_tally"]
    if (sc.ASSETS / "convergence.json").exists():
        out["convergence"] = convergence_summary()
    sc.save_json(out, "summary.json")
    print(json.dumps(out, indent=1))


def sigma_scaling(S, tag):
    """Ratio of the position-sensitivity field change at the second sigma to that at 1 cm (range over
    layouts, records and device/probe draws): 3.0 for exact linear scaling."""
    f = sc.ASSETS / f"convergence_sensitivity_{tag}.json"
    if not f.exists():
        return None
    S2 = json.loads(f.read_text())["layouts"]
    r = [np.asarray(S2[L][q]["dD_rms"]) / np.asarray(S[L][q]["dD_rms"]) for L in S for q in ("device_position", "probe_position")]
    return rng(np.concatenate(r))


def sigma_short(sh, tag):
    """Short-wave (T 0.8-0.9 s) position-sensitivity field change at the second sigma: range over
    layouts of the per-layout maximum over records and device/probe draws."""
    f = sc.ASSETS / f"convergence_sensitivity_{tag}.json"
    if not f.exists():
        return None
    S2 = json.loads(f.read_text())["layouts"]
    return rng([max(np.max(np.asarray(S2[L][q]["dD_rms"])[sh[L]]) for q in ("device_position", "probe_position"))
                for L in S2])


def convergence_summary():
    """SW-11 headline numbers (convergence.py): change of the 32 x 10 model under refinement and
    the report-only sensitivities, all normalised like the NRMSE (÷ ||measured field||)."""
    cv = load("convergence.json")
    base = cv["base"]
    L = cv["layouts"]
    sh = {k: np.isin(np.asarray(v["period"]), (0.8, 0.9)) for k, v in L.items()}
    mx = lambda f: round(float(max(np.max(f(k, v)) for k, v in L.items())), 4)  # noqa: E731
    lv = lambda v: v["levels"][base]  # noqa: E731
    out = {
        "layouts": list(L), "base_mesh": base, "levels": cv["levels"],
        "panel_size_over_lambda_min_base": round(lv(L["L0"])["panel_over_lambda_min"], 4),
        "dD_base_vs_richardson_short": mx(lambda k, v: np.asarray(lv(v)["dD_vs_richardson"])[sh[k]]),
        "dD_base_vs_richardson_T1.0-1.5": mx(lambda k, v: np.asarray(lv(v)["dD_vs_richardson"])[~sh[k]]),
        "dR_base_vs_richardson_all": mx(lambda k, v: lv(v)["dR_vs_richardson"]),
        "nrmse_D_change_base_to_richardson": mx(lambda k, v: np.abs(np.subtract(lv(v)["nrmse_D"], v["richardson_nrmse_D"]))),
        "nrmse_R_change_base_to_richardson": mx(lambda k, v: np.abs(np.subtract(lv(v)["nrmse_R"], v["richardson_nrmse_R"]))),
        "dF_base_vs_finest": mx(lambda k, v: lv(v)["dF_rel"]),
        "dA_base_vs_finest": mx(lambda k, v: lv(v)["dA_rel"]),
        "dB_base_vs_finest": mx(lambda k, v: lv(v)["dB_rel"]),
        "richardson_order_D": rng([v["richardson_order"]["D"] for v in L.values()]),
        "richardson_order_R": rng([v["richardson_order"]["R"] for v in L.values()]),
        "lid_dD": mx(lambda k, v: [np.max(x["dD"]) for x in v["lid"].values()]),
        "lid_dF": mx(lambda k, v: [np.max(x["dF_rel"]) for x in v["lid"].values()]),
        "field_eval_tight_series_dD": mx(lambda k, v: [np.max(x["eigen_tight"]["dD"]) for x in v["field_eval"].values()]),
        "field_eval_near_capytaine_dD": mx(lambda k, v: [np.max(x["near_capytaine"]["dD"]) for x in v["field_eval"].values()]),
        "field_eval_capytaine_dD": mx(lambda k, v: [np.max(x["capytaine"]["dD"]) for x in v["field_eval"].values()]),
        "repeat_RSS2_D": rng([cv["repeatability"][k]["D_RSS2"] for k in L]),
        "repeat_RSS4_D": rng([cv["repeatability"][k]["D_RSS4"] for k in L]),
        "nrmse_D_short_base": rng(np.concatenate([np.asarray(lv(v)["nrmse_D"])[sh[k]] for k, v in L.items()])),
    }
    if (sc.ASSETS / "convergence_sensitivity.json").exists():
        s = load("convergence_sensitivity.json")
        S = s["layouts"]
        sm = lambda f: round(float(max(np.max(f(k, v)) for k, v in S.items())), 4)  # noqa: E731
        geo = lambda v, names, q: [np.max(v["geometry"][g][q]) for g in names]  # noqa: E731
        out["sensitivity"] = {
            "sigma_device_m": s["sigma_device_m"], "sigma_probe_m": s["sigma_probe_m"], "n_draws": s["n_draws"],
            "device_position_dD_rms_short": sm(lambda k, v: np.asarray(v["device_position"]["dD_rms"])[sh[k]]),
            "device_position_dD_rms_all": sm(lambda k, v: v["device_position"]["dD_rms"]),
            "probe_position_dD_rms_short": sm(lambda k, v: np.asarray(v["probe_position"]["dD_rms"])[sh[k]]),
            "probe_position_dD_rms_all": sm(lambda k, v: v["probe_position"]["dD_rms"]),
            "draft_5mm_dD": sm(lambda k, v: geo(v, ("draft-5mm", "draft+5mm"), "dD")),
            "draft_5mm_dR": sm(lambda k, v: geo(v, ("draft-5mm", "draft+5mm"), "dR")),
            "hinge_1cm_dD": sm(lambda k, v: geo(v, ("hinge_dx-1cm", "hinge_dx+1cm", "hinge_dz-1cm", "hinge_dz+1cm"), "dD")),
            "hinge_1cm_dR": sm(lambda k, v: geo(v, ("hinge_dx-1cm", "hinge_dx+1cm", "hinge_dz-1cm", "hinge_dz+1cm"), "dR")),
            "position_dD_rms_ratio_sigma3cm_over_1cm": sigma_scaling(S, "sigma30mm"),
            "position_dD_rms_short_sigma3cm_layout_max": sigma_short(sh, "sigma30mm"),
            "position_nrmse_D_p95_minus_p05_max": sm(lambda k, v: np.maximum(
                np.subtract(v["device_position"]["nrmse_D_p95"], v["device_position"]["nrmse_D_p05"]),
                np.subtract(v["probe_position"]["nrmse_D_p95"], v["probe_position"]["nrmse_D_p05"]))),
        }
    return out


if __name__ == "__main__":
    main()
