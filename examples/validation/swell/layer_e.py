"""Layer (e): pywecsim time-domain simulations of the irregular-sea tests, driven by the measured
empty-basin elevation at the D1 centre (Test 1, WP15), against the measured motion and power.

* Test 3 (zero PTO force reference) and Test 4 (passive P / reactive PI control, Table 5 gains) in
  ISS1-1, ISS2-1, ISS3-1, layouts L0-L5 (Test 4 exists for L0-L5 only).
* Per device: standard deviation of the angle, mean absorbed power ``P = phi <dtheta^2> + psi <theta dtheta>``
  (the "measured" power is -(recorded torque *reference*) x (Kalman-filtered angular velocity), not the
  power the motor delivered: its force tracking error is 34-54 % RMS in the IO chirps; under passive
  control the power ratio is simply the squared velocity-std ratio), time-series NRMSE and correlation of the
  angle on t = 20 s ... end, and the array power ratio ``P_j^L / P_D1^L0``.
* Repeatability: SWELL repeats no irregular realisation; ISS*_2 is a different phase realisation of
  the same spectrum, so the realisation-to-realisation scatter of std/power (Test 3 only) is
  reported as a statistical yardstick.
* Sensitivity: linear-motor tracking lag (first-order, 0.05 s, from the IO chirps) on L0 and L4.

    python -I layer_e.py [--jobs 10]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import swell_common as sc  # noqa: E402

LAYOUTS = ["L0", "L1", "L2", "L3", "L4", "L5"]
SEAS = ["ISS1_1", "ISS2_1", "ISS3_1"]
MODES = ["UM", "P", "PI"]
T0 = 20.0
KEYS = {"UM": ("angularPos_UM", "angularVel_UM", None), "P": ("angularPos_CM_P", "angularVel_CM_P", "controlTorque_CM_P"),
        "PI": ("angularPos_CM_PI", "angularVel_CM_PI", "controlTorque_CM_PI")}


def cache_file(L, sea, mode, T_lag):
    tag = "_wp14" if sea == "ISS2_1" else ""     # incident from the same run's WP14 (timedomain.BAD_TEST1)
    return sc.CACHE / f"td_{L}_{sea}_{mode}_lag{int(round(T_lag * 1000))}{tag}.npz"


def _run(args):
    L, sea, mode, T_lag = args
    f = cache_file(L, sea, mode, T_lag)
    if f.exists():
        return str(f)
    import timedomain as td
    out = td.simulate(L, sea, mode, T_lag=T_lag)
    if not np.all(np.isfinite(out["theta"])):        # one 3-float run diverged at dt = 0.01 s: halve the step
        out = td.simulate(L, sea, mode, T_lag=T_lag, dt=0.005)
    np.savez(f, time=out["time"], theta=out["theta"], dtheta=out["dtheta"], tau=out["tau_ctrl"])
    return str(f)


def measured(L, sea, mode):
    d = sc.load(L, sea)
    kp, kv, kt = KEYS[mode]
    th = sc.DATA_SIGN * d[kp]
    om = sc.DATA_SIGN * d[kv]
    tq = sc.DATA_SIGN * d[kt] if kt else np.zeros_like(th)
    return d["time"], th, om, tq


def stats(t, th, om, tq, t0=T0):
    s = t >= t0
    return {"theta_std": th[:, s].std(1), "power": np.mean(-tq[:, s] * om[:, s], 1)}


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from multiprocessing import get_context
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--jobs", type=int, default=10)
    a = ap.parse_args()
    import timedomain as td
    for L in LAYOUTS:                      # build the BEM files first (they run their own parallel BEM)
        td.build_h5(sc.LAYOUTS[L])
    jobs = [(L, s, m, 0.0) for L in LAYOUTS for s in SEAS for m in MODES]
    jobs += [(L, s, m, 0.05) for L in ("L0", "L4") for s in SEAS for m in ("P", "PI")]
    with get_context("spawn").Pool(a.jobs) as pool:
        for i, f in enumerate(pool.imap_unordered(_run, jobs)):
            print(f"[{i + 1}/{len(jobs)}] {Path(f).name}", flush=True)
    res = {"t0_s": T0, "cases": {}}
    rows = []
    for L, sea, mode, lag in jobs:
        z = np.load(cache_file(L, sea, mode, lag))
        tm, thm, omm, tqm = z["time"], z["theta"].T, z["dtheta"].T, z["tau"].T
        t, th, om, tq = measured(L, sea, mode)
        # model on the measurement time base
        thi = np.array([np.interp(t, tm, x) for x in thm])
        sm = stats(tm, thm, omm, tqm)
        sx = stats(t, th, om, tq)
        s = (t >= T0) & (t <= tm[-1])
        nr = np.sqrt(np.mean((thi[:, s] - th[:, s]) ** 2, 1)) / th[:, s].std(1)
        cc = np.array([np.corrcoef(thi[j, s], th[j, s])[0, 1] for j in range(len(th))])
        key = f"{L}_{sea}_{mode}" + ("_lag" if lag else "")
        res["cases"][key] = {"devices": sc.LAYOUTS[L], "theta_std_meas": sx["theta_std"], "theta_std_model": sm["theta_std"],
                             "power_meas": sx["power"], "power_model": sm["power"], "theta_nrmse": nr, "theta_corr": cc}
        if not lag:
            for j, dv in enumerate(sc.LAYOUTS[L]):
                rows.append((L, sea, mode, dv, sx["theta_std"][j], sm["theta_std"][j], sx["power"][j], sm["power"][j],
                             nr[j], cc[j]))
    # realisation scatter (Test 3, ISS*_1 vs ISS*_2)
    scat = {}
    for L in LAYOUTS:
        for fam in ("ISS1", "ISS2", "ISS3"):
            v = []
            for r in ("1", "2"):
                t, th, om, tq = measured(L, f"{fam}_{r}", "UM")
                v.append(stats(t, th, om, tq)["theta_std"])
            scat[f"{L}_{fam}"] = float(np.mean(np.abs(v[0] - v[1]) / (0.5 * (v[0] + v[1]))))  # relative difference
    res["realisation_scatter_theta_std"] = scat
    # array power ratios (Test 4): P_j^L / P_D1^L0
    q = {}
    for sea in SEAS:
        for mode in ("P", "PI"):
            iso = res["cases"][f"L0_{sea}_{mode}"]
            for L in LAYOUTS[1:]:
                c = res["cases"][f"{L}_{sea}_{mode}"]
                q[f"{L}_{sea}_{mode}"] = {"q_meas": np.array(c["power_meas"]) / iso["power_meas"][0],
                                          "q_model": np.array(c["power_model"]) / iso["power_model"][0],
                                          "devices": sc.LAYOUTS[L]}
    res["power_ratio"] = q
    modes_of_rows = np.array([r[2] for r in rows])
    rows = np.array([(r[4], r[5], r[6], r[7], r[8], r[9]) for r in rows])
    res["summary"] = {}
    for mode in MODES:
        sel = modes_of_rows == mode
        rr = rows[sel]
        res["summary"][mode] = {"theta_std_ratio_median": float(np.nanmedian(rr[:, 1] / rr[:, 0])),
                                "theta_std_ratio_p10_p90": np.nanpercentile(rr[:, 1] / rr[:, 0], [10, 90]),
                                "theta_nrmse_median": float(np.nanmedian(rr[:, 4])),
                                "theta_corr_median": float(np.nanmedian(rr[:, 5]))}
        if mode != "UM":
            res["summary"][mode].update({"power_ratio_median": float(np.nanmedian(rr[:, 3] / rr[:, 2])),
                                         "power_ratio_p10_p90": np.nanpercentile(rr[:, 3] / rr[:, 2], [10, 90])})
    sc.save_json(res, "layer_e.json")
    print(json.dumps(res["summary"], indent=1, default=lambda o: o.tolist()))
    print("realisation scatter", scat)
    # figures
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.6))
    mk = {"UM": "o", "P": "s", "PI": "^"}
    col = {"ISS1_1": "C0", "ISS2_1": "C1", "ISS3_1": "C2"}
    for key, c in res["cases"].items():
        if key.endswith("_lag"):
            continue
        L, s1, s2, mode = key.split("_")
        sea = f"{s1}_{s2}"
        ax[0].plot(c["theta_std_meas"], c["theta_std_model"], mk[mode], color=col[sea], ms=4)
        if mode != "UM":
            ax[1].plot(c["power_meas"], c["power_model"], mk[mode], color=col[sea], ms=4)
    for a_, lab in zip(ax, ["std(theta) (rad)", "mean absorbed power (W)"]):
        lim = [0, max(a_.get_xlim()[1], a_.get_ylim()[1])]
        a_.plot(lim, lim, "k:")
        a_.set_xlabel("measured " + lab)
        a_.set_ylabel("pywecsim " + lab)
        a_.grid(alpha=0.3)
    from matplotlib.lines import Line2D
    ax[0].legend([Line2D([], [], marker=mk[m], ls="", color="k") for m in MODES] +
                 [Line2D([], [], marker="o", ls="", color=col[s]) for s in SEAS], MODES + SEAS, fontsize=7)
    fig.suptitle("Layer (e): every device of L0-L5, Test 3 (UM) and Test 4 (P, PI)")
    fig.tight_layout()
    fig.savefig(sc.ASSETS / "layer_e_scatter.png", dpi=110)
    # time series example: L4 ISS1_1 PI
    z = np.load(cache_file("L4", "ISS1_1", "PI", 0.0))
    t, th, om, tq = measured("L4", "ISS1_1", "PI")
    fig, axs = plt.subplots(3, 1, figsize=(11, 7), sharex=True)
    for j in range(3):
        axs[j].plot(t, th[j], "k-", lw=0.8, label="measured")
        axs[j].plot(z["time"], z["theta"][:, j], "C3-", lw=0.8, label="pywecsim")
        axs[j].set_ylabel(f"D{j + 1} theta (rad)")
        axs[j].set_xlim(100, 140)
        axs[j].grid(alpha=0.3)
    axs[0].legend(fontsize=7)
    axs[-1].set_xlabel("t (s)")
    axs[0].set_title("L4, ISS1-1, reactive (PI) control")
    fig.tight_layout()
    fig.savefig(sc.ASSETS / "layer_e_timeseries_L4_ISS1_PI.png", dpi=110)


if __name__ == "__main__":
    main()
