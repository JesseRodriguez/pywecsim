"""Layer (d): array interaction.  Excitation moment and uncontrolled motion of every device in every
layout relative to the same quantity for the isolated device (D1 alone in L0 for D1-D4, which are
identical; D5 alone in L8), each normalised by the Test-1 elevation at its own centre probe:

    q_F = (tau_j^L / eta_j) / (tau_iso / eta_iso),     q_theta = (theta_j^L / eta_j) / (theta_iso / eta_iso)

Single-device modelling errors largely cancel in these ratios, which isolate the interaction
effect (q = 1: no interaction).  Model ratios from the coupled BEM (``F_local``) and the coupled
response with the identified single-device corrections (layer a).

    python -I layer_d.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bem  # noqa: E402
import swell_common as sc  # noqa: E402
from layer_c import model_params  # noqa: E402

WIN = (15.0, 45.0)
BAND = (4.0, 9.5)
ISO = {1: "L0", 2: "L0", 3: "L0", 4: "L0", 5: "L8"}


def local_rao(r, w, kind="identified"):
    """``theta_j / eta_j`` with ``eta_j`` the incident elevation at device j's centre."""
    p = model_params(kind)
    Z = bem.impedance(r, w, B_visc=p["B_v"], K_pto=p["dK"], I_extra=p["dI"])
    F = bem.interp_c(w, r["omega"], r["F"])                     # per unit incident at origin
    th = np.linalg.solve(Z, F[..., None])[..., 0]
    X = np.array([sc.DEVICE_XY[d][0] for d in r["devices"]])
    return th * np.exp(-1j * np.outer(sc.wavenumber(w), X))   # per unit incident at each centre


def meas_regular(L, s):
    d = sc.load(L, s)
    t = d["time"]
    om = 2 * np.pi / s.period
    out = {}
    for j, dev in enumerate(sc.LAYOUTS[L]):
        eta = sc.harmonic_fit(t, d["waveElevation_UD"][sc.CENTRE_PROBE[dev] - 1], om, *WIN)[0]
        tau = sc.DATA_SIGN * sc.harmonic_fit(t, d["excitationTorque_WE"][j], om, *WIN)[0]
        th = sc.DATA_SIGN * sc.harmonic_fit(t, d["angularPos_UM"][j], om, *WIN)[0]
        out[dev] = (tau / eta, th / eta)
    return om, out


def meas_wn(L, s):
    d = sc.load(L, s)
    t = d["time"]
    sel = t > 10.0
    out = {}
    for j, dev in enumerate(sc.LAYOUTS[L]):
        x = d["waveElevation_UD"][sc.CENTRE_PROBE[dev] - 1][sel]
        w, hF, cF = sc.cross_tf(x, sc.DATA_SIGN * d["excitationTorque_WE"][j][sel])
        _, hT, cT = sc.cross_tf(x, sc.DATA_SIGN * d["angularPos_UM"][j][sel])
        out[dev] = (hF, hT, cF, cT)
    return w, out


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    hyd = {L: bem.hydro(devs) for L, devs in sc.LAYOUTS.items()}
    # measured isolated references
    reg_iso = {L: {s.name: meas_regular(L, s) for s in sc.REGULAR} for L in ("L0", "L8")}
    wn_iso = {L: {sn: meas_wn(L, sn) for sn in ("WNSS2_1", "WNSS3_1")} for L in ("L0", "L8")}
    res = {"band_rad_s": BAND, "layouts": {}}
    summary = []
    fig, axs = plt.subplots(5, 2, figsize=(12, 15), sharex=True)
    for L, devs in sc.LAYOUTS.items():
        if L in ("L0", "L8"):
            continue
        r = hyd[L]
        out = {"regular": {}, "white_noise": {}}
        for s in sc.REGULAR:
            om, m = meas_regular(L, s)
            w1 = np.array([om])
            Fm = bem.interp_c(w1, r["omega"], r["F_local"])[0]
            Tm = local_rao(r, w1)[0]
            rows = {}
            for j, dev in enumerate(devs):
                iso = ISO[dev]
                ri = hyd[iso]
                Fi = bem.interp_c(w1, ri["omega"], ri["F_local"])[0, 0]
                Ti = local_rao(ri, w1)[0, 0]
                mi = reg_iso[iso][s.name][1][sc.LAYOUTS[iso][0]]
                qF_meas = m[dev][0] / mi[0]
                qT_meas = m[dev][1] / mi[1]
                rows[f"D{dev}"] = {"qF_meas": abs(qF_meas), "qF_model": abs(Fm[j] / Fi),
                                   "qT_meas": abs(qT_meas), "qT_model": abs(Tm[j] / Ti),
                                   "qF_phase_meas_deg": float(np.degrees(np.angle(qF_meas))),
                                   "qF_phase_model_deg": float(np.degrees(np.angle(Fm[j] / Fi))),
                                   "qT_phase_meas_deg": float(np.degrees(np.angle(qT_meas))),
                                   "qT_phase_model_deg": float(np.degrees(np.angle(Tm[j] / Ti)))}
            out["regular"][s.name] = {"omega": om, "devices": rows}
        # white noise (mean of WNSS2 and WNSS3 transfer functions)
        wnL = {sn: meas_wn(L, sn) for sn in ("WNSS2_1", "WNSS3_1")}
        w = wnL["WNSS2_1"][0]
        mk = (w >= BAND[0]) & (w <= BAND[1])
        Fm = bem.interp_c(w[mk], r["omega"], r["F_local"])
        Tm = local_rao(r, w[mk])
        for j, dev in enumerate(devs):
            iso = ISO[dev]
            ri = hyd[iso]
            Fi = bem.interp_c(w[mk], ri["omega"], ri["F_local"])[:, 0]
            Ti = local_rao(ri, w[mk])[:, 0]
            dev_iso = sc.LAYOUTS[iso][0]
            qF = [wnL[sn][1][dev][0][mk] / wn_iso[iso][sn][1][dev_iso][0][mk] for sn in wnL]
            qT = [wnL[sn][1][dev][1][mk] / wn_iso[iso][sn][1][dev_iso][1][mk] for sn in wnL]
            qFm, qTm = np.mean(np.abs(qF), 0), np.mean(np.abs(qT), 0)
            repF, repT = np.abs(np.abs(qF[0]) - np.abs(qF[1])) / 2, np.abs(np.abs(qT[0]) - np.abs(qT[1])) / 2
            eF = np.abs(np.abs(Fm[:, j] / Fi) - qFm)
            eT = np.abs(np.abs(Tm[:, j] / Ti) - qTm)
            out["white_noise"][f"D{dev}"] = {
                "omega": w[mk], "qF_meas": qFm, "qF_model": np.abs(Fm[:, j] / Fi), "qT_meas": qTm,
                "qT_model": np.abs(Tm[:, j] / Ti), "qF_repeat": repF, "qT_repeat": repT,
                "median_abs_err_qF": float(np.median(eF)), "median_abs_err_qT": float(np.median(eT)),
                "median_repeat_qF": float(np.median(repF)), "median_repeat_qT": float(np.median(repT)),
                "median_dev_from_1_qF": float(np.median(np.abs(qFm - 1))),
                "median_dev_from_1_qT": float(np.median(np.abs(qTm - 1)))}
            summary.append((L, dev, out["white_noise"][f"D{dev}"]))
        res["layouts"][L] = out
    # figure: L7, every device
    r7 = res["layouts"]["L7"]["white_noise"]
    for i, dev in enumerate([1, 2, 3, 4, 5]):
        v = r7[f"D{dev}"]
        for c, (q, lab) in enumerate([("qF", "excitation"), ("qT", "motion")]):
            ax = axs[i, c]
            ax.fill_between(v["omega"], v[q + "_meas"] - v[q + "_repeat"], v[q + "_meas"] + v[q + "_repeat"],
                            color="0.8", label="measured +- repeatability")
            ax.plot(v["omega"], v[q + "_meas"], "k.-", ms=3, label="measured (WNSS2/3)")
            ax.plot(v["omega"], v[q + "_model"], "C3-", label="BEM array model")
            for sname, row in res["layouts"]["L7"]["regular"].items():
                ax.plot(row["omega"], row["devices"][f"D{dev}"][q + "_meas"], "ks", ms=4)
                ax.plot(row["omega"], row["devices"][f"D{dev}"][q + "_model"], "C3o", ms=4, mfc="none")
            ax.axhline(1, color="0.5", lw=0.6)
            ax.set_title(f"L7, D{dev}: |q| {lab} (array / isolated)")
            ax.grid(alpha=0.3)
    axs[0, 0].legend(fontsize=7)
    for a_ in axs[-1]:
        a_.set_xlabel("omega (rad/s)")
    fig.tight_layout()
    fig.savefig(sc.ASSETS / "layer_d_L7_q.png", dpi=110)
    # summary figure: model vs measured |q - 1| median per layout/device
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    for c, q in enumerate(["qF", "qT"]):
        xs, ys, es = [], [], []
        for L, dev, v in summary:
            xs.append(np.median(v[q + "_meas"]))
            ys.append(np.median(v[q + "_model"]))
            es.append(v["median_repeat_" + q])
            ax[c].annotate(f"{L}D{dev}", (xs[-1], ys[-1]), fontsize=6)
        ax[c].errorbar(xs, ys, xerr=es, fmt="o", ms=4)
        lo, hi = min(xs + ys) - 0.05, max(xs + ys) + 0.05
        ax[c].plot([lo, hi], [lo, hi], "k:")
        ax[c].set_xlabel(f"measured median |{q}| over {BAND[0]}-{BAND[1]} rad/s")
        ax[c].set_ylabel("model")
        ax[c].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(sc.ASSETS / "layer_d_summary.png", dpi=110)
    sc.save_json(res, "layer_d.json")
    for L, dev, v in summary:
        print(f"{L} D{dev}: qF err {v['median_abs_err_qF']:.3f} (rep {v['median_repeat_qF']:.3f}, |q-1| "
              f"{v['median_dev_from_1_qF']:.3f}) | qT err {v['median_abs_err_qT']:.3f} (rep {v['median_repeat_qT']:.3f}, "
              f"|q-1| {v['median_dev_from_1_qT']:.3f})")


if __name__ == "__main__":
    main()
