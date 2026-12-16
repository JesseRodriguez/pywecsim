"""Layer (a): single-device hydrodynamics, D1 alone (L0) and D5 alone (L8).

* excitation moment per unit incident amplitude at the device centre: Test 2 (locked) torque over
  the Test 1 (empty basin) elevation at the probe that sits at the device centre (WP15 / WP19), vs
  the BEM; regular waves (harmonic fit, repeatability from the 3 realisations of RSS2 and RSS4)
  and white noise (H1 estimate, WNSS1-3);
* intrinsic impedance ``Z = tau_exc / theta`` from Test 2 torque and Test 3 (uncontrolled, zero PTO
  force reference) motion - the closest SWELL gets to a radiation/free-decay test - vs the BEM
  ``-w^2 (I + A) - i w (B + B_v) + K``.  ``B_v`` (viscous + residual PTO friction) is identified
  **only** from D1/L0/WNSS2 and then held fixed for every other comparison;
* response amplitude operator ``theta / eta`` (Test 3 / Test 1) vs ``F / Z``.

    python -I layer_a.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bem  # noqa: E402
import swell_common as sc  # noqa: E402

BAND = (4.0, 10.0)          # rad/s, white-noise analysis band (coherence checked)
WIN = (15.0, 45.0)          # s, regular-wave fit window (after ramp, before the far-absorber return)
B_V_SOURCE = ("L0", "WNSS2_1")
ID_BAND = (4.0, 8.5)        # rad/s, identification band (cross-run timing jitter grows with omega)


def regular_table(L, dev, r):
    rows = []
    j = r["devices"].index(dev)
    for s in sc.REGULAR:
        om = 2 * np.pi / s.period
        d = sc.load_aligned(L, s)
        t = d["time"]
        eta = sc.harmonic_fit(t, d["waveElevation_UD"][sc.CENTRE_PROBE[dev] - 1], om, *WIN)[0]
        tau = sc.DATA_SIGN * sc.harmonic_fit(t, d["excitationTorque_WE"][j], om, *WIN)[0]
        th = sc.DATA_SIGN * sc.harmonic_fit(t, d["angularPos_UM"][j], om, *WIN)[0]
        rows.append({"sea": s.name, "omega": om, "eta_amp": abs(eta), "F_meas": tau / eta, "rao_meas": th / eta,
                     "theta_amp": abs(th)})
    return rows


def wn_tf(L, dev, r, sea):
    j = r["devices"].index(dev)
    d = sc.load_aligned(L, sea)
    t = d["time"]
    sel = t > 10.0
    eta = d["waveElevation_UD"][sc.CENTRE_PROBE[dev] - 1][sel]
    tau = sc.DATA_SIGN * d["excitationTorque_WE"][j][sel]
    th = sc.DATA_SIGN * d["angularPos_UM"][j][sel]
    w, Hf, Cf = sc.cross_tf(eta, tau)
    _, Hz, Cz = sc.cross_tf(th, tau)          # Z = tau / theta
    _, Hr, Cr = sc.cross_tf(eta, th)
    return {"omega": w, "F": Hf, "cohF": Cf, "Z": Hz, "cohZ": Cz, "rao": Hr, "cohR": Cr}


def identify_bv(r, tf):
    """Constant extra damping: median of ``-Im(Z_meas)/w - B_bem`` over the band (coherent bins)."""
    w = tf["omega"]
    m = (w >= BAND[0]) & (w <= BAND[1]) & (tf["cohZ"] > 0.9)
    B = bem.interp_c(w[m], r["omega"], r["B"][:, 0, 0])
    bv = -tf["Z"][m].imag / w[m] - B
    return float(np.median(bv)), float(np.std(bv))


def identify_corrections(r, tf, band=ID_BAND):
    """Least-squares ``Z_meas - Z_bem = dK - w^2 dI - i w B_v`` on coherent bins of ``band``."""
    w = tf["omega"]
    m = (w >= band[0]) & (w <= band[1]) & (tf["cohZ"] > 0.9)
    res = tf["Z"][m] - bem.interp_c(w[m], r["omega"], bem.impedance(r)[:, 0, 0])
    A = np.column_stack([np.ones(m.sum()), -w[m] ** 2])
    (dK, dI), *_ = np.linalg.lstsq(A, res.real, rcond=None)
    Bv = float(np.linalg.lstsq(-w[m][:, None], res.imag, rcond=None)[0][0])
    return {"dK_Nm_per_rad": float(dK), "dI_kg_m2": float(dI), "B_v_Nms_per_rad": Bv, "band_rad_s": band,
            "n_bins": int(m.sum())}


def band_err(w, meas, model, coh, thr=0.8):
    m = (w >= BAND[0]) & (w <= BAND[1]) & (coh > thr)
    e = np.abs(model[m] - meas[m]) / np.abs(meas[m])
    ea = np.abs(np.abs(model[m]) / np.abs(meas[m]) - 1)
    ph = np.degrees(np.angle(model[m] / meas[m]))
    return {"median_complex_err": float(np.median(e)), "median_amp_err": float(np.median(ea)),
            "median_abs_phase_deg": float(np.median(np.abs(ph))), "n_bins": int(m.sum())}


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    hs = bem.hydrostatics()
    res = {"hydrostatics": hs, "band_rad_s": BAND, "regular_window_s": WIN}
    cases = {"D1 (L0)": ("L0", 1), "D5 (L8)": ("L8", 5)}
    hyd = {k: bem.hydro(sc.LAYOUTS[L]) for k, (L, _) in cases.items()}
    tfs = {k: {s.name: wn_tf(L, dev, hyd[k], s) for s in sc.WHITE} for k, (L, dev) in cases.items()}
    idc = identify_corrections(hyd["D1 (L0)"], tfs["D1 (L0)"][B_V_SOURCE[1]])
    bv_only, bv_sd = identify_bv(hyd["D1 (L0)"], tfs["D1 (L0)"][B_V_SOURCE[1]])
    params = {"apriori": {"dK": 0.0, "dI": 0.0, "B_v": 0.0,
                          "source": "Table 1 + float geometry + Capytaine; no extra damping"},
              "identified": {"dK": idc["dK_Nm_per_rad"], "dI": idc["dI_kg_m2"], "B_v": idc["B_v_Nms_per_rad"],
                             "source": "least squares on Z = tau_exc/theta, D1 alone (L0), WNSS2 only, "
                                       f"{ID_BAND[0]}-{ID_BAND[1]} rad/s"},
              "K_hinge": hs["K_hinge_Nm_per_rad"], "I_A": hs["I_A_kg_m2"],
              "WECCCOMP_linear_damping_for_reference": 1.8}
    sc.save_json(params, "model_params.json")
    res["model_params"] = params
    res["B_v_only_fit"] = {"value": bv_only, "spread": bv_sd}
    print("identified", idc)
    bv = idc["B_v_Nms_per_rad"]
    fig, ax = plt.subplots(4, 2, figsize=(12, 13), sharex=True)
    for c, (k, (L, dev)) in enumerate(cases.items()):
        r = hyd[k]
        j = 0
        w0 = r["omega"]
        F = r["F_local"][:, j]
        Z0 = bem.impedance(r)[:, j, j]
        Zv = bem.impedance(r, B_visc=bv, K_pto=idc["dK_Nm_per_rad"], I_extra=idc["dI_kg_m2"])[:, j, j]
        reg = regular_table(L, dev, r)
        out = {"regular": [], "white_noise": {}}
        for row in reg:
            i = np.argmin(abs(w0 - row["omega"]))
            Fm = F[i]
            rao = Fm / Zv[i]
            rao0 = Fm / Z0[i]
            out["regular"].append({"sea": row["sea"], "omega": row["omega"], "eta_amp_mm": 1e3 * row["eta_amp"],
                                   "theta_amp_rad": row["theta_amp"],
                                   "F_meas_abs": abs(row["F_meas"]), "F_bem_abs": abs(Fm),
                                   "F_ratio": abs(Fm) / abs(row["F_meas"]),
                                   "F_phase_err_deg": float(np.degrees(np.angle(Fm / row["F_meas"]))),
                                   "rao_meas_abs": abs(row["rao_meas"]), "rao_model_abs": abs(rao),
                                   "rao_apriori_abs": abs(rao0), "rao_ratio": abs(rao) / abs(row["rao_meas"]),
                                   "rao_apriori_ratio": abs(rao0) / abs(row["rao_meas"]),
                                   "rao_phase_err_deg": float(np.degrees(np.angle(rao / row["rao_meas"]))),
                                   "rao_apriori_phase_err_deg": float(np.degrees(np.angle(rao0 / row["rao_meas"])))})
        # repeatability: RSS2 and RSS4 realisations
        rep = {}
        for fam in ("RSS2", "RSS4"):
            v = np.array([abs(x["F_meas"]) for x in reg if x["sea"].startswith(fam)])
            q = np.array([abs(x["rao_meas"]) for x in reg if x["sea"].startswith(fam)])
            rep[fam] = {"F_cv": float(v.std() / v.mean()), "rao_cv": float(q.std() / q.mean())}
        out["repeatability"] = rep
        for sname, tf in tfs[k].items():
            w = tf["omega"]
            Fi = bem.interp_c(w, w0, F)
            Zi = bem.interp_c(w, w0, Zv)
            Za = bem.interp_c(w, w0, Z0)
            out["white_noise"][sname] = {"excitation": band_err(w, tf["F"], Fi, tf["cohF"]),
                                         "impedance_apriori": band_err(w, tf["Z"], Za, tf["cohZ"]),
                                         "impedance_identified": band_err(w, tf["Z"], Zi, tf["cohZ"]),
                                         "rao_apriori": band_err(w, tf["rao"], Fi / Za, tf["cohR"]),
                                         "rao_identified": band_err(w, tf["rao"], Fi / Zi, tf["cohR"])}
            m = (w > 2.5) & (w < 11) & (tf["cohF"] > 0.8)
            ax[0, c].plot(w[m], np.abs(tf["F"][m]), ".", ms=3, label=f"{sname} meas.")
            ax[1, c].plot(w[m], np.degrees(np.angle(tf["F"][m])), ".", ms=3)
            m = (w > 2.5) & (w < 11) & (tf["cohZ"] > 0.8)
            ax[2, c].plot(w[m], -tf["Z"][m].imag / w[m], ".", ms=3)
            m = (w > 2.5) & (w < 11) & (tf["cohR"] > 0.8)
            ax[3, c].plot(w[m], np.abs(tf["rao"][m]), ".", ms=3)
        # repeatability across the three white-noise levels (linearity + run-to-run)
        wref = tfs[k]["WNSS2_1"]["omega"]
        mm = (wref >= BAND[0]) & (wref <= BAND[1])
        stackF = np.array([np.abs(tfs[k][s]["F"][mm]) for s in tfs[k]])
        stackR = np.array([np.abs(tfs[k][s]["rao"][mm]) for s in tfs[k]])
        out["wn_level_spread"] = {"F_cv_median": float(np.median(stackF.std(0) / stackF.mean(0))),
                                  "rao_cv_median": float(np.median(stackR.std(0) / stackR.mean(0)))}
        ax[0, c].plot(w0, np.abs(F), "k-", label="BEM")
        ax[0, c].plot([x["omega"] for x in reg], [abs(x["F_meas"]) for x in reg], "rs", label="regular")
        ax[1, c].plot(w0, np.degrees(np.angle(F)), "k-")
        ax[1, c].plot([x["omega"] for x in reg], [np.degrees(np.angle(x["F_meas"])) for x in reg], "rs")
        Bi = r["B"][:, j, j]
        ax[2, c].plot(w0, Bi, "k--", label="BEM B")
        ax[2, c].plot(w0, Bi + bv, "k-", label=f"BEM B + B_v ({bv:.2f}, identified)")
        ax[3, c].plot(w0, np.abs(F / Zv), "k-", label="model, identified dK, dI, B_v")
        ax[3, c].plot(w0, np.abs(F / Z0), "k:", label="model, a priori")
        ax[3, c].plot([x["omega"] for x in reg], [abs(x["rao_meas"]) for x in reg], "rs", label="regular")
        ax[0, c].set_title(k)
        res[k] = out
    ax[0, 0].set_ylabel("|tau_exc / eta| (Nm/m)")
    ax[1, 0].set_ylabel("phase (deg)")
    ax[2, 0].set_ylabel("-Im(Z)/w (Nms/rad)")
    ax[3, 0].set_ylabel("|theta / eta| (rad/m)")
    for a in ax[-1]:
        a.set_xlabel("omega (rad/s)")
    for a in ax.ravel():
        a.grid(alpha=0.3)
    ax[0, 0].legend(fontsize=7)
    ax[2, 0].legend(fontsize=7)
    ax[3, 0].legend(fontsize=7)
    ax[2, 0].set_ylim(0, 8)
    ax[2, 1].set_ylim(0, 8)
    fig.tight_layout()
    sc.ASSETS.mkdir(parents=True, exist_ok=True)
    fig.savefig(sc.ASSETS / "layer_a_single_device.png", dpi=110)
    # real part of Z: stiffness/inertia check
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    for c, (k, (L, dev)) in enumerate(cases.items()):
        r = hyd[k]
        for sname, tf in tfs[k].items():
            w = tf["omega"]
            m = (w > 2.5) & (w < 11) & (tf["cohZ"] > 0.8)
            ax[c].plot(w[m], tf["Z"][m].real, ".", ms=3, label=sname)
        ax[c].plot(r["omega"], bem.impedance(r)[:, 0, 0].real, "k:", label="a priori K - w^2 (I + A)")
        ax[c].plot(r["omega"], bem.impedance(r, K_pto=idc["dK_Nm_per_rad"], I_extra=idc["dI_kg_m2"])[:, 0, 0].real,
                   "k-", label="identified (D1/L0/WNSS2)")
        ax[c].axhline(0, color="0.5", lw=0.5)
        ax[c].set_title(k)
        ax[c].set_xlabel("omega (rad/s)")
        ax[c].grid(alpha=0.3)
    ax[0].set_ylabel("Re Z (Nm/rad)")
    ax[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(sc.ASSETS / "layer_a_impedance_real.png", dpi=110)
    sc.save_json(res, "layer_a.json")
    for k in cases:
        print(k, res[k]["repeatability"], res[k]["wn_level_spread"])
        for row in res[k]["regular"]:
            print("  ", {kk: (round(v, 3) if isinstance(v, float) else v) for kk, v in row.items()})
        for s, v in res[k]["white_noise"].items():
            print("  ", s, {kk: {a: round(b, 3) for a, b in vv.items()} for kk, vv in v.items()})


if __name__ == "__main__":
    main()
