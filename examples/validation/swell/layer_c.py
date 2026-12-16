"""Layer (c): the radiated wave field.

SWELL has no forced-oscillation or still-water radiation tests, so the radiated field is estimated
as in Stratigaki et al. (2014): Test 3 (floats free, zero PTO force reference) minus Test 2 (floats
locked) at the 14 probes.  In linear theory ``eta_free - eta_locked = sum_j theta_j eta_R,j`` exactly;
the estimate also contains whatever is nonlinear in the moving-body problem (large-amplitude
radiation, motion-dependent diffraction, friction-induced harmonics are removed by the harmonic
fit / H1 estimate).

Two model variants:
* ``measured motion``: ``sum_j theta_j,meas eta_R,j`` - tests the radiated-field model alone;
* ``predicted motion``: ``theta`` from the coupled array model (identified dK, dI, B_v of layer a).
Probe records are on the Test-1 time base (WP14 lag), device channels as published.

    python -I layer_c.py [--layouts ...]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bem  # noqa: E402
import field  # noqa: E402
import swell_common as sc  # noqa: E402
from layer_b import P, WIN, nrmse, ref_probe  # noqa: E402

BAND = (3.5, 10.0)


def model_params(kind="identified"):
    p = json.loads((sc.ASSETS / "model_params.json").read_text())[kind]
    return p


def predicted_rao(r, w, kind="identified"):
    """``theta / eta_ref`` ``(nw, n_dev)`` of the coupled array (zero PTO force)."""
    p = model_params(kind)
    Z = bem.impedance(r, w, B_visc=p["B_v"], K_pto=p["dK"], I_extra=p["dI"])
    F = bem.interp_c(w, r["omega"], r["F"])
    X0 = sc.DEVICE_XY[r["devices"][0]][0]
    F = F * np.exp(-1j * sc.wavenumber(w) * X0)[:, None]   # per unit incident at the reference device
    return np.linalg.solve(Z, F[..., None])[..., 0]


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--layouts", nargs="*", default=[L for L in sc.LAYOUTS])
    a = ap.parse_args()
    res = {"band_rad_s": BAND, "window_s": WIN, "layouts": {}}
    fig, axs = plt.subplots(3, 3, figsize=(14, 10), sharex=True, sharey=True)
    for li, L in enumerate(a.layouts):
        devs = sc.LAYOUTS[L]
        r = bem.hydro(devs)
        tr = field.transfer(field.raw_transfer(devs, 0), 0.0)
        X0 = sc.DEVICE_XY[devs[0]][0]
        out = {"regular": {}, "white_noise": {}, "repeatability": {}}
        meas_by = {}
        for s in sc.REGULAR:
            d = sc.load_aligned(L, s)
            t = d["time"]
            om = 2 * np.pi / s.period
            ref = sc.harmonic_fit(t, d["waveElevation_UD"][ref_probe(devs) - 1], om, *WIN)[0]
            Rm = sc.harmonic_fit(t, d["waveElevation_UM"][P - 1] - d["waveElevation_WE"][P - 1], om, *WIN)[:, 0] / ref
            th = sc.DATA_SIGN * sc.harmonic_fit(t, d["angularPos_UM"], om, *WIN)[:, 0] / ref
            eR = bem.interp_c(om, tr["omega"], tr["eta_R"])[0]           # (n_dev, np)
            mod_meas = th @ eR
            th_pred = predicted_rao(r, np.array([om]))[0]
            mod_pred = th_pred @ eR
            meas_by[s.name] = Rm
            out["regular"][s.name] = {
                "omega": om, "meas_abs": np.abs(Rm), "meas_rms": float(np.sqrt(np.mean(np.abs(Rm) ** 2))),
                "theta_meas_per_eta": th, "theta_pred_per_eta": th_pred,
                "measured_motion": {"nrmse": nrmse(mod_meas, Rm), "model_abs": np.abs(mod_meas),
                                    "rms_err": float(np.sqrt(np.mean(np.abs(mod_meas - Rm) ** 2)))},
                "predicted_motion": {"nrmse": nrmse(mod_pred, Rm), "model_abs": np.abs(mod_pred),
                                     "rms_err": float(np.sqrt(np.mean(np.abs(mod_pred - Rm) ** 2)))}}
        for fam in ("RSS2", "RSS4"):
            names = [s.name for s in sc.REGULAR if s.name.startswith(fam)]
            pairs = [(i, j) for i in range(3) for j in range(i + 1, 3)]
            out["repeatability"][fam] = float(np.mean([nrmse(meas_by[names[i]], meas_by[names[j]]) / np.sqrt(2)
                                                       for i, j in pairs]))
        # white noise: WNSS2 and WNSS3
        Hs, Ts = [], []
        for sname in ("WNSS2_1", "WNSS3_1"):
            d = sc.load_aligned(L, sname)
            t = d["time"]
            sel = t > 10.0
            x = d["waveElevation_UD"][ref_probe(devs) - 1][sel]
            H = []
            for p in P:
                w, h, _ = sc.cross_tf(x, (d["waveElevation_UM"][p - 1] - d["waveElevation_WE"][p - 1])[sel])
                H.append(h)
            T = []
            for j in range(len(devs)):
                w, h, _ = sc.cross_tf(x, sc.DATA_SIGN * d["angularPos_UM"][j][sel])
                T.append(h)
            Hs.append(np.array(H).T)
            Ts.append(np.array(T).T)
        m = (w >= BAND[0]) & (w <= BAND[1])
        Hbar = 0.5 * (Hs[0] + Hs[1])[m]
        Tbar = 0.5 * (Ts[0] + Ts[1])[m]
        eR = bem.interp_c(w[m], tr["omega"], tr["eta_R"])                 # (nw, n_dev, np)
        mod_meas = np.einsum("wj,wjp->wp", Tbar, eR)
        mod_pred = np.einsum("wj,wjp->wp", predicted_rao(r, w[m]), eR)
        den = np.sum(np.abs(Hbar) ** 2, 1)
        e_meas = np.sqrt(np.sum(np.abs(mod_meas - Hbar) ** 2, 1) / den)
        e_pred = np.sqrt(np.sum(np.abs(mod_pred - Hbar) ** 2, 1) / den)
        rep = np.sqrt(np.sum(np.abs(Hs[0][m] - Hs[1][m]) ** 2, 1) / 4 / den)
        out["white_noise"] = {"omega": w[m], "nrmse_measured_motion": e_meas, "nrmse_predicted_motion": e_pred,
                              "repeat_nrmse": rep, "median_measured_motion": float(np.median(e_meas)),
                              "median_predicted_motion": float(np.median(e_pred)),
                              "median_repeat": float(np.median(rep))}
        ax = axs.ravel()[li]
        ax.plot(w[m], e_meas, "C2-", label="model with measured motion")
        ax.plot(w[m], e_pred, "C1-", label="model with predicted motion")
        ax.plot(w[m], rep, "k:", label="repeatability (WNSS2 vs WNSS3)")
        for row in out["regular"].values():
            ax.plot(row["omega"], row["measured_motion"]["nrmse"], "C2o", ms=4)
            ax.plot(row["omega"], row["predicted_motion"]["nrmse"], "C1s", ms=4)
        ax.set_title(f"{L}: D{','.join(map(str, devs))}")
        ax.set_ylim(0, 1.5)
        ax.grid(alpha=0.3)
        res["layouts"][L] = out
        print(L, "WN meas-motion %.2f pred-motion %.2f repeat %.2f" % (
            out["white_noise"]["median_measured_motion"], out["white_noise"]["median_predicted_motion"],
            out["white_noise"]["median_repeat"]),
            {k: (round(v["measured_motion"]["nrmse"], 2), round(v["predicted_motion"]["nrmse"], 2))
             for k, v in out["regular"].items()}, out["repeatability"])
    axs.ravel()[0].legend(fontsize=7)
    for a_ in axs[-1]:
        a_.set_xlabel("omega (rad/s)")
    for a_ in axs[:, 0]:
        a_.set_ylabel("NRMSE over probes 1-14")
    fig.suptitle("Radiated field (Test 3 - Test 2): model error vs repeatability; markers = regular waves")
    fig.tight_layout()
    fig.savefig(sc.ASSETS / "layer_c_radiated_nrmse.png", dpi=110)
    sc.save_json(res, "layer_c.json")


if __name__ == "__main__":
    main()
