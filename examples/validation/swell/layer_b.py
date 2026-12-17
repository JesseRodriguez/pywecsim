"""Layer (b): the diffracted wave field.  Test 2 (all floats locked) minus Test 1 (empty basin) at
probes WP1-13 (WP14 is the timing reference), per unit incident amplitude at the first device's centre (Test-1 probe WP15/WP19),
against the BEM diffracted elevation ``eta_D`` at the probe positions.

Probe records of the Test-2 run are put on the Test-1 time base with the control-probe lag
(``swell_common.load_aligned``).  Regular waves: first-harmonic fit on 15-45 s.  White noise: H1
estimate against the Test-1 reference elevation.  Walls: ``field.transfer`` with R = 0 (absorbing)
and R = 1 (rigid side walls; images up to the number of reflections that can arrive within the
analysis window, and the converged long-time sum).

    python -I layer_b.py [--layouts L0 L1 ...]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import field  # noqa: E402
import swell_common as sc  # noqa: E402

WIN = (15.0, 45.0)
BAND = (3.0, 10.0)
ORDER_MAX = 16
P = np.array([p for p in field.PROBES if p != sc.CONTROL_PROBE])   # WP1-13: WP14 is the alignment reference
I14 = field.PROBES.index(sc.CONTROL_PROBE)                          # its column in the transfer functions


def ref_probe(devices):
    return sc.CENTRE_PROBE[devices[0]]


def meas_regular(L, s, diff_key="waveElevation_WE", base_key="waveElevation_UD", expected=None):
    d = sc.load_aligned(L, s, expected=expected)
    t = d["time"]
    om = 2 * np.pi / s.period
    devs = sc.LAYOUTS[L]
    ref = sc.harmonic_fit(t, d["waveElevation_UD"][ref_probe(devs) - 1], om, *WIN)[0]
    dif = d[diff_key][P - 1] - d[base_key][P - 1]
    X = sc.harmonic_fit(t, dif, om, *WIN)[:, 0]
    return om, X / ref, d


def meas_wn(L, s, diff_key="waveElevation_WE", base_key="waveElevation_UD", nperseg=4096, expected=None):
    d = sc.load_aligned(L, s, expected=expected)
    t = d["time"]
    sel = t > 10.0
    devs = sc.LAYOUTS[L]
    x = d["waveElevation_UD"][ref_probe(devs) - 1][sel]
    H, C = [], []
    for p in P:
        w, h, c = sc.cross_tf(x, (d[diff_key][p - 1] - d[base_key][p - 1])[sel], nperseg=nperseg)
        H.append(h)
        C.append(c)
    _, _, cref = sc.cross_tf(x, d[base_key][P[0] - 1][sel], nperseg=nperseg)
    return w, np.array(H).T, np.array(C).T, cref


def model_at(tr, om, devices, probes=None):
    """Model diffracted elevation at ``om`` (WP1-13 by default) normalised to the incident at the
    reference device."""
    from bem import interp_c
    X = sc.DEVICE_XY[devices[0]][0]
    k = sc.wavenumber(om)
    eD = interp_c(om, tr["omega"], tr["eta_D"])
    eD = eD * np.exp(-1j * np.outer(k, np.ones(1)) * X).reshape(-1, 1)
    idx = [field.PROBES.index(p) for p in (P if probes is None else probes)]
    return eD[:, idx]


def wp14_expected_we(tr):
    """Modelled eta_Test2 / eta_Test1 at WP14 (= 1 + eta_D / eta_I there; absorbing walls)."""
    from bem import interp_c
    return lambda w: 1.0 + interp_c(np.atleast_1d(w), tr["omega"], tr["eta_D"][:, I14]) / \
        interp_c(np.atleast_1d(w), tr["omega"], tr["eta_I"][:, I14])


def merge_json(name, res):
    """Update ``layouts`` of an existing asset JSON (so a ``--layouts`` subset does not drop the rest)."""
    import json
    f = sc.ASSETS / name
    if f.exists():
        old = json.loads(f.read_text())
        old.update({k: v for k, v in res.items() if k != "layouts"})
        old.setdefault("layouts", {}).update(json.loads(json.dumps(res["layouts"], default=_conv)))
        res = old
    sc.save_json(res, name)
    return res


def _conv(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, complex):
        return [o.real, o.imag]
    raise TypeError(type(o))


def nrmse(model, meas):
    return float(np.sqrt(np.sum(np.abs(model - meas) ** 2) / np.sum(np.abs(meas) ** 2)))


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--layouts", nargs="*", default=list(sc.LAYOUTS))
    a = ap.parse_args()
    res = {"probes": P.tolist(), "window_s": WIN, "band_rad_s": BAND, "layouts": {}}
    figw, axw = plt.subplots(3, 3, figsize=(14, 10), sharex=True, sharey=True)
    for li, L in enumerate(a.layouts):
        devs = sc.LAYOUTS[L]
        raw = field.raw_transfer(devs, ORDER_MAX)
        tr0 = field.transfer(raw, 0.0)
        exp_we = {"WE": wp14_expected_we(tr0)}
        out = {"regular": {}, "white_noise": {}, "repeatability": {}}
        meas_by = {}
        for s in sc.REGULAR:
            om, Dm, d = meas_regular(L, s)
            meas_by[s.name] = Dm
            t_avail = WIN[1] - (abs(sc.X_WAVEMAKER) / float(sc.group_velocity(om)[0]) + 3 * s.period)
            n_tl = int(field.time_limited_order(om, t_avail))
            mods = {"open (R=0)": model_at(field.transfer(raw, 0.0), om, devs)[0],
                    "walls R=1, time-limited": model_at(field.transfer(raw, 1.0, n_tl), om, devs)[0],
                    "walls R=1, 16 reflections": model_at(field.transfer(raw, 1.0, ORDER_MAX), om, devs)[0]}
            row = {"omega": om, "time_limited_order": n_tl, "meas_abs": np.abs(Dm), "meas": Dm}
            row["meas_rms"] = float(np.sqrt(np.mean(np.abs(Dm) ** 2)))
            for k, v in mods.items():
                row[k] = {"nrmse": nrmse(v, Dm), "rms_err": float(np.sqrt(np.mean(np.abs(v - Dm) ** 2))),
                          "abs_err_per_probe": np.abs(v - Dm), "model_abs": np.abs(v), "model": v}
            # alignment sensitivity: WP14 lag after removing the modelled scattered-wave phase at WP14
            _, Dm_alt, _ = meas_regular(L, s, expected=exp_we)
            row["open (R=0)"]["nrmse_alt_alignment"] = nrmse(mods["open (R=0)"], Dm_alt)
            row["open (R=0)"]["rms_err_alt_alignment"] = float(np.sqrt(np.mean(np.abs(mods["open (R=0)"] - Dm_alt) ** 2)))
            out["regular"][s.name] = row
        for fam in ("RSS2", "RSS4"):
            names = [s.name for s in sc.REGULAR if s.name.startswith(fam)]
            pairs = [(i, j) for i in range(3) for j in range(i + 1, 3)]
            out["repeatability"][fam] = float(np.mean([nrmse(meas_by[names[i]], meas_by[names[j]]) / np.sqrt(2)
                                                       for i, j in pairs]))
            out["repeatability"][fam + "_rms"] = float(np.mean(
                [np.sqrt(np.mean(np.abs(meas_by[names[i]] - meas_by[names[j]]) ** 2)) / np.sqrt(2) for i, j in pairs]))
        # white noise
        wn, wn_alt = {}, {}
        for s in sc.WHITE:
            w, H, C, cref = meas_wn(L, s)
            wn[s.name] = (w, H, C)
            if s.name != "WNSS1_1":
                wn_alt[s.name] = meas_wn(L, s, expected=exp_we)[1]
        w = wn["WNSS2_1"][0]
        m = (w >= BAND[0]) & (w <= BAND[1])
        # WNSS1 (Hs = 1 cm) is too weak for the diffracted field: model vs the mean of WNSS2 and WNSS3,
        # repeatability = their half-difference
        stack = np.array([wn[n][1][m] for n in ("WNSS2_1", "WNSS3_1")])   # (2, nw, np)
        Hbar = stack.mean(0)
        rep_w = np.sqrt(np.sum(np.abs(stack[0] - stack[1]) ** 2, axis=1) / 4 / np.sum(np.abs(Hbar) ** 2, axis=1))
        t_avail = 280.0
        mod_open = model_at(field.transfer(raw, 0.0), w[m], devs)
        nt = field.time_limited_order(w[m], t_avail)
        mod_wall = np.array([model_at(field.transfer(raw, 1.0, int(min(n, ORDER_MAX))), wi, devs)[0]
                             for wi, n in zip(w[m], nt)])
        e_open = np.sqrt(np.sum(np.abs(mod_open - Hbar) ** 2, 1) / np.sum(np.abs(Hbar) ** 2, 1))
        e_wall = np.sqrt(np.sum(np.abs(mod_wall - Hbar) ** 2, 1) / np.sum(np.abs(Hbar) ** 2, 1))
        Hbar_alt = 0.5 * (wn_alt["WNSS2_1"][m] + wn_alt["WNSS3_1"][m])
        e_open_alt = np.sqrt(np.sum(np.abs(mod_open - Hbar_alt) ** 2, 1) / np.sum(np.abs(Hbar_alt) ** 2, 1))
        out["white_noise"] = {"omega": w[m], "nrmse_open": e_open, "nrmse_walls": e_wall, "repeat_nrmse": rep_w,
                              "per_probe_err_open": np.sqrt(np.mean(np.abs(mod_open - Hbar) ** 2, 0)),
                              "per_probe_meas_rms": np.sqrt(np.mean(np.abs(Hbar) ** 2, 0)),
                              "nrmse_open_alt_alignment": e_open_alt,
                              "median_nrmse_open": float(np.median(e_open)),
                              "median_nrmse_open_alt_alignment": float(np.median(e_open_alt)),
                              "median_nrmse_walls": float(np.median(e_wall)),
                              "median_repeat": float(np.median(rep_w))}
        ax = axw.ravel()[li]
        ax.fill_between(w[m], np.minimum(e_open, e_open_alt), np.maximum(e_open, e_open_alt), color="C0",
                        alpha=0.25, lw=0, label="alignment sensitivity")
        ax.plot(w[m], e_open, "C0-", label="model, absorbing walls")
        ax.plot(w[m], e_wall, "C3-", label="model, rigid side walls")
        ax.plot(w[m], rep_w, "k:", label="repeatability (WNSS2 vs WNSS3)")
        for sname, row in out["regular"].items():
            ax.plot(row["omega"], row["open (R=0)"]["nrmse"], "C0o", ms=4)
            ax.plot(row["omega"], row["walls R=1, time-limited"]["nrmse"], "C3s", ms=4)
        ax.set_title(f"{L}: D{','.join(map(str, devs))}")
        ax.set_ylim(0, 1.5)
        ax.grid(alpha=0.3)
        res["layouts"][L] = out
        print(L, "WN median nrmse open %.2f walls %.2f repeat %.2f" % (
            out["white_noise"]["median_nrmse_open"], out["white_noise"]["median_nrmse_walls"],
            out["white_noise"]["median_repeat"]),
            {k: (round(v["open (R=0)"]["nrmse"], 2), round(v["walls R=1, time-limited"]["nrmse"], 2))
             for k, v in out["regular"].items()}, out["repeatability"])
    axw.ravel()[0].legend(fontsize=7)
    for a_ in axw[-1]:
        a_.set_xlabel("omega (rad/s)")
    for a_ in axw[:, 0]:
        a_.set_ylabel("NRMSE over probes 1-13")
    figw.suptitle("Diffracted field (Test 2 - Test 1): model error vs repeatability; markers = regular waves")
    figw.tight_layout()
    figw.savefig(sc.ASSETS / "layer_b_diffracted_nrmse.png", dpi=110)
    res = merge_json("layer_b.json", res)
    per_probe_figure(res)


def per_probe_figure(res):
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(2, 2, figsize=(13, 7.5), sharey="row")
    for c, L in enumerate(["L0", "L7"]):
        if L not in res["layouts"]:
            continue
        for r_, sname in enumerate(["RSS2_1", "RSS4_1"]):
            row = res["layouts"][L]["regular"][sname]
            ax = axs[r_, c]
            x = np.arange(len(P))
            ax.bar(x - 0.27, row["meas_abs"], 0.27, color="0.3", label="measured")
            ax.bar(x, row["open (R=0)"]["model_abs"], 0.27, color="C0", label="BEM, absorbing walls")
            ax.bar(x + 0.27, row["walls R=1, time-limited"]["model_abs"], 0.27, color="C3",
                   label="BEM, rigid side walls")
            ax.set_xticks(x, [f"WP{p}" for p in P], fontsize=7, rotation=90)
            ax.set_title(f"{L} {sname}: |eta_D / eta_I|")
            ax.grid(alpha=0.3, axis="y")
    axs[0, 0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(sc.ASSETS / "layer_b_per_probe.png", dpi=110)


if __name__ == "__main__":
    main()
