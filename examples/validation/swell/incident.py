"""SW-10: spatially varying incident wave.  Each float is driven by the empty-basin (Test 1)
elevation at its own centre instead of one reference wave (WP15 at D1), with the pywecsim
body-specific incident wave (``bodyClass.setIncidentWave``) in the time domain and per-device
complex incident amplitudes in the frequency domain.

* Incident records: the Test-1 probe *at* each device centre (WP15-WP19, present in the
  empty-basin run only), declared at that centre, so the excitation IRF is re-referenced from the
  global origin to the device (pywecsim removes the BEM propagation phase).  No interpolation:
  every device centre has its own probe.  ISS2-1 has no Test-1 record (inventory.py): its incident
  at each centre is the same run's WP14 record filtered by the empirical transfer function
  WP14 -> centre probe measured in the ISS2-2 empty-basin run (same spectrum, other phases).
* Uncertainty of the incident records (``nonuniformity``): the Test-1 run is the same file in all
  nine layouts (identical records, no repeat), so the scatter is bounded by (i) the change of the
  per-centre Hm0 ratio between the two phase realisations ISS*-1 / ISS*-2 of the same spectrum and
  (ii) the variation over half a float spacing (WP4/WP5, 0.195 m either side of D1, vs WP15).
* Layer (e): Test 3/4 time-domain runs of L0-L5 in ISS1-1/2-1/3-1, uniform and per-device
  incident side by side (std(theta), correlation, power), and the Test-4 power ratios q_P.
* Layer (d): q_theta with the per-device incident.  The model excitation of each float scales with
  its own incident amplitude (local plane wave), so the per-device incident leaves the model q_F
  (normalised by the same centre elevation) unchanged; q_theta changes through the coupling of each
  float's motion to its neighbours' excitation: ``theta_j/eta_j = sum_k G_jk F_k/E_k (eta_k/eta_j)``,
  with the measured Test-1 transfer function ``eta_k/eta_j`` between the centre probes.

Test-1 data are inputs only; nothing is adjusted to Tests 2-4.

    python -I incident.py [--jobs 10]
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
BAND_TF = (2.5, 14.0)        # rad/s: band where the WP14 -> centre transfer function is used (ISS2-1)
COH_MIN = 0.8
SUBSTITUTE = {"ISS2_1": "ISS2_2"}     # Test-1 record of ISS2-1 is the ISS2-2 wave (inventory.py)


# ---------------------------------------------------------------------------
# incident records
# ---------------------------------------------------------------------------

def _transfer(x, y):
    """``Y/X`` in the numpy-FFT convention (``exp(+i w t)``) and coherence on the Welch grid."""
    w, H, C = sc.cross_tf(x, y)               # BEM convention exp(-i w t)
    return w, np.conj(H), C


def _filter(x, w, H, C, X_dev, fs=sc.FS):
    """Apply the transfer function ``H(w)`` (numpy convention) to the record ``x``.  Outside
    ``BAND_TF`` or where the coherence is below ``COH_MIN`` the plane-wave propagation from X = 0
    to the device (``exp(-i k X_dev)``) is used instead (negligible wave energy there)."""
    n = len(x)
    nf = 2 * n
    F = np.fft.rfft(x, nf)
    f = np.fft.rfftfreq(nf, 1 / fs)
    wf = 2 * np.pi * f
    ok = (w >= BAND_TF[0]) & (w <= BAND_TF[1]) & (C >= COH_MIN)
    k = sc.wavenumber(np.maximum(wf, 1e-6))
    Hp = np.exp(-1j * k * X_dev)
    Hf = Hp.copy()
    inb = (wf >= w[ok].min()) & (wf <= w[ok].max())
    Hf[inb] = (np.interp(wf[inb], w[ok], np.abs(H[ok])) *
               np.exp(1j * np.interp(wf[inb], w[ok], np.unwrap(np.angle(H[ok])))))
    return np.fft.irfft(F * Hf, nf)[:n]


def device_records(layout, sea, mode, d=None):
    """Incident elevation at each device centre of ``layout`` on the record's time base:
    ``{device: eta(t)}``.  ``d`` is the loaded file (optional)."""
    d = sc.load(layout, sea) if d is None else d
    devs = sc.LAYOUTS[layout]
    if sea not in SUBSTITUTE:
        return {dv: d["waveElevation_UD"][sc.CENTRE_PROBE[dv] - 1].copy() for dv in devs}
    run = {"UM": "UM", "P": "CM_P", "PI": "CM_PI"}[mode]
    x = d[f"waveElevation_{run}"][sc.CONTROL_PROBE - 1]          # as the uniform model (timedomain.py)
    ref = sc.load(layout, SUBSTITUTE[sea])
    sel = ref["time"] > 10.0
    e14 = ref["waveElevation_UD"][sc.CONTROL_PROBE - 1][sel]
    out = {}
    for dv in devs:
        w, H, C = _transfer(e14, ref["waveElevation_UD"][sc.CENTRE_PROBE[dv] - 1][sel])
        out[dv] = _filter(x, w, H, C, sc.DEVICE_XY[dv][0])
    return out


# ---------------------------------------------------------------------------
# Test-1 non-uniformity and its uncertainty
# ---------------------------------------------------------------------------

def _hm0(x, t, t0=20.0):
    return 4.0 * float(np.std(x[t >= t0]))


def nonuniformity():
    """Hm0 (irregular/white) or first-harmonic amplitude (regular) at each device centre relative
    to WP15, per sea state; plus WP4/WP5 (+-0.195 m from D1) relative to WP15."""
    out = {"sea_states": {}}
    for s in sc.SEA_STATES:
        if s.kind == "bimodal":
            continue
        d = sc.load("L0", s)
        t, e = d["time"], d["waveElevation_UD"]
        if s.kind == "regular":
            t0, t1 = 15.0, min(45.0, t[-1] - 1)
            amp = {p: float(np.abs(sc.harmonic_fit(t, e[p - 1], 2 * np.pi / s.period, t0, t1)[0])) for p in range(1, 20)}
        else:
            amp = {p: _hm0(e[p - 1], t) for p in range(1, 20)}
        ref = amp[15]
        out["sea_states"][s.name] = {
            "kind": s.kind,
            "centre_ratio": {f"D{dv}": amp[p] / ref for dv, p in sc.CENTRE_PROBE.items()},
            "half_spacing_ratio": {"WP4": amp[4] / ref, "WP5": amp[5] / ref},
            "all_probes_ratio": {f"WP{p}": amp[p] / ref for p in range(1, 20)}}
    ss = out["sea_states"]
    # realisation dependence (same spectrum, other phases)
    real = {}
    for fam in ("ISS1", "ISS2", "ISS3"):
        a, b = ss[f"{fam}_1"]["centre_ratio"], ss[f"{fam}_2"]["centre_ratio"]
        real[fam] = {k: abs(a[k] - b[k]) for k in a}
    out["realisation_change_of_centre_ratio"] = real
    vals = [v for fam in real.values() for k, v in fam.items() if k != "D1"]
    out["realisation_change_median_max"] = [float(np.median(vals)), float(np.max(vals))]
    # regular-wave repeats (RSS2 x3, RSS4 x3): spread of the centre ratio between nominally equal runs
    rr = []
    for fam in ("RSS2", "RSS4"):
        runs = [ss[n]["centre_ratio"] for n in ss if n.startswith(fam)]
        rr += [max(r[k] for r in runs) - min(r[k] for r in runs) for k in runs[0] if k != "D1"]
    out["regular_repeat_spread_median_max"] = [float(np.median(rr)), float(np.max(rr))]
    hs = [abs(v - 1) for s_ in ss.values() for v in s_["half_spacing_ratio"].values()]
    out["half_spacing_change_median_max"] = [float(np.median(hs)), float(np.max(hs))]
    cr = [abs(v - 1) for s_ in ss.values() for k, v in s_["centre_ratio"].items() if k != "D1"]
    out["centre_ratio_dev_median_max"] = [float(np.median(cr)), float(np.max(cr))]
    return out


# ---------------------------------------------------------------------------
# layer (e): time-domain runs
# ---------------------------------------------------------------------------

def cache_file(L, sea, mode, incident):
    if incident == "uniform":                    # the layer (e) runs themselves
        from layer_e import cache_file as cf
        return cf(L, sea, mode, 0.0)
    tag = "_wp14" if sea == "ISS2_1" else ""
    return sc.CACHE / f"td_{L}_{sea}_{mode}_lag0{tag}_{incident}.npz"


def _run(args):
    L, sea, mode, incident = args
    f = cache_file(L, sea, mode, incident)
    if f.exists():
        return str(f)
    import timedomain as td
    out = td.simulate(L, sea, mode, incident=incident)
    if not np.all(np.isfinite(out["theta"])):        # as layer_e.py: halve the step if a run diverges
        out = td.simulate(L, sea, mode, incident=incident, dt=0.005)
    np.savez(f, time=out["time"], theta=out["theta"], dtheta=out["dtheta"], tau=out["tau_ctrl"])
    return str(f)


def layer_e_stats(jobs):
    from layer_e import T0, measured, stats
    cases = {}
    for L, sea, mode, inc in jobs:
        z = np.load(cache_file(L, sea, mode, inc))
        tm, thm, omm, tqm = z["time"], z["theta"].T, z["dtheta"].T, z["tau"].T
        t, th, om, tq = measured(L, sea, mode)
        thi = np.array([np.interp(t, tm, x) for x in thm])
        sm, sx = stats(tm, thm, omm, tqm), stats(t, th, om, tq)
        s = (t >= T0) & (t <= tm[-1])
        cc = np.array([np.corrcoef(thi[j, s], th[j, s])[0, 1] for j in range(len(th))])
        nr = np.sqrt(np.mean((thi[:, s] - th[:, s]) ** 2, 1)) / th[:, s].std(1)
        cases.setdefault(inc, {})[f"{L}_{sea}_{mode}"] = {
            "devices": sc.LAYOUTS[L], "theta_std_meas": sx["theta_std"], "theta_std_model": sm["theta_std"],
            "power_meas": sx["power"], "power_model": sm["power"], "theta_corr": cc, "theta_nrmse": nr}
    return cases


def summarise(cases):
    out = {}
    for mode in MODES:
        r_std, r_pow, cc, perrow = [], [], [], []
        for key, c in cases.items():
            if not key.endswith(f"_{mode}") or (mode == "P" and key.endswith("_PI")):
                continue
            r_std += list(np.asarray(c["theta_std_model"]) / np.asarray(c["theta_std_meas"]))
            cc += list(c["theta_corr"])
            if mode != "UM":
                r_pow += list(np.asarray(c["power_model"]) / np.asarray(c["power_meas"]))
        o = {"theta_std_ratio_median": float(np.median(r_std)), "theta_std_ratio_min_max": [min(r_std), max(r_std)],
             "theta_corr_median": float(np.median(cc)), "theta_corr_min_max": [min(cc), max(cc)], "n": len(r_std)}
        if r_pow:
            o.update(power_ratio_median=float(np.median(r_pow)), power_ratio_min_max=[min(r_pow), max(r_pow)])
        out[mode] = o
    return out


def power_ratios(cases):
    q = {}
    for sea in SEAS:
        for mode in ("P", "PI"):
            iso = cases[f"L0_{sea}_{mode}"]
            for L in LAYOUTS[1:]:
                c = cases[f"{L}_{sea}_{mode}"]
                q[f"{L}_{sea}_{mode}"] = {"devices": sc.LAYOUTS[L],
                                          "q_meas": np.asarray(c["power_meas"]) / iso["power_meas"][0],
                                          "q_model": np.asarray(c["power_model"]) / iso["power_model"][0]}
    err = np.concatenate([np.abs(v["q_model"] - v["q_meas"]) for v in q.values()])
    dev1 = np.concatenate([np.abs(v["q_meas"] - 1) for v in q.values()])
    qm = np.concatenate([v["q_meas"] for v in q.values()])
    qs = np.concatenate([v["q_model"] for v in q.values()])
    return q, {"abs_err_median": float(np.median(err)), "abs_err_p90": float(np.percentile(err, 90)),
               "meas_dev_from_1_median": float(np.median(dev1)), "corr_model_meas": float(np.corrcoef(qm, qs)[0, 1]),
               "n": int(err.size)}


def mirror_pairs(q):
    """Within-layout differences between floats, measured vs model (e.g. L1 D1 - D2)."""
    out = {}
    for key, v in q.items():
        devs = v["devices"]
        for a in range(len(devs)):
            for b in range(a + 1, len(devs)):
                if 5 in (devs[a], devs[b]):
                    continue                     # D5 sits behind: not a mirror/row pair
                out[f"{key}_D{devs[a]}-D{devs[b]}"] = {
                    "meas": float(v["q_meas"][a] - v["q_meas"][b]), "model": float(v["q_model"][a] - v["q_model"][b])}
    return out


SUBSETS = {"all": SEAS, "clean_ISS1_ISS3": ["ISS1_1", "ISS3_1"], "ISS2_1": ["ISS2_1"]}


def pairs_summary(pu, pd, seas=SEAS):
    """Within-row pair differences (no D5), uniform vs per-device model, over ``seas``.  The
    slopes are least-squares fits of the per-device model difference on the measured one."""
    keys = [k for k in pu if any(f"_{s}_" in k for s in seas)]
    dm = np.array([pu[k]["meas"] for k in keys])
    du = np.array([pu[k]["model"] for k in keys])
    dd = np.array([pd[k]["model"] for k in keys])
    return {"n": int(dm.size), "meas_abs_median": float(np.median(np.abs(dm))),
            "uniform_abs_median": float(np.median(np.abs(du))),
            "device_abs_median": float(np.median(np.abs(dd))),
            "err_uniform_median": float(np.median(np.abs(du - dm))),
            "err_device_median": float(np.median(np.abs(dd - dm))),
            "corr_device_meas": float(np.corrcoef(dd, dm)[0, 1]),
            "same_sign_device": int(np.sum(np.sign(dd) == np.sign(dm))),
            "slope_ols_device_on_meas": float(np.polyfit(dm, dd, 1)[0]),
            "slope_origin_device_on_meas": float(dm @ dd / (dm @ dm))}


def q_summary(q, seas):
    """|q_model - q_meas| over the Test-4 power ratios q_P of ``seas``."""
    v = [x for k, x in q.items() if any(f"_{s}_" in k for s in seas)]
    err = np.concatenate([np.abs(np.asarray(x["q_model"]) - np.asarray(x["q_meas"])) for x in v])
    qm = np.concatenate([x["q_meas"] for x in v])
    qs = np.concatenate([x["q_model"] for x in v])
    return {"abs_err_median": float(np.median(err)), "abs_err_p90": float(np.percentile(err, 90)),
            "corr_model_meas": float(np.corrcoef(qm, qs)[0, 1]), "n": int(err.size)}


def power_median(cases, seas, mode):
    r = np.concatenate([np.asarray(c["power_model"]) / np.asarray(c["power_meas"]) for k, c in cases.items()
                        if k.endswith(f"_{mode}") and any(f"_{s}_" in k for s in seas)])
    return float(np.median(r))


def by_subset(le):
    """Attribution: the clean seas (ISS1/ISS3, per-device effect only) against ISS2-1, where the
    per-device record also replaces the raw WP14 proxy."""
    out = {}
    for name, seas in SUBSETS.items():
        o = {"seas": seas, "pairs": pairs_summary(le["uniform"]["pairs"], le["device"]["pairs"], seas)}
        for inc in ("uniform", "device"):
            o[f"q_P_{inc}"] = q_summary(le[inc]["power_ratio"], seas)
            o[f"power_ratio_median_P_{inc}"] = power_median(le[inc]["cases"], seas, "P")
            o[f"power_ratio_median_PI_{inc}"] = power_median(le[inc]["cases"], seas, "PI")
        out[name] = o
    return out


# ---------------------------------------------------------------------------
# layer (d): q_theta with the per-device incident
# ---------------------------------------------------------------------------

def layer_d_per_device(phase="measured"):
    """``phase``: ``"measured"`` (complex Test-1 transfer function between the centre probes) or
    ``"plane"`` (its magnitude only, with the plane-wave propagation phase): the second separates
    the amplitude non-uniformity from the probe-to-probe phase, which is noisier."""
    import bem
    import layer_d as ld
    from layer_c import model_params
    p = model_params("identified")
    hyd = {L: bem.hydro(devs) for L, devs in sc.LAYOUTS.items()}
    seas = ("WNSS2_1", "WNSS3_1")
    t1 = {sn: sc.load("L0", sn) for sn in seas}            # Test 1 is the same run in every layout file

    def ratio(sn, k, j, w):
        """Test-1 eta_k / eta_j (BEM convention) on ``w``."""
        d = t1[sn]
        sel = d["time"] > 10.0
        e = d["waveElevation_UD"]
        wg, H, _ = sc.cross_tf(e[sc.CENTRE_PROBE[j] - 1][sel], e[sc.CENTRE_PROBE[k] - 1][sel])
        R = np.interp(w, wg, H.real) + 1j * np.interp(w, wg, H.imag)
        if phase == "plane":
            kk = sc.wavenumber(w)
            R = np.abs(R) * np.exp(1j * kk * (sc.DEVICE_XY[k][0] - sc.DEVICE_XY[j][0]))
        return R

    def rao_device(r, w, sn):
        Z = bem.impedance(r, w, B_visc=p["B_v"], K_pto=p["dK"], I_extra=p["dI"])
        Fl = bem.interp_c(w, r["omega"], r["F_local"])                 # per unit incident at each centre
        G = np.linalg.inv(Z)
        devs = r["devices"]
        out = np.zeros((len(w), len(devs)), complex)
        for j, dj in enumerate(devs):
            for k, dk in enumerate(devs):
                R = np.ones(len(w)) if k == j else ratio(sn, dk, dj, w)
                out[:, j] += G[:, j, k] * Fl[:, k] * R
        return out

    res = {}
    wn_iso = {L: {sn: ld.meas_wn(L, sn) for sn in seas} for L in ("L0", "L8")}
    for L, devs in sc.LAYOUTS.items():
        if L in ("L0", "L8"):
            continue
        r = hyd[L]
        wnL = {sn: ld.meas_wn(L, sn) for sn in seas}
        w = wnL[seas[0]][0]
        mk = (w >= ld.BAND[0]) & (w <= ld.BAND[1])
        Tu = ld.local_rao(r, w[mk])
        Td = {sn: rao_device(r, w[mk], sn) for sn in seas}
        for j, dev in enumerate(devs):
            iso = ld.ISO[dev]
            ri = hyd[iso]
            Ti = ld.local_rao(ri, w[mk])[:, 0]
            dev_iso = sc.LAYOUTS[iso][0]
            qT = [wnL[sn][1][dev][1][mk] / wn_iso[iso][sn][1][dev_iso][1][mk] for sn in seas]
            qTm = np.mean(np.abs(qT), 0)
            qu = np.abs(Tu[:, j] / Ti)
            qd = np.mean([np.abs(Td[sn][:, j] / Ti) for sn in seas], 0)
            res[f"{L}_D{dev}"] = {"median_abs_err_qT_uniform": float(np.median(np.abs(qu - qTm))),
                                  "median_abs_err_qT_device": float(np.median(np.abs(qd - qTm))),
                                  "median_qT_meas": float(np.median(qTm)), "median_qT_uniform": float(np.median(qu)),
                                  "median_qT_device": float(np.median(qd)),
                                  "median_repeat_qT": float(np.median(np.abs(np.abs(qT[0]) - np.abs(qT[1])) / 2))}
    eu = [v["median_abs_err_qT_uniform"] for v in res.values()]
    ed = [v["median_abs_err_qT_device"] for v in res.values()]
    mm = [v["median_qT_meas"] for v in res.values()]
    return {"cases": res, "summary": {
        "median_err_uniform": float(np.median(eu)), "median_err_device": float(np.median(ed)),
        "n_improved": int(np.sum(np.array(ed) < np.array(eu))), "n": len(eu),
        "corr_median_q_uniform": float(np.corrcoef(mm, [v["median_qT_uniform"] for v in res.values()])[0, 1]),
        "corr_median_q_device": float(np.corrcoef(mm, [v["median_qT_device"] for v in res.values()])[0, 1])}}


# ---------------------------------------------------------------------------

def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from multiprocessing import get_context
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--jobs", type=int, default=10)
    a = ap.parse_args()
    import timedomain as td
    for L in LAYOUTS:
        td.build_h5(sc.LAYOUTS[L])
    res = {"nonuniformity": nonuniformity()}
    jobs = [(L, s, m, inc) for inc in ("uniform", "device") for L in LAYOUTS for s in SEAS for m in MODES]
    with get_context("spawn").Pool(a.jobs) as pool:
        for i, f in enumerate(pool.imap_unordered(_run, jobs)):
            print(f"[{i + 1}/{len(jobs)}] {Path(f).name}", flush=True)
    cases = layer_e_stats(jobs)
    # consistency: the uniform runs here are the layer (e) runs (same cache, layer_e.json)
    pub = json.loads((sc.ASSETS / "layer_e.json").read_text())["cases"]
    dmax = max(float(np.max(np.abs(np.asarray(c["theta_std_model"]) / np.asarray(pub[k]["theta_std_model"]) - 1)))
               for k, c in cases["uniform"].items())
    res["uniform_vs_layer_e_max_rel_diff_theta_std"] = dmax
    res["layer_e"] = {}
    for inc in ("uniform", "device"):
        q, qs = power_ratios(cases[inc])
        res["layer_e"][inc] = {"summary": summarise(cases[inc]), "power_ratio": q, "power_ratio_summary": qs,
                               "pairs": mirror_pairs(q), "cases": cases[inc]}
    res["pairs_summary"] = pairs_summary(res["layer_e"]["uniform"]["pairs"], res["layer_e"]["device"]["pairs"])
    res["by_subset"] = by_subset(res["layer_e"])
    res["layer_d"] = layer_d_per_device()
    res["layer_d_plane_phase"] = layer_d_per_device("plane")
    sc.save_json(res, "incident.json")
    # ---------------------------------------------------------------- figures
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.6))
    nu = res["nonuniformity"]["sea_states"]
    names = [n for n in nu if nu[n]["kind"] != "bimodal"]
    for dv, c in zip((2, 3, 4, 5), ("C0", "C1", "C2", "C3")):
        ax[0].plot(range(len(names)), [nu[n]["centre_ratio"][f"D{dv}"] for n in names], "o-", color=c, ms=4,
                   label=f"D{dv} centre (WP{sc.CENTRE_PROBE[dv]})")
    ax[0].plot(range(len(names)), [nu[n]["half_spacing_ratio"]["WP4"] for n in names], "k:", label="WP4 (D1 + 0.195 m)")
    ax[0].plot(range(len(names)), [nu[n]["half_spacing_ratio"]["WP5"] for n in names], "k--", label="WP5 (D1 - 0.195 m)")
    ax[0].set_xticks(range(len(names)))
    ax[0].set_xticklabels(names, rotation=70, fontsize=7)
    ax[0].axhline(1, color="0.5", lw=0.6)
    ax[0].set_ylabel("empty-basin amplitude / WP15 (D1)")
    ax[0].legend(fontsize=7)
    ax[0].set_title("Test 1: incident at the device centres")
    mk = {"P": "s", "PI": "^"}
    for i, inc in enumerate(("uniform", "device")):
        for key, v in res["layer_e"][inc]["power_ratio"].items():
            mode = key.split("_")[-1]
            ax[1].plot(v["q_meas"], v["q_model"], mk[mode], color=f"C{i}", ms=4, mfc="none" if i == 0 else None)
    lo, hi = 0.3, 1.5
    ax[1].plot([lo, hi], [lo, hi], "k:")
    ax[1].set_xlabel("measured q_P = P_j^L / P_D1^L0")
    ax[1].set_ylabel("pywecsim q_P")
    from matplotlib.lines import Line2D
    ax[1].legend([Line2D([], [], marker="o", ls="", color="C0", mfc="none"), Line2D([], [], marker="o", ls="", color="C1")],
                 ["uniform incident (WP15)", "per-device incident"], fontsize=7)
    ax[1].set_title("Test 4 power ratios (open: uniform, filled: per device)")
    ax[1].grid(alpha=0.3)
    pu, pd = res["layer_e"]["uniform"]["pairs"], res["layer_e"]["device"]["pairs"]
    dm = np.array([pu[k]["meas"] for k in pu])
    du = np.array([pu[k]["model"] for k in pu])
    dd = np.array([pd[k]["model"] for k in pu])
    ax[2].plot(dm, du, "o", color="C0", mfc="none", ms=4, label="uniform incident")
    ax[2].plot(dm, dd, "o", color="C1", ms=4, label="per-device incident")
    lim = max(np.abs(np.concatenate([dm, du, dd]))) * 1.1
    ax[2].plot([-lim, lim], [-lim, lim], "k:")
    ax[2].set_xlabel("measured q_P(Dj) - q_P(Dk), same layout")
    ax[2].set_ylabel("pywecsim")
    ax[2].set_title("Differences between floats of a row")
    ax[2].legend(fontsize=7)
    ax[2].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(sc.ASSETS / "incident_per_device.png", dpi=110)
    print(json.dumps({k: res[k] for k in ("pairs_summary", "uniform_vs_layer_e_max_rel_diff_theta_std")}, indent=1))
    for inc in ("uniform", "device"):
        print(inc, json.dumps(res["layer_e"][inc]["summary"], indent=1), res["layer_e"][inc]["power_ratio_summary"])
    print("layer d", res["layer_d"]["summary"])


if __name__ == "__main__":
    main()
