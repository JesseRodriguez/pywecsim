"""Run the pywecsim Triton model for WT16-18 and compare with the tank measurements.

    python compare.py [--data DIR] [--out docs/assets/triton] [--runs WT16 WT17 WT18]
                      [--variants base wg1 cd_half cd_double linear_d10 linear_fit kt_soft] [--jobs 3]

Pipeline per run: analysis window (``triton_data.analysis_window``) -> incident wave at the WEC
from WG2 (``wave_reconstruction``) -> ``spectrumImport`` file whose components reproduce it over
the window -> 100 s pre-run (20 s ramp) + the window -> comparison over the window.
Simulations are cached in ``_cache/sim_<run>_<variant>.npz`` (delete to rerun).

Comparison frame: the measured PhaseSpace motions are in the flume frame (x away from the wave
maker, z up); the model frame has x towards the wave maker.  Model results are converted to the
flume frame (x, y, roll, pitch change sign) at the float origin (outline centre on the waterline).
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

import triton_data as td  # noqa: E402

T_PRE = 100.0
WP4 = {"pto_friction": True, "pto_inertia": True}
VARIANTS = {
    # model versions, run on every sea state (base = the original model, i.e. "before")
    "base": {},
    "wp4": dict(WP4),                                                        # + PTO friction and inertia
    "wp3": dict(WP4, nonlinear=2),                                           # + nonlinear hydrostatics / FK
    "wp1_ring": dict(WP4, ring_drag="kc"),                                   # + KC ring drag only
    "wp1": dict(WP4, ring_drag="kc", float_drag="panel"),                    # + KC ring drag + float panel drag
    "wp13": dict(WP4, ring_drag="kc", float_drag="panel", nonlinear=2),      # all of the above
    "wp3_m1": dict(WP4, nonlinear=1),                                        # nonlinear, mean free surface
    "wp1_impl": dict(WP4, ring_drag="kc", float_drag="panel", pto_inertia="implicit"),  # wp1, implicit PTO inertia
    # cross-validated PTO law: spring, damper, friction and inertia identified on WT16 only
    # (calibration run), applied to WT17-18 (validation runs); the end stop stays pooled
    "wp4_cv": dict(WP4, pto_calib="WT16"),
    "wp1_cv": dict(WP4, ring_drag="kc", float_drag="panel", pto_calib="WT16"),
    # ring heave Cd referred to the full disc (pi OD^2/4) instead of the annulus (3.0x the area)
    "wp1_disc": dict(WP4, ring_drag="kc", float_drag="panel", pto_calib="WT16", ring_area="disc"),
    # the headline model without the float-ring cross-body radiation terms (simu.b2b = 0): the
    # setting of every run before the b2b fix, kept as the documented "before" row
    "wp1_cv_b2b0": dict(WP4, ring_drag="kc", float_drag="panel", pto_calib="WT16", b2b=0),
    "wp1_b2b0": dict(WP4, ring_drag="kc", float_drag="panel", b2b=0),        # submerged "before" row
    # sensitivity variants of the original study (relative to base, WT16)
    "wg1": {"src": 0},
    "cd_half": {"cd_ring": (1.5, 2.5), "cd_float": (0.5, 0.5, 0.5)},
    "cd_double": {"cd_ring": (6.0, 10.0), "cd_float": (2.0, 2.0, 2.0)},
    "linear_d10": {"damper": "linear", "c_linear": [0.345 / td.R_SHEAVE ** 2] * 3},
    "linear_fit": {"damper": "linear", "c_linear": "fit"},
    "kt_soft": {"k_t": 2.0e4},
    "no_endstop": {"endstops": False},
}


MODEL_VARIANTS = ("base", "wp4", "wp3", "wp1_ring", "wp1", "wp13", "wp4_cv", "wp1_cv", "wp1_disc", "wp1_cv_b2b0")


def simulate(name, variant, data, force=False, max_dur=None, opts_override=None, tag=None):
    import model as M
    import triton_params as tp
    cache = HERE / "_cache" / f"sim_{name}_{tag or variant}.npz"
    if cache.exists() and not force:
        return str(cache)
    p = json.loads((tp.ASSETS / "model_params.json").read_text())
    opts = dict(VARIANTS[variant]) if opts_override is None else dict(opts_override)
    src = opts.pop("src", 1)
    wave_scale = opts.pop("wave_scale", 1.0)
    calib = opts.pop("pto_calib", None)
    if calib:
        p["pto"] = tp.pto_block_from_run(json.loads((tp.ASSETS / "pto_identification.json").read_text()),
                                         calib, p["pto"])
    if opts.get("c_linear") == "fit":
        pid = json.loads((tp.ASSETS / "pto_identification.json").read_text())["summary"]
        opts["c_linear"] = [pid[t]["c_linear"] for t in ("bow", "port", "stbd")]
    r = td.load_run(name, data)
    t0, t1 = td.analysis_window(r)
    if max_dur:
        t1 = min(t1, t0 + max_dur)
    wf = HERE / "_cache" / f"waves_{name}_{tag or variant}.txt"   # one file per job (parallel runs)
    M.spectrum_file(r, t0, t1, wf, src=src, t_pre=T_PRE, scale=wave_scale)
    case = M.build_case(name, p, HERE / "_cache/triton.h5", wf, t_end=T_PRE + (t1 - t0), **opts)
    out, bal = M.run_case(case)
    b0, b1 = out.bodies[0], out.bodies[1]
    np.savez_compressed(
        cache, t=np.asarray(b0.time).ravel(), t0=t0, t1=t1,
        pos_f=np.asarray(b0.position), pos_r=np.asarray(b1.position),
        T=np.asarray(b0.tendonTension), s=np.asarray(b0.ptoPayout), sdot=np.asarray(b0.ptoVelocity),
        Fd=np.asarray(b0.damperForce), Fe=np.asarray(b0.endstopForce), moor=np.asarray(b0.mooringTension),
        Ff=np.asarray(getattr(b0, "frictionForce", np.zeros_like(np.asarray(b0.damperForce)))),
        kc_ring=np.asarray(getattr(b1, "kcMorison", np.zeros(0))), cd_ring=np.asarray(getattr(b1, "cdMorison", np.zeros(0))),
        eta=np.asarray(out.wave.elevation).ravel() if hasattr(out, "wave") and hasattr(out.wave, "elevation") else np.zeros(0),
        corr=bal.corr)
    return str(cache)


def _sim_job(args):
    return simulate(*args)


# ------------------------------------------------------------------------------ comparison
def euler_R(phi, theta, psi):
    from wecsim.core.advanced import _rotmax
    return _rotmax(np.array([0, 0, 0, phi, theta, psi], float))


def sim_on_flume(sim, cg0):
    """Float motion at the body origin, flume frame, relative to the initial pose."""
    pos = sim["pos_f"]
    n = pos.shape[0]
    org = np.zeros((n, 3))
    r = -np.asarray(cg0)
    for i in range(n):
        org[i] = pos[i, :3] + euler_R(*pos[i, 3:]) @ r
    org -= org[0]
    ang = pos[:, 3:] - pos[0, 3:]
    flume = np.column_stack([-org[:, 0], -org[:, 1], org[:, 2], -ang[:, 0], -ang[:, 1], ang[:, 2]])
    return flume


def spec(x, dt=0.01, nper=4096):
    from scipy.signal import welch
    return welch(x - np.mean(x), fs=1 / dt, nperseg=nper)


def channel_metrics(meas, sim, dt=0.01, hp=None):
    m, s = meas - meas.mean(), sim - sim.mean()
    out = dict(std_meas=float(m.std()), std_sim=float(s.std()), std_ratio=float(s.std() / m.std()),
               mean_meas=float(meas.mean()), mean_sim=float(sim.mean()),
               max_meas=float(meas.max()), max_sim=float(sim.max()), min_meas=float(meas.min()),
               min_sim=float(sim.min()), corr=float(np.corrcoef(m, s)[0, 1]))
    if hp:
        from scipy.signal import butter, sosfiltfilt
        sos = butter(4, hp, btype="highpass", fs=1 / dt, output="sos")
        mh, sh = sosfiltfilt(sos, m), sosfiltfilt(sos, s)
        lo_m, lo_s = m - mh, s - sh
        out.update(std_meas_wf=float(mh.std()), std_sim_wf=float(sh.std()), corr_wf=float(np.corrcoef(mh, sh)[0, 1]),
                   std_meas_lf=float(lo_m.std()), std_sim_lf=float(lo_s.std()))
    return out


def events(mask, t, min_gap=0.2):
    idx = np.nonzero(mask)[0]
    if idx.size == 0:
        return 0
    return int(1 + np.sum(np.diff(t[idx]) > min_gap))


def compare_run(name, variant, data):
    import triton_params as tp
    p = json.loads((tp.ASSETS / "model_params.json").read_text())
    sim = dict(np.load(HERE / "_cache" / f"sim_{name}_{variant}.npz"))
    r = td.load_run(name, data)
    t0, t1 = float(sim["t0"]), float(sim["t1"])
    w = r.window(t0, t1)
    tm = r.t[w]
    ts = sim["t"] - T_PRE + t0
    ks = (ts >= t0 - 1e-9) & (ts < t1 - 1e-9)
    n = min(w.sum(), ks.sum())
    w_idx = np.nonzero(w)[0][:n]
    s_idx = np.nonzero(ks)[0][:n]
    tm = r.t[w_idx]
    mot_m = r.mot_on_t()[w_idx]
    mot_s = sim_on_flume(sim, p["float"]["cg"])[s_idx]
    res = {"window": [t0, t1], "duration": float(t1 - t0), "channels": {}}
    ch = res["channels"]
    names6 = ("surge", "sway", "heave", "roll", "pitch", "yaw")
    ok = np.all(np.isfinite(mot_m), axis=1)
    for j, nm in enumerate(names6):
        ch[nm] = channel_metrics(mot_m[ok, j], mot_s[ok, j], hp=0.2 if nm in ("surge", "sway", "yaw") else None)
    tn = ("bow", "port", "stbd")
    for j, nm in enumerate(tn):
        ch[f"payout_{nm}"] = channel_metrics(r.x_pto[w_idx, j], sim["s"][s_idx, j])
        ch[f"tension_{nm}"] = channel_metrics(r.F_tether[w_idx, j], sim["T"][s_idx, j])
        ch[f"damper_{nm}"] = channel_metrics(r.F_damper[w_idx, j], sim["Fd"][s_idx, j])
    for j, nm in enumerate(("bow", "stern")):
        ch[f"mooring_{nm}"] = channel_metrics(r.moor[w_idx, j], sim["moor"][s_idx, j])
    # power absorbed by the dampers (damper force x payout rate), per PTO and total
    Pm = r.F_damper[w_idx] * r.v_pto[w_idx]
    Ps = sim["Fd"][s_idx] * sim["sdot"][s_idx]
    res["power"] = dict(meas=Pm.mean(0).tolist(), sim=Ps.mean(0).tolist(), meas_total=float(Pm.sum(1).mean()),
                        sim_total=float(Ps.sum(1).mean()), ratio_total=float(Ps.sum(1).mean() / Pm.sum(1).mean()))
    # extremes and events
    res["extremes"] = dict(
        max_tension_meas=float(r.F_tether[w_idx].max()), max_tension_sim=float(sim["T"][s_idx].max()),
        min_tension_meas=float(r.F_tether[w_idx].min()), min_tension_sim=float(sim["T"][s_idx].min()),
        slack_events_meas=[events(r.F_tether[w_idx, j] < 5.0, tm) for j in range(3)],
        slack_events_sim=[events(sim["T"][s_idx, j] < 5.0, tm) for j in range(3)],
        endstop_events_meas=[events(r.F_endstop[w_idx, j] > 2.0, tm) for j in range(3)],
        endstop_events_sim=[events(np.abs(sim["Fe"][s_idx, j]) > 2.0, tm) for j in range(3)],
        max_payout_meas=float(np.abs(r.x_pto[w_idx]).max()), max_payout_sim=float(np.abs(sim["s"][s_idx]).max()),
        max_mooring_meas=float(r.moor[w_idx].max()), max_mooring_sim=float(sim["moor"][s_idx].max()))
    res["static_correction"] = np.asarray(sim["corr"]).tolist()
    series = dict(t=tm, mot_m=mot_m, mot_s=mot_s, x_m=r.x_pto[w_idx], x_s=sim["s"][s_idx],
                  T_m=r.F_tether[w_idx], T_s=sim["T"][s_idx], M_m=r.moor[w_idx], M_s=sim["moor"][s_idx],
                  eta3=r.eta[w_idx, 2], Pm=Pm, Ps=Ps)
    return res, series


def figures(all_series, results, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    runs = list(all_series)
    rows = [("heave", lambda s, k: s[f"mot_{k}"][:, 2], "m", "float heave"),
            ("pitch", lambda s, k: np.rad2deg(s[f"mot_{k}"][:, 4]), "deg", "float pitch"),
            ("surge", lambda s, k: s[f"mot_{k}"][:, 0], "m", "float surge"),
            ("payout_bow", lambda s, k: s[f"x_{k}"][:, 0] * 1e3, "mm", "bow PTO payout"),
            ("payout_port", lambda s, k: s[f"x_{k}"][:, 1] * 1e3, "mm", "port PTO payout"),
            ("tension_bow", lambda s, k: s[f"T_{k}"][:, 0], "N", "bow tendon tension"),
            ("tension_port", lambda s, k: s[f"T_{k}"][:, 1], "N", "port tendon tension"),
            ("mooring_bow", lambda s, k: s[f"M_{k}"][:, 0], "N", "bow mooring tension")]
    # spectra
    fig, ax = plt.subplots(len(rows), len(runs), figsize=(4.6 * len(runs), 2.1 * len(rows)), squeeze=False)
    for c, rn in enumerate(runs):
        s = all_series[rn]
        ok = np.all(np.isfinite(s["mot_m"]), axis=1)
        for rr, (key, get, unit, title) in enumerate(rows):
            a = ax[rr, c]
            xm, xs = get(s, "m"), get(s, "s")
            if key in ("heave", "pitch", "surge"):
                xm, xs = xm[ok], xs[ok]
            f, Sm = spec(xm)
            f, Ss = spec(xs)
            a.semilogy(f, Sm, "k", lw=1.2, label="measured")
            a.semilogy(f, Ss, "C3", lw=1.0, label="pywecsim")
            m = results[rn]["channels"][key]
            a.set_xlim(0, 1.5)
            a.set_ylim(max(Sm.max(), Ss.max()) * 1e-4, max(Sm.max(), Ss.max()) * 3)
            fac = {"deg": 180 / np.pi, "mm": 1e3}.get(unit, 1.0)
            a.set_title(f"{rn} {title}: std {m['std_meas'] * fac:.3g} / {m['std_sim'] * fac:.3g} {unit}", fontsize=8)
            a.grid(alpha=0.3)
            if rr == len(rows) - 1:
                a.set_xlabel("f [Hz]")
            if c == 0:
                a.set_ylabel(f"[{unit}$^2$/Hz]", fontsize=8)
    ax[0, 0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(Path(out) / "spectra.png", dpi=100)
    # time series (60 s excerpt)
    fig, ax = plt.subplots(5, len(runs), figsize=(4.6 * len(runs), 10), squeeze=False)
    for c, rn in enumerate(runs):
        s = all_series[rn]
        t = s["t"]
        t_a = t[0] + 0.5 * (t[-1] - t[0])
        m = (t >= t_a) & (t < t_a + 40)
        items = [(s["eta3"] * 100, None, "WG3 elevation [cm] (beside the WEC)"),
                 (s["mot_m"][:, 2] * 100, s["mot_s"][:, 2] * 100, "float heave [cm] (mean removed)"),
                 (np.rad2deg(s["mot_m"][:, 4]), np.rad2deg(s["mot_s"][:, 4]), "float pitch [deg]"),
                 (s["x_m"][:, 0] * 1e3, s["x_s"][:, 0] * 1e3, "bow payout [mm]"),
                 (s["T_m"][:, 0], s["T_s"][:, 0], "bow tendon tension [N]")]
        for rr, (ym, ys, lab) in enumerate(items):
            a = ax[rr, c]
            okm = np.isfinite(ym)
            a.plot(t[m], ym[m] - np.mean(ym[okm]), "k", lw=1.1, label="measured")
            if ys is not None:
                a.plot(t[m], ys[m] - np.mean(ys[okm]), "C3", lw=0.9, label="pywecsim")
            a.set_title(f"{rn}: {lab}", fontsize=9)
            a.grid(alpha=0.3)
        ax[-1, c].set_xlabel("t [s] (tank clock)")
    ax[1, 0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(Path(out) / "timeseries.png", dpi=100)
    # summary bar chart of std ratios
    keys = ["heave", "pitch", "surge", "payout_bow", "payout_port", "payout_stbd", "tension_bow", "tension_port",
            "tension_stbd", "mooring_bow", "mooring_stern"]
    fig, ax = plt.subplots(figsize=(11, 3.8))
    for k, rn in enumerate(runs):
        vals = [results[rn]["channels"][kk]["std_ratio"] for kk in keys] + [results[rn]["power"]["ratio_total"]]
        ax.bar(np.arange(len(keys) + 1) + 0.27 * k, vals, 0.27, label=rn)
    ax.axhline(1, color="k", lw=0.8)
    ax.set_xticks(np.arange(len(keys) + 1) + 0.27)
    ax.set_xticklabels(keys + ["mean power"], rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("pywecsim / measured (std; power: mean)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(Path(out) / "summary_ratios.png", dpi=110)


KEY_CHANNELS = ("heave", "pitch", "surge", "payout_bow", "payout_port", "tension_bow", "tension_port", "mooring_bow")


def variant_table(results, variants, runs):
    """{variant: {run: {channel: std_ratio, power: ratio}}} for the before/after tables."""
    out = {}
    for v in variants:
        out[v] = {}
        for rn in runs:
            rr = results[v][rn]
            d = {k: rr["channels"][k]["std_ratio"] for k in KEY_CHANNELS}
            d.update({k + "_corr": rr["channels"][k]["corr"] for k in KEY_CHANNELS})
            d["power"] = rr["power"]["ratio_total"]
            d["max_tension"] = rr["extremes"]["max_tension_sim"] / rr["extremes"]["max_tension_meas"]
            out[v][rn] = d
    return out


def before_after_figure(table, variants, runs, out, fname="before_after.png", title=""):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    keys = list(KEY_CHANNELS) + ["power"]
    fig, ax = plt.subplots(1, len(runs), figsize=(5.2 * len(runs), 3.8), squeeze=False, sharey=True)
    w = 0.8 / len(variants)
    for c, rn in enumerate(runs):
        a = ax[0, c]
        for k, v in enumerate(variants):
            a.bar(np.arange(len(keys)) + w * k, [table[v][rn][kk] for kk in keys], w, label=v)
        a.axhline(1, color="k", lw=0.8)
        a.set_xticks(np.arange(len(keys)) + 0.4 - w / 2)
        a.set_xticklabels(keys, rotation=40, ha="right", fontsize=8)
        a.set_title(f"{title}{rn}", fontsize=9)
        a.grid(alpha=0.3, axis="y")
    ax[0, 0].set_ylabel("pywecsim / measured (std; power: mean)")
    ax[0, -1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(Path(out) / fname, dpi=105)


def main():
    ap = argparse.ArgumentParser(description="Triton end-to-end comparison")
    ap.add_argument("--data", default=str(td.DEFAULT_DATA))
    ap.add_argument("--out", default=str(REPO / "docs/assets/triton"))
    ap.add_argument("--runs", nargs="+", default=list(td.RUNS))
    ap.add_argument("--model-variants", nargs="+", default=list(MODEL_VARIANTS),
                    help="model versions run on every sea state (the first is the baseline)")
    ap.add_argument("--headline", default="wp1_cv", help="model version shown in the figures and in 'runs'")
    ap.add_argument("--variants", nargs="*", default=["wp3_m1", "wp1_impl"], help="sensitivity variants (run on --sens-run only)")
    ap.add_argument("--sens-run", default="WT16", help="run used for the sensitivity variants")
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    mv = list(dict.fromkeys(a.model_variants + [a.headline]))
    jobs = [(rn, v, a.data, a.force) for v in mv for rn in a.runs]
    jobs += [(a.sens_run, v, a.data, a.force) for v in a.variants if v not in mv]
    with ProcessPoolExecutor(max_workers=a.jobs) as ex:
        for path in ex.map(_sim_job, jobs):
            print("done", path, flush=True)
    results, series = {v: {} for v in mv}, {}
    for v in mv:
        for rn in a.runs:
            res, ser = compare_run(rn, v, a.data)
            results[v][rn] = res
            if v == a.headline:
                series[rn] = ser
    sens = {v: compare_run(a.sens_run, v, a.data)[0] for v in a.variants if v not in mv}
    figures(series, results[a.headline], a.out)
    table = variant_table(results, mv, a.runs)
    before_after_figure(table, mv, a.runs, a.out)
    payload = {"headline": a.headline, "runs": results[a.headline], "variants": results, "variant_table": table,
               "sensitivity": {"run": a.sens_run, "variants": sens},
               "definitions": {k: str(v) for k, v in VARIANTS.items()}}
    Path(a.out, "comparison.json").write_text(json.dumps(payload, separators=(",", ":")))  # compact
    for v in mv:
        for rn in a.runs:
            t = table[v][rn]
            print(f"{v:9s} {rn}", {k: round(t[k], 3) for k in list(KEY_CHANNELS) + ["power", "max_tension"]})


if __name__ == "__main__":
    main()
