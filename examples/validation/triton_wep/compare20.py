"""Run the pywecsim Triton 1:20 model for the selected MASK runs and compare with the tank data.

    python compare20.py [--data DIR] [--out docs/assets/triton_wep] [--tests 1 6 15 16 4 17 8 19]
                        [--variants base cd_half cd_double linear kt_soft inertia_swap g9 no_bungee]
                        [--jobs 8] [--dx0 X]

Pipeline per run: analysis window -> incident wave at the device from G6 (``wave20``), shifted
by dx = dx0 - xbar_NP -> ``spectrumImport`` file reproducing it over the window -> 100 s pre-run
(20 s ramp) + window -> comparison over the window.  dx0 (G6 -> NaturalPoint origin, the only
parameter fitted to the device response, and only to its phase) is identified first, per sea
state, from 600 s pilot runs of the repeats (``identify_dx0``) unless ``--dx0`` is given.

Measured repeatability: the wavemaker replays the same wave train in repeats of a sea state, so
repeats can be compared sample by sample (aligned on the wavemaker trigger).  ``repeatability``
reports the run-to-run std ratios and correlations, the yardstick for the model error.
Simulations are cached in ``_cache/sim20_T<test>_<variant>.npz`` (delete to rerun).
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
REPO = HERE.parents[2]
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

import pto20  # noqa: E402
import triton_common as tc  # noqa: E402
import wave20  # noqa: E402
import wep20_data as wd  # noqa: E402

T_PRE = 100.0
TESTS = (1, 6, 15, 16, 4, 17, 8, 19)
GROUPS = {"IWS2": (1, 6, 15, 16), "IWS1": (4, 17), "IWS4": (8, 19)}
WP4 = {"pto_friction": True, "pto_inertia": True}
VARIANTS = {
    # model versions, run on every test (base = the original model, i.e. "before")
    "base": {},
    "wp4": dict(WP4),                                                  # + PTO friction / inertia
    "wp1_plate": dict(WP4, plate_drag="kc"),                           # + KC plate drag
    "wp1": dict(WP4, plate_drag="kc", float_drag="panel"),             # + KC plate drag + float panel drag
    # cross-validated PTO law only: spring, damper and friction of the calibration test of each
    # sea state (CALIB: 1, 4, 8) applied to the other tests of that sea; the still-water tether and
    # mooring tensions are still each run's own and dx0 is the per-sea value fitted on all tests
    "wp4_cv": dict(WP4, pto_calib="sea"),
    "wp1_cv": dict(WP4, plate_drag="kc", float_drag="panel", pto_calib="sea"),
    # fully out-of-sample: PTO law, still-water tether and mooring tensions AND dx0 all from the
    # calibration test of the sea state; nothing of the validation run is used except its wave gauge
    "wp4_oos": dict(WP4, pto_calib="sea", static_calib=True, dx0_calib=True),
    "wp1_oos": dict(WP4, plate_drag="kc", float_drag="panel", pto_calib="sea", static_calib=True, dx0_calib=True),
    # plate heave Cd referred to the full disc instead of the annulus
    "wp1_disc": dict(WP4, plate_drag="kc", float_drag="panel", pto_calib="sea", static_calib=True,
                     dx0_calib=True, plate_area="disc"),
    # the headline model without the float-plate cross-body radiation terms (simu.b2b = 0): the
    # setting of every run before the b2b fix, kept as the documented "before" row
    "wp1_oos_b2b0": dict(WP4, plate_drag="kc", float_drag="panel", pto_calib="sea", static_calib=True,
                         dx0_calib=True, b2b=0),
    # sensitivity variants of the original study (relative to base)
    "cd_half": {"cd_plate": (1.5, 0.75), "cd_float": (0.5, 0.5, 0.5)},
    "cd_double": {"cd_plate": (6.0, 3.0), "cd_float": (2.0, 2.0, 2.0)},
    "linear": {"damper": "linear"},
    "kt_soft": {"k_t": 2.0e4},
    "inertia_swap": {"inertia_swap": True},
    "g9": {"src": 8},
    "no_bungee": {"k_upper": 2.0e4},
}
MODEL_VARIANTS = ("base", "wp4", "wp1_plate", "wp1", "wp4_cv", "wp1_cv", "wp4_oos", "wp1_oos", "wp1_oos_b2b0")
CALIB = {"IWS2": 1, "IWS1": 4, "IWS4": 8}     # calibration test of each sea state (cross-validation)
KEY_CHANNELS = ("heave", "pitch", "surge", "payout_bow", "payout_port", "tension_bow", "tension_port", "mooring_1")
PILOT_WINDOW = (300.0, 900.0)
CH6 = ("surge", "sway", "heave", "roll", "pitch", "yaw")
PTO = pto20.PTO_NAMES


def params(test):
    """Geometry/masses of the representative run of the tether setting (that of the BEM),
    PTO laws and still-water loads of ``test``."""
    import bem20
    allp = json.loads((pto20_assets() / "model_params.json").read_text())
    p = allp[str(test)]
    rep = json.loads(json.dumps(allp[str(bem20.CONFIG_TEST[p["tether_pct"]])]))
    rep.update(test=test, sea=p["sea"], pto=p["pto"])
    rep["tendons"]["static_tension"] = p["tendons"]["static_tension"]
    rep["mooring"] = p["mooring"]
    return rep


def pto20_assets():
    import wep20_params as wp
    return wp.ASSETS


def cache_path(test, variant, tag=""):
    return HERE / "_cache" / f"sim20_T{test}_{variant}{tag}.npz"


def simulate(test, variant, data, dx0, window, tag="", force=False, opts_override=None):
    import bem20
    import model20 as M
    cp = cache_path(test, variant, tag)
    if cp.exists() and not force:
        return str(cp)
    p = params(test)
    opts = dict(VARIANTS[variant]) if opts_override is None else dict(opts_override)
    src = opts.pop("src", wave20.SRC)
    if opts.pop("pto_calib", None) == "sea":
        p["pto"] = params(CALIB[p["sea"]])["pto"]
    if opts.pop("static_calib", False):
        pc = params(CALIB[p["sea"]])
        p["tendons"]["static_tension"] = pc["tendons"]["static_tension"]
        p["mooring"] = pc["mooring"]
    opts.pop("dx0_calib", None)          # handled by the caller (dx0 argument)
    r = wd.load_run(test, data)
    t0, t1 = window
    xbar = wave20.np_mean_x(r, t0, t1)
    dx = dx0 - xbar
    if src != wave20.SRC:            # along-wave offset of the alternative gauge from G6
        dx -= wave20.phase_offset(r.eta[r.window(t0, t1), wave20.SRC], r.eta[r.window(t0, t1), src], r.dt,
                                  wave20.BANDS[r.sea])[0]
    t, e, f, E = wave20.incident(r, t0, t1, dx, src=src)
    wf = cp.with_suffix(".waves.txt")
    tc.write_spectrum_file(f, E, t.size, wf, T_PRE, 0.1, 2.0)
    pct = p["tether_pct"]
    tagL = f"L{int(round(pct * 10))}"
    stl = (HERE / "_cache" / f"float20_{tagL}.stl", HERE / "_cache" / f"plate20_{tagL}.stl")
    # the sheave state is stiff (tether k_t against the damper slope): weak dampers need dt = 5 ms
    dt = 0.005 if min(d["C"] for d in p["pto"]["power"]) < 300.0 else 0.01
    case = M.build_case(p, bem20.h5_path(pct), stl, wf, t_end=T_PRE + (t1 - t0), dt=dt, **opts)
    out, bal, moor = M.run_case(case)
    b0, b1 = out.bodies[0], out.bodies[1]
    np.savez_compressed(
        cp, t=np.asarray(b0.time).ravel(), t0=t0, t1=t1, dx=dx, xbar=xbar,
        pos_f=np.asarray(b0.position), pos_p=np.asarray(b1.position),
        T=np.asarray(b0.tendonTension), s=np.asarray(b0.ptoPayout), sdot=np.asarray(b0.ptoVelocity),
        Fd=np.asarray(b0.damperForce), Fe=np.asarray(b0.endstopForce), moor=np.asarray(b0.mooringTension),
        Ff=np.asarray(getattr(b0, "frictionForce", np.zeros_like(np.asarray(b0.damperForce)))),
        kc_plate=np.asarray(getattr(b1, "kcMorison", np.zeros(0))), cd_plate=np.asarray(getattr(b1, "cdMorison", np.zeros(0))),
        eta_dev=e, corr=bal.corr, moor_static=moor.static_wrench)
    return str(cp)


def _job(args):
    return simulate(*args)


# ------------------------------------------------------------------------------ channels
def rotmat(phi, theta, psi):
    from wecsim.core.advanced import _rotmax
    return _rotmax(np.array([0, 0, 0, phi, theta, psi], float))


def sim_channels(sim, p, t_out=None):
    """Model series on the window (resampled to ``t_out``, the measurement clock), means kept."""
    ts = sim["t"] - T_PRE + float(sim["t0"])
    k = (ts >= float(sim["t0"]) - 0.05) & (ts < float(sim["t1"]) + 0.05)
    ts = ts[k]
    pos = sim["pos_f"][k]
    rm = np.asarray(p["np_marker"]) - np.asarray(p["float"]["cg"])
    mk = np.array([pos[i, :3] + rotmat(*pos[i, 3:]) @ rm for i in range(pos.shape[0])])
    mot = np.column_stack([mk, pos[:, 3:]])
    ch = {n: mot[:, j] for j, n in enumerate(CH6)}
    for j, n in enumerate(PTO):
        ch[f"payout_{n}"] = sim["s"][k, j]
        ch[f"tension_{n}"] = sim["T"][k, j]
        ch[f"damper_{n}"] = sim["Fd"][k, j]
        ch[f"power_{n}"] = sim["Fd"][k, j] * sim["sdot"][k, j]
    for j in range(3):
        ch[f"mooring_{j + 1}"] = sim["moor"][k, j]
    ch["plate_heave"] = sim["pos_p"][k, 2]
    ch["plate_surge"] = sim["pos_p"][k, 0]
    if t_out is None:
        t_out = np.arange(float(sim["t0"]), float(sim["t1"]) - 1e-9, 0.02)
    ch = {c: np.interp(t_out, ts, v) for c, v in ch.items()}
    ch["eta_dev"] = np.interp(t_out, float(sim["t0"]) + 0.02 * np.arange(sim["eta_dev"].size), sim["eta_dev"])
    return t_out, ch


def meas_channels(r, t0, t1, lag=None):
    """Measured series on [t0, t1) of the LabVIEW clock, in the model's frame (x up-wave/bow,
    y port, z up); float motion of the NaturalPoint origin marker."""
    from scipy.spatial.transform import Rotation as Rot
    w = r.window(t0, t1)
    t = r.t[w]
    lag = wave20.np_lag(r) if lag is None else lag
    tt = r.np_t - r.np_t[0] + lag
    P = r.np_pose
    ok = np.isfinite(P[:, 0])
    win = ok & (tt >= t0) & (tt < t1)
    q = P[ok, 3:7]
    Rm = Rot.from_quat(np.mean(P[win, 3:7], axis=0))
    rv = (Rot.from_quat(q) * Rm.inv()).as_rotvec()
    # tracking glitches (marker swaps: single frames with ~100 deg pitch) are removed: samples
    # more than 5 cm / 5 deg away from a 0.5 s running median of any pose component are dropped
    # and interpolated over
    from scipy.ndimage import median_filter
    comps = np.column_stack([P[ok, :3], rv])
    bad = np.zeros(comps.shape[0], bool)
    for j in range(comps.shape[1]):
        dev = comps[:, j] - median_filter(comps[:, j], size=25, mode="nearest")
        bad |= np.abs(dev) > (0.05 if j < 3 else np.deg2rad(5.0))
    good = ~bad
    ip = lambda y: np.interp(t, tt[ok][good], y[good])  # noqa: E731
    ch = {"surge": ip(P[ok, 0]), "sway": -ip(P[ok, 2]), "heave": ip(P[ok, 1]),
          "roll": ip(rv[:, 0]), "pitch": -ip(rv[:, 2]), "yaw": ip(rv[:, 1])}
    ch["np_glitch_fraction"] = float(bad.mean())
    sig = pto20.tether_signals(r)
    for j, n in enumerate(PTO):
        ch[f"payout_{n}"] = sig["s"][w, j]
        ch[f"tension_{n}"] = r.F_tether[w, j]
        ch[f"damper_{n}"] = sig["F_d"][w, j]
        ch[f"power_{n}"] = sig["tau"][w, j] * sig["omega"][w, j]
        ch[f"spring_{n}"] = sig["F_s"][w, j]
    for j in range(3):
        ch[f"mooring_{j + 1}"] = r.moor[w, j]
    ch["eta_G6"] = r.eta[w, 5]
    return t, ch


def best_lag_corr(a, b, dt, maxlag=1.0):
    a0, b0 = a - a.mean(), b - b.mean()
    n = int(maxlag / dt)
    best = (0.0, -2.0)
    for L in range(-n, n + 1, 2):
        c = np.corrcoef(a0[L:], b0[:b0.size - L])[0, 1] if L >= 0 else np.corrcoef(a0[:L], b0[-L:])[0, 1]
        if c > best[1]:
            best = (L * dt, c)
    return best


COMPARED = (list(CH6) + [f"{k}_{n}" for k in ("payout", "tension", "damper") for n in PTO] +
            [f"mooring_{j}" for j in (1, 2, 3)])


def compare_run(test, variant, data, tag=""):
    sim = dict(np.load(cache_path(test, variant, tag)))
    p = params(test)
    r = wd.load_run(test, data)
    t0, t1 = float(sim["t0"]), float(sim["t1"])
    tm, M = meas_channels(r, t0, t1)
    ts, S = sim_channels(sim, p, tm)
    n = tm.size
    res = {"test": test, "sea": r.sea, "window": [t0, t1], "dx": float(sim["dx"]), "xbar_NP": float(sim["xbar"]),
           "channels": {}}
    for c in COMPARED:
        hp = 0.2 if c in ("surge", "sway", "yaw") or c.startswith("mooring") else None
        m = tc.channel_metrics(M[c][:n], S[c][:n], dt=r.dt, hp=hp)
        lag, cl = best_lag_corr(M[c][:n], S[c][:n], r.dt)
        m.update(best_lag=lag, corr_best=cl)
        res["channels"][c] = m
    Pm = np.array([M[f"power_{k}"][:n].mean() for k in PTO])
    Ps = np.array([S[f"power_{k}"][:n].mean() for k in PTO])
    res["power"] = dict(meas=Pm.tolist(), sim=Ps.tolist(), meas_total=float(Pm.sum()), sim_total=float(Ps.sum()),
                        ratio_total=float(Ps.sum() / Pm.sum()), official=wd.OFFICIAL_POWER.get(test))
    res["extremes"] = dict(
        max_tension_meas=[float(M[f"tension_{k}"][:n].max()) for k in PTO],
        max_tension_sim=[float(S[f"tension_{k}"][:n].max()) for k in PTO],
        min_tension_meas=[float(M[f"tension_{k}"][:n].min()) for k in PTO],
        min_tension_sim=[float(S[f"tension_{k}"][:n].min()) for k in PTO],
        max_payout_meas=[float(np.abs(M[f"payout_{k}"][:n]).max()) for k in PTO],
        max_payout_sim=[float(np.abs(S[f"payout_{k}"][:n]).max()) for k in PTO],
        endstop_events_meas=[tc.events(np.abs(M[f"payout_{k}"][:n]) > 0.98 * wd.R_SHEAVE * pto20.THETA_STOP, tm[:n])
                             for k in PTO],
        endstop_events_sim=[tc.events(np.abs(sim["Fe"][:, j]) > 1.0, sim["t"]) for j in range(3)],
        max_mooring_meas=[float(M[f"mooring_{j}"][:n].max()) for j in (1, 2, 3)],
        max_mooring_sim=[float(S[f"mooring_{j}"][:n].max()) for j in (1, 2, 3)])
    res["static_correction"] = np.asarray(sim["corr"]).tolist()
    res["incident_Hm0"] = float(4 * np.std(S["eta_dev"]))
    res["G6_Hm0"] = float(4 * np.std(M["eta_G6"]))
    res["np_glitch_fraction"] = M["np_glitch_fraction"]
    return res, (tm[:n], M, S)


# ------------------------------------------------------------------------------ dx0
def identify_dx0(data, tests, channels=("heave", "pitch", "payout_bow", "tension_bow", "tension_port",
                                                        "tension_stbd", "surge"), band=(0.3, 0.75)):
    """dx0 from the phase between model (device at G6 - xbar) and measurement: for a linear(ish)
    system the measured response is the model response propagated by dx0, so the cross-spectral
    phase is -k dx0.  Coherence- and energy-weighted grid search, summed over channels and runs."""
    from scipy.signal import csd, welch
    dxs = np.linspace(-8, 8, 3201)
    cost = np.zeros_like(dxs)
    per = {}
    for t in tests:
        sim = dict(np.load(cache_path(t, "base", "_pilot")))
        r = wd.load_run(t, data)
        tm, M = meas_channels(r, float(sim["t0"]), float(sim["t1"]))
        ts, S = sim_channels(sim, params(t), tm)
        n = tm.size
        per[str(t)] = {}
        for c in channels:
            a, b = S[c][:n] - S[c][:n].mean(), M[c][:n] - M[c][:n].mean()
            f, C = csd(a, b, fs=1 / r.dt, nperseg=2048)
            f, Pa = welch(a, fs=1 / r.dt, nperseg=2048)
            f, Pb = welch(b, fs=1 / r.dt, nperseg=2048)
            coh = np.abs(C) ** 2 / (Pa * Pb)
            m = (f > band[0]) & (f < band[1])
            k = tc.wavenumber(2 * np.pi * f[m], wd.DEPTH)
            wts = coh[m] * Pb[m] / Pb[m].sum()
            cc = np.array([np.sum(wts * (1 - np.cos(np.angle(C[m]) + k * d))) for d in dxs])
            cost += cc
            per[str(t)][c] = float(dxs[np.argmin(cc)])
    return float(dxs[np.argmin(cost)]), per


# ------------------------------------------------------------------------------ repeatability
def ttl_start(r):
    return float(r.t[np.nonzero(r.raw["wm_ttl"] > 2.5)[0][0]])


def repeatability(data, window):
    """Pairwise comparison of repeats (aligned on the wavemaker trigger) per channel."""
    out = {}
    runs = {t: wd.load_run(t, data) for t in TESTS}
    for g, tests in GROUPS.items():
        out[g] = {}
        for a, b in itertools.combinations(tests, 2):
            ra, rb = runs[a], runs[b]
            sa, sb = ttl_start(ra), ttl_start(rb)
            off = sb - sa
            tma, Ma = meas_channels(ra, *window)
            tmb, Mb = meas_channels(rb, window[0] + off, window[1] + off)
            n = min(tma.size, tmb.size)
            pair = {}
            for c in COMPARED + ["eta_G6"]:
                x, y = Ma[c][:n], Mb[c][:n]
                if c in ("surge", "sway", "yaw") or c.startswith("mooring"):
                    from scipy.signal import butter, sosfiltfilt
                    sos = butter(4, 0.2, btype="highpass", fs=1 / ra.dt, output="sos")
                    x, y = sosfiltfilt(sos, x - x.mean()), sosfiltfilt(sos, y - y.mean())
                lag, cb = best_lag_corr(x, y, ra.dt)
                pair[c] = dict(std_ratio=float(np.std(y) / np.std(x)), corr=float(np.corrcoef(x, y)[0, 1]),
                               corr_best=cb, lag=lag)
            pa = sum(np.mean(Ma[f"power_{k}"][:n]) for k in PTO)
            pb = sum(np.mean(Mb[f"power_{k}"][:n]) for k in PTO)
            pair["power_total"] = dict(ratio=float(pb / pa), a=float(pa), b=float(pb))
            out[g][f"{a}-{b}"] = pair
    return out


# ------------------------------------------------------------------------------ figures
def figures(series, results, rep, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    tests = list(series)
    rows = [("heave", 1.0, "m", "float heave (marker)"), ("pitch", 180 / np.pi, "deg", "float pitch"),
            ("surge", 1.0, "m", "float surge (marker)"), ("payout_bow", 1e3, "mm", "bow payout"),
            ("payout_port", 1e3, "mm", "port payout"), ("tension_bow", 1.0, "N", "bow tether tension"),
            ("tension_port", 1.0, "N", "port tether tension"), ("mooring_1", 1.0, "N", "mooring line 1 (bow)")]
    sel = [t for t in (15, 16, 17, 19) if t in tests] or tests[:4]
    fig, ax = plt.subplots(len(rows), len(sel), figsize=(4.4 * len(sel), 2.0 * len(rows)), squeeze=False)
    for c, t in enumerate(sel):
        tm, M, S = series[t]
        for rr, (key, fac, unit, title) in enumerate(rows):
            a = ax[rr, c]
            f, Sm = tc.welch_spectrum(M[key] * fac, 0.02, nperseg=2048)
            f, Ss = tc.welch_spectrum(S[key] * fac, 0.02, nperseg=2048)
            a.semilogy(f, Sm, "k", lw=1.2, label="measured")
            a.semilogy(f, Ss, "C3", lw=1.0, label="pywecsim")
            m = results[str(t)]["channels"][key]
            a.set_xlim(0, 1.2)
            top = max(Sm.max(), Ss.max())
            a.set_ylim(top * 1e-4, top * 3)
            a.set_title(f"T{t} {results[str(t)]['sea']} {title}: std {m['std_meas'] * fac:.3g} / {m['std_sim'] * fac:.3g} {unit}",
                        fontsize=7.5)
            a.grid(alpha=0.3)
            if rr == len(rows) - 1:
                a.set_xlabel("f [Hz]")
    ax[0, 0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(Path(out) / "spectra.png", dpi=95)
    # time series, 40 s excerpt, with a measured repeat where available
    pairs = {15: 16, 17: None, 19: 8}
    fig, ax = plt.subplots(5, 3, figsize=(15, 11), squeeze=False)
    for c, t in enumerate([t for t in pairs if t in tests][:3]):
        tm, M, S = series[t]
        t_a = tm[0] + 0.5 * (tm[-1] - tm[0])
        m = (tm >= t_a) & (tm < t_a + 40)
        items = [("eta_G6", None, 100, "G6 elevation [cm] / incident at the device (model)"),
                 ("heave", "heave", 100, "float heave [cm]"), ("pitch", "pitch", 180 / np.pi, "float pitch [deg]"),
                 ("payout_bow", "payout_bow", 1e3, "bow payout [mm]"), ("tension_bow", "tension_bow", 1.0, "bow tether tension [N]")]
        for rr, (km, ks, fac, lab) in enumerate(items):
            a = ax[rr, c]
            ym = M[km] * fac
            a.plot(tm[m], ym[m] - ym.mean(), "k", lw=1.1, label="measured")
            ys = (S[ks] if ks else S["eta_dev"]) * fac
            a.plot(tm[m], ys[m] - ys.mean(), "C3", lw=0.9, label="pywecsim" if ks else "incident at device (model input)")
            a.set_title(f"T{t} {results[str(t)]['sea']}: {lab}", fontsize=9)
            a.grid(alpha=0.3)
            if rr <= 1:
                a.legend(fontsize=7, loc="upper right")
        ax[-1, c].set_xlabel("t [s] (LabVIEW clock)")
    fig.tight_layout()
    fig.savefig(Path(out) / "timeseries.png", dpi=95)
    # summary: model/measured std ratio per channel and run, with the measured repeat spread
    keys = ["heave", "pitch", "surge", "payout_bow", "payout_port", "payout_stbd", "tension_bow", "tension_port",
            "tension_stbd", "mooring_1", "mooring_2"]
    fig, axs = plt.subplots(2, 1, figsize=(13, 7.5), sharex=True)
    x = np.arange(len(keys) + 1)
    wbar = 0.8 / len(tests)
    for i, t in enumerate(tests):
        rr = results[str(t)]
        vals = [rr["channels"][k]["std_ratio"] for k in keys] + [rr["power"]["ratio_total"]]
        cors = [rr["channels"][k]["corr"] for k in keys] + [np.nan]
        axs[0].bar(x + wbar * (i - len(tests) / 2), vals, wbar, label=f"T{t} {rr['sea']}")
        axs[1].bar(x + wbar * (i - len(tests) / 2), cors, wbar)
    # measured repeatability band (IWS2 pairs)
    for j, k in enumerate(keys):
        sr = [v[k]["std_ratio"] for v in rep["IWS2"].values()]
        cr = [v[k]["corr"] for v in rep["IWS2"].values()]
        axs[0].plot([j - 0.45, j + 0.45], [min(sr), min(sr)], "k-", lw=0.8)
        axs[0].plot([j - 0.45, j + 0.45], [max(sr), max(sr)], "k-", lw=0.8)
        axs[1].plot([j - 0.45, j + 0.45], [min(cr), min(cr)], "k-", lw=1.2)
    pr = [v["power_total"]["ratio"] for v in rep["IWS2"].values()]
    axs[0].plot([len(keys) - 0.45, len(keys) + 0.45], [min(pr)] * 2, "k-", lw=0.8)
    axs[0].plot([len(keys) - 0.45, len(keys) + 0.45], [max(pr)] * 2, "k-", lw=0.8)
    axs[0].axhline(1, color="k", lw=0.6)
    axs[0].set_ylabel("pywecsim / measured\n(std; power: mean)")
    axs[1].set_ylabel("correlation with measured")
    axs[1].set_ylim(0, 1)
    axs[1].set_xticks(x)
    axs[1].set_xticklabels(keys + ["mean power"], rotation=30, ha="right", fontsize=8)
    axs[0].legend(fontsize=7, ncol=4)
    axs[0].set_title("bars: model vs measurement per run; black lines: range over the six pairs of measured IWS2 repeats", fontsize=9)
    for a in axs:
        a.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(Path(out) / "summary_ratios.png", dpi=105)


def variant_table(results, variants, tests):
    out = {}
    for v in variants:
        out[v] = {}
        for t in tests:
            rr = results[v][str(t)]
            d = {k: rr["channels"][k]["std_ratio"] for k in KEY_CHANNELS}
            d.update({k + "_corr": rr["channels"][k]["corr"] for k in KEY_CHANNELS})
            d["power"] = rr["power"]["ratio_total"]
            d["max_tension_bow"] = rr["extremes"]["max_tension_sim"][0] / rr["extremes"]["max_tension_meas"][0]
            d["endstop_events_sim"] = sum(rr["extremes"]["endstop_events_sim"])
            out[v][str(t)] = d
    return out


def before_after_figure(table, variants, tests, out, fname="before_after.png"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    keys = list(KEY_CHANNELS) + ["power"]
    fig, ax = plt.subplots(1, len(tests), figsize=(4.6 * len(tests), 3.8), squeeze=False, sharey=True)
    w = 0.8 / len(variants)
    for c, t in enumerate(tests):
        a = ax[0, c]
        for k, v in enumerate(variants):
            a.bar(np.arange(len(keys)) + w * k, [table[v][str(t)][kk] for kk in keys], w, label=v)
        a.axhline(1, color="k", lw=0.8)
        a.set_xticks(np.arange(len(keys)) + 0.4 - w / 2)
        a.set_xticklabels(keys, rotation=40, ha="right", fontsize=8)
        a.set_title(f"Test {t} ({wd.TEST_SEA[t]})", fontsize=9)
        a.grid(alpha=0.3, axis="y")
    ax[0, 0].set_ylabel("pywecsim / measured (std; power: mean)")
    ax[0, -1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(Path(out) / fname, dpi=100)


def main():
    ap = argparse.ArgumentParser(description="Triton 1:20 end-to-end comparison")
    ap.add_argument("--data", default=str(wd.DEFAULT_DATA))
    ap.add_argument("--out", default=str(REPO / "docs/assets/triton_wep"))
    ap.add_argument("--tests", type=int, nargs="+", default=list(TESTS))
    ap.add_argument("--model-variants", nargs="+", default=list(MODEL_VARIANTS))
    ap.add_argument("--headline", default="wp1_oos")
    ap.add_argument("--variants", nargs="*", default=["wp1_disc"], help="sensitivity variants (on --sens-tests only)")
    ap.add_argument("--sens-tests", type=int, nargs="+", default=[15, 19])
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--dx0", type=float, default=None)
    ap.add_argument("--dx0-json", default=None,
                    help="take the per-sea dx0 from a previous comparison.json (keeps the phase offset of the "
                         "original model fixed for every model version)")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    window = pto20.WINDOW
    sea = {t: wd.TEST_SEA[t] for t in set(a.tests) | set(a.sens_tests)}
    if a.dx0_json:
        prev = json.loads(Path(a.dx0_json).read_text())
        dx0, per = prev["dx0"], prev.get("dx0_per_channel", {})
    elif a.dx0 is None:
        # one dx0 per sea state: the oblique IWS1/IWS4 seas project the (unknown) lateral offset
        # of G6 from the float onto the wave direction, so their effective offset differs
        pilot = [(t, "base", a.data, 0.0, PILOT_WINDOW, "_pilot", a.force) for g in GROUPS.values() for t in g]
        with ProcessPoolExecutor(max_workers=a.jobs) as ex:
            list(ex.map(_job, pilot))
        dx0, per = {}, {}
        for g, tests in GROUPS.items():
            dx0[g], per[g] = identify_dx0(a.data, tests)
        print("identified dx0 =", dx0, per, flush=True)
    else:
        dx0, per = {g: a.dx0 for g in GROUPS}, {}
    # dx0 of the calibration test alone (for the fully out-of-sample variants, ``dx0_calib``)
    pilot = [(t, "base", a.data, 0.0, PILOT_WINDOW, "_pilot", a.force) for t in CALIB.values()]
    with ProcessPoolExecutor(max_workers=a.jobs) as ex:
        list(ex.map(_job, pilot))
    dx0_cal = {g: identify_dx0(a.data, [t])[0] for g, t in CALIB.items()}
    print("dx0 (all tests) =", dx0, " dx0 (calibration test only) =", dx0_cal, flush=True)

    def dx(t, v):
        return (dx0_cal if VARIANTS[v].get("dx0_calib") else dx0)[sea[t]]

    mv = list(dict.fromkeys(a.model_variants + [a.headline]))
    jobs = [(t, v, a.data, dx(t, v), window, "", a.force) for v in mv for t in a.tests]
    jobs += [(t, v, a.data, dx(t, v), window, "", a.force) for v in a.variants if v not in mv for t in a.sens_tests]
    with ProcessPoolExecutor(max_workers=a.jobs) as ex:
        for pth in ex.map(_job, jobs):
            print("done", pth, flush=True)
    results, series = {v: {} for v in mv}, {}
    for v in mv:
        for t in a.tests:
            res, ser = compare_run(t, v, a.data)
            results[v][str(t)] = res
            if v == a.headline:
                series[t] = ser
    sens = {v: {str(t): compare_run(t, v, a.data)[0] for t in a.sens_tests} for v in a.variants if v not in mv}
    rep = repeatability(a.data, window)
    figures(series, results[a.headline], rep, out)
    table = variant_table(results, mv, a.tests)
    before_after_figure(table, mv, [t for t in (15, 4, 19) if t in a.tests] or a.tests[:3], out)
    payload = dict(dx0=dx0, dx0_calibration_test=dx0_cal, dx0_per_channel=per, window=list(window), headline=a.headline, runs=results[a.headline],
                   variants=results, variant_table=table, repeatability=rep,
                   sensitivity=dict(tests=a.sens_tests, variants=sens),
                   definitions={k: str(v) for k, v in VARIANTS.items()})
    (out / "comparison.json").write_text(json.dumps(payload, separators=(",", ":")))  # compact: ~40 % smaller
    for v in mv:
        for t in a.tests:
            d = table[v][str(t)]
            print(f"{v:9s} T{t}", {k: round(d[k], 3) for k in list(KEY_CHANNELS) + ["power", "max_tension_bow",
                                                                                 "endstop_events_sim"]})


if __name__ == "__main__":
    main()
