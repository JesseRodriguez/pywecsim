"""PTO identification for the Triton 1:20 model from the MASK data alone (no hydrodynamics).

Each tether wraps once around a sheave (D = 118.95 mm).  A Kinetrol T-CRD rotary oil damper sits
on the sheave axle (torque arm 176.3 mm with a load cell, logged as torque), and an air spring
acts through a sprocket/chain (pitch D = 72.90 mm) and a lever (586.46 mm to the chain, 338.07 mm
to the cylinder), so the spring load cell reads RATIO = (118.95/72.90)(586.46/338.07) = 2.83 x
the tether-equivalent spring force (test plan Table 1).  The per-run damper dial, air volume
and tether length were not logged, so every run is identified separately, at the tether:

* spring:  F_s = F0 + k s                       (s = payout = r_sheave theta; spring cell / RATIO)
* damper:  power law F_d = C sign(v)|v|^n (used), linear F_d = c v, Carreau-type
            F_d = c0 v (1 + (|v|/vc)^2)^((n-1)/2)      (torque / r_sheave, v = r_sheave omega)
* balance: tether tension at the heave plate ~ F_s + F_d (residual = fairlead/sheave friction,
           PTO inertia, load-cell offsets)
* friction and inertia: residual = offset + m a + c_v v + F_c tanh(v / v_eps), per run and PTO
           (``wecsim.pto.identify_friction_inertia``; a = Savitzky-Golay derivative of v)
* static:  still-water tether tensions (first 25 s, before the waves arrive)
* end stops: air-cylinder bottoming at |theta| ~ 121 deg (spot checks), i.e. 125 mm payout

Encoder 1 counts the other way round (its spring force falls with angle); it is sign-corrected,
as is torque 1.  Tests 3-4 (encoder 3), 14 (encoder 1) and 24+ (encoder 2) have encoder faults.
Writes ``pto_identification.json`` and ``pto_identification.png`` to ``--out``.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import curve_fit
from scipy.signal import savgol_filter

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import triton_common as tc  # noqa: E402
import wep20_data as wd  # noqa: E402
from wecsim.pto import identify_friction_inertia  # noqa: E402

RATIO = (118.95 / 72.90) * (586.46 / 338.07)
SIGN = np.array([-1.0, 1.0, 1.0])            # encoder/torque 1 counts the other way
THETA_STOP = np.deg2rad(121.0)
TESTS = (1, 6, 15, 16, 4, 17, 8, 19)
PTO_NAMES = ("bow", "port", "stbd")
T_STILL = 25.0                               # still-water segment before the waves arrive
WINDOW = (250.0, 1750.0)                     # analysis window [s] (waves 28-1828 s at the paddle)


def tether_signals(r):
    """Sign-corrected tether-level PTO signals of a run (all (N, 3))."""
    th = r.theta * SIGN
    th = th - th[r.t < T_STILL].mean(0)
    om = savgol_filter(th, 9, 2, deriv=1, delta=r.dt, axis=0)
    tau = (r.torque - r.torque[r.t < T_STILL].mean(0)) * SIGN
    R = wd.R_SHEAVE
    acc = savgol_filter(th, 9, 2, deriv=2, delta=r.dt, axis=0)
    return dict(theta=th, s=R * th, v=R * om, a=R * acc, F_d=tau / R, F_s=r.F_spring / RATIO, T=r.F_tether, tau=tau,
                omega=om)


def fit_run(r, window=WINDOW):
    sig = tether_signals(r)
    w = r.window(*window)
    still = r.t < T_STILL
    out = {"test": r.test, "spot": r.spot, "sea": r.sea, "window": list(window), "pto": {}}
    for j, nm in enumerate(PTO_NAMES):
        v, Fd, s, Fs, T = (sig[k][w, j] for k in ("v", "F_d", "s", "F_s", "T"))
        e0 = float(np.std(Fd))
        st = lambda pred: dict(rms=float(np.sqrt(np.mean((Fd - pred) ** 2))),  # noqa: E731
                               r2=float(1 - np.mean((Fd - pred) ** 2) / e0 ** 2))
        c = float(np.sum(v * Fd) / np.sum(v * v))
        pp, _ = curve_fit(tc.power_law, v, Fd, p0=(c, 0.9), bounds=([1.0, 0.3], [1e5, 1.5]))
        try:
            cc, _ = curve_fit(tc.carreau, v, Fd, p0=(1.2 * c, 0.05, 0.8), bounds=([1.0, 1e-3, 0.2], [1e5, 1.0, 1.5]))
            car = dict(c0=float(cc[0]), vc=float(cc[1]), n=float(cc[2]), **st(tc.carreau(v, *cc)))
        except RuntimeError:
            car = None
        k, F0s = np.polyfit(s, Fs, 1)
        res = T - Fs - Fd
        fric = identify_friction_inertia(res, v, sig["a"][w, j])
        out["pto"][nm] = dict(
            damper=dict(linear=dict(c=c, c_rot=c * wd.R_SHEAVE ** 2, **st(c * v)),
                        power=dict(C=float(pp[0]), n=float(pp[1]), **st(tc.power_law(v, *pp))),
                        carreau=car),
            spring=dict(k=float(k), F0=float(F0s), k_rot_cell=float(k * RATIO * wd.R_SHEAVE),
                        rms=float(np.std(Fs - (F0s + k * s)))),
            static_tether=float(r.F_tether[still, j].mean()),
            static_spring_tether=float(sig["F_s"][still, j].mean()),
            balance_residual=dict(mean=float(res.mean()), std=float(res.std()), tether_std=float(T.std())),
            friction=fric,
            payout=dict(std=float(s.std()), min=float(s.min()), max=float(s.max())),
            theta_deg=dict(min=float(np.rad2deg(sig["theta"][w, j].min())), max=float(np.rad2deg(sig["theta"][w, j].max()))),
            endstop_samples=int(np.sum(np.abs(sig["theta"][w, j]) > np.deg2rad(115.0))),
            power_mean=float(np.mean(sig["tau"][w, j] * sig["omega"][w, j])))
    out["power_total"] = float(sum(out["pto"][n]["power_mean"] for n in PTO_NAMES))
    out["official_power"] = wd.OFFICIAL_POWER.get(r.test)
    out["static_total_tether"] = float(sum(out["pto"][n]["static_tether"] for n in PTO_NAMES))
    out["static_mooring"] = r.moor[still].mean(0).tolist()
    return out


def figure(res, runs, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 4, figsize=(18, 4.3))
    r = runs[15]
    sig = tether_signals(r)
    w = r.window(*WINDOW)
    for j, nm in enumerate(PTO_NAMES):
        v, Fd = sig["v"][w, j], sig["F_d"][w, j]
        bins = np.linspace(-0.2, 0.2, 41)
        idx = np.digitize(v, bins)
        vb = np.array([v[idx == i].mean() for i in range(1, len(bins)) if np.sum(idx == i) > 50])
        Fb = np.array([Fd[idx == i].mean() for i in range(1, len(bins)) if np.sum(idx == i) > 50])
        ax[0].plot(vb, Fb, "o", ms=3, color=f"C{j}", label=f"{nm} (binned)")
        pw = res["15"]["pto"][nm]["damper"]["power"]
        vv = np.linspace(-0.2, 0.2, 200)
        ax[0].plot(vv, tc.power_law(vv, pw["C"], pw["n"]), "-", color=f"C{j}", lw=1)
    ax[0].set(xlabel="payout rate v [m/s]", ylabel="damper force at the tether [N]",
              title="Test 15 (IWS2): damper, power-law fits")
    ax[0].legend(fontsize=8)
    for j, nm in enumerate(PTO_NAMES):
        s, Fs = sig["s"][w, j], sig["F_s"][w, j]
        ax[1].plot(s[::20] * 1e3, Fs[::20], ".", ms=1, color=f"C{j}", alpha=0.3)
        sp = res["15"]["pto"][nm]["spring"]
        ss = np.linspace(s.min(), s.max(), 10)
        ax[1].plot(ss * 1e3, sp["F0"] + sp["k"] * ss, "-", color=f"C{j}", label=f"{nm}: k = {sp['k']:.0f} N/m")
    ax[1].set(xlabel="payout s [mm]", ylabel="spring force at the tether [N]", title="Test 15: air springs")
    ax[1].legend(fontsize=8)
    tests = [str(t) for t in TESTS]
    x = np.arange(len(tests))
    for j, nm in enumerate(PTO_NAMES):
        ax[2].bar(x + 0.27 * (j - 1), [res[t]["pto"][nm]["damper"]["linear"]["c_rot"] for t in tests], 0.27, label=nm)
        ax[3].bar(x + 0.27 * (j - 1), [res[t]["pto"][nm]["spring"]["k"] for t in tests], 0.27, label=nm)
    lab = [f"T{t}\n{res[t]['sea']}" for t in tests]
    for a in ax[2:]:
        a.set_xticks(x)
        a.set_xticklabels(lab, fontsize=8)
        a.legend(fontsize=8)
    for cd, dial in zip((0.574, 0.682, 1.024, 1.862), ("0", "44", "78", "100")):
        ax[2].axhline(cd, color="k", lw=0.6, ls=":")
        ax[2].text(len(tests) - 0.5, cd, f"catalogue {dial} %", fontsize=7, va="bottom", ha="right")
    ax[2].set(ylabel="linear damping [N m s/rad]", title="identified damper setting per run")
    ax[3].set(ylabel="spring stiffness at the tether [N/m]", title="identified air-spring stiffness per run")
    for a in ax:
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(Path(out) / "pto_identification.png", dpi=105)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", default=str(wd.DEFAULT_DATA))
    ap.add_argument("--out", default=str(HERE.parents[2] / "docs/assets/triton_wep"))
    a = ap.parse_args()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    runs = {t: wd.load_run(t, a.data) for t in TESTS}
    res = {str(t): fit_run(r) for t, r in runs.items()}
    figure(res, runs, a.out)
    payload = dict(ratio_spring_cell_to_tether=RATIO, r_sheave=wd.R_SHEAVE, sign=SIGN.tolist(), window=list(WINDOW),
                   runs=res)
    Path(a.out, "pto_identification.json").write_text(json.dumps(payload, indent=1))
    for t, rr in res.items():
        print(t, rr["sea"], "P", round(rr["power_total"], 3), "official", rr["official_power"],
              {n: (round(rr["pto"][n]["damper"]["power"]["C"], 1), round(rr["pto"][n]["damper"]["power"]["n"], 3),
                   round(rr["pto"][n]["damper"]["linear"]["c_rot"], 3), round(rr["pto"][n]["spring"]["k"]),
                   round(rr["pto"][n]["static_tether"], 1)) for n in PTO_NAMES})


if __name__ == "__main__":
    main()
