"""PTO identification for the Triton 1:30 model from the tank data alone (no hydrodynamics).

Each tendon PTO (bow, port, starboard) is a sheave (r = 30 mm) driving a Kinetrol S-CRD rotary
oil damper directly and an extension spring through a 2.45:1 chain drive, with a cam end stop at
+-95 deg sheave rotation.  Every element has its own load cell, so the force-displacement and
force-velocity laws can be identified directly, at the tendon:

* spring:   F_s = F0 + k x                      (x = tendon payout = r theta)
* damper:   linear  F_d = c v;  power law  F_d = C sign(v) |v|^n;  viscous + Coulomb
            F_d = c v + F_c sign(v);  shear-thinning (Carreau-type)
            F_d = c0 v (1 + (|v|/v_c)^2)^((n-1)/2) (used in the simulation);  and the power law with a first-order lag
            (tau dF/dt + F = C sign(v)|v|^n, a Maxwell-type fluid/compliance model)
* end stop: F_e = k_e max(|theta| - theta_e, 0)^p
* balance:  F_tether ~= F_s + F_d + F_e  (residual = sheave/chain friction and inertia,
            load-cell offsets)
* friction and inertia: the balance residual is regressed on the payout rate and acceleration,
            residual = offset + m a + c_v v + F_c tanh(v / v_eps)
            (``wecsim.pto.identify_friction_inertia``; a = Savitzky-Golay derivative of v)

Uncertainties are the spread over the three runs and a 10-block bootstrap within each run.
Writes ``pto_identification.json`` and ``pto_identification.png`` to ``--out``.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import curve_fit

import triton_data as td
from scipy.signal import savgol_filter

from wecsim.pto import identify_friction_inertia

TENDONS = ("bow", "port", "stbd")
THETA_STOP = np.deg2rad(95.0)


def power_law(v, C, n):
    return C * np.sign(v) * np.abs(v) ** n


def carreau(v, c0, vc, n):
    """Shear-thinning (Carreau-type) damper: slope c0 at small |v|, ~|v|^n above v ~ vc."""
    return c0 * v * (1 + (np.abs(v) / vc) ** 2) ** ((n - 1) / 2)


def visc_coulomb(v, c, Fc):
    return c * v + Fc * np.sign(v)


def lagged(F_target, dt, tau):
    """First-order lag (tau y' + y = F_target), exact discretisation."""
    a = np.exp(-dt / tau) if tau > 0 else 0.0
    y = np.empty_like(F_target)
    y[0] = F_target[0]
    for i in range(1, y.size):
        y[i] = a * y[i - 1] + (1 - a) * F_target[i]
    return y


def fit_damper(v, F, dt):
    out = {}
    rms0 = float(np.std(F))

    def stats(pred):
        e = F - pred
        return dict(rms=float(np.sqrt(np.mean(e ** 2))), r2=float(1 - np.mean(e ** 2) / rms0 ** 2))

    c = float(np.sum(v * F) / np.sum(v * v))
    out["linear"] = dict(c=c, c_rot=c * td.R_SHEAVE ** 2, **stats(c * v))
    p, cov = curve_fit(power_law, v, F, p0=(200.0, 0.6))
    out["power"] = dict(C=float(p[0]), n=float(p[1]), **stats(power_law(v, *p)))
    cc, _ = curve_fit(carreau, v, F, p0=(1500.0, 0.03, 0.4), bounds=([10, 1e-4, 0], [1e5, 1, 1.5]))
    out["carreau"] = dict(c0=float(cc[0]), vc=float(cc[1]), n=float(cc[2]), **stats(carreau(v, *cc)))
    q, _ = curve_fit(visc_coulomb, v, F, p0=(500.0, 5.0))
    out["visc_coulomb"] = dict(c=float(q[0]), Fc=float(q[1]), **stats(visc_coulomb(v, *q)))
    # power law + lag: scan tau, refit C, n for each
    best = None
    for tau in (0.0, 0.005, 0.01, 0.015, 0.02, 0.03, 0.04, 0.06):
        def model(vv, C, n, _tau=tau):
            return lagged(power_law(vv, C, n), dt, _tau)
        try:
            pp, _ = curve_fit(model, v, F, p0=(p[0], p[1]))
        except RuntimeError:
            continue
        s = stats(model(v, *pp))
        if best is None or s["rms"] < best["rms"]:
            best = dict(C=float(pp[0]), n=float(pp[1]), tau=tau, **s)
    out["power_lag"] = best
    return out


def fit_endstop(theta, Fe):
    """Fit on samples beyond 85 deg where the cam is close to the pad."""
    out = {}
    for side, s in (("upper", 1.0), ("lower", -1.0)):
        th = s * theta
        m = th > np.deg2rad(85.0)
        hits = Fe[m] > 2.0
        if hits.sum() < 20:
            out[side] = dict(n_samples_beyond_85deg=int(m.sum()), n_contact=int(hits.sum()))
            continue

        def law(x, k, th0, p):
            return k * np.clip(x - th0, 0, None) ** p

        pp, _ = curve_fit(law, th[m], Fe[m], p0=(500.0, THETA_STOP, 1.5),
                          bounds=([1.0, np.deg2rad(85), 1.0], [1e6, np.deg2rad(105), 3.0]))
        e = Fe[m] - law(th[m], *pp)
        out[side] = dict(k=float(pp[0]), theta0_deg=float(np.rad2deg(pp[1])), p=float(pp[2]),
                         rms=float(np.sqrt(np.mean(e ** 2))), n_contact=int(hits.sum()))
    return out


def events(mask, t, min_gap=0.2):
    """Number of contiguous events in a boolean series (gaps < min_gap merged)."""
    idx = np.nonzero(mask)[0]
    if idx.size == 0:
        return 0
    gaps = np.diff(t[idx]) > min_gap
    return int(1 + gaps.sum())


def identify(names, data):
    res = {"runs": {}}
    for name in names:
        r = td.load_run(name, data)
        t0, t1 = td.analysis_window(r)
        w = r.window(t0, t1)
        dur = t1 - t0
        rr = {"window": [t0, t1], "tendons": {}}
        for j, tn in enumerate(TENDONS):
            x, v = r.x_pto[w, j], r.v_pto[w, j]
            Fs, Fd, Fe, T = r.F_spring[w, j], r.F_damper[w, j], r.F_endstop[w, j], r.F_tether[w, j]
            k, F0 = np.polyfit(x, Fs, 1)
            # block bootstrap of k and the power-law damper
            nb = 10
            blocks = np.array_split(np.arange(x.size), nb)
            rng = np.random.default_rng(1)
            kb, Cb, nbs = [], [], []
            for _ in range(40):
                sel = np.concatenate([blocks[i] for i in rng.integers(0, nb, nb)])
                kb.append(np.polyfit(x[sel], Fs[sel], 1)[0])
                pp, _ = curve_fit(power_law, v[sel], Fd[sel], p0=(200, 0.6))
                Cb.append(pp[0]); nbs.append(pp[1])
            dmp = fit_damper(v, Fd, r.dt)
            bal = T - (Fs + Fd + Fe)
            acc = savgol_filter(r.v_pto[:, j], 11, 2, deriv=1, delta=r.dt)[w]
            fric = identify_friction_inertia(bal, v, acc)
            rr["tendons"][tn] = dict(
                spring=dict(k=float(k), F0=float(F0), k_boot_std=float(np.std(kb)),
                            rms=float(np.std(Fs - (F0 + k * x)))),
                damper=dmp,
                damper_power_boot_std=dict(C=float(np.std(Cb)), n=float(np.std(nbs))),
                endstop=fit_endstop(r.theta[w, j], Fe),
                balance=dict(mean=float(bal.mean()), std=float(bal.std()),
                             rel_std=float(bal.std() / T.std())),
                friction=fric,
                stats=dict(x_std=float(x.std()), x_min=float(x.min()), x_max=float(x.max()),
                           v_std=float(v.std()), T_mean=float(T.mean()), T_std=float(T.std()),
                           T_min=float(T.min()), T_max=float(T.max()),
                           endstop_events=events(Fe > 2.0, r.t[w]),
                           endstop_time_frac=float(np.mean(Fe > 2.0)),
                           slack_events=events(T < 5.0, r.t[w]),
                           slack_time_frac=float(np.mean(T < 5.0)),
                           theta_beyond_95deg_frac=float(np.mean(np.abs(r.theta[w, j]) > THETA_STOP)),
                           duration=float(dur)),
            )
        res["runs"][name] = rr
    # pooled summary
    summ = {}
    for tn in TENDONS:
        ks = [res["runs"][n]["tendons"][tn]["spring"]["k"] for n in names]
        F0 = [res["runs"][n]["tendons"][tn]["spring"]["F0"] for n in names]
        C = [res["runs"][n]["tendons"][tn]["damper"]["power"]["C"] for n in names]
        nn = [res["runs"][n]["tendons"][tn]["damper"]["power"]["n"] for n in names]
        cl = [res["runs"][n]["tendons"][tn]["damper"]["linear"]["c"] for n in names]
        summ[tn] = dict(k=float(np.mean(ks)), k_std=float(np.std(ks)), F0=float(np.mean(F0)),
                        F0_std=float(np.std(F0)), C=float(np.mean(C)), C_std=float(np.std(C)),
                        n=float(np.mean(nn)), n_std=float(np.std(nn)),
                        c_linear=float(np.mean(cl)), c_linear_std=float(np.std(cl)),
                        c_linear_rot=float(np.mean(cl) * td.R_SHEAVE ** 2))
    # Carreau damper pooled over the three runs, per tendon (the law used in the simulation)
    for j, tn in enumerate(TENDONS):
        vv, FF = [], []
        for name in names:
            r = td.load_run(name, data)
            t0, t1 = td.analysis_window(r)
            w = r.window(t0, t1)
            vv.append(r.v_pto[w, j]); FF.append(r.F_damper[w, j])
        vv, FF = np.concatenate(vv), np.concatenate(FF)
        cc, cov = curve_fit(carreau, vv, FF, p0=(1500.0, 0.03, 0.4), bounds=([10, 1e-4, 0], [1e5, 1, 1.5]))
        e = FF - carreau(vv, *cc)
        runs_c = [res["runs"][n]["tendons"][tn]["damper"]["carreau"] for n in names]
        summ[tn]["carreau_pooled"] = dict(
            c0=float(cc[0]), vc=float(cc[1]), n=float(cc[2]), rms=float(np.sqrt(np.mean(e ** 2))),
            run_spread=dict(c0=float(np.std([q["c0"] for q in runs_c])), vc=float(np.std([q["vc"] for q in runs_c])),
                            n=float(np.std([q["n"] for q in runs_c]))))
    # friction + inertia pooled over the three runs, per tendon (used in the simulation)
    for j, tn in enumerate(TENDONS):
        rr_, vv, aa = [], [], []
        for name in names:
            r = td.load_run(name, data)
            t0, t1 = td.analysis_window(r)
            w = r.window(t0, t1)
            rr_.append((r.F_tether - r.F_spring - r.F_damper - r.F_endstop)[w, j])
            vv.append(r.v_pto[w, j])
            aa.append(savgol_filter(r.v_pto[:, j], 11, 2, deriv=1, delta=r.dt)[w])
        fp = identify_friction_inertia(np.concatenate(rr_), np.concatenate(vv), np.concatenate(aa))
        runs_f = [res["runs"][n]["tendons"][tn]["friction"] for n in names]
        fp["run_spread"] = {k: float(np.std([q[k] for q in runs_f])) for k in ("m", "c_v", "Fc", "offset")}
        summ[tn]["friction_pooled"] = fp
    # end stop: pool all contact samples of all runs (only the bow tendon, upper side, hits)
    th_all, fe_all = [], []
    for name in names:
        r = td.load_run(name, data)
        t0, t1 = td.analysis_window(r)
        w = r.window(t0, t1)
        th_all.append(r.theta[w, 0]); fe_all.append(r.F_endstop[w, 0])
    summ["endstop_bow_pooled"] = fit_endstop(np.concatenate(th_all), np.concatenate(fe_all))
    res["summary"] = summ
    return res


def figure(res, names, data, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 3, figsize=(14, 8))
    cols = {"WT16": "C0", "WT17": "C1", "WT18": "C2"}
    vv = np.linspace(-0.35, 0.35, 400)
    for name in names:
        r = td.load_run(name, data)
        t0, t1 = res["runs"][name]["window"]
        w = r.window(t0, t1)
        j = 0
        ax[0, 0].plot(r.x_pto[w, j][::7] * 1e3, r.F_spring[w, j][::7], ",", color=cols[name], alpha=0.4)
        ax[0, 1].plot(r.v_pto[w, j][::3], r.F_damper[w, j][::3], ",", color=cols[name], alpha=0.4)
        ax[0, 2].plot(np.rad2deg(r.theta[w, j]), r.F_endstop[w, j], ",", color=cols[name], alpha=0.6)
        for jj in range(3):
            ax[1, 0].plot((r.F_spring + r.F_damper + r.F_endstop)[w, jj][::11], r.F_tether[w, jj][::11],
                          ",", color=cols[name], alpha=0.3)
        ax[1, 1].plot(r.v_pto[w, 1][::3], r.F_damper[w, 1][::3], ",", color=cols[name], alpha=0.4)
    s = res["summary"]["bow"]
    ax[0, 1].plot(vv, power_law(vv, s["C"], s["n"]), "k", lw=1.5,
                  label=f"power law C={s['C']:.0f}, n={s['n']:.2f}")
    cp = s["carreau_pooled"]
    ax[0, 1].plot(vv, carreau(vv, cp["c0"], cp["vc"], cp["n"]), "m", lw=1.5,
                  label=f"Carreau c0={cp['c0']:.0f}, vc={cp['vc']:.3f}, n={cp['n']:.2f}")
    ax[0, 1].plot(vv, s["c_linear"] * vv, "k--", lw=1, label=f"best linear c={s['c_linear']:.0f} N s/m")
    ax[0, 1].plot(vv, 0.345 / td.R_SHEAVE ** 2 * vv, "r:", lw=1, label="D10 nominal 0.345 N m s/rad")
    sp = res["summary"]["port"]
    ax[1, 1].plot(vv, power_law(vv, sp["C"], sp["n"]), "k", lw=1.5, label=f"power C={sp['C']:.0f}, n={sp['n']:.2f}")
    cq = sp["carreau_pooled"]
    ax[1, 1].plot(vv, carreau(vv, cq["c0"], cq["vc"], cq["n"]), "m", lw=1.5,
                  label=f"Carreau c0={cq['c0']:.0f}, vc={cq['vc']:.3f}, n={cq['n']:.2f}")
    ax[0, 0].set(xlabel="bow payout x [mm]", ylabel="spring force at tendon [N]",
                 title=f"spring: k = {s['k']:.0f} N/m, F0 = {s['F0']:.0f} N")
    ax[0, 1].set(xlabel="bow payout rate [m/s]", ylabel="damper force at tendon [N]", title="bow damper",
                 xlim=(-0.2, 0.35))
    ax[0, 1].legend(fontsize=8)
    es = res["summary"]["endstop_bow_pooled"].get("upper", {})
    th = np.linspace(85, 105, 100)
    if "k" in es:
        ax[0, 2].plot(th, es["k"] * np.clip(np.deg2rad(th) - np.deg2rad(es["theta0_deg"]), 0, None) ** es["p"],
                      "k", label=f"k={es['k']:.0f}, th0={es['theta0_deg']:.1f} deg, p={es['p']:.2f}")
        ax[0, 2].legend(fontsize=8)
    ax[0, 2].set(xlabel="bow sheave angle [deg]", ylabel="end-stop force at tendon [N]",
                 title="bow end stop", xlim=(60, 110))
    lim = [0, 320]
    ax[1, 0].plot(lim, lim, "k", lw=0.8)
    ax[1, 0].set(xlabel="spring + damper + end stop [N]", ylabel="tendon load cell [N]",
                 title="force balance, all tendons")
    ax[1, 1].set(xlabel="port payout rate [m/s]", ylabel="damper force [N]", title="port damper", xlim=(-0.2, 0.2))
    ax[1, 1].legend(fontsize=8)
    # model comparison bars
    labels = ["linear", "visc_coulomb", "power", "power_lag", "carreau"]
    for k_, name in enumerate(names):
        rms = [np.mean([res["runs"][name]["tendons"][tn]["damper"][lab]["rms"] for tn in TENDONS]) for lab in labels]
        ax[1, 2].bar(np.arange(5) + 0.25 * k_, rms, 0.25, color=cols[name], label=name)
    ax[1, 2].set_xticks(np.arange(5) + 0.25)
    ax[1, 2].set_xticklabels(["linear", "visc.+\nCoulomb", "power\nlaw", "power\n+ lag", "Carreau"], fontsize=8)
    ax[1, 2].set(ylabel="RMS residual [N] (mean of 3 tendons)", title="damper model residuals")
    ax[1, 2].legend(fontsize=8)
    for a in ax.flat:
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(Path(out) / "pto_identification.png", dpi=110)


def main():
    ap = argparse.ArgumentParser(description="Triton PTO identification")
    ap.add_argument("--data", default=str(td.DEFAULT_DATA))
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[3] / "docs/assets/triton"))
    a = ap.parse_args()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    res = identify(td.RUNS, a.data)
    with open(Path(a.out) / "pto_identification.json", "w") as f:
        json.dump(res, f, indent=1)
    figure(res, td.RUNS, a.data, a.out)
    for tn in TENDONS:
        print(tn, res["summary"][tn])
        f = res["summary"][tn]["friction_pooled"]
        print("   friction/inertia (pooled):", {k: round(f[k], 3) for k in ("offset", "m", "c_v", "Fc", "v_eps", "rms_before", "rms")})
    print("end stop (bow, pooled):", res["summary"]["endstop_bow_pooled"])
    for n in td.RUNS:
        for tn in TENDONS:
            d = res["runs"][n]["tendons"][tn]
            print(n, tn, {k: round(d["damper"][k]["rms"], 2) for k in d["damper"]},
                  "lag tau", d["damper"]["power_lag"]["tau"], "stats", {k: round(v, 4) for k, v in d["stats"].items()})


if __name__ == "__main__":
    main()
