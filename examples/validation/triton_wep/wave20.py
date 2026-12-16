"""Wave-gauge layout and incident-wave reconstruction for the Triton 1:20 MASK runs.

The MHKDR 200 documents do not give the positions of the 15 wave gauges (OSSI-01..15).  The
layout is therefore recovered from the data:

* coherence: the gauges form three 5-gauge clusters, G1-5, G6-10 and G11-15.  Only G6-10 is
  coherent with the float motion (gamma^2 ~ 0.93-0.98 at 0.35-0.7 Hz); the other two clusters
  are tens of metres away (wave arrival 26 s and 16 s earlier) and their coherence with G6-10
  is 0.01-0.6, so linear propagation from them to the device is not usable;
* along-wave offsets inside each cluster: the cross-spectral phase between two gauges of a
  long-crested sea is -k(f) dx; dx is fitted over the energetic band (grid search, coherence-
  weighted).  The 0 deg sea (IWS2) gives dx, the +10 / -10 deg seas (IWS1 / IWS4) give
  dx cos(b) + dy sin(b) and hence the lateral offsets (sign convention of b not documented);
* G6 propagated to G10 / G8 over-predicts their wave height by 5-17 % in every run (G7, G9:
  within 3 %); whether this is the float's lee or a basin-scale pattern is not resolved (the
  oblique-sea offsets below suggest the cluster is ~19 m to the side of the float).

Incident wave at the device: G6, the most up-wave gauge of the device cluster, propagated
linearly by dx_dev = dx0 - xbar_NP, where xbar_NP is the run's mean NaturalPoint position along
the wave axis (the moorings were reset after Test 13/14, moving the float 0.15-0.39 m) and dx0
(G6 -> NaturalPoint origin) is identified in ``compare20.py`` from the phases of the float
response, per sea state (IWS2: -1.49 m; the oblique IWS1 / IWS4 seas give -4.69 / +2.15 m,
symmetric about IWS2, which with the nominal +-10 deg headings puts G6 about 19 m to the side
of the float); amplitudes are not affected by dx_dev.  The logged gauge signals are positive
downwards (``wep20_data``).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import triton_common as tc  # noqa: E402
import wep20_data as wd  # noqa: E402

CLUSTERS = {"G1-5": (0, 1, 2, 3, 4), "G6-10": (5, 6, 7, 8, 9), "G11-15": (10, 11, 12, 13, 14)}
SRC = 5                         # G6
BANDS = {"IWS1": (0.4, 0.9), "IWS2": (0.3, 0.75), "IWS4": (0.25, 0.6)}
HEADING = {"IWS1": 10.0, "IWS2": 0.0, "IWS4": -10.0}


def _cross(e1, e2, dt, nps=4096):
    from scipy.signal import csd, welch
    f, C = csd(e1 - e1.mean(), e2 - e2.mean(), fs=1 / dt, nperseg=nps)
    f, P1 = welch(e1 - e1.mean(), fs=1 / dt, nperseg=nps)
    f, P2 = welch(e2 - e2.mean(), fs=1 / dt, nperseg=nps)
    return f, C, P1, P2


def phase_offset(e1, e2, dt, band, h=wd.DEPTH, nps=4096, span=5.0):
    """Down-wave offset dx of gauge 2 relative to gauge 1 from the cross-spectral phase
    (coherence- and energy-weighted grid search over |dx| <= span)."""
    f, C, P1, P2 = _cross(e1, e2, dt, nps)
    coh = np.abs(C) ** 2 / (P1 * P2)
    m = (f > band[0]) & (f < band[1])
    k = tc.wavenumber(2 * np.pi * f[m], h)
    ph = np.angle(C[m])
    wts = coh[m] * P1[m]
    dxs = np.linspace(-span, span, int(400 * span) + 1)
    cost = np.array([np.sum(wts * (1 - np.cos(ph + k * d))) for d in dxs])
    return float(dxs[np.argmin(cost)]), float(np.mean(coh[m]))


def layout(runs, window):
    """Along-wave offsets inside each cluster per run, and the lateral offsets from the
    oblique seas."""
    out = {"per_run": {}, "clusters": {}}
    for t, r in runs.items():
        w = r.window(*window)
        e = r.eta[w]
        band = BANDS[r.sea]
        out["per_run"][str(t)] = {"sea": r.sea, "Hm0": (4 * e.std(0)).tolist(),
                                  **{c: [phase_offset(e[:, g[0]], e[:, gg], r.dt, band)[0] for gg in g]
                                     for c, g in CLUSTERS.items()}}
    for c in CLUSTERS:
        along = {s: np.mean([v[c] for v in out["per_run"].values() if v["sea"] == s], axis=0)
                 for s in ("IWS1", "IWS2", "IWS4")}
        dx = along["IWS2"]
        b = np.deg2rad(10.0)
        dy_p = (along["IWS1"] - dx * np.cos(b)) / np.sin(b)
        dy_m = (along["IWS4"] - dx * np.cos(b)) / np.sin(-b)
        out["clusters"][c] = dict(dx=dx.tolist(), dy_from_IWS1=dy_p.tolist(), dy_from_IWS4=dy_m.tolist(),
                                  dy=(0.5 * (dy_p + dy_m)).tolist())
    return out


def incident(run, t0, t1, dx, src=SRC, fmax=2.0):
    """Incident elevation at the device over [t0, t1): gauge ``src`` propagated by ``dx``."""
    w = run.window(t0, t1)
    e, f, E = tc.propagate(run.eta[w, src], run.dt, dx, wd.DEPTH, fmax=fmax)
    return run.t[w], e, f, E


def np_mean_x(run, t0, t1, lag=None):
    """Mean NaturalPoint position along the wave axis (x_NP, bow/up-wave positive) in [t0, t1)."""
    lag = np_lag(run) if lag is None else lag
    tt = run.np_t - run.np_t[0] + lag
    ok = np.isfinite(run.np_pose[:, 0]) & (tt >= t0) & (tt < t1)
    return float(np.mean(run.np_pose[ok, 0]))


def np_lag(run):
    """Clock offset [s] of the NaturalPoint export: LabVIEW time = CSV time - first frame + lag,
    from the cross-correlation of the CSV x position with the NP-X analog channel logged by
    LabVIEW (correlation 0.997)."""
    from scipy.signal import correlate
    tt = run.np_t - run.np_t[0]
    ok = np.isfinite(run.np_pose[:, 0])
    s = np.interp(run.t, tt[ok], run.np_pose[ok, 0])
    a = run.raw["np_xy"][:, 0]
    a0, s0 = a - a.mean(), s - s.mean()
    c = correlate(a0, s0, mode="full", method="fft")
    i = int(np.argmax(c)) - (a0.size - 1)
    return float(i * run.dt)


def check_run(run, window):
    """Gauge-to-gauge prediction checks with the fitted offsets and the wave statistics."""
    w = run.window(*window)
    e = run.eta[w]
    band = BANDS[run.sea]
    res = {"stats": {}, "pred": {}}
    for g in (2, 5, 8, 10):
        res["stats"][f"G{g + 1}"] = tc.spectral_stats(e[:, g], run.dt, fmin=0.15, fmax=2.0)
    for name, src, dst in (("G6->G7", 5, 6), ("G6->G9", 5, 8), ("G6->G8", 5, 7), ("G6->G10", 5, 9),
                           ("G11->G12", 10, 11), ("G11->G15", 10, 14), ("G11->G6", 10, 5)):
        dx, coh = phase_offset(e[:, src], e[:, dst], run.dt, band, span=5.0 if src != 10 or dst != 5 else 30.0)
        p, _, _ = tc.propagate(e[:, src], run.dt, dx, wd.DEPTH)
        pr, me = p - p.mean(), e[:, dst] - e[:, dst].mean()
        res["pred"][name] = dict(dx=dx, coh=coh, corr=float(np.corrcoef(pr, me)[0, 1]),
                                 std_ratio=float(pr.std() / me.std()),
                                 nrmse=float(np.sqrt(np.mean((pr - me) ** 2)) / me.std()))
    res["np_lag"] = np_lag(run)
    res["np_mean_x"] = np_mean_x(run, *window, lag=res["np_lag"])
    return res


def figure(runs, lay, checks, window, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.signal import coherence
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
    r = runs[15]
    w = r.window(*window)
    e = r.eta[w]
    M = np.zeros((15, 15))
    for i in range(15):
        for j in range(15):
            f, c = coherence(e[:, i], e[:, j], fs=50, nperseg=4096)
            m = (f > 0.3) & (f < 0.75)
            M[i, j] = c[m].mean()
    im = ax[0].imshow(M, vmin=0, vmax=1, cmap="viridis")
    ax[0].set_xticks(range(15))
    ax[0].set_xticklabels([f"{i + 1}" for i in range(15)], fontsize=7)
    ax[0].set_yticks(range(15))
    ax[0].set_yticklabels([f"G{i + 1}" for i in range(15)], fontsize=7)
    ax[0].set_title("Test 15: mean coherence 0.3-0.75 Hz")
    plt.colorbar(im, ax=ax[0], fraction=0.046)
    c = lay["clusters"]["G6-10"]
    ax[1].scatter(c["dy"], c["dx"], c="C0")
    for i, (yy, xx) in enumerate(zip(c["dy"], c["dx"])):
        ax[1].annotate(f"G{6 + i}", (yy, xx), fontsize=9, xytext=(4, 4), textcoords="offset points")
    c2 = lay["clusters"]["G11-15"]
    ax[1].scatter(c2["dy"], np.asarray(c2["dx"]) - 3.0, c="C1", marker="s")
    for i, (yy, xx) in enumerate(zip(c2["dy"], c2["dx"])):
        ax[1].annotate(f"G{11 + i}", (yy, xx - 3.0), fontsize=8, xytext=(4, 4), textcoords="offset points")
    ax[1].set(xlabel="lateral offset dy [m] (sign convention unknown)", ylabel="down-wave offset dx [m]",
              title="cluster shapes from the data (G11-15 drawn 3 m up-wave)")
    ax[1].invert_yaxis()
    ax[1].set_aspect("equal")
    t = r.t[w]
    m = (t > 800) & (t < 830)
    p, _, _ = tc.propagate(e[:, 5], r.dt, checks["15"]["pred"]["G6->G7"]["dx"], wd.DEPTH)
    ax[2].plot(t[m], e[m, 6] * 100, "k", lw=1.2, label="G7 measured")
    ax[2].plot(t[m], p[m] * 100, "r--", lw=1, label="G6 propagated to G7")
    pr = checks["15"]["pred"]["G6->G7"]
    ax[2].set(xlabel="t [s]", ylabel="eta [cm]", title=f"Test 15: G6 -> G7 corr {pr['corr']:.3f}, NRMSE {pr['nrmse']:.2f}")
    ax[2].legend(fontsize=8)
    for a in ax[1:]:
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(Path(out) / "wave_reconstruction.png", dpi=105)


def main():
    import pto20
    ap = argparse.ArgumentParser(description="Triton 1:20 gauge layout and wave checks")
    ap.add_argument("--data", default=str(wd.DEFAULT_DATA))
    ap.add_argument("--out", default=str(HERE.parents[2] / "docs/assets/triton_wep"))
    a = ap.parse_args()
    runs = {t: wd.load_run(t, a.data) for t in pto20.TESTS}
    lay = layout(runs, pto20.WINDOW)
    checks = {str(t): check_run(r, pto20.WINDOW) for t, r in runs.items()}
    figure(runs, lay, checks, pto20.WINDOW, a.out)
    Path(a.out, "wave_reconstruction.json").write_text(json.dumps(dict(layout=lay, checks=checks), indent=1))
    for c, v in lay["clusters"].items():
        print(c, "dx", np.round(v["dx"], 3), "dy", np.round(v["dy"], 2))
    for t, c in checks.items():
        print(t, {k: round(v["Hm0"], 4) for k, v in c["stats"].items()}, {k: (round(v["corr"], 3), round(v["std_ratio"], 3))
              for k, v in c["pred"].items()}, "lag", c["np_lag"], "xNP", round(c["np_mean_x"], 3))


if __name__ == "__main__":
    main()
