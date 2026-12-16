"""Incident-wave reconstruction at the Triton position from the up-wave gauges.

Linear propagation in constant depth h = 2.7 m: every Fourier component of a gauge record
eta_g(t) = sum A_j cos(w_j t + phi_j) is shifted to x_WEC by phi_j -> phi_j - k_j (x_WEC - x_g),
k_j from w^2 = g k tanh(k h).  The check is the same operator applied WG1 -> WG2 (3.7 m), where
both records are measured; WG3 sits at the WEC's x but 1.38 m to the side, so it also contains the
waves radiated and scattered by the model (indicative only).

A two-gauge (Goda & Suzuki 1976) incident/reflected split of WG1/WG2 estimates the reflection
from the passive beach (and from the model itself, which also radiates up-wave) in the frequency
bins where it is well conditioned (|sin(k dx)| > 0.3); it is reported, not used.

``reconstruct(run, t0, t1, src=...)`` returns (time, eta_at_WEC, freq, complex amplitudes) over
the analysis window; the components are what the pywecsim ``spectrumImport`` file is built from.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import triton_data as td

G = 9.81


def wavenumber(w, h=td.DEPTH, g=G):
    w = np.atleast_1d(np.asarray(w, float))
    k = np.where(w > 0, w * w / g, 0.0)
    for _ in range(60):
        k = np.where(w > 0, k - (g * k * np.tanh(k * h) - w * w) /
                     (g * np.tanh(k * h) + g * k * h / np.cosh(k * h) ** 2 + 1e-30), 0.0)
    return k


def propagate(eta, dt, dx, fmax=2.5, h=td.DEPTH):
    """Propagate a record by dx (m, positive down-wave) with linear dispersion; components
    above fmax are dropped.  The record is treated as periodic (use a window with tapered/
    matched ends or accept the small wrap-around error)."""
    n = eta.size
    E = np.fft.rfft(eta - eta.mean())
    f = np.fft.rfftfreq(n, dt)
    k = wavenumber(2 * np.pi * f, h)
    E2 = E * np.exp(-1j * k * dx)
    E2[f > fmax] = 0
    E2[0] = 0
    return np.fft.irfft(E2, n) + eta.mean(), f, E2


def spectrum(x, dt, nseg=16):
    from scipy.signal import welch
    n = len(x)
    f, S = welch(x - np.mean(x), fs=1 / dt, nperseg=max(256, n // nseg))
    return f, S


def spectral_stats(x, dt, fmin=0.15, fmax=2.0):
    f, S = spectrum(x, dt)
    m = (f >= fmin) & (f <= fmax)
    m0 = np.trapezoid(S[m], f[m])
    m1 = np.trapezoid(S[m] * f[m], f[m])
    mm1 = np.trapezoid(S[m] / f[m], f[m])
    return dict(Hm0=float(4 * np.sqrt(m0)), Tp=float(1 / f[m][np.argmax(S[m])]),
                Te=float(mm1 / m0), Tm01=float(m0 / m1))


def goda_suzuki(e1, e2, dt, dx, h=td.DEPTH):
    """Incident/reflected amplitude spectra from two gauges dx apart (Goda & Suzuki 1976)."""
    n = e1.size
    A1 = np.fft.rfft(e1 - e1.mean())
    A2 = np.fft.rfft(e2 - e2.mean())
    f = np.fft.rfftfreq(n, dt)
    k = wavenumber(2 * np.pi * f, h)
    # eta1 = I + R ; eta2 = I e^{-ik dx} + R e^{+ik dx}
    det = np.exp(1j * k * dx) - np.exp(-1j * k * dx)
    with np.errstate(divide="ignore", invalid="ignore"):
        I = (A1 * np.exp(1j * k * dx) - A2) / det
        R = (A2 - A1 * np.exp(-1j * k * dx)) / det
    ok = np.abs(np.sin(k * dx)) > 0.3
    bad = ~(np.isfinite(I) & np.isfinite(R))
    I[bad] = 0
    R[bad] = 0
    return f, I, R, ok


def reconstruct(run, t0, t1, src=0, fmax=2.5):
    """Incident elevation at x = 25.1 m over [t0, t1) from gauge ``src`` (0 = WG1, 1 = WG2)."""
    w = run.window(t0, t1)
    eta = run.eta[w, src]
    dx = td.WEC_X - td.GAUGE_X[src]
    e_wec, f, E = propagate(eta, run.dt, dx, fmax=fmax)
    return run.t[w], e_wec, f, E


def check_run(run, t0, t1):
    w = run.window(t0, t1)
    dt = run.dt
    out = {}
    e1, e2, e3 = run.eta[w, 0], run.eta[w, 1], run.eta[w, 2]
    p12, _, _ = propagate(e1, dt, td.GAUGE_X[1] - td.GAUGE_X[0])
    p13, _, _ = propagate(e1, dt, td.GAUGE_X[2] - td.GAUGE_X[0])
    p23, _, _ = propagate(e2, dt, td.GAUGE_X[2] - td.GAUGE_X[1])
    def cmp(pred, meas):
        pr, me = pred - pred.mean(), meas - meas.mean()
        return dict(corr=float(np.corrcoef(pr, me)[0, 1]), std_ratio=float(pr.std() / me.std()),
                    nrmse=float(np.sqrt(np.mean((pr - me) ** 2)) / me.std()))
    out["WG1->WG2"] = cmp(p12, e2)
    out["WG1->WG3"] = cmp(p13, e3)
    out["WG2->WG3"] = cmp(p23, e3)
    out["stats"] = {f"WG{i + 1}": spectral_stats(run.eta[w, i], dt) for i in range(4)}
    out["stats"]["WEC_from_WG1"] = spectral_stats(p13, dt)
    f, I, R, ok = goda_suzuki(e1, e2, dt, td.GAUGE_X[1] - td.GAUGE_X[0])
    # reflection coefficient: median of the smoothed |R|/|I| over well-conditioned
    # (|sin(k dx)| > 0.3), energetic (WG1 energy > 10 % of its peak) frequency bins
    sm = lambda a: np.convolve(np.abs(a) ** 2, np.ones(41) / 41, "same")  # noqa: E731
    Kr = np.sqrt(sm(R) / sm(I))
    good = np.abs(np.sin(wavenumber(2 * np.pi * f) * (td.GAUGE_X[1] - td.GAUGE_X[0]))) > 0.3
    E1 = sm(np.fft.rfft(e1 - e1.mean()))
    band = good & (E1 > 0.1 * E1.max()) & (f > 0.1)
    out["reflection_coeff_median"] = float(np.median(Kr[band])) if band.any() else None
    out["reflection_band_Hz"] = [float(f[band].min()), float(f[band].max())] if band.any() else None
    out["_series"] = dict(p12=p12, p13=p13, e2=e2, e3=e3, t=run.t[w], f=f, I=I, R=R, ok=ok)
    return out


def figure(checks, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 3, figsize=(15, 7.5))
    for i, (name, c) in enumerate(checks.items()):
        s = c["_series"]
        m = (s["t"] >= s["t"][0] + 300) & (s["t"] < s["t"][0] + 330)
        ax[0, i].plot(s["t"][m], s["e2"][m] * 100, "k", lw=1.2, label="WG2 measured")
        ax[0, i].plot(s["t"][m], s["p12"][m] * 100, "r--", lw=1, label="WG1 propagated to WG2")
        ax[0, i].set(title=f"{name}: corr {c['WG1->WG2']['corr']:.3f}, NRMSE {c['WG1->WG2']['nrmse']:.2f}",
                     xlabel="t [s]", ylabel="eta [cm]")
        ax[0, i].legend(fontsize=8, loc="upper right")
        f, I, R, ok = s["f"], s["I"], s["R"], s["ok"]
        sm = lambda a: np.convolve(np.abs(a) ** 2, np.ones(41) / 41, "same")  # noqa: E731
        Kr = np.sqrt(sm(R) / sm(I))
        Kr[~(np.abs(np.sin(wavenumber(2 * np.pi * f) * (td.GAUGE_X[1] - td.GAUGE_X[0]))) > 0.3)] = np.nan
        ax[1, i].plot(f, Kr, "C0", label="reflection coeff. |R|/|I| (WG1/WG2)")
        fe, Se = spectrum(s["e2"], 0.01)
        ax2 = ax[1, i].twinx()
        ax2.plot(fe, Se, "0.6", lw=1)
        ax2.set_ylabel("WG2 spectrum [m^2/Hz]", color="0.5")
        ax[1, i].set(xlim=(0, 1.5), ylim=(0, 1), xlabel="f [Hz]", ylabel="K_r",
                     title="median K_r (energetic, well-conditioned bins) = " + (
                         f"{c['reflection_coeff_median']:.2f}" if c["reflection_coeff_median"] is not None else "n/a"))
        ax[1, i].legend(fontsize=8, loc="upper left")
        ax[0, i].grid(alpha=0.3); ax[1, i].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(Path(out) / "wave_reconstruction.png", dpi=110)


def main():
    ap = argparse.ArgumentParser(description="Triton incident-wave reconstruction checks")
    ap.add_argument("--data", default=str(td.DEFAULT_DATA))
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[3] / "docs/assets/triton"))
    a = ap.parse_args()
    checks = {}
    for name in td.RUNS:
        r = td.load_run(name, a.data)
        t0, t1 = td.analysis_window(r)
        checks[name] = check_run(r, t0, t1)
        print(name, {k: v for k, v in checks[name].items() if k != "_series"})
    figure(checks, a.out)
    with open(Path(a.out) / "wave_reconstruction.json", "w") as f:
        json.dump({n: {k: v for k, v in c.items() if k != "_series"} for n, c in checks.items()}, f, indent=1)


if __name__ == "__main__":
    main()
