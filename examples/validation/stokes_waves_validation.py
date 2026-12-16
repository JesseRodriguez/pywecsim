"""Validation of the nonlinear regular waves (wecsim.stokes) -- ProteusDS parity, Stokes waves.

Targets (see docs/validation/parity/stokes_waves.md):

1. Fenton (1985) Table 2, column 4: the 22 coefficients at d/L = 0.12 (published values, 6 decimals).
2. Fenton (1985) Table 3: error orders n(j) of the Fourier components of the free-surface residuals of
   the fifth-order theory (6, 7, 6, 7, ...), and residual orders N+1 for the lower orders.
3. Independent numerical reference: Fourier stream-function solution (Rienecker & Fenton 1981) with
   N = 32 modes vs Stokes orders 1..5 -- elevation, velocity, dynamic pressure and wavenumber over a
   steepness sweep in deep, intermediate and shallow-ish water; fitted convergence slopes.
4. Demonstration: RM3 heave in a steep regular wave with nonlinear Froude-Krylov (linear vs Stokes-5).

Run:  PYTHONPATH=src python examples/validation/stokes_waves_validation.py [--no-rm3]
Writes docs/assets/parity/stokes_*.png and docs/assets/parity/stokes_validation.json.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

from wecsim.stokes import StokesWave, StreamFunctionWave, fenton_coefficients

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs/assets/parity"
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]

FENTON_TABLE2 = dict(A11=1.208490, A22=0.799840, A31=-9.105340, A33=0.368275, A42=-12.196150, A44=0.058723,
                     A51=108.467921, A53=-6.941756, A55=-0.074979, B22=2.502414, B31=-5.731666,
                     B42=-32.407508, B44=14.033758, B53=-103.445042, B55=37.200027, C0=0.798448,
                     C2=1.940215, C4=-12.970403, D2=-0.626215, D4=3.257104, E2=1.781926, E4=-11.573657)


def table2():
    c = fenton_coefficients(2 * np.pi * 0.12)
    diffs = {k: abs(round(c[k], 6) - v) for k, v in FENTON_TABLE2.items()}
    rel = {k: abs(c[k] - v) / abs(v) for k, v in FENTON_TABLE2.items()}
    print("1. Fenton (1985) Table 2 col. 4 (kd = 0.753982): 22 coefficients")
    print(f"   max |rounded(computed) - published| = {max(diffs.values()):.1e}; "
          f"max rel. diff (unrounded) = {max(rel.values()):.1e}")
    return {"max_abs_diff_rounded": max(diffs.values()), "max_rel_diff": max(rel.values()), "n": len(diffs)}


def residual_orders(order, kd=1.0, e1=0.01, e2=0.02, n=64):
    d = 10.0
    k = kd / d
    out = []
    for e in (e1, e2):
        s = StokesWave(2 * e / k, d=d, order=order, k=k)
        _, rk = s.psi_residual(n)
        _, _, rd = s.surface_residuals(n)
        out.append((np.abs(np.fft.rfft(rk))[:8] / n, np.abs(np.fft.rfft(rd))[:8] / n))
    nk = np.log(out[1][0] / out[0][0]) / np.log(e2 / e1)
    nd = np.log(out[1][1] / out[0][1]) / np.log(e2 / e1)
    return nk, nd


def table3(plt):
    print("2. Free-surface residual error orders n(j) (Fenton 1985 Eq. 21, eps = 0.01/0.02, kd = 1)")
    res = {}
    for N in range(1, 6):
        nk, nd = residual_orders(N)
        m = 8 if N == 5 else 5
        res[N] = {"kinematic": np.round(nk[:m], 2).tolist(), "dynamic": np.round(nd[:m], 2).tolist()}
        print(f"   order {N}: kinematic {np.round(nk[:m], 2)}  dynamic {np.round(nd[:m], 2)}")
    print("   Fenton Table 3 (present theory): 6 7 6 7 6 7 6 7 (both conditions)")
    # residual magnitude vs order at fixed steepness
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    eps = np.geomspace(0.01, 0.2, 12)
    mags = {}
    for N in range(1, 6):
        r = []
        for e in eps:
            s = StokesWave(2 * e / 0.1, d=10.0, order=N, k=0.1)
            _, rk, rd = s.surface_residuals(128)
            r.append(max(np.abs(rk).max(), np.abs(rd).max()))
        mags[N] = r
        ax.loglog(eps, r, "o-", color=COLORS[N - 1], lw=2, ms=4, label=f"order {N}")
    ax.set_xlabel(r"steepness $\varepsilon = kH/2$")
    ax.set_ylabel("max free-surface BC residual (dimensionless)")
    ax.set_title("Stokes BC residuals, kd = 1: slope N+1")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "stokes_bc_residuals.png", dpi=150)
    plt.close(fig)
    res["residual_vs_eps"] = {"eps": eps.tolist(), **{f"order{N}": mags[N] for N in mags}}
    return res


def compare(s, f):
    th = np.linspace(0, 2 * np.pi, 129)
    es, ef = s._eta(th), f._eta(th)
    z = np.minimum(es, ef)
    zz = np.concatenate([z, np.linspace(-0.5 * f.d if np.isfinite(f.d) else -20, 0, 20)[:-1] + 0 * th[:19]])
    tt = np.concatenate([th, th[:19]])
    us, ws, _, _ = s._velocity2d(tt, zz)
    uf, wf, _, _ = f._velocity2d(tt, zz)
    us, uf = us + s.cE, uf + f.cE
    sc = np.abs(uf).max()
    # same phase points for both (each with its own wavenumber); direction 0
    ps = s.dynamic_pressure(np.c_[tt / s.k, 0 * tt, zz], 0.0, 1025.0)
    pf = f.dynamic_pressure(np.c_[tt / f.k, 0 * tt, zz], 0.0, 1025.0)
    H = f.H
    return dict(eta=float(np.abs(es - ef).max() / H),
                vel=float(max(np.abs(us - uf).max(), np.abs(ws - wf).max()) / sc),
                p=float(np.abs(ps - pf).max() / (1025.0 * 9.81 * H / 2)),
                k=float(abs(s.k / f.k - 1)))


def stream_function_comparison(plt):
    print("3. Stokes (orders 1-5) vs Fourier stream function (N = 32), errors relative to H, max|u|, rho g H/2")
    cases = [("deep", 200.0, 8.0), ("intermediate", 20.0, 6.0), ("shallow-ish", 10.0, 8.0)]
    out = {}
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.0), sharey=True)
    for ax, (name, d, T) in zip(axes, cases):
        f0 = StreamFunctionWave(0.1, T, d, N=32)
        Hb = 0.142 * f0.wavelength * np.tanh(f0.kd)
        Hs = Hb * np.array([0.03, 0.06, 0.12, 0.25, 0.4, 0.55])
        rows = []
        for crit in (1, 2):
            for H in Hs:
                f = StreamFunctionWave(H, T, d, N=32, criterion=crit)
                r = {"H": float(H), "eps": float(f.eps), "criterion": crit, "L_over_d": float(f.wavelength / d),
                     "Ursell": float(H * f.wavelength ** 2 / d ** 3), "sf_residual": float(f.residual_max)}
                for N in range(1, 6):
                    r[f"order{N}"] = compare(StokesWave(H, T, d, order=N, criterion=crit), f)
                rows.append(r)
        out[name] = {"d": d, "T": T, "H_breaking": float(Hb), "rows": rows}
        c1 = [r for r in rows if r["criterion"] == 1]
        eps = np.array([r["eps"] for r in c1])
        print(f"   {name}: d = {d} m, T = {T} s, L/d = {c1[0]['L_over_d']:.2f}")
        for N in range(1, 6):
            e = np.array([r[f"order{N}"]["eta"] for r in c1])
            v = np.array([r[f"order{N}"]["vel"] for r in c1])
            p = np.array([r[f"order{N}"]["p"] for r in c1])
            sl = np.polyfit(np.log(eps[:3]), np.log(e[:3]), 1)[0]
            out[name][f"slope_eta_order{N}"] = float(sl)
            ax.loglog(eps, e, "o-", color=COLORS[N - 1], lw=2, ms=4, label=f"order {N}")
            print(f"     order {N}: eta err {e[0]:.1e} .. {e[-1]:.1e} (H/Hb 0.03..0.55), vel {v[0]:.1e}..{v[-1]:.1e}, "
                  f"p {p[0]:.1e}..{p[-1]:.1e}; small-eps slope {sl:.2f} (expect {N})")
        from matplotlib.ticker import NullFormatter
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_title(f"{name}: d = {d:g} m, T = {T:g} s")
        ax.set_xlabel(r"$\varepsilon = kH/2$")
        ax.grid(True, which="both", alpha=0.25)
    axes[0].set_ylabel(r"max $|\eta_{Stokes}-\eta_{Fourier}|\,/\,H$")
    axes[0].legend(frameon=False)
    fig.suptitle("Stokes vs Fourier stream-function elevation (criterion 1, cE = 0)")
    fig.tight_layout()
    fig.savefig(OUT / "stokes_vs_streamfunction.png", dpi=150)
    plt.close(fig)
    # profile figure for a steep wave
    d, T = 20.0, 6.0
    f = StreamFunctionWave(0.55 * out["intermediate"]["H_breaking"], T, d, N=32)
    th = np.linspace(-np.pi, np.pi, 400)
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ax.plot(th / np.pi, f._eta(th), color="#222222", lw=2.5, label="Fourier (N=32)")
    for N, ls in ((1, "--"), (2, "-"), (5, "-")):
        s = StokesWave(f.H, T, d, order=N)
        ax.plot(th / np.pi, s._eta(th), ls, color=COLORS[N - 1], lw=1.6, label=f"Stokes {N}")
    ax.set_xlabel(r"phase $\theta/\pi$"); ax.set_ylabel(r"$\eta$ [m]")
    ax.set_title(f"H = {f.H:.2f} m (0.55 H_b), T = {T} s, d = {d} m")
    ax.grid(alpha=0.25); ax.legend(frameon=False, ncol=2)
    fig.tight_layout()
    fig.savefig(OUT / "stokes_profile.png", dpi=150)
    plt.close(fig)
    return out


def rm3_demo():
    ref = Path(os.environ.get("PYWECSIM_REF", ROOT.parent / "ref")) / "WEC-Sim/examples/RM3"
    if not (ref / "hydroData/rm3.h5").exists():
        print("4. RM3 demo skipped (no WEC-Sim reference)")
        return None
    from wecsim import bodyClass, constraintClass, ptoClass, simulationClass, waveClass, wecSim
    H5 = str(ref / "hydroData/rm3.h5")

    def run(stokes):
        simu = simulationClass(); simu.rampTime = 20; simu.endTime = 80; simu.dt = 0.05; simu.verbose = 0
        simu.nonlinearDt = 0.05
        waves = waveClass("regular"); waves.height = 3.0; waves.period = 8.0; waves.stokes = stokes
        body = [bodyClass(H5), bodyClass(H5)]
        body[0].geometryFile = str(ref / "geometry/float.stl"); body[0].nonlinearHydro = 2
        body[0].mass = "equilibrium"; body[0].inertia = [20907301, 21306090.66, 37085481.11]
        body[1].geometryFile = str(ref / "geometry/plate.stl")
        body[1].mass = "equilibrium"; body[1].inertia = [94419614.57, 94407091.24, 28542224.82]
        c = constraintClass("Constraint1", "Floating (3DOF)", "world", 2); c.location = [0, 0, 0]
        p = ptoClass("PTO1", "Translational PTO", 2, 1); p.location = [0, 0, 0]; p.damping = 1.2e6
        return wecSim(simu, waves, body, constraint=[c], pto=[p])

    lin, st = run(None), run({"order": 5})
    t = np.asarray(lin.bodies[0].time).ravel()
    late = t > 48
    zl = np.asarray(lin.bodies[0].position)[late, 2]
    zs = np.asarray(st.bodies[0].position)[late, 2]
    r = {"heave_range_linear": float(np.ptp(zl)), "heave_range_stokes5": float(np.ptp(zs)),
         "heave_mean_shift": float(zs.mean() - zl.mean())}
    print(f"4. RM3 float heave (H=3 m, T=8 s, nonlinearHydro=2): range linear {r['heave_range_linear']:.3f} m, "
          f"Stokes-5 {r['heave_range_stokes5']:.3f} m, mean shift {r['heave_mean_shift']:+.3f} m")
    return r


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    OUT.mkdir(parents=True, exist_ok=True)
    res = {"table2": table2(), "table3": table3(plt), "stream_function": stream_function_comparison(plt)}
    if "--no-rm3" not in sys.argv:
        res["rm3"] = rm3_demo()
    (OUT / "stokes_validation.json").write_text(json.dumps(res, indent=1))
    print(f"wrote {OUT}/stokes_*.png and stokes_validation.json")


if __name__ == "__main__":
    main()
