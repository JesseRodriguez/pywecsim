"""Validation of wind fields and wind loads on dry panels -- ProteusDS parity, wind.

Targets (see docs/validation/parity/wind.md):

1. Steady drag on a 2x2x2 cube in a 10 m/s uniform wind (ProteusDS validation case AT062 analogue,
   DNV-RP-C205 drag formula F = 1/2 rho Cd A U^2).
2. Vertical cylinder centred at 50 m in log / power / NPD mean profiles (AT072-AT074 analogues):
   panel sum vs the analytic integral int 1/2 rho Cd D U(z)^2 dz.
3. Kaimal (IEC 61400-1 Ed. 3) and API RP 2A turbulence: Welch PSD of the synthesised gust vs the
   formula, variance vs sigma^2 = (I U)^2 (band-limited and full).
4. Mean drag in turbulent wind (AT075 analogue): mean of 1/2 rho Cd A u|u| vs 1/2 rho Cd A (U^2 + sigma^2).
5. End-to-end wecSim run: RM3 float held fixed in a 20 m/s wind; logged forceWind vs the dry
   projected area of the STL mesh.

Run:  PYTHONPATH=src python examples/validation/wind_loads_validation.py
Writes docs/assets/parity/wind_*.png and docs/assets/parity/wind_validation.json.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.integrate import quad
from scipy.signal import welch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "docs/assets/parity"
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]

from tests.test_wind_loads import box_panels, ctx_at, cylinder_panels, make_plugin, wind_force  # noqa: E402
from wecsim.windfield import api_psd, kaimal_psd, windFieldClass  # noqa: E402

RHO = 1.225


def cube():
    wind = windFieldClass(speed=10.0)
    p, m = make_plugin(box_panels(), {"wind": wind, "cd": [1.0] * 3})
    F = wind_force(p, m, ctx_at(0.0, r=(0, 0, 20.0)))[0]
    ref = 0.5 * RHO * 1.0 * 4.0 * 100
    print(f"1. cube 2x2x2, 10 m/s, Cd=1: F = {F:.6f} N, analytic {ref:.6f} N, rel. err {abs(F / ref - 1):.1e}")
    return {"F": F, "analytic": ref, "rel_err": abs(F / ref - 1)}


def cylinders():
    D, h, zc, cd = 2.0, 10.0, 50.0, 0.8
    out = {}
    print("2. vertical cylinder D=2 m, h=10 m, centre 50 m, U_ref(10 m) = 12 m/s, Cd=0.8")
    for prof, kw in (("log", {"z0": 0.001}), ("power", {"alpha": 0.12}), ("npd", {}), ("uniform", {})):
        wind = windFieldClass(speed=12.0, profile=prof, **kw)
        p, m = make_plugin(cylinder_panels(D, h), {"wind": wind, "cd": [cd, cd, 1.0]})
        F = wind_force(p, m, ctx_at(0.0, r=(0, 0, zc)))
        Fx = quad(lambda z: 0.5 * RHO * cd * D * wind.mean_speed(z) ** 2, zc - h / 2, zc + h / 2)[0]
        out[prof] = {"F": float(F[0]), "analytic": Fx, "rel_err": abs(F[0] / Fx - 1), "U50": float(wind.mean_speed(50.0))}
        print(f"   {prof:8s}: U(50) = {out[prof]['U50']:.3f} m/s, F = {F[0]:.3f} N, analytic {Fx:.3f} N, "
              f"rel. err {out[prof]['rel_err']:.1e}")
    return out


def spectra(plt):
    U, I, zr = 11.0, 0.14, 10.0
    dt, Tr = 0.2, 3 * 3600.0
    t = np.arange(0, Tr, dt)
    out = {}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.0))
    print("3. turbulence spectra (U_ref = 11 m/s at 10 m, 3 h record, dt = 0.2 s)")
    for ax, (spec, psd_fun) in zip(axes, (("kaimal", kaimal_psd), ("api", api_psd))):
        wind = windFieldClass(speed=U, refHeight=zr, spectrum=spec, turbulenceIntensity=I if spec == "kaimal" else None,
                              nFreq=4000, fMin=1e-3, fMax=2.0, seed=7).setup()
        sig = wind.sigma
        u = wind.gust(t)
        f, P = welch(u, fs=1 / dt, nperseg=2 ** 14)
        target = psd_fun(f, U, sig, zr)
        band = quad(lambda x: float(psd_fun(x, U, sig, zr)), wind.fMin, wind.fMax, limit=200)[0]
        full = quad(lambda x: float(psd_fun(x, U, sig, zr)), 0, np.inf, limit=200)[0]
        sel = (f > 0.01) & (f < 1.0)
        ratio = P[sel] / target[sel]
        bands = {}
        for lo, hi in ((0.01, 0.05), (0.05, 0.2), (0.2, 1.0)):
            s = (f[sel] >= lo) & (f[sel] < hi)
            bands[f"{lo}-{hi}Hz"] = float(np.mean(ratio[s]))
        out[spec] = {"sigma_target": sig, "var_full_analytic": full, "var_band_analytic": band,
                     "var_components": wind.band_variance(), "var_series": float(np.var(u)),
                     "psd_ratio_band_means": bands, "psd_ratio_rms_dev_0.01_1Hz": float(np.sqrt(np.mean((ratio - 1) ** 2)))}
        print(f"   {spec}: sigma^2 = {sig ** 2:.4f}, full integral {full:.4f}, band [1e-3, 2] Hz {band:.4f}, "
              f"series variance {np.var(u):.4f} ({np.var(u) / band - 1:+.2%} vs band); PSD/target band means {bands}")
        ax.loglog(f[1:], P[1:], color=COLORS[0], lw=1.0, alpha=0.8, label="synthesised (Welch)")
        ax.loglog(f[1:], target[1:], color="#222222", lw=2, label=f"{spec} formula")
        ax.set_ylim(target[f <= 2.0].min() * 0.1, target[1:].max() * 5)
        ax.set_xlim(1e-3, 2.5); ax.set_xlabel("f [Hz]"); ax.set_ylabel(r"S(f) [m$^2$/s$^2$/Hz]")
        ax.set_title(f"{'Kaimal (IEC 61400-1)' if spec == 'kaimal' else 'API RP 2A'}: U = {U} m/s, "
                     f"sigma = {sig:.2f} m/s")
        ax.grid(True, which="both", alpha=0.25); ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "wind_spectra.png", dpi=150)
    plt.close(fig)
    return out


def turbulent_mean_force():
    U, I = 15.0, 0.12
    wind = windFieldClass(speed=U, spectrum="kaimal", turbulenceIntensity=I, nFreq=3000, fMin=1e-3, fMax=2.0, seed=11)
    p, m = make_plugin(box_panels(), {"wind": wind, "cd": [1.0] * 3})
    t = np.arange(0, 3600.0, 0.25)
    F = np.array([wind_force(p, m, ctx_at(tt, r=(0, 0, 10.0)))[0] for tt in t])
    var = wind.band_variance()
    ref = 0.5 * RHO * 4.0 * (U * U + var)
    print(f"4. turbulent wind (U = {U}, I = {I}): mean force {F.mean():.2f} N vs 1/2 rho Cd A (U^2 + sigma^2) "
          f"= {ref:.2f} N ({F.mean() / ref - 1:+.2%}); std {F.std():.2f} N vs rho Cd A U sigma = "
          f"{RHO * 4.0 * U * np.sqrt(var):.2f} N")
    return {"mean": float(F.mean()), "analytic_mean": ref, "std": float(F.std()),
            "analytic_std_linearised": float(RHO * 4.0 * U * np.sqrt(var))}


def rm3_fixed():
    ref = Path(os.environ.get("PYWECSIM_REF", ROOT.parent / "ref")) / "WEC-Sim/examples/RM3"
    if not (ref / "hydroData/rm3.h5").exists():
        print("5. RM3 run skipped (no WEC-Sim reference)")
        return None
    from wecsim import bodyClass, constraintClass, simulationClass, waveClass, wecSim
    from wecsim.core.wind_loads import body_panels
    simu = simulationClass(); simu.rampTime = 5; simu.endTime = 20; simu.dt = 0.1; simu.verbose = 0
    body = bodyClass(str(ref / "hydroData/rm3.h5"))
    body.geometryFile = str(ref / "geometry/float.stl")
    body.mass = "equilibrium"; body.inertia = [20907301, 21306090.66, 37085481.11]
    U = 20.0
    body.windLoad = {"wind": windFieldClass(speed=U), "cd": [1.0] * 3, "dry": "mean"}
    c = constraintClass("Constraint1", "Fixed", "world", 1); c.location = [0, 0, 0]
    out = wecSim(simu, waveClass("noWaveCIC"), [body], constraint=[c])
    b = out.bodies[0]
    late = np.asarray(b.time).ravel() > 6
    C, N, A = body_panels(body)
    zc = C[:, 2] + np.asarray(body.centerGravity, float).ravel()[2]
    Aproj = float(np.sum((A * np.abs(N[:, 0]))[(zc > 0) & (N[:, 0] < 0)]))
    Fsim = float(np.mean(np.asarray(b.forceWind)[late, 0]))
    Fref = 0.5 * RHO * Aproj * U * U
    print(f"5. RM3 float fixed, U = 20 m/s: forceWind = {Fsim:.2f} N vs 1/2 rho Cd A_dry U^2 = {Fref:.2f} N "
          f"(A_dry,proj = {Aproj:.3f} m^2), rel. err {abs(Fsim / Fref - 1):.1e}")
    return {"F_sim": Fsim, "F_ref": Fref, "A_dry_proj": Aproj}


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    OUT.mkdir(parents=True, exist_ok=True)
    res = {"cube": cube(), "cylinder_profiles": cylinders(), "spectra": spectra(plt),
           "turbulent_mean_force": turbulent_mean_force(), "rm3_fixed": rm3_fixed()}
    (OUT / "wind_validation.json").write_text(json.dumps(res, indent=1))
    print(f"wrote {OUT}/wind_spectra.png and wind_validation.json")


if __name__ == "__main__":
    main()
