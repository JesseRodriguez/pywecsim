"""WEC-Sim_Applications/Mean_Drift -- floating hemisphere with WAMIT mean drift force.

sphere.slx: Rigid Body + Floating (3DOF); no user blocks. ``body(1).meanDrift = 1`` reads the
control-surface mean drift coefficients (``hydro_coeffs/mean_drift/control_surface``) from
``hydroData/sphere.h5``; the linear excitation then contains the steady term ``md * A^2``
(``regExcF``: ``F = A^2 md + A (re cos - im sin)``).

Validation = userDefinedFunctions.m: the mean of the surge excitation after
``rampTime + 5 T`` must equal the theoretical ``md(1) * A^2`` (they differ only by the
discrete-time averaging of the oscillating part), and the unmoored sphere drifts down-wave.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "applications")))
from _common import app_dir, cli, load_case, run_case, savefig  # noqa: E402

APP = "Mean_Drift"


def read_wamit_drift(path, dof=1):
    """Surge mean drift from a WAMIT numeric output file (.7 control surface, .8 momentum,
    .9 pressure): columns ``T beta1 beta2 i |F| phase Re Im``, normalised by rho g A^2 L^k (L = 1).
    Returns (omega ascending, Re)."""
    d = np.loadtxt(path, skiprows=1)
    d = d[(d[:, 3] == dof) & (d[:, 1] == 0) & (d[:, 2] == 0)]
    w = 2 * np.pi / d[:, 0]
    i = np.argsort(w)
    return w[i], d[i, 6]


def main(short=False, outdir=None, show=False):
    import matplotlib.pyplot as plt

    case = load_case(APP)
    simu, waves, body = case["simu"], case["waves"], case["body"][0]
    out = run_case(case, end_time=50.0 if short else None)
    b = out.bodies[0]
    assert np.all(np.isfinite(b.position)) and np.all(np.isfinite(b.forceExcitation))
    T, A = float(waves.period), float(waves.amplitude)
    t = b.time
    inds = t >= simu.rampTime + T * 5
    md = np.asarray(out.model.bm[0].hf.fExt.md, float).ravel()
    surgeMeanDriftTH = float(md[0] * A ** 2)
    # integer number of periods for the WEC-Sim mean (removes the oscillating part exactly)
    surgeMeanDriftWS = float(np.mean(b.forceExcitation[inds, 0]))
    nper = int((t[inds][-1] - t[inds][0]) // T)
    sel = inds & (t < t[inds][0] + nper * T)
    surgeMeanDriftWS_periods = float(np.mean(b.forceExcitation[sel, 0]))
    rel = surgeMeanDriftWS_periods / surgeMeanDriftTH - 1
    print(f"Surge mean drift force: theory md(1)*A^2 = {surgeMeanDriftTH:.6g} N, "
          f"WEC-Sim mean (userDefinedFunctions) = {surgeMeanDriftWS:.6g} N, "
          f"mean over {nper} whole periods = {surgeMeanDriftWS_periods:.6g} N ({rel:+.2e})")
    assert surgeMeanDriftTH > 0                     # waves travel in +x: drift force pushes +x
    assert abs(rel) < 1e-3, rel
    assert abs(surgeMeanDriftWS / surgeMeanDriftTH - 1) < 0.05
    # the md coefficient read from sphere.h5 must be WAMIT's control-surface result (sphere.7)
    from scipy.interpolate import CubicSpline
    hd = app_dir(APP) / "hydroData"
    wamit = {k: read_wamit_drift(hd / f"sphere.{e}") for k, e in
             (("Control Surfaces", 7), ("Momentum Conservation", 8), ("Pressure Integration", 9))}
    w = 2 * np.pi / T
    md_cs = float(CubicSpline(*wamit["Control Surfaces"])(w)) * simu.rho * simu.gravity * A ** 2
    print(f"WAMIT sphere.7 (control surface) at w = {w:.4f} rad/s: {md_cs:.6g} N")
    assert abs(md_cs / surgeMeanDriftTH - 1) < 0.01, (md_cs, surgeMeanDriftTH)
    # without mooring the sphere drifts down-wave
    drift = float(b.position[-1, 0] - b.position[0, 0])
    assert drift > 0
    res = dict(surgeMeanDriftTH=surgeMeanDriftTH, surgeMeanDriftWS=surgeMeanDriftWS,
               surgeMeanDriftWS_wholePeriods=surgeMeanDriftWS_periods, surge_drift_end=drift)

    # ------------------------------------------------------------- userDefinedFunctions.m
    nd = simu.rho * simu.gravity * A
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(t / T, b.forceExcitation[:, 0] / nd, label="Surge Excitation Force")
    ax.plot(t / T, np.full_like(t, surgeMeanDriftWS / nd), "--", label="Surge Mean Drift Force WEC-Sim")
    ax.plot(t / T, np.full_like(t, surgeMeanDriftTH / nd), "-.", label="Surge Mean Drift Force Theory")
    ax.grid(True); ax.legend()
    ax.set_xlabel("Time, t/T, [-]"); ax.set_ylabel(r"Surge Wave Excitation Force, $f_{ext,1}/\rho g A$, [N/(N/m$^2$)]")
    savefig(fig, __file__, "surge_excitation_mean_drift", outdir, show)
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(t / T, b.position[:, 0]); ax.grid(True)
    ax.set_xlabel("Time, t/T, [-]"); ax.set_ylabel(r"Surge Displacement, $\zeta_1$, [m]")
    savefig(fig, __file__, "surge_displacement", outdir, show)
    # bemio.m: normalised surge drift of the three WAMIT methods vs kr (deep water, r = 1 m)
    fig, ax = plt.subplots(figsize=(8, 5))
    for (lab, (ww, md_)), ls in zip(wamit.items(), ("-.", "-", "--")):
        ax.plot(ww ** 2 / 9.81, md_, ls, label=lab)
    ax.plot([w ** 2 / 9.81], [surgeMeanDriftTH / (simu.rho * simu.gravity * A ** 2)], "ko", label="simulated wave")
    ax.set_xlim(0, 3); ax.set_ylim(0, 1); ax.grid(True); ax.legend()
    ax.set_xlabel("Wave Number x Sphere Radius, kr, [-]")
    ax.set_ylabel(r"Normalized Surge Mean Drift Force, $f_{md,1}/\rho g A^2$, [1/m$^2$]")
    savefig(fig, __file__, "bemio_mean_drift_coefficients", outdir, show)
    res["md_wamit_control_surface"] = md_cs
    return res


if __name__ == "__main__":
    cli(main)
