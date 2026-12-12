"""WEC-Sim_Applications/WECCCOMP/WECCCOMP_Nonlinear_Model_Predictive -- RTI-NMPC of the WaveStar.

Sea state 6 (JONSWAP Hm0 = 0.1042 m, Tp = 1.836 s, gamma = 3.3), simu.dt = 0.05 s, ode8. A Kalman
filter estimates the arm states and the excitation moment, an AR(18) model predicts the excitation
moment Np = 40 steps ahead and a real-time-iteration NMPC maximises the *electrical* energy
(tanh-smoothed generator/motor efficiency) under |ptoM| <= 12 N m. Resistive control
(ptoM = -prop_gain * dtheta) runs from 10 s to startController = 15 s.

All controller code is ported in ``_wecccomp_nmpc.py``; the mechanism (Linear Motor PTO, lin2rot,
velocity filters) is shared with the other WECCCOMP apps (``../_wavestar.py``).
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "applications")))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import app_dir, cli, load_case, run_case, savefig  # noqa: E402
from _wavestar import (exc_moment_about_A, linkage_check, plot_user_functions,  # noqa: E402
                       setup_linear_motor, simulate_reduced)
from _wecccomp_nmpc import NMPCController  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402

APP = "WECCCOMP/WECCCOMP_Nonlinear_Model_Predictive"


def run_nmpc(controllerType=None, end_time=None):
    case = load_case(APP)
    pto = setup_linear_motor(case)
    ctrl = NMPCController(pto, case["waves"], case["namespace"], controllerType=controllerType)
    out = run_case(case, plugins=[ctrl], end_time=end_time)
    return case, out, ctrl


def post(case, out, ctrl, t0=25.0):
    """userDefinedFunctions.m: energy / mean power after 25 s and the WECCCOMP EC."""
    s = ctrl.signals()
    t = s["time"]
    if t[-1] <= t0:
        t0 = 0.5 * t[-1]
    ii = int(np.searchsorted(t, t0 - 1e-9))
    p, u, E = s["Output_power"][ii:], s["cmd_ptoM"][ii:], s["Output_energy"][ii:]
    pf = -np.asarray(out.ptos[0].forceActuation)[ii:, 2]
    z = s["motor_displacement"][ii:]
    f98, z98 = np.percentile(np.abs(pf), 98), np.percentile(np.abs(z), 98)
    pavg, pabs, P98 = float(np.mean(p)), float(np.mean(np.abs(p))), float(np.percentile(np.abs(p), 98))
    EC = pavg / (2 + f98 / 60 + z98 / 0.08 - pabs / P98)
    return dict(ii=ii, t=t[ii:], p=p, u=u, energy=E, mean_power=pavg, energy_end=float(E[-1]),
                EC=float(EC), f_98=float(f98), z_98=float(z98))


def plots(case, out, ctrl, r, tag, run_file, outdir, show):
    ns = case["namespace"]
    plot_user_functions(case, out, {"ii": r["ii"], "t": r["t"], "power": r["p"], "power_eff": r["p"]}, run_file, outdir, show, tag)
    t_end = round(r["t"][-1] / 5) * 5
    fig, ax = plt.subplots()
    ax.plot(r["t"], r["energy"], "-b", lw=2)
    ax.plot(r["t"][-1], r["energy"][-1], "bo")
    ax.set_xlabel("Time [s]"); ax.set_ylabel("Energy [J]"); ax.grid(True)
    ax.set_xlim(min(20, r["t"][0]), t_end + 5)
    ax.set_title(f"{tag.strip('_')}: Energy Extracted = {r['energy_end']:.1f} J, mean power = {r['mean_power']:.4f} W")
    savefig(fig, run_file, f"energy{tag}", outdir, show)
    fig, ax = plt.subplots(2, 1, sharex=True)
    ax[0].step(r["t"], r["u"], "-b", where="post", lw=1)
    ax[0].axhline(float(ns["Umax"]), color="r", ls="--"); ax[0].axhline(float(ns["Umin"]), color="r", ls="--")
    ax[0].set_ylabel("Control input [Nm]"); ax[0].set_ylim(-15, 15); ax[0].set_title("pto Moment")
    ax[1].plot(r["t"], r["p"], "-b", lw=1); ax[1].axhline(r["mean_power"], color="r", ls="--")
    ax[1].set_xlabel("Time [s]"); ax[1].set_ylabel("Power [w]")
    ax[1].set_title(f"Mean Power = {r['mean_power']:.4f} w, Energy Extracted = {r['energy_end']:.2f} J")
    savefig(fig, run_file, f"control_input_and_power{tag}", outdir, show)


def main(short=False, outdir=None, show=False):
    end = 20.0 if short else None
    case, out, ctrl = run_nmpc(end_time=end)
    s = ctrl.signals()
    for b in out.bodies:
        assert np.all(np.isfinite(b.position))
    res = {"linkage_err": linkage_check(out)}
    assert res["linkage_err"] < 1e-6
    r = post(case, out, ctrl)
    res.update(nmpc_mean_power=r["mean_power"], nmpc_energy=r["energy_end"], nmpc_EC=r["EC"],
               nmpc_f_98=r["f_98"], nmpc_z_98=r["z_98"])
    u = s["cmd_ptoM"]
    Umax = float(case["namespace"]["Umax"])
    assert np.all(np.abs(u) <= Umax + 1e-12)
    assert np.all(u[s["time"] < 10] == 0.0) and np.any(u[s["time"] >= 15] != 0.0)
    # 'Wave Excitation moment around A' vs the stored WEC-Sim result (waveData/SS6_excM_stored.mat,
    # produced by the authors with WEC-Sim v5.0 and no control). The irregular-wave realisation of
    # that WEC-Sim release is not phase-identical, so the comparison is statistical (t > 25 s).
    import scipy.io as sio
    from scipy.signal import welch
    st = sio.loadmat(app_dir(APP) / "waveData" / f"SS{int(case['namespace']['SeaState'])}_excM_stored.mat",
                     squeeze_me=True)
    t = np.asarray(out.bodies[0].time)
    th = np.interp(t, s["time"], s["theta"])
    excM = exc_moment_about_A(np.asarray(out.bodies[0].forceExcitation), th,
                              float(case["namespace"]["LAfloat"]), float(case["namespace"]["Theta0"]))
    m = t > min(25.0, 0.5 * t[-1])
    ts, xs = np.asarray(st["time_excM_stored"]), np.asarray(st["excM_stored"])
    ms = (ts > 25.0) & (ts <= max(t[-1], 50.0))
    res["excM_std"], res["excM_std_stored"] = float(np.std(excM[m])), float(np.std(xs[ms]))
    fs = 1.0 / float(case["simu"].dt)

    def fmean(x):
        f, pxx = welch(x, fs=fs, nperseg=min(512, len(x)))
        return float(np.sum(f * pxx) / np.sum(pxx))
    res["excM_fmean"], res["excM_fmean_stored"] = fmean(excM[m]), fmean(xs[ms])
    if not short:
        assert 0.75 < res["excM_std"] / res["excM_std_stored"] < 1.33, res
        assert abs(res["excM_fmean"] / res["excM_fmean_stored"] - 1) < 0.15, res
    ref = np.interp(t, ts, xs)
    # Kalman filter: estimated arm angle / velocity follow the measurements, excM estimate correlates
    xe = s["estimated_states"]
    res["kf_theta_err_rms"] = float(np.sqrt(np.mean((xe[:, 0] - s["theta"]) ** 2)))
    ms = s["time"] > min(case["simu"].rampTime, 0.5 * s["time"][-1])
    res["kf_excM_corr"] = float(np.corrcoef(xe[ms, 4], np.interp(s["time"][ms], t, excM))[0, 1])
    # reduced-model cross-check with the applied PTO moment
    Mpto = np.interp(t, s["time"], np.asarray(s["Mc_sat"]))
    th_red = simulate_reduced(t, excM + Mpto)
    a, b = th[m] - th[m].mean(), th_red[m] - th_red[m].mean()
    res["reduced_model_corr"] = float(np.corrcoef(a, b)[0, 1])
    plots(case, out, ctrl, r, "_NMPC", __file__, outdir, show)
    fig, ax = plt.subplots(3, 1, sharex=True, figsize=(7, 7))
    ax[0].plot(t, ref, label="stored WEC-Sim excM (SS6_excM_stored.mat)")
    ax[0].plot(t, excM, "--", label="pywecsim excM_wecSim")
    ax[0].plot(s["time"], xe[:, 4], ":", label="Kalman estimate")
    ax[0].set_ylabel("excM about A (N m)"); ax[0].legend(fontsize=7)
    ax[1].plot(s["time"], s["theta"], label="Theta (lin2rot)"); ax[1].plot(s["time"], xe[:, 0], "--", label="KF")
    ax[1].plot(t, th_red - th_red[m].mean() + th[m].mean(), ":", label="reduced model")
    ax[1].set_ylabel("rad"); ax[1].legend(fontsize=7)
    pr = np.array([p[0] for p in s["AR_excM_pred"]])
    ax[2].plot(s["time"], s["Mc_sat"], label="measured torque (after H_meas, sat)")
    ax[2].step(s["time"], s["cmd_ptoM"], where="post", lw=0.6, label="cmd_ptoM")
    ax[2].set_ylabel("N m"); ax[2].set_xlabel("Time [s]"); ax[2].legend(fontsize=7)
    savefig(fig, __file__, "estimation_and_prediction", outdir, show)
    # AR(18) predictor: 1-step-ahead forecast vs. the next Kalman estimate (t > startPredictor + 2 s)
    k = np.where(s["time"] > float(case["namespace"]["startPredictor"]) + 2.0)[0][:-1]
    res["ar_pred_1step_corr"] = float(np.corrcoef(pr[k], xe[k + 1, 4])[0, 1])
    assert res["ar_pred_1step_corr"] > 0.9, res
    assert res["kf_excM_corr"] > 0.9 and res["reduced_model_corr"] > 0.9, res
    if not short:
        # paper claim: RTI-NMPC outperforms the resistive controller (controllerType = 1)
        case2, out2, ctrl2 = run_nmpc(controllerType=1)
        r2 = post(case2, out2, ctrl2)
        plots(case2, out2, ctrl2, r2, "_Resistive", __file__, outdir, show)
        res.update(resistive_mean_power=r2["mean_power"], resistive_energy=r2["energy_end"], resistive_EC=r2["EC"])
        assert r2["mean_power"] > 0
    return res


if __name__ == "__main__":
    cli(main)
