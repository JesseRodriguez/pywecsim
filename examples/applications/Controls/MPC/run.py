"""WEC-Sim_Applications/Controls/MPC -- sphere with a model predictive controller (sphereMPC.slx).

The unmodified case (wecSimInputFile.m, which runs setupMPC.m) is loaded; the controller
parameters are taken from its ``controller(1).modelPredictiveControl`` struct, and the Simulink
subsystem 'Subsystem/Model Predictive Controller' (variant ``controller.MPC == 1``) is ported as
the solver plugin :class:`mpc_controller.MPCController` driving pto(1) (Translational PTO
Actuation Force). See ``mpc_controller.py`` for the MATLAB -> Python mapping and the
Rate-Transition timing.
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "applications")))
from _common import app_dir, load_case, run_case, savefig, cli  # noqa: E402

APP = "Controls/MPC"
_spec = importlib.util.spec_from_file_location("_wecsim_app_mpc_controller", Path(__file__).with_name("mpc_controller.py"))
M = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = M
_spec.loader.exec_module(M)

# WEC-Sim docs (docs/user/advanced_features.rst, "Model Predictive Control (MPC)") table
DOC = {"maxPos": 4.02, "maxVel": 2.95, "maxForce_kN": 2180.0, "maxForceChange_kNs": 1500.0,
       "peakPower_kW": 4870.0, "avgPower_kW": 300.0}


def mpc_params(case):
    """controller(1).modelPredictiveControl from the interpreted wecSimInputFile.m."""
    mp = case["namespace"]["controller"][1].modelPredictiveControl
    keys = ("maxPTOForce", "maxPTOForceChange", "maxPos", "maxVel", "rScale", "Ho", "predictionHorizon",
            "dt", "order", "yLen", "coeffFile")
    return {k: (getattr(mp, k) if k == "coeffFile" else float(getattr(mp, k))) for k in keys}


def h5_path(case):
    f = case["body"][0].h5File
    return Path(case["dir"]) / str(f if isinstance(f, (str, Path)) else f[0])


def build_controller(case, timing="multitasking", keep_qp=True):
    simu, body = case["simu"], case["body"][0]
    mpc = mpc_params(case)
    h5 = h5_path(case)
    ctrl = M.setup_mpc(mpc, h5, Path(case["dir"]) / mpc["coeffFile"], rho=simu.rho, g=simu.gravity, sim_dt=simu.dt)
    # cross-check against setupMPC.m as evaluated by the MATLAB-input interpreter
    ns = case["namespace"]["controller"][1].MPCSetup
    for k in ("H", "Sx", "Su", "Sv", "Q", "R"):
        ref = np.asarray(getattr(ns, k), float)
        assert np.allclose(ctrl["MPCSetup"][k], ref, rtol=1e-9, atol=1e-12 * np.abs(ref).max()), k
    return ctrl, M.MPCController(case["pto"][0], ctrl, timing=timing, keep_qp=keep_qp)


def simulate(timing="multitasking", end_time=None):
    case = load_case(APP)
    ctrl, plug = build_controller(case, timing)
    out = run_case(case, plugins=[plug], end_time=end_time)
    return case, ctrl, plug, out


def metrics(case, plug, out):
    """userDefinedFunctions.m printouts (power of controller1_out over the last 10 wave periods)."""
    L = plug.arrays()
    t = L["time"]
    T = float(case["waves"].period)
    i0 = int(np.argmin(np.abs(t - (t[-1] - 10 * T))))
    b = out.bodies[0]
    z = b.position[:, 2] - case["body"][0].centerGravity[2]
    dFdt = np.gradient(L["force"]) / case["simu"].dt
    return dict(meanPower_kW=float(L["power"][i0:].mean() / 1e3),
                peakPower_kW=float(np.abs(L["power"][i0:]).max() / 1e3),
                peakPowerAll_kW=float(np.abs(L["power"]).max() / 1e3),
                maxPos=float(np.abs(z).max()), maxVel=float(np.abs(b.velocity[:, 2]).max()),
                maxForce_kN=float(np.abs(L["force"]).max() / 1e3),
                maxForceChange_kNs=float(np.abs(dFdt).max() / 1e3),
                infeasibleCount=int(plug.infeasibleCount), nQP=len(plug.qp_log),
                plantVelErrMax=float(np.abs(L["plant_vel"] - L["velocity"]).max()))


def check_qps(plug, mpc, n=6):
    """QP cross-checks on the n solves with the largest active sets (+ first one): SLSQP + KKT."""
    ok = [q for q in plug.qp_log if q["res"].exitflag == 1]
    qs = sorted(ok, key=lambda q: -len(q["res"].active))[:n] + ok[:1]
    rows = []
    for q in qs:
        H, f, A, B, r = q["H"], q["f"], q["A"], q["B"], q["res"]
        k = M.kkt_check(H, f, A, B, r.x)
        xs, fs, _ = M.slsqp_solve(H, f, A, B)
        rows.append(dict(t=q["t"], n_active=len(r.active), f_as=r.fval, f_slsqp=fs,
                         rel_dobj=abs(r.fval - fs) / max(abs(fs), 1e-300),
                         du0=abs(r.x[0] - xs[0]) / mpc["maxPTOForceChange"],
                         viol_rel=k["violation"] / mpc["maxPTOForce"], stationarity=k["stationarity"]))
    # every QP: constraints honoured to round-off, |dF| bound exact
    worst = max(max((q["A"] @ q["res"].x - q["B"]).max(), 0.0) / np.abs(q["B"]).max()
                for q in plug.qp_log if q["res"].exitflag == 1)
    return rows, float(worst)


def plot_freq_dep(case, run_file, outdir, show):
    """plotFreqDep.m: C(w) bode plot; fit (tfest replacement) and coeff.mat overlaid."""
    import matplotlib.pyplot as plt

    h5 = h5_path(case)
    w, C = M.freq_dep(h5, case["simu"].rho)
    coeff = M.load_coeff(Path(case["dir"]) / mpc_params(case)["coeffFile"])
    num, den = M.tf_fit(w, C)
    ww = np.geomspace(w.min(), w.max(), 400)
    fig, ax = plt.subplots(2, 1, figsize=(7, 6), sharex=True)
    ax[0].semilogx(w, 20 * np.log10(np.abs(C)), "k", lw=2, label="BEM  C(w) = B + jw(A - A_inf)")
    for (n, d), lab, st in (((coeff["KradNum"], coeff["KradDen"]), "coeff.mat (MATLAB tfest)", "-o"),
                            ((num, den), "Python fit (SK + LM)", "--")):
        e = M.tf_eval(n, d, ww)
        ax[0].semilogx(ww, 20 * np.log10(np.abs(e)), st, ms=2, label=lab)
        ax[1].semilogx(ww, np.degrees(np.angle(e)), st, ms=2)
    ax[1].semilogx(w, np.degrees(np.angle(C)), "k", lw=2)
    ax[0].set_ylabel("mag (dB)"); ax[1].set_ylabel("phase (deg)"); ax[1].set_xlabel("freq (rad/s)")
    for a in ax:
        a.grid(True, which="both")
    ax[0].legend(fontsize=8)
    ax[0].set_title("plotFreqDep.m: frequency-dependent radiation term")
    savefig(fig, run_file, "plotFreqDep_bode", outdir, show)
    rel = lambda n, d: float(np.linalg.norm(M.tf_eval(n, d, w) - C) / np.linalg.norm(C))  # noqa: E731
    return dict(fit_err_coeff=rel(coeff["KradNum"], coeff["KradDen"]), fit_err_python=rel(num, den),
                fit_num=num.tolist(), fit_den=den.tolist())


def figures(case, out, plug, run_file, outdir, show, compare=None):
    """userDefinedFunctions.m plots."""
    import matplotlib.pyplot as plt

    simu, waves = case["simu"], case["waves"]
    mpc = mpc_params(case)
    savefig(waves.plotElevation(simu.rampTime), run_file, "wave_elevation", outdir, show)
    try:
        savefig(waves.plotSpectrum(), run_file, "wave_spectrum", outdir, show)
    except Exception:  # noqa: BLE001  (try/catch as in userDefinedFunctions.m)
        pass
    savefig(out.plotResponse(1, 3), run_file, "body1_heave_response", outdir, show)
    savefig(out.plotForces(1, 3), run_file, "body1_heave_forces", outdir, show)
    L = plug.arrays()
    t = L["time"]
    b = out.bodies[0]
    z = b.position[:, 2] - case["body"][0].centerGravity[2]
    dFdt = np.gradient(L["force"]) / simu.dt
    specs = [("controller_power", "Controller Power", "Power (kW)", t, L["power"] / 1e3, None),
             ("heave_position", "Heave Position", "Position (m)", b.time, z, mpc["maxPos"]),
             ("heave_velocity", "Heave Velocity", "Velocity (m/s)", b.time, b.velocity[:, 2], mpc["maxVel"]),
             ("pto_force", "PTO Force", "Force (kN)", t, L["force"] / 1e3, mpc["maxPTOForce"] / 1e3),
             ("pto_force_change", "PTO Force Change", "Force Change (kN/s)", t, dFdt / 1e3, mpc["maxPTOForceChange"] / 1e3)]
    for name, title, ylab, x, y, lim in specs:
        fig, ax = plt.subplots(figsize=(7, 4.5))
        ax.plot(x, y, lw=0.8)
        if lim is not None:
            ax.axhline(lim, ls="--", color="k", lw=0.8)
            ax.axhline(-lim, ls="--", color="k", lw=0.8)
            pad = 250 if "kN" in ylab else 0.25
            ax.set_ylim(-(lim + pad), lim + pad)
        ax.set_title(title); ax.set_ylabel(ylab); ax.set_xlabel("Time (s)")
        savefig(fig, run_file, name, outdir, show)
    # extra: internal plant model vs WEC-Sim body; timing variants
    fig, ax = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
    ax[0].plot(t, L["velocity"], label="WEC-Sim body (PTO velocity)")
    ax[0].plot(t, L["plant_vel"], "--", label="MPC plant model state")
    ax[0].set_ylabel("heave velocity (m/s)"); ax[0].legend(fontsize=8)
    ax[1].plot(t, L["force"] / 1e3, label="applied PTO force")
    ax[1].plot(t, L["plant_force"] / 1e3, "--", label="plant-model force state")
    ax[1].set_ylabel("force (kN)"); ax[1].set_xlabel("Time (s)"); ax[1].legend(fontsize=8)
    ax[0].set_title(f"Plant model vs WEC-Sim body (timing = {plug.timing})")
    savefig(fig, run_file, "plant_model_vs_body", outdir, show)
    if compare:
        fig, ax = plt.subplots(figsize=(8, 4.5))
        for name, Lc in compare.items():
            ax.plot(Lc["time"], Lc["force"] / 1e3, lw=0.8, label=name)
        ax.axhline(mpc["maxPTOForce"] / 1e3, ls="--", color="k", lw=0.8)
        ax.axhline(-mpc["maxPTOForce"] / 1e3, ls="--", color="k", lw=0.8)
        ax.set_xlim(t[-1] - 80, t[-1]); ax.legend(fontsize=8)
        ax.set_title("PTO force for the Rate-Transition timing variants"); ax.set_xlabel("Time (s)")
        ax.set_ylabel("Force (kN)")
        savefig(fig, run_file, "timing_variants_force", outdir, show)


def main(short=False, outdir=None, show=False):
    end = 125.0 if short else None
    case, ctrl, plug, out = simulate("multitasking", end)
    mpc = mpc_params(case)
    L = plug.arrays()
    for k, v in L.items():
        assert np.all(np.isfinite(v)), k
    # the plugin force is the PTO actuation force in the WEC-Sim output
    p = out.ptos[0]
    fa = np.interp(np.asarray(p.time).ravel(), L["time"], L["force"])
    assert np.allclose(np.asarray(p.forceActuation)[:, 2], fa, atol=1e-6 * max(1.0, np.abs(fa).max()))
    S = ctrl["MPCSetup"]
    hit = int(mpc["Ho"] + mpc["order"]) + 1                     # first QP at k = Ho+order+1
    t_first = hit * mpc["dt"]
    assert plug.qp_log and abs(plug.qp_log[0]["t"] - t_first) < 1e-9, plug.qp_log[0]["t"]
    assert np.all(L["force"][L["time"] < t_first + mpc["dt"] - 1e-9] == 0.0)   # 1 period delay
    # constraints: |dF| <= maxPTOForceChange exactly; QP constraints honoured to round-off
    assert np.abs(L["dF_cmd"]).max() <= mpc["maxPTOForceChange"] * (1 + 1e-12)
    assert all(q["res"].exitflag in (1, -2) for q in plug.qp_log)   # solved or proven infeasible
    qp_rows, worst = check_qps(plug, mpc)
    assert worst < 1e-12, worst
    for r in qp_rows:
        assert r["rel_dobj"] < 1e-6 and r["du0"] < 1e-4 and r["stationarity"] < 1e-8, r
    # applied force bounded by maxPTOForce + one period of the maximum rate (multitasking lag)
    assert np.abs(L["force"]).max() <= mpc["maxPTOForce"] + mpc["dt"] * mpc["maxPTOForceChange"] + 1e-6
    m = metrics(case, plug, out)
    # the open-loop plant model (coeff.mat radiation fit) tracks the WEC-Sim body
    assert m["plantVelErrMax"] < 0.1, m
    res = {"HpInk": S["HpInk"], "t_first_QP": t_first, "qp_worst_violation_rel": worst,
           "qp_max_rel_dobj_vs_slsqp": max(r["rel_dobj"] for r in qp_rows), **m}
    compare = None
    if not short:
        # absorbed (negative) power of the right size: WEC-Sim docs quote 300 kW average
        assert -400 < m["meanPower_kW"] < -150, m
        assert m["maxForceChange_kNs"] <= mpc["maxPTOForceChange"] / 1e3 * (1 + 1e-9)
        compare = {"multitasking": L}
        for tm in ("multitasking_literal", "singletasking"):
            c2, _, p2, o2 = simulate(tm)
            m2 = metrics(c2, p2, o2)
            compare[tm] = p2.arrays()
            res.update({f"{tm}_{k}": v for k, v in m2.items() if k in ("meanPower_kW", "maxPos", "maxVel", "maxForce_kN")})
            if tm == "singletasking":
                # plant force == applied force -> the force constraint is met exactly
                assert m2["maxForce_kN"] <= mpc["maxPTOForce"] / 1e3 * (1 + 1e-9), m2
                assert m2["maxPos"] < mpc["maxPos"] + 0.1 and m2["maxVel"] < mpc["maxVel"] + 0.1, m2
            if tm == "multitasking_literal":   # same dF sequence, force shifted by one period
                d1 = np.asarray(L["dF_cmd"]); d2 = np.asarray(compare[tm]["dF_cmd"])
                assert np.allclose(d1, d2, atol=1e-6 * mpc["maxPTOForceChange"])
        res.update(plot_freq_dep(case, __file__, outdir, show))
        assert res["fit_err_python"] < 1.02 * res["fit_err_coeff"]
    figures(case, out, plug, __file__, outdir, show, compare)
    print("MPC (timing=multitasking): " + ", ".join(f"{k}={v:.4g}" for k, v in m.items()))
    print("WEC-Sim docs:              " + ", ".join(f"{k}={v:.4g}" for k, v in DOC.items()))
    for r in qp_rows:
        print(f"  QP t={r['t']:.1f}s active={r['n_active']} obj={r['f_as']:.6e} SLSQP={r['f_slsqp']:.6e} "
              f"rel={r['rel_dobj']:.1e} |du0|/max={r['du0']:.1e} KKT={r['stationarity']:.1e}")
    return res


if __name__ == "__main__":
    cli(main)
