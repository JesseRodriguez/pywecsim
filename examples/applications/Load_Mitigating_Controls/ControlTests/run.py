"""WEC-Sim_Applications/Load_Mitigating_Controls/ControlTests -- self-tuning, load-mitigating
PI feedback controller of the 3-DOF WaveBot (surge/heave/pitch) in irregular waves.

WaveBot3Dof_Control.slx: user 'Subsystem' (spectral estimation of the excitation from the
identified impedance ``Z_included.mat`` + multi-objective gain optimizer (fminsearch) + weight
adaptation + PI_D_Controller) drives the ``Actuation`` inport of a modified Floating (3DOF)
constraint. Ported as :class:`_lmc.LoadMitigatingController` (constraint joint-force plugin,
see ``../_lmc.py`` for the block-by-block mapping and sample-time handling).

The MCR study (``wecSimMCR`` with ``mcrWeights.mat``: header ``WeightCase``, 51 static weight
matrices: power only, then a sweep of the PTO-load weight W2 = 0.01..10 and of the fatigue
weight W3 = 1e-4..1) is run in parallel; userDefinedFunctions.m logs F_PTO (predicted sum of
|PTO force| spectrum), F_TOT (predicted fatigue damage Df) and the controller gains.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "applications")))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import savefig, cli, run_case  # noqa: E402
import _lmc  # noqa: E402

APP = "Load_Mitigating_Controls/ControlTests"
DOF = ("surge", "heave", "pitch")


def run_single(end_time=None):
    m = _lmc.control_tests_model()
    m["dir"] = Path(m["simu"].caseDir)
    plugins = m["plugins"](m)
    out = run_case(m, plugins=plugins, end_time=end_time, response=False)
    return m, _lmc.control_tests_udf(1, None, out, m)


def run_mcr(end_time=None, n_jobs=12):
    from wecsim.mcr import wecSimMCR
    over = {"simu.endTime": float(end_time)} if end_time else None
    return wecSimMCR(_lmc.control_tests_model, parallel=n_jobs > 1, n_jobs=n_jobs, summary=None,
                     overrides=over, userDefinedFunctionsMCR=_lmc.control_tests_udf)


def _single_figures(s, outdir, show):
    import matplotlib.pyplot as plt
    t = s["time"]
    fig, ax = plt.subplots(3, 1, figsize=(9, 8), sharex=True)
    labels = [("Kp", "Ki")] * 3
    for i in range(3):
        ax[i].plot(t, s["Gains"][:, 2 * i], label=f"Kp {DOF[i]}")
        ax2 = ax[i].twinx()
        ax2.plot(t, s["Gains"][:, 2 * i + 1], "C1", label=f"Ki {DOF[i]}")
        ax[i].set_ylabel(f"Kp {DOF[i]}"); ax2.set_ylabel(f"Ki {DOF[i]}", color="C1")
        ax[i].grid(alpha=0.4)
    ax[0].set_title("Self-tuned PI gains (gainOptimizer every 8 s)"); ax[-1].set_xlabel("Time (s)")
    del labels
    savefig(fig, __file__, "gains", outdir, show)
    fig, ax = plt.subplots(3, 2, figsize=(10, 8), sharex=True)
    for i in range(3):
        ax[i, 0].plot(t, s["u"][:, i]); ax[i, 0].set_ylabel(f"F_actuation {DOF[i]}")
        ax[i, 1].plot(t, s["vel"][:, i], "C2"); ax[i, 1].set_ylabel(f"velocity {DOF[i]}")
        ax[i, 0].grid(alpha=0.4); ax[i, 1].grid(alpha=0.4)
    ax[-1, 0].set_xlabel("Time (s)"); ax[-1, 1].set_xlabel("Time (s)")
    savefig(fig, __file__, "actuation_velocity", outdir, show)
    fig, ax = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
    for i in range(3):
        ax[0].plot(s["slow_time"], s["F_PTO"][:, i], "o-", label=DOF[i])
        ax[1].semilogy(s["slow_time"], np.maximum(s["F_TOT"][:, i], 1e-12), "o-", label=DOF[i])
    ax[0].set_ylabel("F_PTO (sum |F_PTO(w)|)"); ax[1].set_ylabel("F_TOT (fatigue damage Df)")
    ax[1].set_xlabel("Time (s)"); ax[0].legend(); ax[0].grid(alpha=0.4); ax[1].grid(alpha=0.4)
    savefig(fig, __file__, "F_PTO_F_TOT", outdir, show)


def _mcr_figures(W, U, outdir, show):
    import matplotlib.pyplot as plt
    i2, i3 = slice(1, 26), slice(26, 51)
    w2 = np.array([w[1, 1] for w in W[i2]]); w3 = np.array([w[1, 2] for w in W[i3]])
    FP = np.array([u["F_PTO"][-1] for u in U]); FT = np.array([u["F_TOT"][-1] for u in U])
    Pa = np.array([u["Pabs_mean_2nd_half"] for u in U])
    G = np.array([u["Gains"][-1] for u in U])
    fig, ax = plt.subplots(2, 2, figsize=(11, 8))
    for i in range(3):
        ax[0, 0].semilogx(w2, FP[i2, i], "o-", ms=3, label=DOF[i])
        ax[0, 1].loglog(w3, np.clip(FT[i3, i], 1e-3, 1e6), "o-", ms=3, label=DOF[i])
        ax[1, 0].semilogx(w2, Pa[i2, i], "o-", ms=3, label=DOF[i])
        ax[1, 1].semilogx(w3, np.clip(Pa[i3, i], -10, 40), "o-", ms=3, label=DOF[i])
    ax[0, 0].semilogx(w2, np.abs(G[i2, 2]) / 10, "k--", lw=1, label="|Kp heave| / 10")
    for a in (ax[0, 1], ax[1, 1]):
        a.axvspan(w3[19], w3[-1], color="r", alpha=0.08, label="pitch-Df runaway")
    ax[0, 0].set_ylabel("F_PTO = sum|F_PTO(w)| at t_end"); ax[0, 0].set_xlabel("W2 (all DOFs)")
    ax[1, 0].set_ylabel("mean absorbed mech. power (W)"); ax[1, 0].set_xlabel("W2")
    ax[0, 1].set_ylabel("F_TOT = Df at t_end (clipped)"); ax[0, 1].set_xlabel("W3 (heave; pitch x10)")
    ax[1, 1].set_ylabel("mean absorbed mech. power (W, clipped)"); ax[1, 1].set_xlabel("W3")
    for a in ax.ravel():
        a.grid(True, which="both", alpha=0.4); a.legend(fontsize=8)
    fig.suptitle("wecSimMCR over mcrWeights.mat (static weights, 100 s irregular waves H=0.254 m, T=3.5 s)")
    savefig(fig, __file__, "mcr_weights", outdir, show)


def main(short=False, outdir=None, show=False):
    m, s = run_single(end_time=40.0 if short else None)
    t = s["time"]
    assert np.all(np.isfinite(s["u"])) and np.all(np.isfinite(s["vel"])) and np.all(np.isfinite(s["Gains"]))
    nslow = int(np.floor(t[-1] / 8.0 + 1e-9)) + 1
    assert len(s["slow_time"]) == nslow                     # optimizer every Ts*DownSample*32 = 8 s
    # t = 0: zero excitation estimate -> fminsearch returns its initial guesses
    assert np.allclose(s["Gains"][0], [-1000, 0, -1000, 500, -200, 0])
    G = s["Gains"][-1]
    # self-tuned gains: damping (Kp < 0) and a reactive integral term in surge and heave
    assert G[0] < 0 and G[2] < 0 and G[1] > 0 and G[3] > 0, G
    # predicted loads grow while the 256 s spectral window fills; heave dominates
    assert np.all(np.diff(s["F_PTO"][1:, 1]) > 0) and s["F_PTO"][-1, 1] > s["F_PTO"][-1, 0]
    # heave and surge absorb power (pitch: see README, sign convention of the pitch actuation)
    assert s["Pabs_mean_2nd_half"][1] > 0 and s["Pabs_mean_2nd_half"][0] > 0
    _single_figures(s, outdir, show)
    res = {"Kp_surge": float(G[0]), "Ki_surge": float(G[1]), "Kp_heave": float(G[2]), "Ki_heave": float(G[3]),
           "Kp_pitch": float(G[4]), "Ki_pitch": float(G[5])}
    for i in range(3):
        res[f"Pabs_{DOF[i]}"] = float(s["Pabs_mean_2nd_half"][i])
        res[f"F_PTO_{DOF[i]}_end"] = float(s["F_PTO"][-1, i])
        res[f"F_TOT_{DOF[i]}_end"] = float(s["F_TOT"][-1, i])
    print("final gains [Kp_s Ki_s Kp_h Ki_h Kp_p Ki_p]:", np.round(G, 2))
    print("mean absorbed mechanical power, 2nd half [W] (surge, heave, pitch):", np.round(s["Pabs_mean_2nd_half"], 3))
    if short:
        return res

    mcr = run_mcr()
    U = [r["user"] for r in mcr]
    W = [np.asarray(r["case"]["WeightCase"], float) for r in mcr]
    assert len(U) == 51
    # case 1 (= the input file's WeightCase) reproduces the single run exactly
    assert np.allclose(U[0]["Gains"], s["Gains"]) and np.allclose(U[0]["F_PTO"], s["F_PTO"])
    FP = np.array([u["F_PTO"][-1] for u in U]); FT = np.array([u["F_TOT"][-1] for u in U])
    ur = np.array([u["u_rms_2nd_half"] for u in U]); Pa = np.array([u["Pabs_mean_2nd_half"] for u in U])
    assert np.all(np.isfinite(FP)) and np.all(np.isfinite(FT)) and np.all(np.isfinite(ur))
    G = np.array([u["Gains"][-1] for u in U])
    Pa_ok = Pa
    # documentation.pdf (Eq. 7): penalizing sum|F_PTO| (W2, cases 2-26) trades absorbed power for
    # lower PTO load. Heave: Kp, F_PTO, rms actuation and power decrease monotonically until the
    # controller switches off (W2 >= 0.237); surge/pitch switch off already at W2 = 0.01.
    h = slice(0, 13)
    assert np.all(np.diff(FP[h, 1]) < 0) and np.all(np.diff(ur[h, 1]) < 0) and np.all(np.diff(Pa_ok[h, 1]) < 0)
    assert np.all(np.diff(np.abs(G[h, 2])) < 0) and np.allclose(G[12:26], 0, atol=0.01)
    assert np.allclose(G[1:26][:, [0, 1, 4, 5]], 0, atol=0.01)
    # penalizing Df (W3, cases 27-51): surge and heave fatigue damage decrease monotonically while
    # the optimum stays bounded (cases 27-45, W3 <= 0.1, pitch W3 <= 1) at almost unchanged power.
    # WaveBot_power flips the sign of the pitch Df weight ("to align with WS sign convention on
    # pitch force"), so the surge/pitch cost is unbounded below; for pitch W3 >= 1.47 (cases
    # 46-51) fminsearch runs into a closed-loop pole (predicted Df ~ 1e50) and the last cases
    # destabilize the device -- a property of the original cost function, not of the port.
    d = slice(26, 45)
    for i in (0, 1):
        assert np.all(np.diff(FT[[0] + list(range(26, 45)), i]) < 0), (i, FT[d, i])
    assert FT[44, 1] < 0.15 * FT[0, 1] and FT[44, 0] < 0.4 * FT[0, 0]
    assert np.all(Pa_ok[d, 1] > 0.8 * Pa_ok[0, 1])
    assert np.all(FT[45:51, 2] > 1e30)                      # pitch-Df runaway (see above)
    res.update(mcr_heave_F_PTO_ratio_W2_0p178=float(FP[11, 1] / FP[0, 1]),
               mcr_heave_Pabs_ratio_W2_0p178=float(Pa_ok[11, 1] / Pa_ok[0, 1]),
               mcr_heave_Df_ratio_W3_0p1=float(FT[44, 1] / FT[0, 1]),
               mcr_surge_Df_ratio_W3_0p1=float(FT[44, 0] / FT[0, 0]),
               mcr_heave_Pabs_ratio_W3_0p1=float(Pa_ok[44, 1] / Pa_ok[0, 1]),
               mcr_n_unstable_cases=int(np.sum(np.array([u["vel_rms_2nd_half"].max() for u in U]) > 1.0)))
    _mcr_figures(W, U, outdir, show)
    for k, v in res.items():
        if k.startswith("mcr_"):
            print(f"{k}: {v:.3f}")
    return res


if __name__ == "__main__":
    cli(main)
