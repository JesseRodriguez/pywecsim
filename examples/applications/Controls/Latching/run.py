"""WEC-Sim_Applications/Controls/Latching -- sphere with a latching controller.

latchTime.slx: 'Latching Controller' = MATLAB Function ``latchingTime.m`` + three Memory blocks
(tLatch, tNormal, velPrev) reading velocity(3) of the PTO response bus; output force into the
"Translational PTO Actuation Force" block (:class:`wecsim.controls.LatchingController`, which
reproduces Simulink's Memory-block timing). Also ports optimalTimeCalc.m, mcrBuildTimes.m and the
wecSimMCR + userDefinedFunctionsMCR.m latch-time sweep.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "applications")))
from _common import cli, savefig  # noqa: E402
from Controls._controls_common import (bode_figure, expected_power, mcr_figure, run_app,  # noqa: E402
                                       run_mcr, sphere_impedance)

APP = "Controls/Latching"


def optimal_time(H, T):
    """optimalTimeCalc.m"""
    imp = sphere_impedance(APP, H, T)
    i = imp["omegaIndex"]
    return imp, dict(optLatchTime=0.5 * (T - imp["resonantPeriod"]), KpOpt=float(imp["radiationDamping"][i]),
                     force=80 * (imp["mass"] + imp["addedMass"][i]))


def mcr_build_times():
    """mcrBuildTimes.m"""
    return {"header": ["controller(1).latching.latchTime"], "cases": np.linspace(2.0666, 2.9666, 25).reshape(-1, 1)}


def latch_intervals(t, force, v, Kp):
    """Time intervals where the controller is in the latched state (force != -Kp v)."""
    latched = np.abs(force + Kp * v) > 1e-6 * max(1.0, np.abs(force).max())
    edges = np.flatnonzero(np.diff(latched.astype(int)))
    return latched, edges


def main(short=False, outdir=None, show=False):
    import matplotlib.pyplot as plt

    case, out, ctl, meanP = run_app(APP, __file__, short, outdir, show)
    H, T = float(case["waves"].height), float(case["waves"].period)
    imp, opt = optimal_time(H, T)
    savefig(bode_figure(imp, "Latching: intrinsic impedance"), __file__, "optimalTimeCalc_bode", outdir, show)
    print(f"optimalTimeCalc: optLatchTime = {opt['optLatchTime']:.4f} s, KpOpt = {opt['KpOpt']:.6g}, "
          f"force = {opt['force']:.6g}, P_max = {imp['P_max']:.6g} W")
    b = out.bodies[0]
    t, v = b.time, b.velocity[:, 2]
    fig, ax = plt.subplots()
    ax.plot(t, v, label="Velocity")
    ax.set_xlabel("Time (s)"); ax.set_ylabel("Velocity (m/s)"); ax.set_ylim(-10, 10)
    ax2 = ax.twinx()
    ax2.plot(t, b.forceExcitation[:, 2] / 1000, color="C1", label="Excitation force")
    ax2.set_ylabel("Excitation Force (kN)")
    ax.set_xlim((200, 220) if t[-1] >= 220 else (max(0, t[-1] - 20), t[-1]))
    ax.set_title("Latching")
    savefig(fig, __file__, "latching_velocity_excitation", outdir, show)
    # latching check: during the latch the body is (almost) at rest for latchTime seconds
    lt = np.asarray(ctl.log["time"])
    latched = np.asarray(ctl.log["switched"], bool)
    on = np.flatnonzero(np.diff(latched.astype(int)) == 1)
    off = np.flatnonzero(np.diff(latched.astype(int)) == -1)
    durs = np.array([lt[o] - lt[s] for s in on for o in off[off > s][:1]])
    ss = t > (t[-1] / 2)
    v_latch = np.abs(np.interp(lt[latched], t, v)).max() if latched.any() else np.nan
    print(f"mean power (last 10 periods) = {meanP:.6g} W; latch durations {durs.min():.3f}-{durs.max():.3f} s "
          f"(latchTime {ctl.switchTime}); max |v| while latched {v_latch:.3g} m/s vs {np.abs(v[ss]).max():.3g} free")
    assert meanP < 0
    assert np.allclose(durs, ctl.switchTime, atol=1.5 * ctl.dt), durs
    res = dict(meanPower=meanP, latchTime=float(ctl.switchTime), n_latches=int(durs.size), **opt, P_max=imp["P_max"])
    P_passive = expected_power(imp, ctl.Kp)
    res["P_passive_same_Kp_theory"] = P_passive
    if not short:
        assert v_latch < 0.1 * np.abs(v[ss]).max()
        assert meanP < 5 * P_passive          # latching multiplies the power of the bare damper
        mcr = mcr_build_times()
        s = run_mcr(APP, mcr)
        x = mcr["cases"][:, 0]
        mcr_figure(x, s["meanPower"], "Latching Time (s)", "Mean Power vs. Latching Time", 2.6666,
                   __file__, outdir, show)
        best = float(x[np.argmin(s["meanPower"])])
        print(f"MCR: best latch time {best:.4f} s (theory {opt['optLatchTime']:.4f} s)")
        assert abs(best - opt["optLatchTime"]) < 0.3
        res.update(mcr_best_latchTime=best, mcr_meanPower=s["meanPower"].tolist())
    return res


if __name__ == "__main__":
    cli(main)
