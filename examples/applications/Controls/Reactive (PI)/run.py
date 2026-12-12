"""WEC-Sim_Applications/Controls/Reactive (PI) -- sphere with a reactive (PI) controller.

reactive.slx: 'Proportional Integral Controller1' reads velocity(3) and position(3) of the PTO
response bus and feeds ``F = -Kp*v - Ki*x`` into the "Translational PTO Actuation Force" block
(:class:`wecsim.controls.ReactiveController`). Also ports optimalGainCalc.m, mcrBuildGains.m and
the wecSimMCR + userDefinedFunctionsMCR.m (Kp, Ki) sweep.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "applications")))
from _common import cli, savefig  # noqa: E402
from Controls._controls_common import (bode_figure, expected_power, run_app, run_mcr,  # noqa: E402
                                       sphere_impedance)

APP = "Controls/Reactive (PI)"


def optimal_gains(H, T):
    """optimalGainCalc.m: Kp = B(w), Ki = -(-w^2 (m + A(w)) + K)."""
    imp = sphere_impedance(APP, H, T)
    i, w = imp["omegaIndex"], imp["omega"]
    KpOpt = float(imp["radiationDamping"][i])
    KiOpt = float(-(-w ** 2 * (imp["mass"] + imp["addedMass"][i]) + imp["hydrostaticStiffness"]))
    return imp, KpOpt, KiOpt, expected_power(imp, KpOpt, KiOpt)


def mcr_build_gains():
    """mcrBuildGains.m (incl. its loop-index swap, which yields the same 9x9 grid)."""
    Kp = np.linspace(1.8181e4, 8.0181e4, 9)
    Ki = np.linspace(-6.0355e5, -5.4355e5, 9)
    rows = [[Kp[jj], Ki[ii]] for jj in range(len(Ki)) for ii in range(len(Kp))]
    return {"header": ["controller(1).proportionalIntegral.Kp", "controller(1).proportionalIntegral.Ki"],
            "cases": np.array(rows)}


def main(short=False, outdir=None, show=False):
    case, out, ctl, meanP = run_app(APP, __file__, short, outdir, show)
    H, T = float(case["waves"].height), float(case["waves"].period)
    imp, KpOpt, KiOpt, P_opt = optimal_gains(H, T)
    savefig(bode_figure(imp, "Reactive (PI): intrinsic impedance"), __file__, "optimalGainCalc_bode", outdir, show)
    P_lin = expected_power(imp, ctl.Kp, ctl.Ki)
    print(f"Controller Power (mean of last 10 periods): {meanP:.6g} W   (linear theory {P_lin:.6g} W)")
    print(f"optimalGainCalc: Kp = {KpOpt:.6g}, Ki = {KiOpt:.6g}, P = {P_opt:.6g} W, P_max = {imp['P_max']:.6g} W")
    res = dict(Kp=float(ctl.Kp), Ki=float(ctl.Ki), meanPower=meanP, P_theory=P_lin, KpOpt=KpOpt, KiOpt=KiOpt,
               P_opt_theory=P_opt, P_max=imp["P_max"])
    if not short:   # short run (60 s, ramp 50 s) is still in the resonant transient
        assert meanP < 0
        assert abs(meanP / P_lin - 1) < 0.01, (meanP, P_lin)
        mcr = mcr_build_gains()
        s = run_mcr(APP, mcr)
        kps, kis = np.unique(mcr["cases"][:, 0]), np.unique(mcr["cases"][:, 1])
        P = np.zeros((kis.size, kps.size))
        i = 0
        for a in range(kps.size):              # userDefinedFunctionsMCR.m loop order
            for b in range(kis.size):
                P[b, a] = s["meanPower"][i]
                i += 1
        import matplotlib.pyplot as plt
        fig = plt.figure(figsize=(7, 5))
        ax = fig.add_subplot(projection="3d")
        X, Y = np.meshgrid(kps, kis)
        ax.plot_surface(X, Y, P, cmap="jet")
        ax.set_xlabel("Proportional Gain/Damping (Ns/m)")
        ax.set_ylabel("Integral Gain/Stiffness (N/m)")
        ax.set_zlabel("Mean Controller Power (W)")
        ax.set_title("Mean Power vs. Proportional and Integral Gains")
        savefig(fig, __file__, "mcr_mean_power_surface", outdir, show)
        th = np.array([expected_power(imp, kp, ki) for kp, ki in mcr["cases"]])
        err = np.abs(s["meanPower"] / th - 1)
        print(f"MCR: max |sim/theory - 1| = {err.max():.3%}; best case Kp={mcr['cases'][np.argmin(s['meanPower'])]}")
        assert err.max() < 0.02, err
        res.update(mcr_best=mcr["cases"][np.argmin(s["meanPower"])].tolist(), mcr_max_rel_err=float(err.max()))
    return res


if __name__ == "__main__":
    cli(main)
