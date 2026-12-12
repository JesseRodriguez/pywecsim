"""WEC-Sim_Applications/Controls/Passive (P) -- sphere with a passive (proportional) controller.

passive.slx: 'Proportional Controller1' reads the PTO response bus velocity(3) and feeds
``F = -controller(1).proportional.Kp * v`` into the "Translational PTO Actuation Force" block
(:class:`wecsim.controls.PassiveController`). Also ports optimalGainCalc.m, mcrBuildGains.m and
the wecSimMCR + userDefinedFunctionsMCR.m gain sweep.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "applications")))
from _common import cli  # noqa: E402
from Controls._controls_common import (bode_figure, expected_power, mcr_figure, run_app,  # noqa: E402
                                       run_mcr, sphere_impedance)
from _common import savefig  # noqa: E402

APP = "Controls/Passive (P)"


def optimal_gain(H, T):
    """optimalGainCalc.m (note: it uses added_mass.inf_freq, as the MATLAB script does)."""
    imp = sphere_impedance(APP, H, T, added_mass="inf")
    i, w = imp["omegaIndex"], imp["omega"]
    KpOpt = float(np.sqrt(imp["radiationDamping"][i] ** 2
                          + (imp["hydrostaticStiffness"] / w - w * (imp["mass"] + imp["addedMass"][i])) ** 2))
    return imp, KpOpt, expected_power(imp, KpOpt)


def mcr_build_gains():
    """mcrBuildGains.m"""
    return {"header": ["controller(1).proportional.Kp"],
            "cases": np.linspace(4.8345e5, 12.8345e5, 9).reshape(-1, 1)}


def main(short=False, outdir=None, show=False):
    case, out, ctl, meanP = run_app(APP, __file__, short, outdir, show)
    H, T = float(case["waves"].height), float(case["waves"].period)
    Kp = float(ctl.Kp)
    imp, KpOpt, P_opt = optimal_gain(H, T)
    savefig(bode_figure(imp, "Passive (P): intrinsic impedance"), __file__, "optimalGainCalc_bode", outdir, show)
    # frequency-domain reference for validation: same impedance but with A(w) interpolated at the
    # wave frequency (the time-domain model's radiation convolution reproduces A(w), B(w) exactly)
    imp_w = sphere_impedance(APP, H, T)
    P_lin = expected_power(imp_w, Kp)
    i, w = imp_w["omegaIndex"], imp_w["omega"]
    KpOpt_w = float(np.sqrt(imp_w["radiationDamping"][i] ** 2 + (imp_w["hydrostaticStiffness"] / w
                                                                  - w * (imp_w["mass"] + imp_w["addedMass"][i])) ** 2))
    res = dict(Kp=Kp, meanPower=meanP, P_theory=P_lin, KpOpt_script=KpOpt, KpOpt_Aw=KpOpt_w, P_opt_theory=P_opt, P_max=imp["P_max"])
    print(f"Controller Power (mean of last 10 periods): {meanP:.6g} W   (linear theory {P_lin:.6g} W)")
    print(f"KpOpt with A(w) = {KpOpt_w:.6g} (the 'Theoretical Optimal' line of userDefinedFunctionsMCR.m: 8.8345e5)")
    print(f"optimalGainCalc: KpOpt = {KpOpt:.6g}, P(KpOpt) = {P_opt:.6g} W, P_max = {imp['P_max']:.6g} W")
    assert meanP < 0                           # absorbed power is negative (force*velocity)
    if not short:
        assert abs(meanP / P_lin - 1) < 0.005, (meanP, P_lin)
        mcr = mcr_build_gains()
        s = run_mcr(APP, mcr)
        kp = mcr["cases"][:, 0]
        mcr_figure(kp, s["meanPower"], "Proportional Gain/Damping (Ns/m)", "Mean Power vs. Proportional Gain",
                   8.8345e5, __file__, outdir, show)
        th = np.array([expected_power(imp_w, k) for k in kp])
        assert np.max(np.abs(s["meanPower"] / th - 1)) < 0.005, (s["meanPower"], th)
        res.update(mcr_best_Kp=float(kp[np.argmin(s["meanPower"])]), mcr_meanPower=s["meanPower"].tolist())
    return res


if __name__ == "__main__":
    cli(main)
