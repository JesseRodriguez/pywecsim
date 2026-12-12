"""WEC-Sim_Applications/Controls/Declutching -- sphere with a declutching controller.

declutch.slx: 'Declutching Controller' = MATLAB Function ``declutching.m`` + three Memory blocks
(tDeclutch, tNormal, velPrev) reading velocity(3) of the PTO response bus; output force into the
"Translational PTO Actuation Force" block (:class:`wecsim.controls.DeclutchingController`). Also
ports optimalTimeCalc.m, mcrBuildTimes.m and the wecSimMCR + userDefinedFunctionsMCR.m sweep.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "applications")))
from _common import cli, savefig  # noqa: E402
from Controls._controls_common import (bode_figure, expected_power, mcr_figure, run_app,  # noqa: E402
                                       run_mcr, sphere_impedance)

APP = "Controls/Declutching"


def optimal_time(H, T):
    """optimalTimeCalc.m (Declutching variant)."""
    imp = sphere_impedance(APP, H, T)
    i, w = imp["omegaIndex"], imp["omega"]
    KpOpt = float(np.sqrt(imp["radiationDamping"][i] ** 2
                          + (imp["hydrostaticStiffness"] / w - w * (imp["mass"] + imp["addedMass"][i])) ** 2))
    return imp, dict(optDeclutchTime=0.5 * (imp["resonantPeriod"] - T), KpOpt=KpOpt)


def mcr_build_times():
    """mcrBuildTimes.m"""
    return {"header": ["controller(1).declutching.declutchTime"], "cases": np.linspace(0, 1.2, 13).reshape(-1, 1)}


def main(short=False, outdir=None, show=False):
    case, out, ctl, meanP = run_app(APP, __file__, short, outdir, show)
    H, T = float(case["waves"].height), float(case["waves"].period)
    imp, opt = optimal_time(H, T)
    savefig(bode_figure(imp, "Declutching: intrinsic impedance"), __file__, "optimalTimeCalc_bode", outdir, show)
    print(f"optimalTimeCalc: optDeclutchTime = {opt['optDeclutchTime']:.4f} s (negative: the sphere's resonance "
          f"period is shorter than the wave period), KpOpt = {opt['KpOpt']:.6g}, P_max = {imp['P_max']:.6g} W")
    lt = np.asarray(ctl.log["time"])
    sw = np.asarray(ctl.log["switched"], bool)
    on = np.flatnonzero(np.diff(sw.astype(int)) == 1)
    off = np.flatnonzero(np.diff(sw.astype(int)) == -1)
    durs = np.array([lt[o] - lt[s] for s in on for o in off[off > s][:1]])
    f_decl = np.abs(np.asarray(ctl.log["force"])[sw]).max()
    print(f"mean power (last 10 periods) = {meanP:.6g} W; declutch durations {durs.min():.3f}-{durs.max():.3f} s "
          f"(declutchTime {ctl.switchTime}); max |F| while declutched = {f_decl}")
    assert meanP < 0 and f_decl == 0.0
    assert np.allclose(durs, ctl.switchTime, atol=1.5 * ctl.dt), durs
    res = dict(meanPower=meanP, declutchTime=float(ctl.switchTime), n_declutch=int(durs.size), **opt,
               P_max=imp["P_max"], P_passive_same_Kp_theory=expected_power(imp, ctl.Kp))
    if not short:
        mcr = mcr_build_times()
        s = run_mcr(APP, mcr)
        x = mcr["cases"][:, 0]
        mcr_figure(x, s["meanPower"], "Declutching Time (s)", "Mean Power vs. Declutching Time", 0.4166,
                   __file__, outdir, show)
        # declutchTime = 0 is (up to one dt per zero crossing) a passive damper: linear theory
        P0 = expected_power(imp, ctl.Kp)
        print(f"MCR: declutchTime=0 -> {s['meanPower'][0]:.6g} W vs passive theory {P0:.6g} W; "
              f"best declutch time {x[np.argmin(s['meanPower'])]:.2f} s")
        assert abs(s["meanPower"][0] / P0 - 1) < 0.01
        res.update(mcr_best_declutchTime=float(x[np.argmin(s["meanPower"])]), mcr_meanPower=s["meanPower"].tolist())
    return res


if __name__ == "__main__":
    cli(main)
