"""WEC-Sim_Applications/WECCCOMP/WECCCOMP -- WaveStar arm of the WEC Control Competition.

Five-body Simscape mechanism (float + arm pivoting about A on the frame, BC rod and linear motor
closing the loop through the 'Linear Motor' prismatic PTO) in JONSWAP waves. The reference
controller (Rotary variant) has all gains zero (mc = cc = kc = 0) and pto(1).damping = 0, i.e.
the reference case simulates the *uncontrolled* device: zero absorbed power by construction.

Ported user blocks (see ../_wavestar.py and README.md): Linear Motor (pto(1) as a translational
PTO actuation force between Motor and BC with the rigid-transform frame), Wave Gauge 1-3,
float_accel (Delay), Controller/Rotary (lin2rot, WECCCOMP Controller, rot2lin), and the
userDefinedFunctions.m / userDefinedFunctionsMCR.m post-processing (power, EC, power matrix).
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "applications")))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import cli, load_case, run_case, savefig  # noqa: E402
from _wavestar import (RotaryController, evaluation_criteria, fix_linear_motor_power,  # noqa: E402
                       plot_user_functions, setup_linear_motor, validate)

import matplotlib.pyplot as plt  # noqa: E402

APP = "WECCCOMP/WECCCOMP"


def run_wavestar(case, end_time=None, gains=None):
    pto = setup_linear_motor(case)
    ns = dict(case["namespace"])
    ns.update(gains or {})
    ctrl = RotaryController(pto, case["waves"], ns)
    out = run_case(case, plugins=[ctrl], end_time=end_time)
    fix_linear_motor_power(out, pto)
    return out, ctrl, pto


def run_mcr(end_time=None):
    """wecSimMCR over WECCCOMP_ss.mat (6 JONSWAP sea states) + userDefinedFunctionsMCR.m."""
    import scipy.io as sio
    from _common import app_dir
    m = sio.loadmat(app_dir(APP) / "WECCCOMP_ss.mat", squeeze_me=True, struct_as_record=False)["mcr"]
    rows = []
    for imcr, (H, T, gamma, ramp, endT) in enumerate(np.atleast_2d(m.cases), start=1):
        case = load_case(APP)
        w, s = case["waves"], case["simu"]
        w.height, w.period, w.gamma = float(H), float(T), float(gamma)    # header 'waves.H/T/gamma'
        s.rampTime, s.endTime = float(ramp), float(endT)
        out, ctrl, pto = run_wavestar(case, end_time=end_time)
        p = out.ptos[0]
        ec = evaluation_criteria(np.asarray(p.time), p.powerInternalMechanics[:, 2],
                                 p.forceInternalMechanics[:, 2], p.position[:, 2])
        rows.append(dict(imcr=imcr, H=H, T=T, gamma=gamma, power_average=ec["power_average"],
                         pto_damping=float(pto.damping), EC=ec["EC"],
                         pitch_std=float(np.std(out.bodies[0].position[ec["ii"]:, 4]))))
    return rows


def plot_mcr(rows, run_file, outdir, show):
    P = np.array([r["power_average"] for r in rows])
    mat = np.array([[P[3], P[4], P[5]], [P[0], P[1], P[2]]])
    fig, ax = plt.subplots()
    im = ax.imshow(mat, cmap="viridis")
    for (i, j), v in np.ndenumerate(mat):
        ax.text(j, i, f"{v:0.2f}", ha="center", va="center", color="w")
    fig.colorbar(im, ax=ax, label="Power (Watts)")
    ax.set_xticks(range(3), ["[0.0208, 0.9880]", "[0.0625, 1.4120]", "[0.1042,1.8360]"])
    ax.set_yticks(range(2), ["3.3", "1"])
    ax.set_xlabel("[ Tp (s), Hs (m) ]"); ax.set_ylabel("gamma")
    ax.set_title(f"Power Matrix for Damping = {rows[0]['pto_damping']:g} [N/m/s]")
    savefig(fig, run_file, "mcr_power_matrix", outdir, show)
    fig, ax = plt.subplots()
    ax.bar(range(1, len(rows) + 1), [np.nan_to_num(r["EC"]) for r in rows])
    ax.set_xlabel("Sea State"); ax.set_ylabel("Evaluation Criteria (EC)")
    ax.set_title("EC (NaN -> 0: zero power, 0/0)")
    savefig(fig, run_file, "mcr_EC", outdir, show)
    fig, ax = plt.subplots()
    ax.bar(range(1, len(rows) + 1), [r["pitch_std"] for r in rows])
    ax.set_xlabel("Sea State"); ax.set_ylabel("std float pitch (rad), t > 25 s")
    savefig(fig, run_file, "mcr_pitch_std", outdir, show)


def main(short=False, outdir=None, show=False):
    case = load_case(APP)
    out, ctrl, pto = run_wavestar(case, end_time=6.0 if short else None)
    p = out.ptos[0]
    t = np.asarray(p.time)
    ec = evaluation_criteria(t, p.powerInternalMechanics[:, 2], p.forceInternalMechanics[:, 2],
                             p.position[:, 2])
    res, (tt, th, th_red, m) = validate(case, out, ctrl)
    # reference controller: zero gains, zero PTO damping -> no PTO force, no power
    assert np.all(np.asarray(ctrl.signals()["cmd_force"]) == 0.0)
    assert np.allclose(p.forceActuation[:, 2], 0.0) and np.allclose(p.powerInternalMechanics, 0.0)
    if not short:
        assert res["reduced_model_corr"] > 0.9, res
        assert 0.6 < res["reduced_model_std_ratio"] < 1.6, res
    plot_user_functions(case, out, ec, __file__, outdir, show)
    fig, ax = plt.subplots(2, 1, sharex=True)
    ax[0].plot(tt, th - th[m].mean(), label="Theta (lin2rot of motor stroke), multibody")
    ax[0].plot(tt, th_red - th_red[m].mean(), "--", label="reduced 1-DOF model (NMPC controller_init)")
    ax[0].set_ylabel("arm angle (rad)"); ax[0].legend(fontsize=7)
    ax[1].plot(tt, p.position[:, 2], label="motor stroke x (pto(1).position(:,3))")
    ax[1].plot(tt, out.bodies[0].position[:, 4] * 0.2, ":", label="0.2 m x float pitch")
    ax[1].set_xlabel("Time (s)"); ax[1].set_ylabel("m"); ax[1].legend(fontsize=7)
    savefig(fig, __file__, "linkage_and_reduced_model", outdir, show)
    result = dict(mean_power=ec["power_average"], EC=ec["EC"], pitch_std=float(np.std(out.bodies[0].position[:, 4])),
                  stroke_max=float(np.max(np.abs(p.position[:, 2]))), **res)
    if not short:
        # power sign/size check against Lindbeck & Tom (2019, WECCCOMP_Fault_Implementation/report):
        # sea state 2 optimum of the Rotary damping/spring controller, cc = 6, kc = -30 (their
        # c [N s/m], k [N/m] are the Rotary-controller gains), EC = 0.0563 in their Table 2.
        case_d = load_case(APP)
        out_d, ctrl_d, _ = run_wavestar(case_d, gains={"cc": 6.0, "kc": -30.0})
        pd = out_d.ptos[0]
        Pd = -pd.forceActuation[:, 2] * pd.velocity[:, 2]
        ecd = evaluation_criteria(np.asarray(pd.time), Pd, pd.forceActuation[:, 2], pd.position[:, 2])
        result.update(damped_mean_power=ecd["power_average"], damped_EC=ecd["EC"])
        assert ecd["power_average"] > 0 and 0.5 < ecd["EC"] / 0.0563 < 2.0, ecd["EC"]
        plot_user_functions(case_d, out_d, ecd, __file__, outdir, show, tag="_cc6_kc-30")
        rows = run_mcr(end_time=40.0)
        plot_mcr(rows, __file__, outdir, show)
        result["mcr_pitch_std"] = [r["pitch_std"] for r in rows]
        assert all(abs(r["power_average"]) < 1e-12 for r in rows)
    return result


if __name__ == "__main__":
    cli(main)
