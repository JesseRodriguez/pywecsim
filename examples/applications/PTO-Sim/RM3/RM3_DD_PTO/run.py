"""WEC-Sim_Applications/PTO-Sim/RM3/RM3_DD_PTO -- RM3 with a direct-drive linear generator.

RM3_DD_PTO.slx: the 'PTO-Sim' subsystem feeds the ``Response`` bus of the 'Translational PTO
Actuation Force' block (pto(1): spar -> float) into the library 'Direct Drive Linear Generator'
(ptoSim(1)); its ``Force`` output is the actuation force. Ported as
:func:`wecsim.ptosim.chains.direct_drive_diagram`.

Validation (no WEC-Sim reference output exists):

* energy bookkeeping of the coupled run: mechanical power absorbed by the generator
  = electrical power to the load + winding (Rs) losses + friction + change of magnetic energy;
* linear-damper limit: for ``k v Ls << R`` the machine is a linear damper
  ``c = (pi/tau_p)^2 lambda_fd^2/(Rs - Rload) - Bfric``; the float/spar heave of the PTO-Sim run is
  compared with a run where the PTO-Sim chain is replaced by ``pto.damping = c``.
"""
import sys
from pathlib import Path

import numpy as np
from scipy.integrate import trapezoid

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from _ptosim_common import (cli, energy_figure, line_figure, load_ptosim_case, run_case, savefig,  # noqa: E402
                            shorten)

from wecsim.ptosim.chains import direct_drive_diagram  # noqa: E402

APP = "PTO-Sim/RM3/RM3_DD_PTO"
SLOW = False


def equivalent_damping(p):
    g = p.directLinearGenerator
    k = np.pi / g.tau_p
    return k ** 2 * g.lambda_fd ** 2 / (g.Rs - g.Rload) - g.Bfric


def main(short=False, outdir=None, show=False):
    case = load_ptosim_case(APP)
    if short:
        shorten(case, end_time=16, ramp_time=4, dt=1e-3)
    ps = case["ptoSim"][0]
    net = direct_drive_diagram(case["pto"][0], ps)
    out = run_case(case, plugins=[net])
    o = out.ptoSim[0]
    t = o.time
    # --- userDefinedFunctions.m figures
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 1, figsize=(8, 7))
    ax[0].plot(t, o.Ia); ax[0].set_title("Phase A Current")
    ax[1].plot(t, o.Ia, t, o.Ib, t, o.Ic); ax[1].set_title("Three-Phase Current"); ax[1].legend(["Ia", "Ib", "Ic"])
    for a in ax:
        a.set_xlabel("Time (s)"); a.set_ylabel("Current (A)"); a.grid(True)
    savefig(fig, __file__, "current", outdir, show)
    fig, ax = plt.subplots(2, 1, figsize=(8, 7))
    ax[0].plot(t, o.Va); ax[0].set_title("Phase A Voltage")
    ax[1].plot(t, o.Va, t, o.Vb, t, o.Vc); ax[1].set_title("Three-Phase Voltage"); ax[1].legend(["Va", "Vb", "Vc"])
    for a in ax:
        a.set_xlabel("Time (s)"); a.set_ylabel("Voltage (V)"); a.grid(True)
    savefig(fig, __file__, "voltage", outdir, show)
    savefig(line_figure([(t, o.elecPower)], "Time (s)", "Power (W)", "Electric Power"), __file__,
            "electric_power", outdir, show)

    # --- checks: actuation force == generator force; energy bookkeeping
    fa = out.ptos[0].forceActuation[:, 2]
    assert np.allclose(fa, o.force, rtol=1e-9, atol=1e-9 * max(1.0, np.abs(fa).max()))
    g = ps.directLinearGenerator
    i2 = o.Ia ** 2 + o.Ib ** 2 + o.Ic ** 2
    E_in = trapezoid(o.absPower, t)
    E_el = trapezoid(o.elecPower, t)
    E_cu = trapezoid(g.Rs * i2, t)
    E_fr = trapezoid(-g.Bfric * o.vel ** 2, t)
    # magnetic energy from the phase currents: W = Ls |i|^2 / 2 (Park transform is orthonormal)
    dW = 0.5 * g.Ls * (i2[-1] - i2[0])
    resid = E_in - E_el - E_cu - E_fr - dW
    print(f"energy: in {E_in:.6g} J = elec {E_el:.6g} + Rs {E_cu:.6g} + friction {E_fr:.6g} "
          f"+ dW {dW:.3g}  (residual {resid:.3g} J = {resid / max(abs(E_in), 1e-12):.2e})")
    assert abs(resid) <= 2e-3 * abs(E_in) + 1e-6
    savefig(energy_figure({"absorbed (mech.)": E_in, "electrical (load)": E_el, "winding Rs": E_cu,
                           "friction": E_fr, "magnetic dW": dW}, "RM3_DD_PTO energy bookkeeping"),
            __file__, "energy_bookkeeping", outdir, show)
    c_eq = equivalent_damping(ps)
    res = dict(mean_elecPower=float(np.mean(o.elecPower[t >= t[-1] - 10 * float(case["waves"].period)])),
               E_absorbed=E_in, E_elec=E_el, energy_residual=resid, c_equivalent=c_eq)
    # --- equivalent linear damper run
    if not short:
        case2 = load_ptosim_case(APP)
        case2["pto"][0].damping = c_eq
        out2 = run_case(case2)
        z1, z2 = out.bodies[0].position[:, 2], out2.bodies[0].position[:, 2]
        T = float(case["waves"].period)
        m = t >= t[-1] - 5 * T
        err = np.max(np.abs(z1[m] - z2[m])) / np.ptp(z2[m])
        fig = line_figure([(t, z1 - z1[0]), (out2.bodies[0].time, z2 - z2[0])], "Time (s)", "Heave (m)",
                          f"Float heave: DD generator vs linear damper c = {c_eq:.4g} Ns/m",
                          ["PTO-Sim DD generator", "pto.damping = c_eq"])
        savefig(fig, __file__, "damper_limit", outdir, show)
        print(f"linear-damper limit: c_eq = {c_eq:.6g} N s/m, max heave difference = {err:.3%} of range")
        res["damper_heave_rel_err"] = float(err)
        assert err < 0.02
    return res


if __name__ == "__main__":
    cli(main)
