"""WEC-Sim_Applications/PTO-Sim/RM3/RM3_cHydraulic_PTO -- RM3 with a compressible hydraulic PTO.

RM3_cHydraulic_PTO.slx 'PTO-Sim' subsystem (library blocks, ptoSim index in brackets)::

    Response ──> Compressible Fluid Piston (1) ──ForcePTO──> Translational PTO Actuation Force
                     PA,PB │  ▲ QA,QB
                           ▼  │
                 Rectifying Check Valve (2) ──QC──(+)──> HP Accumulator (3) ──p_HP──┐
                           ▲  ▲      QD──(+)──> LP Accumulator (4) ──p_LP───────────┤
                         p_HP p_LP     ▲ Q_motor                                    │
                 Hydraulic Motor (5) <── Displ = 1, DeltaP = p_HP - p_LP ───────────┘
                     │ Torque ──(-1)──> Electric Generator EC (6) ──shaftSpeed──┐
                     └──────────── shaftSpeed <────────────────────────────────-┘
                 Rload = Discrete PID(P=I=0.001)(1000 rpm - shaftSpeed)

Ported as :func:`wecsim.ptosim.chains.hydraulic_diagram`. Validation: hydraulic/electric energy
bookkeeping over the run (mechanical work in = valve + motor + generator losses + electrical
energy + stored energy in the piston chambers, accumulators, shaft and inductance), the check
valves rectify the piston flow (QC >= 0 into the HP side, QD <= 0 out of the LP side), and the
accumulator pressures/volumes are bounded and the PID holds the shaft speed at its reference.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from _ptosim_common import cli, line_figure, load_ptosim_case, run_case, savefig, shorten  # noqa: E402
from _hydraulic_common import check_hydraulic_run  # noqa: E402

from wecsim.ptosim.chains import hydraulic_diagram  # noqa: E402

APP = "PTO-Sim/RM3/RM3_cHydraulic_PTO"
SLOW = False


def build(case):
    ps = case["ptoSim"]
    return hydraulic_diagram(case["pto"][0], ps[0], ps[1], ps[2], ps[3], ps[4], ps[5],
                             shaft_speed_ref=1000.0, P=0.001, I=0.001)


def main(short=False, outdir=None, show=False):
    case = load_ptosim_case(APP)
    if short:
        shorten(case, end_time=40, ramp_time=10)
    net = build(case)
    out = run_case(case, plugins=[net])
    p = out.ptoSim
    # --- userDefinedFunctions.m figures
    import matplotlib.pyplot as plt
    savefig(line_figure([(p[2].time, p[2].pressure / 1e6), (p[3].time, p[3].pressure / 1e6)], "Time (s)",
                        "Pressure (MPa)", "High Accumulator Pressure and Low Accummulator Pressure",
                        ["highPressure", "lowPressure"]), __file__, "accumulator_pressure", outdir, show)
    savefig(line_figure([(p[0].time, p[0].forcePTO / 1e6)], "Time (s)", "Force (MN)", "PTO Force"),
            __file__, "pto_force", outdir, show)
    savefig(line_figure([(p[5].time, p[5].shaftSpeed)], "Time (s)", "Speed (rpm)", "Speed"),
            __file__, "shaft_speed", outdir, show)
    fig, ax = plt.subplots(2, 1, figsize=(8, 7))
    ax[0].plot(p[4].time, p[4].deltaP); ax[0].set_ylabel("Pressure (MPa)")
    ax[0].set_title("Pressure Differential in the Hydraulic Motor")
    ax[1].plot(p[4].time, p[4].flowRate); ax[1].set_ylabel("Volume (m^3)")
    ax[1].set_title("Hydraulic Motor Flow Rate")
    for a in ax:
        a.set_xlabel("Time (s)"); a.grid(True)
    savefig(fig, __file__, "motor", outdir, show)
    res = check_hydraulic_run(case, out, net, __file__, outdir, show, idx=dict(piston=0, rcv=1, hp=2, lp=3,
                                                                                 motor=4, gen=5),
                              speed_ref=1000.0, short=short)
    return res


if __name__ == "__main__":
    cli(main)
