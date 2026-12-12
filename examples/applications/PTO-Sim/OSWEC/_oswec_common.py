"""Shared driver of OSWEC_Hydraulic_PTO (adjustable rod) and OSWEC_Hydraulic_Crank_PTO (crank).

OSWEC_Hydraulic(_Crank)_PTO.slx 'PTO-Sim' subsystem: the ``Response`` of the 'Rotational PTO
Actuation Torque' (pto(1): base -> flap, joint coordinate q in position(5)) drives the motion
conversion block ptoSim(1) ('Rotary to Linear Adjustable Rod' / 'Rotary to Linear Crank'), whose
``LinearResponse`` drives the Compressible Fluid Piston ptoSim(2); the piston force goes back
through the conversion block, whose ``Torque`` is the PTO actuation torque. The hydraulic circuit
(Rectifying Check Valve (3), HP/LP accumulators (4)/(5), Hydraulic Motor (6), Generator EC (7),
PID on ``PTOControl.ShaftSpeedRef``) is identical to RM3_cHydraulic_PTO
(:func:`wecsim.ptosim.chains.hydraulic_diagram` with ``conversion=ptoSim(1)``).
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _ptosim_common import line_figure, load_ptosim_case, run_case, savefig, shorten  # noqa: E402
from _hydraulic_common import check_hydraulic_run  # noqa: E402

from wecsim.ptosim.chains import hydraulic_diagram  # noqa: E402


def run_oswec(app, run_file, short, outdir, show, tol=0.05):
    case = load_ptosim_case(app)
    if short:
        shorten(case, end_time=40, ramp_time=10)
    ctl = case["namespace"]["PTOControl"]
    ps = case["ptoSim"]
    net = hydraulic_diagram(case["pto"][0], ps[1], ps[2], ps[3], ps[4], ps[5], ps[6],
                            shaft_speed_ref=float(ctl.ShaftSpeedRef), P=float(ctl.PG), I=float(ctl.IG),
                            conversion=ps[0])
    out = run_case(case, plugins=[net])
    p = out.ptoSim
    # --- userDefinedFunctions.m figures
    savefig(line_figure([(p[1].time, p[1].pressureA / 1e6), (p[1].time, p[1].pressureB / 1e6)], "Time (s)",
                        "Pressure (MPa)", "Piston Pressure", ["Pressure A", "Pressure B"]),
            run_file, "piston_pressure", outdir, show)
    savefig(line_figure([(p[1].time, p[1].forcePTO / 1e6)], "Time (s)", "Force (MN)", "PTO Force"),
            run_file, "pto_force", outdir, show)
    savefig(line_figure([(p[5].time, p[5].shaftSpeed)], "Time (s)", "Speed (rpm)", "Hydraulic motor shaft speed"),
            run_file, "shaft_speed", outdir, show)
    savefig(line_figure([(out.bodies[0].time, np.degrees(out.bodies[0].position[:, 4]))], "Time (s)",
                        "Pitch (deg)", "Flap pitch"), run_file, "flap_pitch", outdir, show)
    # the actuation torque applied to the PTO joint == conversion block torque
    fa = out.ptos[0].forceActuation[:, 4]
    assert np.allclose(np.abs(fa), np.abs(p[0].ptoTorque), rtol=1e-9, atol=1e-6 * max(1.0, np.abs(fa).max()))
    res = check_hydraulic_run(case, out, net, run_file, outdir, show,
                              idx=dict(piston=1, rcv=2, hp=3, lp=4, motor=5, gen=6),
                              speed_ref=float(ctl.ShaftSpeedRef), short=short, conv_idx=0, tol=tol)
    res["max_pitch_deg"] = float(np.degrees(np.abs(out.bodies[0].position[:, 4]).max()))
    return case, out, net, res
