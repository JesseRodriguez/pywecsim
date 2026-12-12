"""WEC-Sim_Applications/Desalination -- OSWEC driving a hydraulic reverse-osmosis (RO) system.

OSWEC_RO.slx: the flap (body 1) is hinged to the fixed base (constraint 2); a slider linkage
world --Rotational (constraint 3)-- [Translational PTO Actuation Force, pto(1)] --Rotational
(constraint 4)-- flap converts the pitch into the stroke of the PTO, whose follower frame carries a
Simscape 'Inertia' (point mass ``inertiaBlock`` = 1e-3 kg; pywecsim's joint-to-joint frames carry the
same 1e-3 kg). The user subsystem 'Piston & RO' (Simscape Fluids) maps the PTO velocity to the
hydraulic RO circuit and returns the cylinder force; it is ported in ``desal_network.py``
(:class:`PistonAndRO`) and wired with :class:`wecsim.ptosim.PTOSimDiagram`.

There is no ``userDefinedFunctions.m``; the figures show the logged ``simout`` / ``simout1``
signals (PTO velocity, force and power; HP pressure; cylinder, permeate and accumulator flows).
Checks: flow continuity at the HP node, power balance ``PTO work = valve losses + HP-node energy``
(HP-node energy = accumulator gas energy + relief-valve + RO energy), pressure bounded by the
relief setting, permeate produced only above the 30 bar osmotic pressure.
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(next(p for p in HERE.parents if p.name == "applications") / "PTO-Sim"))
from _ptosim_common import cli, energy_figure, line_figure, load_ptosim_case, run_case, savefig, shorten  # noqa: E402
from desal_network import PistonAndRO, orifice  # noqa: E402

from wecsim.ptosim import PTOSimDiagram  # noqa: E402

APP = "Desalination"
SLOW = False


def build(case):
    net = PTOSimDiagram(case["pto"][0], name="Piston & RO")
    net.add("ro", PistonAndRO())
    net.connect("pto.response", "ro.Response")
    net.connect("ro.Force Out", "pto.force")
    return net


def main(short=False, outdir=None, show=False):
    case = load_ptosim_case(APP)
    if short:
        shorten(case, end_time=40, ramp_time=10)
    net = build(case)
    out = run_case(case, plugins=[net])
    blk = net.blocks["ro"]
    t = np.asarray(blk.time)
    so = np.asarray(blk.simout)
    s1 = np.asarray(blk.simout1)
    v, F, P = so.T
    q_cyl, q_perm, _, _, q_tot, p_hp, q_acc = s1.T
    savefig(line_figure([(t, v)], "Time (s)", "Velocity (m/s)", "PTO velocity"), __file__, "pto_velocity", outdir, show)
    savefig(line_figure([(t, F / 1e3)], "Time (s)", "Force (kN)", "Cylinder force (PTO actuation)"),
            __file__, "pto_force", outdir, show)
    savefig(line_figure([(t, -P / 1e3)], "Time (s)", "Power (kW)", "Absorbed PTO power"), __file__,
            "pto_power", outdir, show)
    savefig(line_figure([(t, p_hp / 1e5)], "Time (s)", "Pressure (bar)", "HP node / accumulator pressure"),
            __file__, "pressure", outdir, show)
    savefig(line_figure([(t, q_cyl * 1e3), (t, q_perm * 1e3), (t, q_acc * 1e3)], "Time (s)", "Flow (L/s)",
                        "Flow rates", ["Saltwater (cylinder -> HP)", "Permeate (RO)", "Accumulator"]),
            __file__, "flows", outdir, show)
    savefig(line_figure([(out.bodies[0].time, np.degrees(out.bodies[0].position[:, 4]))], "Time (s)",
                        "Pitch (deg)", "Flap pitch"), __file__, "flap_pitch", outdir, show)
    # ---- checks
    fa = out.ptos[0].forceActuation[:, 2]
    assert np.allclose(fa[1:], F[:-1], rtol=1e-9, atol=1e-6 * np.abs(F).max())   # Delay(1)
    # flow continuity at the HP node (q_relief = q_cyl - q_acc - q_RO >= 0)
    q_rel = q_cyl - q_acc - q_tot
    assert q_rel.min() > -1e-9
    assert p_hp.max() < 58e5                                 # relief valve set at 56 bar (+range, lag)
    assert np.all(q_perm[p_hp < 29.9e5] < 1e-6)               # no permeate below osmotic pressure
    # energy: PTO work -> cylinder (filtered velocity) -> valves -> HP node
    dt = np.diff(t)
    W_pto = -float(np.sum(fa[:-1] * v[:-1] * dt))
    x = net.blocks["ro"]
    VF = np.concatenate([[0.0], np.cumsum(q_acc[:-1] * dt)])
    a = x.acc
    gas = lambda V: a["p_pr"] * a["V_C"] / (a["k"] - 1) * ((a["V_C"] / (a["V_C"] - V)) ** (a["k"] - 1) - 1)  # noqa: E731
    dE_gas = gas(max(VF[-1], 0)) - gas(max(VF[0], 0))
    E_rel = float(np.sum((p_hp * q_rel)[:-1] * dt))
    E_ro = float(np.sum((p_hp * q_tot)[:-1] * dt))
    E_perm_res = float(np.sum((q_perm ** 2 * x.R_membrane)[:-1] * dt))
    W_cyl = float(np.sum((-F * v)[:-1] * dt))          # sensor force x velocity (no delay)
    E_hp = float(np.sum((p_hp * q_cyl)[:-1] * dt))
    E_valves = W_cyl - E_hp
    terms = {"PTO work": W_pto, "valve losses": E_valves, "accumulator gas": dE_gas, "relief valve": E_rel,
             "osmotic (30 bar)": E_ro - E_perm_res, "membrane resistance": E_perm_res}
    for k, val in terms.items():
        print(f"  {k:22s} {val / 1e6:10.4f} MJ")
    resid = (W_pto - (E_valves + dE_gas + E_rel + E_ro)) / max(abs(W_pto), 1.0)
    print(f"  residual {resid:.2%} (delay + velocity filter + RK4 vs. Simscape's local solver)")
    savefig(energy_figure(terms, "Desalination energy bookkeeping"), __file__, "energy_bookkeeping", outdir, show)
    T = float(case["waves"].period)
    m = t >= t[-1] - min(10 * T, 0.5 * (t[-1] - t[0]))
    res = dict(mean_absorbed_power=float(-np.mean(P[m])), mean_permeate_m3_per_day=float(np.mean(q_perm[m]) * 86400),
               mean_pressure_bar=float(np.mean(p_hp[m]) / 1e5), energy_residual=float(resid),
               W_pto=W_pto)
    assert abs(resid) < 0.05, res
    assert res["mean_absorbed_power"] > 0
    _ = orifice
    return res


if __name__ == "__main__":
    cli(main)
