"""Physics checks shared by the hydraulic PTO-Sim application ports (RM3_cHydraulic_PTO,
OSWEC_Hydraulic_PTO, OSWEC_Hydraulic_Crank_PTO).

Energy bookkeeping of the chain piston -> rectifying valve -> accumulators -> motor -> generator,
from the logged ``output.ptoSim`` signals (all at ``dt``; the discrete Forward-Euler states of the
library make the balance exact only to O(dt), so left Riemann sums are used for the discrete
parts)::

    W_piston = -sum F_k (x_{k+1} - x_k)                      work done on the piston (F held)
             = E_valves + dE_chambers + dE_gas(HP) + dE_gas(LP) + E_motor,hyd
    E_motor,hyd = sum Q_m dP dt = E_motor,loss + E_shaft ; E_shaft = sum T_m w dt
    E_shaft = d(J w^2/2) + sum b w^2 dt + d(La I^2/2) + sum Ra I^2 dt + E_load (sum V I dt)
"""
from __future__ import annotations

import numpy as np

from _ptosim_common import energy_figure, line_figure, mean_last, savefig

from wecsim.ptosim import valve_flow


def _lsum(y, t):
    """Left Riemann sum (Forward-Euler consistent)."""
    return float(np.sum(np.asarray(y)[:-1] * np.diff(t)))


def check_hydraulic_run(case, out, net, run_file, outdir, show, idx, speed_ref, short=False,
                        conv_idx=None, tol=0.05):
    ps = case["ptoSim"]
    P = out.ptoSim
    pis, rcv, hp, lp, mot, gen = (P[idx[k]] for k in ("piston", "rcv", "hp", "lp", "motor", "gen"))
    t = pis.time
    pp = ps[idx["piston"]].hydPistonCompressible
    # piston linear motion
    if conv_idx is None:
        x = out.ptos[0].position[:, 2]
        v = out.ptos[0].velocity[:, 2]
        joint_work = -float(np.sum(pis.forcePTO[:-1] * np.diff(x)))
    else:
        blk = net.blocks["conv"]
        cv = P[conv_idx]
        kin = np.array([blk.kinematics(th, w) for th, w in zip(cv.angPosition, cv.angVelocity)])
        x, v = kin[:, 0], kin[:, 1]
        q = cv.angPosition
        joint_work = -float(np.sum(cv.ptoTorque[:-1] * np.diff(q)))
    W_piston = -float(np.sum(pis.forcePTO[:-1] * np.diff(x)))
    # valves (4 orifices of the rectifying check valve)
    vp = {k: ps[idx["rcv"]].param("rectifyingCheckValve", k) for k in
          ("Cd", "Amax", "Amin", "pMax", "pMin", "rho", "k1", "k2")}
    pA, pB, pC, pD = pis.pressureA, pis.pressureB, hp.pressure, lp.pressure
    dps = np.array([pA - pC, pB - pC, pD - pB, pD - pA])
    E_valves = _lsum(np.sum(valve_flow(dps, **vp) * dps, axis=0), t)
    # chamber storage V p^2 / (2 beta)
    beta = pp.bulkModulus
    VA = pp.Ap_A * (pp.xi_piston - x)
    VB = pp.Ap_B * (x - pp.xi_piston + pp.pistonStroke)
    Ech = VA * pA ** 2 / (2 * beta) + VB * pB ** 2 / (2 * beta)
    dE_ch = float(Ech[-1] - Ech[0])
    # accumulators (gas energy of the isentropic law, V = cumulative inflow)
    acc_blocks = [b for b in net.blocks.values() if b.__class__.__name__ == "GasChargedAccumulator"]
    hpb = next(b for b in acc_blocks if b.ptosim is ps[idx["hp"]])
    lpb = next(b for b in acc_blocks if b.ptosim is ps[idx["lp"]])
    dt = np.diff(t)
    V_hp = np.concatenate([[0.0], np.cumsum(hp.flowRate[:-1] * dt)])
    V_lp = np.concatenate([[0.0], np.cumsum(lp.flowRate[:-1] * dt)])
    dE_hp = hpb.gas_energy(V_hp[-1]) - hpb.gas_energy(V_hp[0])
    dE_lp = lpb.gas_energy(V_lp[-1]) - lpb.gas_energy(V_lp[0])
    # motor and generator
    w = mot.shaftSpeed * 2 * np.pi / 60
    E_mhyd = _lsum(mot.flowRate * mot.deltaP, t)
    E_shaft = _lsum(mot.torque * w, t)
    g = ps[idx["gen"]].electricGeneratorEC
    wg = gen.shaftSpeed * 2 * np.pi / 60
    I = gen.current
    dKE = 0.5 * g.Jem * (wg[-1] ** 2 - wg[0] ** 2)
    dEL = 0.5 * g.La * (I[-1] ** 2 - I[0] ** 2)
    E_b = _lsum(g.bShaft * wg ** 2, t)
    E_Ra = _lsum(g.Ra * I ** 2, t)
    E_load = _lsum(gen.voltage * I, t)
    hyd_resid = W_piston - (E_valves + dE_ch + dE_hp + dE_lp + E_mhyd)
    gen_resid = E_shaft - (dKE + E_b + dEL + E_Ra + E_load)
    terms = {"work on piston": W_piston, "valve losses": E_valves, "chamber storage": dE_ch,
             "HP gas": dE_hp, "LP gas": dE_lp, "motor losses": E_mhyd - E_shaft,
             "shaft KE + inductance": dKE + dEL, "shaft friction": E_b, "armature Ra": E_Ra,
             "load (V I)": E_load}
    for k, val in terms.items():
        print(f"  {k:24s} {val / 1e6:12.5f} MJ")
    print(f"  hydraulic residual {hyd_resid / 1e6:.5f} MJ ({hyd_resid / max(abs(W_piston), 1):.2%}); "
          f"generator residual {gen_resid:.4g} J ({gen_resid / max(abs(E_shaft), 1):.2%})")
    print(f"  joint work (actuation) {joint_work / 1e6:.5f} MJ vs work on piston {W_piston / 1e6:.5f} MJ")
    savefig(energy_figure(terms, "PTO-Sim energy bookkeeping"), run_file, "energy_bookkeeping", outdir, show)
    # rectification: chamber A discharges (QA < 0) when it is compressed (v > 0) and is refilled
    # from the LP side when it expands; fraction of agreeing signs while the valve flows (the
    # Forward-Euler chamber/valve loop makes QA chatter at 2 dt, so the sign is the robust check)
    big = (np.abs(rcv.flowRateA) > 0.05 * np.abs(rcv.flowRateA[1:]).max()) & (t > t[0] + 1.0)
    corr = float(np.mean(np.sign(rcv.flowRateA[big]) == np.sign(-v[big])))
    T = float(case["waves"].period)
    res = dict(W_piston=W_piston, joint_work=joint_work, hyd_residual=hyd_resid / max(abs(W_piston), 1),
               gen_residual=gen_resid / max(abs(E_shaft), 1), rectification_sign_agreement=corr,
               mean_shaftSpeed=mean_last(t, gen.shaftSpeed, T, 5),
               mean_elecPower=mean_last(t, gen.voltage * I, T, 5),
               p_HP_final=float(pC[-1]), p_LP_final=float(pD[-1]))
    savefig(line_figure([(t, rcv.flowRateA), (t, -v * pp.Ap_A)], "Time (s)", "Flow (m^3/s)",
                        "Check-valve rectification: chamber A flow vs. displaced volume rate",
                        ["QA (into chamber A)", "-v Ap_A"]), run_file, "rectification", outdir, show)
    assert np.all(np.isfinite(pis.forcePTO))
    assert abs(res["gen_residual"]) < 0.02, res
    assert abs(res["hyd_residual"]) < tol, res
    assert corr > 0.9, corr
    if not short:
        assert abs(res["mean_shaftSpeed"] / speed_ref - 1) < 0.05, res
    return res
