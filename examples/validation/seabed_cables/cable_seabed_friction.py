"""MoorDyn seabed friction vs the quasi-static grounded catenary with friction (Jonkman 2007).

A chain (L = 150 m, w = 902 N/m submerged, EA = 2e6 N) runs from an anchor on a flat seabed
(h = 50 m) to a coupled fairlead point. The line is initialised almost slack (fairlead at
x = 101 m, grounded tension ~ 0) and the fairlead is then pulled slowly (0.05 m/s) to
x = 125 m, so every grounded node that slips moves towards the fairlead and Coulomb friction acts
towards the anchor -- the assumption behind the quasi-static model of Jonkman (2007,
NREL/TP-500-41958; also FAST/MAP and WEC-Sim's ``nonLinearStaticMooring.m``)::

    T(s) = max(H - CB w (L_B - s), 0)  on the seabed,   CB = mu.

Seabed friction (``FrictionCoefficient``, ``FricDamp``, ``StatDynFricScale``), kBot/cBot are
set from Python (:meth:`wecsim.mooring.MoorDynInput.set_seabed`). MoorDyn-C implements friction
as *saturated damping*: F = min(mu FricDamp |v|, mu |F_n|), so it is only fully mobilised when
the node slip speed exceeds |F_n| / FricDamp; the default FricDamp = 200 essentially never
saturates for slow, stretch-driven slip. The script runs FricDamp in {200, 1e6, 2e7} and also
holds the fairlead after the pull to show the creep relaxation of the saturated-damping law
(Housner et al. 2022, doi:10.1088/1742-6596/2362/1/012018, Sec. 3.3 / Fig. 8 describe the
same behaviour qualitatively).

    PYTHONPATH=src python examples/validation/seabed_cables/cable_seabed_friction.py
"""
from __future__ import annotations

import time

import numpy as np

from _common import REF, SIM, SIM2, SIM3, dump, plt, save, style, workdir
from wecsim.mooring import MoorDynInput, build_moordyn_input
from wecsim.mooring.analytic import grounded_catenary, solve_grounded_catenary
from wecsim.mooring.nlstatic import calculateHV

RHO, G = 1025.0, 9.81
H_DEPTH, L, D, MPL, EA = 50.0, 150.0, 0.1, 100.0, 2e6
W = (MPL - RHO * np.pi * D ** 2 / 4) * G
X0, X1, VPULL = 101.0, 125.0, 0.05
NSEG = 30


def run_moordyn(mu, fric_damp, dtM, hold=0.0, tag="fric"):
    import moordyn
    md = build_moordyn_input(
        line_types=[dict(name="chain", diam=D, mass=MPL, EA=EA, BA=-1.0, EI=0.0, Cd=1.0, Ca=1.0, CdAx=0.0, CaAx=0.0)],
        points=[dict(id=1, attachment="Fixed", x=0, y=0, z=-H_DEPTH),
                dict(id=2, attachment="Coupled", x=X0, y=0, z=0.0)],
        lines=[dict(id=1, type="chain", a=1, b=2, length=L, nseg=NSEG)],
        options={"writeLog": 0, "g": G, "WtrDnsty": RHO, "WtrDpth": H_DEPTH, "dtM": dtM,
                 "TmaxIC": 100.0, "threshIC": 1e-5, "dtIC": 1.0, "CdScaleIC": 5.0, "disableOutTime": 1})
    md.set_seabed(kbot=3e6, cbot=3e5, mu=mu, fric_damp=fric_damp, stat_dyn_fric_scale=1.0)
    path = md.write(workdir() / f"{tag}_mu{mu:g}_fd{fric_damp:g}.txt")
    opts = MoorDynInput.read(path).options()
    assert float(opts["FrictionCoefficient"]) == mu and float(opts["FricDamp"]) == fric_damp
    s = moordyn.Create(str(path))
    moordyn.SetVerbosity(s, moordyn.LEVEL_ERR)
    moordyn.Init(s, [X0, 0, 0], [0, 0, 0])
    ln = moordyn.GetLine(s, 1)
    n = moordyn.GetLineNumberNodes(ln)
    t, dt = 0.0, 0.05
    Tp = (X1 - X0) / VPULL
    F = None
    while t < Tp - 1e-9:
        F = moordyn.Step(s, [X0 + VPULL * (t + dt), 0, 0], [VPULL, 0, 0], t, dt)
        t += dt
    ten = np.array([np.linalg.norm(moordyn.GetLineNodeTen(ln, i)) for i in range(n)])
    pos = np.array([moordyn.GetLineNodePos(ln, i) for i in range(n)])
    out = {"F_fair": np.asarray(F, float), "ten": ten, "pos": pos}
    if hold > 0:
        th = 0.0
        while th < hold - 1e-9:
            F = moordyn.Step(s, [X1, 0, 0], [0, 0, 0], t, dt)
            t += dt; th += dt
        out["ten_hold"] = np.array([np.linalg.norm(moordyn.GetLineNodeTen(ln, i)) for i in range(n)])
        out["F_fair_hold"] = np.asarray(F, float)
    moordyn.Close(s)
    return out


def metrics(res, mu):
    H, V, r = solve_grounded_catenary(X1, H_DEPTH, L, W, EA, mu)
    s = np.arange(NSEG + 1) * L / NSEG
    Tf = float(np.linalg.norm(res["F_fair"]))
    Tref = float(np.hypot(H, V))
    # grounded nodes away from the touchdown transition (2 segments) with non-zero analytic tension
    g = (s < r["LB"] - 2 * L / NSEG) & (r["tension"](s) > 0.1 * H)
    T_md, T_an = res["ten"][g], r["tension"](s[g])
    slope = np.polyfit(s[g], T_md, 1)[0] if g.sum() >= 2 else np.nan
    return {"mu": mu, "H_ref": H, "V_ref": V, "LB_ref": r["LB"], "H_A_ref": r["H_A"],
            "T_fair_md": Tf, "T_fair_ref": Tref, "rel_err_T_fair": Tf / Tref - 1,
            "H_fair_md": float(abs(res["F_fair"][0])), "rel_err_H": float(abs(res["F_fair"][0])) / H - 1,
            "T_anchor_md": float(res["ten"][0]),
            "grounded_rms_err_over_H": float(np.sqrt(np.mean((T_md - T_an) ** 2)) / H) if g.any() else np.nan,
            "grounded_slope_md": slope, "grounded_slope_ref": mu * W if mu > 0 else 0.0,
            "rel_err_slope": slope / (mu * W) - 1 if mu > 0 else np.nan}


def main():
    style()
    t0 = time.perf_counter()
    # 0) the analytic model reproduces WEC-Sim's nonLinearStaticMooring closure (calculateHV)
    H, V, r = solve_grounded_catenary(X1, H_DEPTH, L, W, EA, 0.5)
    closure = calculateHV([H, V], H_DEPTH, X1, {"L": L, "w": W, "EA": EA, "CB": 0.5})
    print("calculateHV closure at the analytic solution:", closure)

    cases = {}
    cases["mu0"] = (0.0, 2e7, 5e-5)
    cases["mu0.5_fd2e7"] = (0.5, 2e7, 5e-5)
    cases["mu0.5_fd1e6"] = (0.5, 1e6, 2e-4)
    cases["mu0.5_fd200"] = (0.5, 200.0, 2e-4)
    cases["mu1.0_fd2e7"] = (1.0, 2e7, 2.5e-5)
    res, met = {}, {}
    for k, (mu, fd, dtM) in cases.items():
        res[k] = run_moordyn(mu, fd, dtM, hold=300.0 if k == "mu0.5_fd2e7" else 0.0)
        met[k] = metrics(res[k], mu)
        met[k].update(FricDamp=fd, dtM=dtM)
        print(k, {kk: (round(v, 5) if isinstance(v, float) else v) for kk, v in met[k].items()})
    hold = res["mu0.5_fd2e7"]
    met["mu0.5_fd2e7"]["T_anchor_after_hold"] = float(hold["ten_hold"][0])
    met["mu0.5_fd2e7"]["T_fair_after_hold"] = float(np.linalg.norm(hold["F_fair_hold"]))
    print("after 300 s hold: anchor tension", hold["ten_hold"][0], "N")
    print(f"runtime {time.perf_counter() - t0:.1f} s")

    s = np.arange(NSEG + 1) * L / NSEG
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.0))
    for k, mu, col in (("mu0", 0.0, SIM3), ("mu0.5_fd2e7", 0.5, SIM), ("mu1.0_fd2e7", 1.0, SIM2)):
        r = grounded_catenary(met[k]["H_ref"], met[k]["V_ref"], L, W, EA, mu)
        sg = np.linspace(0, r["LB"], 200)
        ax[0].plot(sg, r["tension"](sg) / 1e3, "--", color=REF, lw=1.2,
                   label="Jonkman (2007) quasi-static" if k == "mu0" else None)
        ax[0].plot(s, res[k]["ten"] / 1e3, "o", ms=4, color=col, label=f"MoorDyn μ = {mu:g}")
    ax[0].axvline(met["mu0.5_fd2e7"]["LB_ref"], color="#c3c2b7", lw=1)
    ax[0].set(xlabel="unstretched arc length from anchor s [m]", ylabel="node tension [kN]",
              title="Tension along the line after the pull (FricDamp 2e7)", xlim=(0, L))
    ax[0].legend(fontsize=8)
    r = grounded_catenary(met["mu0.5_fd2e7"]["H_ref"], met["mu0.5_fd2e7"]["V_ref"], L, W, EA, 0.5)
    sg = np.linspace(0, r["LB"], 200)
    ax[1].plot(sg, r["tension"](sg) / 1e3, "--", color=REF, lw=1.2, label="Jonkman, μ = 0.5")
    for k, col, lab in (("mu0.5_fd2e7", SIM, "FricDamp 2e7"), ("mu0.5_fd1e6", SIM2, "FricDamp 1e6"),
                        ("mu0.5_fd200", SIM3, "FricDamp 200 (default)")):
        ax[1].plot(s, res[k]["ten"] / 1e3, "o", ms=4, color=col, label=f"MoorDyn, {lab}")
    ax[1].plot(s, hold["ten_hold"] / 1e3, "x", ms=5, color=SIM, label="FricDamp 2e7, after 300 s hold")
    ax[1].set(xlabel="s [m]", ylabel="node tension [kN]", title="Saturated-damping friction: FricDamp and creep",
              xlim=(0, met["mu0.5_fd2e7"]["LB_ref"] + 10), ylim=(0, None))
    ax[1].legend(fontsize=8)
    save(fig, "cable_seabed_friction.png")
    dump("cable_seabed_friction.json", {"cases": met, "calculateHV_closure": closure,
                                        "params": {"h": H_DEPTH, "L": L, "w": W, "EA": EA, "D": D, "nseg": NSEG,
                                                   "x0": X0, "x1": X1, "v_pull": VPULL, "kBot": 3e6, "cBot": 3e5}})


if __name__ == "__main__":
    main()
