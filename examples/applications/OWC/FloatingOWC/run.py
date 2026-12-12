"""WEC-Sim_Applications/OWC/FloatingOWC -- floating spar-buoy OWC, rigid-body (two-body) approach.

body(1) = spar floater (Floating 6DOF, MoorDyn mooring with 9 lines), body(2) = water column
(rigid "piston"), coupled by pto(1) 'Translational PTO Actuation Force' (base body 1, follower
body 2). The user 'PTO' subsystem of OWC_rigid.slx (air chamber, Wells turbine with performance
curves, generator torque law) is ported in :mod:`owc_pto` as a plugin with continuous states
``[deltaP, vTurb]`` that applies ``-Ae*deltaP`` on pto(1).

MoorDyn writes ``*.out`` next to its input file, so ``Mooring/lines.txt`` is copied to a scratch
directory first (the reference folder is never written). userDefinedFunctions.m plots are
reproduced (wave elevation, plotResponse(1|2, 1|3), mooring layout, power outputs).
"""
import os
import shutil
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(next(p for p in HERE.parents if p.name == "applications")))
sys.path.insert(0, str(HERE))
from _common import cli, load_case, run_case, savefig  # noqa: E402
from owc_pto import FloatingOWCPTO, gen_power  # noqa: E402

APP = "OWC/FloatingOWC"
SHORT_END = 60.0


@contextmanager
def _quiet_stdout():
    """MoorDyn's C library prints 't = ...' every coupling step to fd 1: silence it."""
    try:
        sys.stdout.flush()
        fd = os.dup(1)
    except (OSError, ValueError):
        yield
        return
    nul = os.open(os.devnull, os.O_WRONLY)
    os.dup2(nul, 1)
    try:
        yield
    finally:
        os.dup2(fd, 1)
        os.close(fd)
        os.close(nul)


def _reintegrate(r, turb, ac):
    """Independent re-integration of the PTO ODEs (block equations re-derived from the diagram,
    driven by the logged water-column heave/velocity) with a tight-tolerance solver."""
    from scipy.integrate import solve_ivp
    t, x, v = r["time"], r["xOWC"], r["vOWC"]
    Ae, Vo, p0, g, ra = ac["Ae"], ac["Vo"], ac["p0"], ac["gamma"], ac["rho_air"]
    Dr, I = turb["Dr"], turb["iTurb"]
    a, b = np.asarray(turb["control"], float).ravel()
    psiV, etaV, piV, phiV = (np.asarray(turb[k], float).ravel() for k in ("psiVec", "etaTurbVec", "piVarVec", "phiVec"))

    def f(tt, y):
        dp, w = y
        xo, vo = np.interp(tt, t, x), np.interp(tt, t, v)
        rho = ra * (1 + dp / p0) ** (1 / g)
        dp_dot = g * (p0 + dp) / (Vo - Ae * xo) * (Ae * vo - dp * Dr / (turb["kappa"] * w * rho))
        rm = max(ra, rho)
        psi = dp / (rm * w * w * Dr * Dr) * (w <= turb["omegaMax"])
        Pi = np.interp(np.clip(psi, psiV[0], psiV[-1]), psiV, piV)
        return [dp_dot, (Dr ** 5 * rm * Pi * w * w - min(a * w ** (b - 1), turb["TurbMax"])) / I]

    sol = solve_ivp(f, (t[0], t[-1]), [0.0, 150.0], t_eval=t, rtol=1e-8, atol=1e-6, max_step=0.01)
    return sol.y


def _mooring_layout(case, ax):
    """3-D mooring layout figure of userDefinedFunctions.m (nodes, connections, floater STL)."""
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    from wecsim.io.stl import read_stl
    n1, n2, n7, n10 = (np.array(v) for v in ([-9.28, 0, -2.58], [-211.2, 0, -80.0], [-53.0, 0, -25.0], [-85.0, 0, -15.0]))
    s, c = np.sin(np.deg2rad(30)), np.cos(np.deg2rad(30))
    rot = lambda n, sgn: np.array([abs(n[0]) * s, sgn * abs(n[0]) * c, n[2]])
    nodes = np.array([n1, n2, rot(n1, 1), rot(n2, 1), rot(n1, -1), rot(n2, -1), n7, rot(n7, 1), rot(n7, -1),
                      n10, rot(n10, 1), rot(n10, -1)])
    conn = np.array([[2, 10], [4, 11], [6, 12], [10, 7], [11, 8], [12, 9], [7, 1], [8, 3], [9, 5]]) - 1
    V, F = read_stl(case["dir"] / "geometry" / "Sparbuoy_Floater.stl")
    V = V.copy()
    V[:, 2] += np.asarray(case["body"][0].centerGravity, float).ravel()[2]
    ax.add_collection3d(Poly3DCollection(V[F], facecolor="k", edgecolor="none"))
    col = {-80.0: "k", -25.0: "b", -15.0: "r"}
    for i, p in enumerate(nodes):
        ax.scatter(*p, color=col.get(p[2], "y"))
        ax.text(p[0] - 5, p[1] - 5, p[2], str(i + 1))
    lengths = []
    for a, b in conn:
        ax.plot(*np.c_[nodes[a], nodes[b]], "k")
        lengths.append(float(np.linalg.norm(nodes[b] - nodes[a])))
        print(f"Initial Length of connection {len(lengths)}: {lengths[-1]:.2f}")
    ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)"); ax.set_zlabel("z (m)")
    ax.set_xlim(-215, 110); ax.set_zlim(-82, 15)
    ax.view_init(elev=2, azim=170 - 90)
    return np.array(lengths)


def main(short=False, outdir=None, show=False) -> dict:
    import matplotlib.pyplot as plt

    case = load_case(APP)
    simu, waves = case["simu"], case["waves"]
    ns = case["namespace"]
    turb, ac, gen = ns["turb"][1], ns["airChamber"][1], ns["generator"][1]
    assert simu.solver == "ode45" and case["pto"][0].type == "Translational PTO Actuation Force"
    assert (case["pto"][0].base, case["pto"][0].follower) == (1, 2)
    moor = case["mooring"][0]
    assert moor.moorDynLines == 9      # moorDyn = 1 is set from the MoorDyn block of the .slx
    plugin = FloatingOWCPTO(case["pto"][0], turb, ac)
    src = Path(moor.moorDynInputFile)
    with tempfile.TemporaryDirectory(prefix="moordyn_") as work:
        inp = Path(work) / "Mooring" / src.name
        inp.parent.mkdir()
        shutil.copy(src, inp)
        moor.moorDynInputFile = str(inp)
        with _quiet_stdout():
            out = run_case(case, plugins=[plugin], end_time=SHORT_END if short else None)
        if not out.moorDyn:
            out.loadMoorDyn(moor.moorDynLines, str(inp), 1, 0)
    r = plugin.results()
    t = r["time"]
    for k, v in r.items():
        assert np.all(np.isfinite(v)), k
    b1, b2 = out.bodies
    assert np.allclose(np.asarray(b1.time), t)

    # -- consistency of the port -----------------------------------------------------------
    fact = np.asarray(out.ptos[0].forceActuation)[:, 2]
    assert np.allclose(fact, -ac["Ae"] * r["deltaP"])              # joint force on pto(1)
    assert np.allclose(r["xOWC"], np.asarray(b2.position)[:, 2] - b2.centerGravity[2])
    # turbine IC 150 rad/s decelerated by u = a*w^2 only while deltaP ~ 0: w = 1/(1/w0 + a t/I)
    a_c = np.asarray(turb["control"], float).ravel()[0]
    i5 = np.searchsorted(t, 5.0)
    w_an = 1.0 / (1.0 / 150.0 + a_c * t[i5] / turb["iTurb"])
    assert abs(r["vTurb"][i5] - w_an) < 0.05, (r["vTurb"][i5], w_an)
    dp_re, w_re = _reintegrate(r, turb, ac)
    err_dp = np.abs(dp_re - r["deltaP"]).max() / np.abs(r["deltaP"]).max()
    err_w = np.abs(w_re - r["vTurb"]).max() / r["vTurb"].max()
    assert err_dp < 0.02 and err_w < 0.005, (err_dp, err_w)

    # -- physical sanity --------------------------------------------------------------------
    nz = np.abs(r["deltaP"]) > 1.0
    assert np.all(np.sign(r["wTurb"][nz]) == np.sign(r["deltaP"][nz]))       # flow follows pressure
    assert np.all(r["P_pneumatic"] >= -1e-9)                                  # always into the turbine
    # rising column compresses the air; the turbine makes the chamber a damper: dp ~ in phase with vOWC
    corr_dp_v = float(np.corrcoef(r["deltaP"], r["vOWC"])[0, 1])
    assert corr_dp_v > 0.8, corr_dp_v
    assert r["vTurb"].max() <= turb["omegaMax"] * 1.01 and r["vTurb"].min() > 0
    assert np.all(r["u"] <= turb["TurbMax"] + 1e-9)
    assert np.all((r["tTurb"] >= 0) & (r["Pi"] >= 0))                        # Wells: unidirectional torque
    P_gen = gen_power(r["vTurb"], r["u"], gen["TgenMax"], gen["PgenRated"])
    P_mech = r["tTurb"] * r["vTurb"]                                          # aerodynamic shaft power
    assert P_gen.max() <= gen["PgenRated"]
    m = t >= (simu.rampTime if not short else 0.5 * t[-1])
    Pp, Pm, Pu, Pg = (float(x[m].mean()) for x in (r["P_pneumatic"], P_mech, r["P_turb"], P_gen))
    assert Pp >= Pm > 0 and Pu >= Pg > 0, (Pp, Pm, Pu, Pg)
    assert np.all(P_mech <= r["P_pneumatic"] + 1e-6)                           # efficiency <= 1
    P_comp = float((ac["Ae"] * r["deltaP"] * r["vOWC"])[m].mean())             # Ae*dp*vOWC
    assert P_comp > 0
    pos1 = np.asarray(b1.position)
    assert np.abs(pos1[:, 0]).max() < 30.0                                     # station keeping

    # -- userDefinedFunctions.m plots --------------------------------------------------------
    fig, ax = plt.subplots(figsize=(8, 3.5))
    waves.plotElevation(simu.rampTime, ax=ax)
    savefig(fig, __file__, "wave_elevation", outdir, show)
    for bn, comp in ((1, 1), (1, 3), (2, 1), (2, 3)):
        fig, ax = plt.subplots(figsize=(8, 4))
        out.plotResponse(bn, comp, ax=ax)
        savefig(fig, __file__, f"response_body{bn}_dof{comp}", outdir, show)
    fig = plt.figure(figsize=(10, 5))
    lengths = _mooring_layout(case, fig.add_subplot(projection="3d"))
    savefig(fig, __file__, "mooring_layout", outdir, show)
    fig, axs = plt.subplots(3, 1, figsize=(8, 8), sharex=True)
    for a, y, ttl in zip(axs, (r["P_pneumatic"], r["P_turb"], P_gen),
                         ("Pneumatic Power", "Turbine Power (P_turb = u*vTurb)", "Generator Power")):
        a.plot(t, y, lw=1.5)
        a.set_title(ttl); a.set_ylabel("Power (W)"); a.grid(True)
    axs[-1].set_xlabel("Time (s)")
    fig.suptitle("Power Outputs")
    savefig(fig, __file__, "power_outputs", outdir, show)
    # extra: PTO internal signals (the Simulink Scopes)
    fig, axs = plt.subplots(4, 1, figsize=(8, 9), sharex=True)
    axs[0].plot(t, r["xOWC"], label="xOWC (m)"); axs[0].plot(t, r["vOWC"], label="vOWC (m/s)")
    axs[1].plot(t, r["deltaP"] / 1e3, label="deltaP (kPa)"); axs[1].plot(t, r["force"] / 1e5, label="PTO force (100 kN)")
    axs[2].plot(t, r["vTurb"], label="vTurb (rad/s)"); axs[2].axhline(turb["omegaMax"], color="r", ls="--", label="omegaMax")
    axs[3].plot(t, r["tTurb"], label="tTurb (N m)"); axs[3].plot(t, r["u"], label="u (N m)")
    for a in axs:
        a.legend(fontsize=8, loc="upper left"); a.grid(True)
    axs[-1].set_xlabel("Time (s)")
    savefig(fig, __file__, "pto_signals", outdir, show)

    res = dict(end_time=float(t[-1]), P_pneumatic_mean_W=Pp, P_turbine_shaft_mean_W=Pm,
               P_turb_mean_W=Pu, P_gen_mean_W=Pg, P_compression_mean_W=P_comp,
               P_gen_max_W=float(P_gen.max()), vTurb_min=float(r["vTurb"].min()),
               vTurb_max=float(r["vTurb"].max()), deltaP_max_Pa=float(np.abs(r["deltaP"]).max()),
               pto_force_max_kN=float(np.abs(r["force"]).max() / 1e3),
               heave1_ptp=float(np.ptp(pos1[m, 2])), heave2_ptp=float(np.ptp(np.asarray(b2.position)[m, 2])),
               reint_err_deltaP=float(err_dp), reint_err_vTurb=float(err_w), corr_deltaP_vOWC=corr_dp_v,
               mooring_conn_len_min=float(lengths.min()))
    if out.moorDyn and "FairTen1" in out.moorDyn[0].Lines:
        ft = np.asarray(out.moorDyn[0].Lines["FairTen1"])
        assert np.all(np.isfinite(ft))
        res["fairten1_max_kN"] = float(ft.max() / 1e3)
    return res


if __name__ == "__main__":
    cli(main)
