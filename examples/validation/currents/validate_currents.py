"""Validation of pywecsim currents and wave–current interaction (docs/validation/parity/currents.md).

Run from the repository root::

    python examples/validation/currents/validate_currents.py [--out docs/assets/currents] [--no-capytaine]

Writes ``currents_validation.json`` (all metrics) and ``currents_validation.png`` into ``--out``.

Cases
-----
1. Doppler dispersion vs the analytic solution (deep water closed form, Peregrine 1976 Eq. 2.13 /
   Jonsson 1990) and the finite-depth blocking condition c_g(k) + U = 0.
2. Time-domain wave kinematics through the full pywecsim path (``waveClass.setup`` ->
   ``morison_wave_constants`` -> ``fluid_kinematics``): period at a fixed probe, wavelength from
   the phase lag between two probes, apparent period seen by a probe drifting with the current,
   and the velocity amplitude, vs analytic values.
3. Shear-current dispersion: the ``'weighted'`` / ``'surface'`` / ``'depthAverage'`` reference
   currents vs the exact constant-vorticity dispersion relation (Thompson 1949; Peregrine 1976).
4. Morison drag on a fixed vertical cylinder in sheared currents (linear, 1/7 power law, custom
   table, step) vs the analytic drag integral (force and overturning moment).
5. MoorDyn line in a current (uniform, transverse; 1/7 power law at 45 deg) vs an independent
   shooting solution of the extensible-cable equations (``cable_shooting.py``).
6. (optional) Excitation of a fixed truncated cylinder in waves on a current: pywecsim's
   'absolute' / 'intrinsic' excitation options vs Capytaine's forward-speed diffraction solver.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from cable_shooting import elastic_catenary_check, solve_cable  # noqa: E402

from wecsim import currents as cur  # noqa: E402
from wecsim.core.advanced import fluid_kinematics, morison_force, morison_wave_constants  # noqa: E402
from wecsim.waves import waveClass  # noqa: E402

G, RHO = 9.81, 1025.0


# ------------------------------------------------------------------------------------------
# 1. Doppler dispersion
# ------------------------------------------------------------------------------------------
def case_dispersion():
    out = {}
    w = 2 * np.pi / 8.0
    tau = np.linspace(-0.2499, 1.0, 400)               # tau = U omega / g
    U = tau * G / w
    k, sig, bl = cur.doppler_wavenumber(np.full_like(U, w), U, np.inf, G)
    k0 = w * w / G
    with np.errstate(invalid="ignore", divide="ignore"):
        ana = np.where(tau == 0, 1.0, (np.sqrt(1 + 4 * tau) - 1) ** 2 / (4 * tau ** 2))
    # independent numerical root of the deep-water relation at large finite depth (h = 1e5 m)
    kf, _, _ = cur.doppler_wavenumber(np.full_like(U, w), U, 1e5, G)
    out["deep_closed_form_max_rel_err"] = float(np.nanmax(np.abs(k / k0 - ana) / ana))
    out["deep_vs_finite_solver_max_rel_err"] = float(np.nanmax(np.abs(kf - k) / k))
    # blocking: deep water tau_b = -1/4
    tb = np.array([-0.2501, -0.2499])
    _, _, blb = cur.doppler_wavenumber(np.full(2, w), tb * G / w, np.inf, G)
    out["deep_blocking_detected"] = [bool(b) for b in blb]
    # finite depth blocking (h = 10 m): find the frequency at which blocking starts for U = -1 m/s
    h, Ub = 10.0, -1.0
    ws = np.linspace(0.3, 4.0, 3000)
    kb, _, blk = cur.doppler_wavenumber(ws, Ub, h, G)
    lo, hi = ws[np.argmax(blk) - 1], ws[np.argmax(blk)]
    for _ in range(60):                                  # bisection on the 'blocked' flag
        mid = 0.5 * (lo + hi)
        if cur.doppler_wavenumber(mid, Ub, h, G)[2][0]:
            hi = mid
        else:
            lo = mid
    wblock = 0.5 * (lo + hi)
    # analytic blocking frequency: omega_b = sigma(k_b) + k_b U with cg(k_b) = -U
    from scipy.optimize import brentq
    cg = lambda kk: 0.5 * np.sqrt(G * kk * np.tanh(kk * h)) / kk * (1 + 2 * kk * h / np.sinh(2 * kk * h))  # noqa: E731
    kbb = brentq(lambda kk: cg(kk) + Ub, 1e-6, 50)
    wb_ana = np.sqrt(G * kbb * np.tanh(kbb * h)) + kbb * Ub
    out["finite_depth_blocking_omega_numeric"] = float(wblock)
    out["finite_depth_blocking_omega_analytic"] = float(wb_ana)
    out["finite_depth_blocking_rel_err"] = float(abs(wblock - wb_ana) / wb_ana)
    # finite-depth residual of the dispersion relation
    good = ~blk
    res = (ws[good] - kb[good] * Ub) ** 2 - G * kb[good] * np.tanh(kb[good] * h)
    out["finite_depth_max_abs_residual"] = float(np.max(np.abs(res)))
    out["_curve"] = dict(tau=tau.tolist(), k_ratio=(k / k0).tolist(), ana=ana.tolist())
    return out


# ------------------------------------------------------------------------------------------
# 2. time-domain kinematics through the pywecsim wave path
# ------------------------------------------------------------------------------------------
def _setup_regular(T, H, h, U, cdir=0.0, wdir=0.0):
    wv = waveClass("regular")
    wv.period, wv.height, wv.direction = T, H, np.array([wdir])
    wv.waterDepth = h
    wv.currentProfile = cur.CurrentProfile.uniform(U, cdir)
    wv.waveCurrentInteraction = True
    dt = T / 200
    tt = np.arange(0, 20 * T, dt)
    wv.setup(np.array([0.1, 3.0]), None, 0.0, dt, tt.size - 1, tt, G, RHO)
    return wv, tt


def _period_zero_cross(t, x):
    s = np.sign(x)
    i = np.where((s[:-1] < 0) & (s[1:] >= 0))[0]
    tc = t[i] - x[i] * (t[i + 1] - t[i]) / (x[i + 1] - x[i])
    return float(np.mean(np.diff(tc)))


def case_kinematics():
    rows = []
    T, H, h = 8.0, 1.0, 30.0
    for U in (-1.5, -0.75, 0.0, 0.75, 1.5):
        wv, tt = _setup_regular(T, H, h, U)
        kind, wave, current = morison_wave_constants(wv)
        # independent analytic root of (omega - k U)^2 = g k tanh(k h) (not wecsim.currents)
        from scipy.optimize import brentq
        w0 = 2 * np.pi / T
        k0 = brentq(lambda kk: w0 ** 2 - G * kk * np.tanh(kk * h), 1e-6, 10.0)
        k_ana = brentq(lambda kk: (w0 - kk * U) ** 2 - G * kk * np.tanh(kk * h), 0.3 * k0, 3 * k0, xtol=1e-15)
        sig_ana = w0 - k_ana * U
        z = -5.0
        dx = 7.3
        P = np.array([[0, 0, z], [dx, 0, z]])
        u = np.array([fluid_kinematics(P, t, kind, wave, current, G, 0.0)[0][:, 0] for t in tt]) - U
        Tfix = _period_zero_cross(tt, u[:, 0])
        # phase lag between the probes (complex demodulation at omega)
        w = 2 * np.pi / T
        c = (u * np.exp(-1j * w * tt)[:, None]).mean(0)
        dphi = np.angle(c[0] / c[1])                   # = k dx (mod 2 pi)
        k_meas = (dphi % (2 * np.pi)) / dx
        amp_meas = 2 * abs(c[0])
        amp_ana = H / 2 * G * k_ana / sig_ana * np.cosh(k_ana * (z + h)) / np.cosh(k_ana * h)
        # probe drifting with the current: apparent (intrinsic) period
        Pm = lambda t: np.array([[U * t, 0, z]])  # noqa: E731
        um = np.array([fluid_kinematics(Pm(t), t, kind, wave, current, G, 0.0)[0][0, 0] for t in tt]) - U
        Tmov = _period_zero_cross(tt, um)
        rows.append(dict(U=U, T_fixed=Tfix, T_abs=T, L_meas=2 * np.pi / k_meas, L_ana=2 * np.pi / k_ana,
                         L_nocurrent=2 * np.pi / float(wv.wavenumberNoCurrent),
                         T_drifting=Tmov, T_intrinsic=2 * np.pi / sig_ana,
                         u_amp=amp_meas, u_amp_ana=amp_ana))
    err = dict(
        fixed_period_max_rel_err=max(abs(r["T_fixed"] - r["T_abs"]) / r["T_abs"] for r in rows),
        wavelength_max_rel_err=max(abs(r["L_meas"] - r["L_ana"]) / r["L_ana"] for r in rows),
        drifting_period_max_rel_err=max(abs(r["T_drifting"] - r["T_intrinsic"]) / r["T_intrinsic"] for r in rows),
        velocity_amp_max_rel_err=max(abs(r["u_amp"] - r["u_amp_ana"]) / r["u_amp_ana"] for r in rows),
    )
    return dict(rows=rows, **err)


# ------------------------------------------------------------------------------------------
# 3. shear current: reference current approximations vs exact constant-vorticity dispersion
# ------------------------------------------------------------------------------------------
def case_shear():
    h, U0 = 20.0, 1.0
    shear = U0 / h                                       # U(z) = U0 (1 + z/h): zero at seabed
    prof = cur.CurrentProfile.linear(U0, 0.0, depth=h)
    ws = np.linspace(0.4, 2.5, 60)
    k_ex = cur.linear_shear_wavenumber(ws, U0, shear, h, G)
    out = {"omega": ws.tolist(), "k_exact": k_ex.tolist()}
    for mode in ("surface", "depthAverage", "weighted"):
        Ur = cur.reference_current(prof, 0.0, h, omega=ws, mode=mode, g=G)
        k, _, _ = cur.doppler_wavenumber(ws, Ur, h, G)
        out[mode] = k.tolist()
        out[f"{mode}_max_rel_err"] = float(np.max(np.abs(k - k_ex) / k_ex))
    # opposing shear
    k_ex2 = cur.linear_shear_wavenumber(ws, -U0, -shear, h, G)
    prof2 = cur.CurrentProfile.linear(U0, 180.0, depth=h)
    for mode in ("surface", "depthAverage", "weighted"):
        Ur = cur.reference_current(prof2, 0.0, h, omega=ws, mode=mode, g=G)
        k, _, _ = cur.doppler_wavenumber(ws, Ur, h, G)
        out[f"{mode}_opposing_max_rel_err"] = float(np.nanmax(np.abs(k - k_ex2) / k_ex2))
    return out


# ------------------------------------------------------------------------------------------
# 4. Morison drag on a fixed vertical cylinder in sheared current
# ------------------------------------------------------------------------------------------
def case_morison():
    D, Cd, h, Lc, U0 = 2.0, 1.0, 40.0, 30.0, 1.5      # cylinder from z=-Lc to 0, water depth h
    profiles = {
        "linear": (cur.CurrentProfile.linear(U0, 0.0, depth=h),
                   lambda: U0 ** 2 * h / 3 * (1 - (1 - Lc / h) ** 3),
                   lambda: U0 ** 2 * _int_moment(lambda z: (1 + z / h) ** 2, Lc)),
        "power1/7": (cur.CurrentProfile.power_law(U0, 0.0, depth=h),
                     lambda: U0 ** 2 * h * 7 / 9 * (1 - (1 - Lc / h) ** (9 / 7)),
                     lambda: U0 ** 2 * _int_moment(lambda z: (1 + z / h) ** (2 / 7), Lc)),
        "table": (cur.CurrentProfile.table([[0, U0, 0], [10, 1.0, 0], [25, 0.5, 0], [40, 0.0, 0]]),
                  None, None),
        "surfaceStep": (cur.CurrentProfile.step(U0, 0.0, step_depth=12.0), lambda: U0 ** 2 * 12.0,
                        lambda: -U0 ** 2 * 12.0 ** 2 / 2),
    }
    out = {}
    for name, (prof, Fana, Mana) in profiles.items():
        if Fana is None:      # piecewise-linear table: exact integral by fine quadrature of the table
            zq = np.linspace(-Lc, 0, 200001)
            uq = np.interp(-zq, prof.depths, prof.ux[0])
            Fa = float(np.trapezoid(uq ** 2, zq)) if hasattr(np, "trapezoid") else float(np.trapz(uq ** 2, zq))
            Ma = float(np.trapezoid(zq * uq ** 2, zq)) if hasattr(np, "trapezoid") else float(np.trapz(zq * uq ** 2, zq))
        else:
            Fa, Ma = Fana(), Mana()
        Fa *= 0.5 * RHO * Cd * D
        Ma *= 0.5 * RHO * Cd * D
        res = []
        for n in (30, 120, 480):
            dz = Lc / n
            zc = -Lc + dz * (np.arange(n) + 0.5)
            me = dict(rgME=np.c_[np.zeros(n), np.zeros(n), zc], z=np.tile([0, 0, 1.0], (n, 1)),
                      cd=np.tile([Cd, Cd, 0.0], (n, 1)), ca=np.zeros((n, 3)),
                      area=np.tile([D * dz, D * dz, 0.0], (n, 1)), VME=np.zeros(n))
            F = morison_force(1, "noWave", 100.0, np.zeros(6), np.zeros(6), np.zeros(6), me, {}, prof,
                              RHO, G, 0.0)
            # moment about the SWL origin: M_y = sum z_i F_x,i  (r x F with r = (0,0,z))
            res.append(dict(n=n, Fx=float(F[0]), My=float(F[4]),
                            F_rel_err=float(abs(F[0] - Fa) / Fa), M_rel_err=float(abs(F[4] - Ma) / abs(Ma))))
        out[name] = dict(F_analytic=Fa, My_analytic=Ma, conv=res)
    return out


def _int_moment(f, Lc):
    """int_{-Lc}^0 z f(z) dz (overturning moment about the SWL origin, M_y = sum z F_x)."""
    from scipy.integrate import quad
    return quad(lambda z: z * f(z), -Lc, 0, epsabs=1e-13, epsrel=1e-13)[0]


# ------------------------------------------------------------------------------------------
# 5. MoorDyn line in current vs shooting solution
# ------------------------------------------------------------------------------------------
LINE = dict(d=0.1, m=30.0, EA=1e7, Cdn=1.2, Cdt=0.0, anchor=(0.0, 0.0, -40.0), fair=(30.0, 0.0, -5.0),
            L=50.0, h=50.0)


def moordyn_input(N, dtM=None):
    p = LINE
    if dtM is None:   # 40 % of the axial-wave CFL limit of one segment
        dtM = 0.4 * (p["L"] / N) / np.sqrt(p["EA"] / p["m"])
    return f"""--------------------- MoorDyn Input File ------------------------------------
Single suspended line in a current (pywecsim currents validation)
----------------------- LINE TYPES ------------------------------------------
TypeName   Diam    Mass/m     EA     BA/-zeta    EI    Cd     Ca    CdAx    CaAx
(name)     (m)     (kg/m)     (N)    (N-s/-)     (N-m^2) (-)  (-)   (-)     (-)
line       {p['d']}     {p['m']}       {p['EA']:.6g}    -1.0        0     {p['Cdn']}    1.0   {p['Cdt']}     0.0
---------------------- POINTS --------------------------------
ID   Attachment   X     Y     Z     Mass  Volume  CdA   CA
(#)   (-)        (m)   (m)   (m)    (kg)  (m^3)  (m^2) (-)
1     Fixed      {p['anchor'][0]}  {p['anchor'][1]}  {p['anchor'][2]}   0     0      0     0
2     Fixed      {p['fair'][0]}  {p['fair'][1]}  {p['fair'][2]}   0     0      0     0
---------------------- LINES --------------------------------------
ID   LineType   AttachA  AttachB  UnstrLen  NumSegs   Outputs
(#)   (name)     (#)      (#)       (m)       (-)      (-)
1     line       1        2         {p['L']}        {N}       -
---------------------- OPTIONS -----------------------------------------
{dtM:.4g}   dtM
{p['h']}       WtrDpth
{RHO}     rho
{G}     g
0        writeLog
----------------------- OUTPUTS -----------------------------------------
END
------------------------- need this line --------------------------------------
"""


def run_moordyn_line(profile, N, workdir, T_settle=80.0):
    import moordyn as md
    src = Path(workdir) / "line_src.dat"
    src.write_text(moordyn_input(N))
    path = cur.write_moordyn_current(profile, src, Path(workdir) / "run", LINE["h"])
    s = md.Create(path)
    md.SetVerbosity(s, md.LEVEL_ERR)
    md.Init(s, [], [])
    line = md.GetLine(s, 1)
    t = 0.0
    for _ in range(int(T_settle)):
        md.Step(s, [], [], t, 1.0)
        t += 1.0
    nn = md.GetLineNumberNodes(line)
    r = np.array([md.GetLineNodePos(line, i) for i in range(nn)])
    Ten = np.array([md.GetLineNodeTen(line, i) for i in range(nn)])
    # one more interval to check stationarity
    md.Step(s, [], [], t, 5.0)
    r2 = np.array([md.GetLineNodePos(line, i) for i in range(nn)])
    md.Close(s)
    return r, np.linalg.norm(Ten, axis=1), float(np.abs(r2 - r).max())


def case_moordyn(workroot):
    try:
        import moordyn  # noqa: F401
    except ImportError:
        return {"skipped": "moordyn not installed"}
    p = LINE
    A = np.pi * p["d"] ** 2 / 4
    w = (p["m"] - RHO * A) * G
    out = {}
    cases = {
        "uniform_1.0mps_transverse": cur.CurrentProfile.uniform(1.0, 90.0),
        "uniform_0.8mps_inplane": cur.CurrentProfile.uniform(0.8, 0.0),
        "power1/7_1.5mps_45deg": cur.CurrentProfile.power_law(1.5, 45.0, depth=p["h"]),
        "none": cur.CurrentProfile.none(),
    }
    for name, prof in cases.items():
        ref = solve_cable(p["anchor"], p["fair"], p["L"], w, p["EA"], p["d"], RHO, p["Cdn"], p["Cdt"],
                          lambda z, prof=prof: prof.velocity([z])[0])
        conv = []
        for N in (20, 40, 80):
            wd = Path(workroot) / f"md_{name.replace('/', '_')}_{N}"
            wd.mkdir(parents=True, exist_ok=True)
            r, T, drift = run_moordyn_line(prof, N, wd)
            s_nodes = np.linspace(0, p["L"], N + 1)
            # reference at the same unstretched arc lengths
            Y = ref["sol"].sol(s_nodes)
            rr = Y[:3].T
            Tr = np.linalg.norm(Y[3:], axis=0)
            # MoorDyn: inner-node tension = average of adjacent segments; ends = end segment
            s_T = s_nodes.copy()
            s_T[0], s_T[-1] = p["L"] / N / 2, p["L"] - p["L"] / N / 2
            YT = ref["sol"].sol(s_T)
            TrT = np.linalg.norm(YT[3:], axis=0)
            pos_err = float(np.linalg.norm(r - rr, axis=1).max())
            if N == 40:
                md_nodes = r.tolist()
            conv.append(dict(N=N, max_pos_err_m=pos_err,
                             max_lateral_offset_md=float(np.abs(r[:, 1]).max()),
                             max_lateral_offset_ref=float(np.abs(rr[:, 1]).max()),
                             fairlead_T_md=float(T[-1]), fairlead_T_ref=float(TrT[-1]),
                             anchor_T_md=float(T[0]), anchor_T_ref=float(TrT[0]),
                             T_max_rel_err=float(np.max(np.abs(T - TrT) / TrT)),
                             stationarity_m=drift))
        out[name] = dict(shooting_residual_m=ref["res"], conv=conv, md_nodes_N40=md_nodes,
                         ref_curve=ref["r"][::8].tolist())
        if name == "none":
            H = np.hypot(ref["T0"][0], ref["T0"][1])
            x, z = elastic_catenary_check(H, ref["T0"][2], w, p["EA"], p["L"])
            out[name]["catenary_selfcheck_err_m"] = float(np.hypot(x - 30.0, z - 35.0))
    return out


# ------------------------------------------------------------------------------------------
# 6. Capytaine forward-speed excitation (optional)
# ------------------------------------------------------------------------------------------
def case_capytaine(U=1.0, h=np.inf):
    try:
        import capytaine as cpt
    except ImportError:
        return {"skipped": "capytaine not installed"}
    import logging
    logging.getLogger("capytaine").setLevel(logging.WARNING)
    R, T_draft = 5.0, 5.0
    mesh = cpt.mesh_vertical_cylinder(length=T_draft + 0.01, radius=R, center=(0, 0, -T_draft / 2 + 0.005),
                                      resolution=(6, 30, 12)).immersed_part()
    body = cpt.FloatingBody(mesh=mesh, dofs=cpt.rigid_body_dofs(rotation_center=(0, 0, 0)))
    solver = cpt.BEMSolver()
    # zero-speed BEM table (what a BEMIO .h5 file holds)
    wt = np.linspace(0.2, 2.6, 49)
    tab = {}
    for wi in wt:
        res = solver.solve(cpt.DiffractionProblem(body=body, omega=wi, wave_direction=0.0, water_depth=h, rho=RHO, g=G),
                           keep_details=False)
        fk = cpt.bem.airy_waves.froude_krylov_force(cpt.DiffractionProblem(body=body, omega=wi, wave_direction=0.0,
                                                                          water_depth=h, rho=RHO, g=G))
        tab[wi] = (res.forces["Surge"] + fk["Surge"], res.forces["Heave"] + fk["Heave"], fk["Surge"], fk["Heave"])
    tab_arr = np.array([tab[w] for w in wt])

    def interp(wq, j):
        return np.interp(wq, wt, tab_arr[:, j].real) + 1j * np.interp(wq, wt, tab_arr[:, j].imag)

    rows = []
    for w_abs in (0.6, 0.8, 1.0, 1.2):
        k, sig, bl = cur.doppler_wavenumber(w_abs, U, h, G)
        sig = float(sig[0])
        # body fixed in a current U along +x == body moving at -U in still water (Capytaine
        # forward_speed); Capytaine's omega is the still-water (= intrinsic) frequency sigma and
        # its encounter frequency sigma + k U = omega_abs
        prob = cpt.DiffractionProblem(body=body, omega=sig, wave_direction=0.0, water_depth=h, rho=RHO, g=G,
                                      forward_speed=-U)
        res = solver.solve(prob, keep_details=False)
        fk = cpt.bem.airy_waves.froude_krylov_force(prob)
        X_c = np.array([res.forces["Surge"] + fk["Surge"], res.forces["Heave"] + fk["Heave"]])
        FK_c = np.array([fk["Surge"], fk["Heave"]])
        X_int = np.array([interp(sig, 0), interp(sig, 1)])
        X_abs = np.array([interp(w_abs, 0), interp(w_abs, 1)])
        FK_int = np.array([interp(sig, 2), interp(sig, 3)])
        rows.append(dict(omega_abs=w_abs, sigma=sig, encounter_omega_capytaine=float(prob.encounter_omega),
                         surge_capy=abs(X_c[0]), surge_intrinsic=abs(X_int[0]), surge_absolute=abs(X_abs[0]),
                         heave_capy=abs(X_c[1]), heave_intrinsic=abs(X_int[1]), heave_absolute=abs(X_abs[1]),
                         FK_rel_diff=float(np.max(np.abs(FK_c - FK_int) / np.abs(FK_c)))))
    return dict(U=U, rows=rows,
                intrinsic_max_rel_diff=max(max(abs(r["surge_intrinsic"] - r["surge_capy"]) / r["surge_capy"],
                                               abs(r["heave_intrinsic"] - r["heave_capy"]) / r["heave_capy"]) for r in rows),
                absolute_max_rel_diff=max(max(abs(r["surge_absolute"] - r["surge_capy"]) / r["surge_capy"],
                                              abs(r["heave_absolute"] - r["heave_capy"]) / r["heave_capy"]) for r in rows),
                FK_max_rel_diff=max(r["FK_rel_diff"] for r in rows))


# ------------------------------------------------------------------------------------------
def make_figure(res, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 4, figsize=(20, 8.5))
    c = res["dispersion"]["_curve"]
    a = ax[0, 0]
    a.plot(c["tau"], c["ana"], "k-", lw=3, alpha=0.35, label="analytic (deep water)")
    a.plot(c["tau"], c["k_ratio"], "C0--", label="pywecsim doppler_wavenumber")
    a.axvline(-0.25, color="C3", ls=":", label="blocking  Uω/g = -1/4")
    a.set(xlabel="U ω / g", ylabel="k / k₀", title="1. Doppler dispersion", yscale="log")
    a.legend(fontsize=8)
    a = ax[0, 1]
    rows = res["kinematics"]["rows"]
    Us = [r["U"] for r in rows]
    a.plot(Us, [r["L_ana"] for r in rows], "k-", lw=3, alpha=0.35, label="analytic L")
    a.plot(Us, [r["L_meas"] for r in rows], "C0o", label="L from 2-probe phase")
    a.plot(Us, [r["L_nocurrent"] for r in rows], "C7:", label="no-current L")
    a2 = a.twinx()
    a2.plot(Us, [r["T_fixed"] for r in rows], "C1s", label="T at fixed probe")
    a2.plot(Us, [r["T_drifting"] for r in rows], "C2^", label="T drifting probe")
    a2.plot(Us, [r["T_intrinsic"] for r in rows], "C2-", alpha=0.5, label="2π/σ analytic")
    a2.set_ylabel("period [s]")
    a.set(xlabel="current U [m/s] (+ following)", ylabel="wavelength [m]", title="2. kinematics, T=8 s, h=30 m")
    h1, l1 = a.get_legend_handles_labels(); h2, l2 = a2.get_legend_handles_labels()
    a.legend(h1 + h2, l1 + l2, fontsize=7, loc="upper left")
    a = ax[0, 2]
    s = res["shear"]
    a.plot(s["omega"], s["k_exact"], "k-", lw=3, alpha=0.35, label="exact (constant vorticity)")
    for m, st in (("surface", "C3:"), ("depthAverage", "C1-."), ("weighted", "C0--")):
        a.plot(s["omega"], s[m], st, label=f"{m} ({100 * s[m + '_max_rel_err']:.2f}%)")
    a.set(xlabel="ω [rad/s]", ylabel="k [rad/m]", title="3. linear shear current, h=20 m, U₀=1 m/s")
    a.legend(fontsize=8)
    a = ax[1, 0]
    m = res["morison"]
    for i, (name, d) in enumerate(m.items()):
        n = [c_["n"] for c_ in d["conv"]]
        a.loglog(n, [c_["F_rel_err"] for c_ in d["conv"]], "o-", color=f"C{i}", label=f"{name} F")
        a.loglog(n, [c_["M_rel_err"] for c_ in d["conv"]], "s--", color=f"C{i}", alpha=0.6)
    a.set(xlabel="Morison elements", ylabel="relative error vs analytic",
          title="4. drag on vertical cylinder (o F, s M; step: exact)")
    a.set_xticks([30, 120, 480], ["30", "120", "480"])
    a.minorticks_off()
    a.legend(fontsize=7)
    a = ax[1, 1]
    md = res["moordyn"]
    if "skipped" not in md:
        for i, (name, d) in enumerate((k_, v) for k_, v in md.items() if k_ != "none"):
            rc = np.array(d["ref_curve"])
            a.plot(rc[:, 0], rc[:, 1], "-", color=f"C{i}", lw=3, alpha=0.35)
            mn = np.array(d["md_nodes_N40"])
            a.plot(mn[:, 0], mn[:, 1], "o", color=f"C{i}", ms=3)
            a.plot([], [], "-", color=f"C{i}", label=name)
        a.set(xlabel="x [m]", ylabel="y [m] (transverse)", title="5. MoorDyn line, plan view (lines: shooting; o: MoorDyn N=40)")
        a.legend(fontsize=7)
        a = ax[1, 2]
        for i, (name, d) in enumerate(md.items()):
            N = [c_["N"] for c_ in d["conv"]]
            a.loglog(N, [c_["max_pos_err_m"] for c_ in d["conv"]], "o-", color=f"C{i}", label=f"{name} pos [m]")
            a.loglog(N, [c_["T_max_rel_err"] for c_ in d["conv"]], "s--", color=f"C{i}", alpha=0.6)
        a.set(xlabel="MoorDyn segments N", ylabel="max error", title="5. MoorDyn vs shooting (o pos [m], s tension rel.)")
        a.legend(fontsize=7)
    a = ax[0, 3]
    cp = res.get("capytaine", {})
    if cp and "skipped" not in next(iter(cp.values())):
        for i, (lab, d) in enumerate(cp.items()):
            wv = [r["omega_abs"] for r in d["rows"]]
            for dof, mk in (("heave", "o"), ("surge", "s")):
                a.plot(wv, [r[f"{dof}_intrinsic"] / r[f"{dof}_capy"] for r in d["rows"]], mk + "-", color=f"C{i}",
                       label=f"{lab} {dof} intrinsic")
                a.plot(wv, [r[f"{dof}_absolute"] / r[f"{dof}_capy"] for r in d["rows"]], mk + ":", color=f"C{i}",
                       alpha=0.6, label=f"{lab} {dof} absolute")
        a.axhline(1, color="k", lw=0.8)
        a.set(xlabel="absolute ω [rad/s]", ylabel="|X| / |X| Capytaine forward speed",
              title="6. fixed cylinder excitation on a current")
        a.legend(fontsize=6, ncol=2)
    ax[1, 3].axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=110)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="docs/assets/currents")
    ap.add_argument("--no-capytaine", action="store_true")
    ap.add_argument("--workdir", default=None)
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    work = a.workdir or tempfile.mkdtemp(prefix="pywecsim_currents_")
    res = {}
    res["dispersion"] = case_dispersion(); print("dispersion", {k: v for k, v in res["dispersion"].items() if k[0] != "_"})
    res["kinematics"] = case_kinematics(); print("kinematics", {k: v for k, v in res["kinematics"].items() if k != "rows"})
    res["shear"] = case_shear(); print("shear", {k: v for k, v in res["shear"].items() if "err" in k})
    res["morison"] = case_morison()
    for k, v in res["morison"].items():
        print("morison", k, v["conv"][-1])
    res["moordyn"] = case_moordyn(work)
    for k, v in res["moordyn"].items():
        if isinstance(v, dict):
            print("moordyn", k, v["conv"][1])
    if not a.no_capytaine:
        res["capytaine"] = {}
        for U in (-0.5, 0.5, 1.0):
            r = case_capytaine(U=U)
            res["capytaine"][f"U={U:+.1f}"] = r
            print("capytaine", {k: v for k, v in r.items() if k != "rows"})
    make_figure(res, os.path.join(a.out, "currents_validation.png"))
    with open(os.path.join(a.out, "currents_validation.json"), "w") as f:
        json.dump(res, f, indent=1, default=float)
    print("wrote", a.out)
    return res


if __name__ == "__main__":
    main()
