"""Validation of the hydrodynamic coefficient laws and the panel-wise Morison inertia.

Produces ``docs/assets/validation_coefficients.json`` and ``docs/assets/validation_coefficients.png``
(catalogue entry: ``docs/validation/parity/coefficients.md``). Run from the repository root::

    python examples/validation/coefficients_validation.py          # ~3-6 min (57 + 12 + 4 runs, Capytaine)
    python examples/validation/coefficients_validation.py --quick  # subset, no figure-quality

Cases
-----
A. Keulegan & Carpenter (1958), Table 3: a horizontal cylinder (Morison element, KC-dependent
   Cd/Ca from the built-in ``kc1958_cylinder`` law, *running* KC estimate) is forced to oscillate
   sinusoidally in still water at the KC of each of the 57 runs. The fixed-cylinder-in-oscillating-
   flow force is F_body + rho V du/dt (u = -v); Cd and Cm are recovered with Keulegan & Carpenter's
   Fourier averages and compared with the published values (plus a leave-one-out version of the
   smoothed curve, and a constant-coefficient baseline Cd = 1.2, Cm = 2).
B. Reynolds law: a fixed vertical cylinder (option-1 element, laws on x/y) in uniform currents spanning
   Re = 10 .. 1e7; recovered Cd = F / (1/2 rho A U^2) vs the ProteusDS 2015 default $CDcRe curve.
C. Panel inertia: added mass of a submerged sphere (analytic Ca = 0.5) and of a submerged
   horizontal cylinder (2-D strip Ca = 1) vs Capytaine (omega = 0 and infinity bracket the
   free-surface effect); wave excitation of a submerged sphere vs Capytaine (FK + diffraction).
D. Buoyant sphere pendulum (analogue of DSA validation test AT035): oscillation period from a full
   pywecsim time-domain run with panelInertia vs T = 2 pi sqrt((I + Ia) / ((rho V - m) g L)).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from wecsim import bodyClass, constraintClass, ptoClass, simulationClass, waveClass, wecSim
from wecsim.core import coefficients as cf
from wecsim.core.advanced import PanelInertiaPlugin, panel_added_mass

ROOT = Path(__file__).resolve().parents[2]
RHO, G = 1025.0, 9.81
COL = dict(blue="#2a78d6", orange="#eb6834", aqua="#1baf7a", gray="#8a8984", ink="#0b0b0b", ink2="#52514e")


# ==========================================================================================
# meshes
# ==========================================================================================
def icosphere(R=1.0, level=3, center=(0.0, 0.0, 0.0)):
    t = (1 + 5 ** 0.5) / 2
    V = [[-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0], [0, -1, t], [0, 1, t], [0, -1, -t], [0, 1, -t],
         [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1]]
    F = [[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4], [11, 10, 2],
         [10, 7, 6], [7, 1, 8], [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9], [4, 9, 5],
         [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1]]
    V = [np.array(v, float) / np.linalg.norm(v) for v in V]
    for _ in range(level):
        cache, F2 = {}, []

        def mid(a, b):
            key = (min(a, b), max(a, b))
            if key not in cache:
                m = V[a] + V[b]
                V.append(m / np.linalg.norm(m))
                cache[key] = len(V) - 1
            return cache[key]
        for a, b, c in F:
            ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
            F2 += [[a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]]
        F = F2
    return np.array(V) * R + np.asarray(center, float), np.array(F)


def panels(V, F):
    cr = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    area = 0.5 * np.linalg.norm(cr, axis=1)
    return V[F].mean(1), cr / (2 * area[:, None]), area


def cylinder_mesh(R=1.0, L=10.0, nth=48, nx=40):
    """Closed horizontal cylinder along x (triangles, outward normals), centred on the origin."""
    th = np.linspace(0, 2 * np.pi, nth, endpoint=False)
    xs = np.linspace(-L / 2, L / 2, nx + 1)
    V = [[x, R * np.cos(a), R * np.sin(a)] for x in xs for a in th]
    F = []
    for i in range(nx):
        for j in range(nth):
            a, b = i * nth + j, i * nth + (j + 1) % nth
            c, d = a + nth, b + nth
            F += [[a, c, b], [b, c, d]]
    c0 = len(V); V.append([-L / 2, 0, 0]); c1 = len(V); V.append([L / 2, 0, 0])
    for j in range(nth):
        F.append([c0, j, (j + 1) % nth])
        F.append([c1, nx * nth + (j + 1) % nth, nx * nth + j])
    V, F = np.array(V, float), np.array(F)
    c, n, a = panels(V, F)
    s = np.sign(np.einsum("ij,ij->i", n, c))
    s[s == 0] = 1
    F = np.where(s[:, None] > 0, F, F[:, ::-1])
    return V, F


def write_stl(path, V, F):
    """ASCII STL (WEC-Sim needs a geometry file for bodies with Morison elements)."""
    c, n, _ = panels(V, F)
    with open(path, "w") as fh:
        fh.write("solid body\n")
        for f, nn in zip(F, n):
            fh.write(f"facet normal {nn[0]:e} {nn[1]:e} {nn[2]:e}\nouter loop\n")
            for v in V[f]:
                fh.write(f"vertex {v[0]:e} {v[1]:e} {v[2]:e}\n")
            fh.write("endloop\nendfacet\n")
        fh.write("endsolid body\n")


def _geometry_file(D, L=1.0):
    import tempfile
    path = Path(tempfile.gettempdir()) / f"pywecsim_cyl_{D:.4f}.stl"
    if not path.exists():
        write_stl(path, *cylinder_mesh(D / 2, L, 16, 2))
    return str(path)


# ==========================================================================================
# A. Keulegan & Carpenter
# ==========================================================================================
def kc_run(KC, D=0.0508, T=2.075, nper=30, dt_per=100):
    """Forced heave oscillation of a neutrally buoyant cylinder element; returns recovered (Cd, Cm)."""
    L = 1.0
    Um = KC * D / T
    X = Um * T / (2 * np.pi)
    w = 2 * np.pi / T
    vol = np.pi * D * D / 4 * L
    simu = simulationClass(); simu.rampTime = 0; simu.endTime = nper * T; simu.dt = T / dt_per
    simu.verbose = 0; simu.rho = RHO
    waves = waveClass("noWave"); waves.bem["range"] = [0.1, 5.0]; waves.period = 10.0; waves.waterDepth = 100.0
    b = bodyClass()
    b.geometryFile = _geometry_file(D, L)
    b.name = "cyl"; b.mass = RHO * vol; b.volume = vol; b.inertia = [1.0, 1.0, 1.0]
    b.centerGravity = [0.0, 0.0, -5.0]
    me = b.morisonElement
    me["option"] = 1
    me["rgME"] = np.zeros((1, 3)); me["z"] = np.array([[0.0, 1.0, 0.0]])
    me["cd"] = np.array([[0.0, 0.0, 1.0]]); me["ca"] = np.array([[0.0, 0.0, 1.0]])
    me["area"] = np.array([[0.0, 0.0, D * L]]); me["VME"] = vol
    me["coefficients"] = {"D": D, "cd": {"kc": "kc1958_cylinder"}, "ca": {"kc": "kc1958_cylinder"},
                          "kc": {"method": "running", "window": 3 * T}, "axes": [0, 0, 1]}
    p = ptoClass("PTO1", "Translational PTO Actuation Motion", "world", 1); p.location = [0, 0, -5.0]
    p.motion = lambda t: (X * np.sin(w * t), X * w * np.cos(w * t), -X * w * w * np.sin(w * t))
    out = wecSim(simu, waves, [b], None, [p], response=False)
    bd = out["bodies"][0]
    t = np.asarray(bd["time"]).ravel()
    Fz = np.asarray(bd["forceMorison"])[:, 2]
    kc_est = np.asarray(bd["kcMorison"])[:, 0]
    sel = t >= t[-1] - 5 * T - 1e-9
    t, Fz = t[sel], Fz[sel]
    th = w * t
    u = -X * w * np.cos(th)                         # flow relative to the cylinder (u = -v)
    dudt = X * w * w * np.sin(th)
    Ffix = Fz + RHO * vol * dudt                     # fixed cylinder in oscillating flow (adds FK)
    # Keulegan & Carpenter Fourier averages with u = -Um cos(th): drop the last (duplicate) sample
    Ff, thh = Ffix[:-1], th[:-1]
    I_c = np.mean(Ff * np.cos(thh)) * 2 * np.pi      # int_0^2pi F cos(th) dth  (5 whole periods, mean)
    I_s = np.mean(Ff * np.sin(thh)) * 2 * np.pi
    Cd = -(3.0 / 4.0) * I_c / (RHO * D * L * Um ** 2)
    Cm = I_s / (RHO * np.pi ** 2 * D * D / 4 * L * Um * w)
    return Cd, Cm, float(kc_est[-1])


def loo_curve(data):
    """Leave-one-out prediction of the smoothed curve at each run's KC."""
    pr = np.zeros((len(data), 2))
    for i in range(len(data)):
        d = np.delete(data, i, 0)
        kc = d[:, 3]
        pr[i, 0] = cf.kernel_smooth_log(kc, d[:, 1], [data[i, 3]])[0]
        pr[i, 1] = cf.kernel_smooth_log(kc, d[:, 2], [data[i, 3]])[0]
    return pr


def case_kc(quick):
    data = cf.KC1958_CYLINDERS
    rows = data if not quick else data[::6]
    rec = []
    for r in rows:
        Cd, Cm, kce = kc_run(r[3])
        rec.append((r[0], r[3], r[1], r[2], Cm, Cd, kce))
        print(f"  run {int(r[0]):3d}  KC {r[3]:6.1f} (est {kce:6.2f})  Cm {r[1]:.2f} -> {Cm:.3f}   "
              f"Cd {r[2]:.2f} -> {Cd:.3f}")
    rec = np.array(rec)
    lcd = cf.resolve_law("kc1958_cylinder", "cd", "kc")
    lca = cf.resolve_law("kc1958_cylinder", "ca", "kc")
    model_cm = cf.eval_law(lca, rec[:, 1]) + 1
    model_cd = cf.eval_law(lcd, rec[:, 1])
    loo = loo_curve(data)
    idx = np.searchsorted(data[:, 0], rec[:, 0]) if not quick else [list(data[:, 0]).index(x) for x in rec[:, 0]]
    rms = lambda a: float(np.sqrt(np.mean(np.square(a))))  # noqa: E731
    res = dict(
        n_runs=int(len(rec)),
        kc_estimate_max_rel_error=float(np.max(np.abs(rec[:, 6] / rec[:, 1] - 1))),
        recovery_vs_model_max_abs=dict(Cm=float(np.max(np.abs(rec[:, 4] - model_cm))),
                                       Cd=float(np.max(np.abs(rec[:, 5] - model_cd)))),
        simulated_vs_table_rms=dict(Cm=rms(rec[:, 4] - rec[:, 2]), Cd=rms(rec[:, 5] - rec[:, 3])),
        simulated_vs_table_median_abs=dict(Cm=float(np.median(np.abs(rec[:, 4] - rec[:, 2]))),
                                           Cd=float(np.median(np.abs(rec[:, 5] - rec[:, 3])))),
        leave_one_out_vs_table_rms=dict(Cm=rms(loo[idx, 0] - rec[:, 2]), Cd=rms(loo[idx, 1] - rec[:, 3])),
        constant_baseline_vs_table_rms=dict(Cm=rms(2.0 - rec[:, 2]), Cd=rms(1.2 - rec[:, 3])),
        table_spread_std=dict(Cm=float(np.std(data[:, 1])), Cd=float(np.std(data[:, 2]))),
    )
    return res, rec


# ==========================================================================================
# B. Reynolds law
# ==========================================================================================
def case_re():
    D, L, nu = 0.1, 1.0, 1.0e-6
    Re_targets = np.geomspace(10, 1e7, 12)
    law = cf.resolve_law("proteusds_cylinder_re", "cd", "re")
    out = []
    for Re in Re_targets:
        U = Re * nu / D
        simu = simulationClass(); simu.rampTime = 0; simu.endTime = 1.0; simu.dt = 0.1
        simu.verbose = 0; simu.rho = RHO
        waves = waveClass("noWave"); waves.bem["range"] = [0.1, 5.0]; waves.period = 10.0; waves.waterDepth = 100.0
        waves.current.option = 0; waves.current.speed = U; waves.current.depth = 100.0
        b = bodyClass()
        b.geometryFile = _geometry_file(D, L)
        b.name = "pile"; b.mass = 1.0; b.volume = 1.0 / RHO; b.inertia = [1.0, 1.0, 1.0]
        b.centerGravity = [0.0, 0.0, -5.0]
        me = b.morisonElement
        me["option"] = 1                 # (WEC-Sim's no-wave option-2 Morison variant ignores currents)
        me["rgME"] = np.zeros((1, 3)); me["z"] = np.array([[0.0, 0.0, 1.0]])
        me["cd"] = np.array([[1.0, 0.0, 0.0]]); me["ca"] = np.array([[0.0, 0.0, 0.0]])
        me["area"] = np.array([[D * L, 0.0, 0.0]]); me["VME"] = 0.0
        me["coefficients"] = {"D": D, "nu": nu, "cd": {"re": "proteusds_cylinder_re"}, "axes": [1, 1, 0]}
        c = constraintClass("c1", "Fixed", "world", 1); c.location = [0, 0, -5.0]
        o = wecSim(simu, waves, [b], [c], None, response=False)
        Fx = np.asarray(o["bodies"][0]["forceMorison"])[-1, 0]
        Cd = Fx / (0.5 * RHO * D * L * U * U)
        ref = float(cf.eval_law(law, [Re])[0])
        out.append((Re, Cd, ref))
        print(f"  Re {Re:9.3g}  Cd {Cd:.4f}  ProteusDS table {ref:.4f}")
    out = np.array(out)
    return dict(max_rel_error=float(np.max(np.abs(out[:, 1] / out[:, 2] - 1))), n=len(out)), out


# ==========================================================================================
# C. panel inertia vs analytic and Capytaine
# ==========================================================================================
def capytaine_added_mass(V, F, center, dofs, omegas=(0.0, np.inf)):
    import capytaine as cpt
    mesh = cpt.Mesh(vertices=V, faces=np.c_[F, F[:, 2]] if F.shape[1] == 3 else F)
    body = cpt.FloatingBody(mesh=mesh, dofs=cpt.rigid_body_dofs(rotation_center=center), center_of_mass=center)
    solver = cpt.BEMSolver()
    res = {}
    for om in omegas:
        probs = [cpt.RadiationProblem(body=body, radiating_dof=d, omega=om, water_depth=np.inf, rho=RHO)
                 for d in dofs]
        sol = solver.solve_all(probs, progress_bar=False)
        res[om] = {d: {d2: float(s.added_mass[d2]) for d2 in dofs} for d, s in zip(dofs, sol)}
    return res


def capytaine_excitation(V, F, center, omegas):
    import capytaine as cpt
    from capytaine.bem.airy_waves import froude_krylov_force
    mesh = cpt.Mesh(vertices=V, faces=np.c_[F, F[:, 2]])
    body = cpt.FloatingBody(mesh=mesh, dofs=cpt.rigid_body_dofs(rotation_center=center), center_of_mass=center)
    solver = cpt.BEMSolver()
    out = []
    for om in omegas:
        d = solver.solve(cpt.DiffractionProblem(body=body, wave_direction=0.0, omega=om, water_depth=np.inf,
                                                rho=RHO), keep_details=False)
        fk = froude_krylov_force(cpt.DiffractionProblem(body=body, wave_direction=0.0, omega=om,
                                                            water_depth=np.inf, rho=RHO))
        out.append((abs(d.forces["Surge"] + fk["Surge"]), abs(d.forces["Heave"] + fk["Heave"])))
    return np.array(out)


def panel_plugin(pan, zc, T, ca, fk="pressure"):
    from types import SimpleNamespace
    simu = simulationClass(); simu.endTime = 10.0; simu.setup()
    wv = waveClass("regular"); wv.height = 2.0; wv.period = T; wv.bem["range"] = [0.1, 5.0]
    wv.waterDepth = 1000.0
    wv.setup(None, None, 0.0, 0.1, simu.maxIt, simu.time, G, RHO)
    b = bodyClass()
    b.geometry.center, b.geometry.norm, b.geometry.area = pan
    b.centerGravity = [0.0, 0.0, zc]
    b.panelInertia = {"ca": ca, "froude_krylov": fk}
    m = SimpleNamespace(bodies=[b], waves_list=[wv], simu=SimpleNamespace(rho=RHO, gravity=G, rampTime=0.0))
    p = PanelInertiaPlugin(0)
    p.setup(m)
    return p


def first_harmonic(p, T, zc):
    ts = np.linspace(0, T, 64, endpoint=False)
    F = np.array([p.excitation(t, np.eye(3), np.array([0.0, 0.0, zc])) for t in ts])
    w = 2 * np.pi / T
    amp = lambda f: 2 * abs(np.mean(f * np.exp(-1j * w * ts)))  # noqa: E731
    return amp(F[:, 0]), amp(F[:, 2])


def case_panel_inertia(quick):
    res = {}
    # --- sphere, R = 1, centre 5 R below the surface
    R, zc = 1.0, -5.0
    V, F = icosphere(R, 3 if quick else 4)
    pan = panels(V, F)
    M, Vt, _, _ = panel_added_mass(*pan, 0.5, RHO, rotation="normal")
    Mfull = panel_added_mass(*pan, 0.5, RHO, rotation="full")[0]
    vol_exact = 4 / 3 * np.pi * R ** 3
    sph = dict(n_panels=int(len(F)), mesh_volume_rel_error=float(Vt.sum() / vol_exact - 1),
               panel_Ca=float(M[0, 0] / (RHO * vol_exact)), analytic_Ca=0.5,
               panel_spin_inertia_normal=float(M[3, 3]), panel_spin_inertia_full=float(Mfull[3, 3]))
    t0 = time.perf_counter()
    Vc, Fc = icosphere(R, 3, (0, 0, zc))
    cap = capytaine_added_mass(Vc, Fc, (0, 0, zc), ["Surge", "Heave", "Pitch"])
    for om, tag in ((0.0, "omega0"), (np.inf, "omegaInf")):
        sph[f"capytaine_Ca_surge_{tag}"] = float(cap[om]["Surge"]["Surge"] / (RHO * vol_exact))
        sph[f"capytaine_Ca_heave_{tag}"] = float(cap[om]["Heave"]["Heave"] / (RHO * vol_exact))
        sph[f"capytaine_pitch_inertia_{tag}"] = float(cap[om]["Pitch"]["Pitch"])
    sph["capytaine_time_s"] = time.perf_counter() - t0
    res["sphere"] = sph
    # --- horizontal cylinder along x, R = 1, L = 10, centre 5 R below the surface
    Rc, L = 1.0, 10.0
    Vy, Fy = cylinder_mesh(Rc, L, 32 if quick else 48, 20 if quick else 40)
    pan_c = panels(Vy, Fy)
    Mc, Vtc, _, _ = panel_added_mass(*pan_c, [0.0, 1.0, 1.0], RHO)
    vol_c = np.pi * Rc ** 2 * L
    capc = capytaine_added_mass(Vy + np.array([0, 0, zc]), Fy, (0, 0, zc), ["Sway", "Heave", "Pitch"],
                                omegas=(0.0, np.inf))
    cyl = dict(n_panels=int(len(Fy)), panel_Ca_heave=float(Mc[2, 2] / (RHO * vol_c)),
               strip_theory_Ca=1.0,
               panel_pitch_added_inertia_full=float(Mc[4, 4]),
               panel_pitch_added_inertia_normal=float(
                   panel_added_mass(*pan_c, [0.0, 1.0, 1.0], RHO, rotation="normal")[0][4, 4]),
               strip_theory_pitch_added_inertia=float(RHO * np.pi * Rc ** 2 * L ** 3 / 12))
    for om, tag in ((0.0, "omega0"), (np.inf, "omegaInf")):
        cyl[f"capytaine_Ca_sway_{tag}"] = float(capc[om]["Sway"]["Sway"] / (RHO * vol_c))
        cyl[f"capytaine_Ca_heave_{tag}"] = float(capc[om]["Heave"]["Heave"] / (RHO * vol_c))
        cyl[f"capytaine_pitch_inertia_{tag}"] = float(capc[om]["Pitch"]["Pitch"])
    res["cylinder"] = cyl
    # --- wave excitation of the submerged sphere: panel FK + Ca vs Capytaine FK + diffraction
    Ts = np.array([4.0, 5.0, 6.0, 8.0, 10.0, 14.0]) if not quick else np.array([5.0, 10.0])
    om = 2 * np.pi / Ts
    capx = capytaine_excitation(Vc, Fc, (0, 0, zc), om)
    rows = []
    for T, (cx, cz) in zip(Ts, capx):
        p = panel_plugin(pan, zc, T, 0.5)
        px, pz = first_harmonic(p, T, zc)
        k = (2 * np.pi / T) ** 2 / G
        rows.append((k * R, px, pz, cx, cz))           # wave amplitude 1 m
    rows = np.array(rows)
    res["sphere_excitation"] = dict(kR=rows[:, 0].tolist(), ratio_surge=(rows[:, 1] / rows[:, 3]).tolist(),
                                    ratio_heave=(rows[:, 2] / rows[:, 4]).tolist())
    return res, rows


# ==========================================================================================
# D. buoyant sphere pendulum (DSA AT035 analogue)
# ==========================================================================================
def pendulum(ca, R=1.0, Lr=10.0, zp=-20.0, theta0=np.deg2rad(5.0), endTime=120.0, level=3):
    V, F = icosphere(R, level)
    pan = panels(V, F)
    vol = abs((pan[2] * np.einsum("ij,ij->i", pan[1], pan[0])).sum() / 3)
    m = 0.5 * RHO * vol
    Icg = 0.4 * m * R * R
    simu = simulationClass(); simu.rampTime = 0; simu.endTime = endTime; simu.dt = 0.05
    simu.verbose = 0; simu.rho = RHO
    waves = waveClass("noWave"); waves.bem["range"] = [0.1, 5.0]; waves.period = 10.0; waves.waterDepth = 100.0
    b = bodyClass()
    b.name = "sphere"; b.mass = m; b.volume = vol; b.inertia = [Icg] * 3
    b.centerGravity = [0.0, 0.0, zp + Lr]
    b.geometry.center, b.geometry.norm, b.geometry.area = pan
    if ca is not None:
        b.panelInertia = {"ca": ca, "rotation": "normal"}      # sphere: no spin added inertia
    b.setInitDisp([0.0, 0.0, Lr], [[0.0, 1.0, 0.0, theta0]], [0.0, 0.0, 0.0])
    c = constraintClass("pivot", "Rotational", "world", 1); c.location = [0.0, 0.0, zp]
    o = wecSim(simu, waves, [b], [c], None, response=False)
    bd = o["bodies"][0]
    t = np.asarray(bd["time"]).ravel()
    x = np.asarray(bd["position"])[:, 0]
    s = x - np.mean(x)
    zc = np.where((s[:-1] < 0) & (s[1:] >= 0))[0]
    tc = t[zc] - s[zc] * (t[zc + 1] - t[zc]) / (s[zc + 1] - s[zc])
    Tsim = float(np.mean(np.diff(tc)))
    Ia = 0.0 if ca is None else ca * RHO * vol * Lr ** 2
    Tana = 2 * np.pi * np.sqrt((Icg + m * Lr ** 2 + Ia) / ((RHO * vol - m) * G * Lr))
    return Tsim, float(Tana), t, x


def case_pendulum():
    out = {}
    series = {}
    for tag, ca in (("ca0.5", 0.5), ("no_added_mass", None)):
        Ts, Ta, t, x = pendulum(ca)
        out[tag] = dict(T_sim=Ts, T_analytic=Ta, rel_error=Ts / Ta - 1)
        series[tag] = (t, x)
        print(f"  pendulum {tag}: T_sim {Ts:.4f} s  analytic {Ta:.4f} s  ({100 * (Ts / Ta - 1):+.3f} %)")
    return out, series


# ==========================================================================================
def make_figure(rec, re_rows, exc_rows, pend_series, res, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": COL["ink2"], "axes.labelcolor": COL["ink"],
                         "xtick.color": COL["ink2"], "ytick.color": COL["ink2"], "axes.grid": True,
                         "grid.color": "#e4e3df", "grid.linewidth": 0.6, "axes.spines.top": False,
                         "axes.spines.right": False})
    fig, ax = plt.subplots(2, 3, figsize=(13, 7.4), constrained_layout=True)
    data = cf.KC1958_CYLINDERS
    k, cm, cd = cf.kc1958_curve(data)
    for a, col, mcol, name, j in ((ax[0, 0], 1, 4, "C$_m$", cm), (ax[0, 1], 2, 5, "C$_d$", cd)):
        a.plot(data[:, 3], data[:, col], "o", ms=5, mfc="none", mec=COL["gray"], label="K&C 1958, Table 3")
        a.plot(k, j, "-", lw=2, color=COL["blue"], label="built-in law (smoothed table)")
        a.plot(rec[:, 1], rec[:, mcol], "x", ms=6, mew=1.6, color=COL["orange"], label="pywecsim forced oscillation")
        a.set_xscale("log"); a.set_xlabel("KC = U$_m$T/D"); a.set_ylabel(name)
        a.set_title(f"{name} vs KC, cylinder", loc="left", fontsize=10)
    ax[0, 0].legend(frameon=False, fontsize=8)
    a = ax[0, 2]
    tab = cf.PROTEUSDS_CDRE
    a.plot(tab[:, 0], tab[:, 1], "o", ms=5, mfc="none", mec=COL["gray"], label="ProteusDS default $CDcRe")
    rr = np.geomspace(0.1, 1e7, 300)
    a.plot(rr, cf.eval_law(cf.resolve_law("proteusds_cylinder_re", "cd", "re"), rr), "-", lw=2,
           color=COL["blue"], label="law (log-linear interp.)")
    a.plot(re_rows[:, 0], re_rows[:, 1], "x", ms=6, mew=1.6, color=COL["orange"], label="pywecsim, current")
    a.set_xscale("log"); a.set_yscale("log"); a.set_xlabel("Re = UD/ν"); a.set_ylabel("C$_d$ factor")
    a.set_title("Reynolds-number law", loc="left", fontsize=10); a.legend(frameon=False, fontsize=8)
    # added mass bars
    a = ax[1, 0]
    s, c = res["panel_inertia"]["sphere"], res["panel_inertia"]["cylinder"]
    labels = ["sphere\nsurge", "sphere\nheave", "cylinder\nsway", "cylinder\nheave"]
    pan = [s["panel_Ca"], s["panel_Ca"], c["panel_Ca_heave"], c["panel_Ca_heave"]]
    ana = [0.5, 0.5, 1.0, 1.0]
    b0 = [s["capytaine_Ca_surge_omega0"], s["capytaine_Ca_heave_omega0"], c["capytaine_Ca_sway_omega0"],
          c["capytaine_Ca_heave_omega0"]]
    bi = [s["capytaine_Ca_surge_omegaInf"], s["capytaine_Ca_heave_omegaInf"], c["capytaine_Ca_sway_omegaInf"],
          c["capytaine_Ca_heave_omegaInf"]]
    x = np.arange(4)
    wdt = 0.2
    a.bar(x - 1.5 * wdt, ana, wdt, color=COL["gray"], label="analytic (3-D sphere / 2-D strip)")
    a.bar(x - 0.5 * wdt, pan, wdt, color=COL["blue"], label="panel inertia (input Ca)")
    a.bar(x + 0.5 * wdt, b0, wdt, color=COL["aqua"], label="Capytaine ω = 0")
    a.bar(x + 1.5 * wdt, bi, wdt, color=COL["orange"], label="Capytaine ω = ∞")
    a.set_xticks(x, labels); a.set_ylabel("C$_a$ = A / (ρV)")
    a.set_title("Added mass, submerged at 5R", loc="left", fontsize=10); a.legend(frameon=False, fontsize=7)
    a = ax[1, 1]
    a.plot(exc_rows[:, 0], exc_rows[:, 1] / exc_rows[:, 3], "o-", color=COL["blue"], lw=2, label="surge")
    a.plot(exc_rows[:, 0], exc_rows[:, 2] / exc_rows[:, 4], "s-", color=COL["orange"], lw=2, label="heave")
    a.axhline(1.0, color=COL["gray"], lw=1)
    a.set_ylim(0.85, 1.05)
    a.set_xlabel("kR"); a.set_ylabel("|F| panel / |F| Capytaine")
    a.set_title("Wave excitation, sphere at 5R", loc="left", fontsize=10); a.legend(frameon=False, fontsize=8)
    a = ax[1, 2]
    t1, x1 = pend_series["ca0.5"]
    t2, x2 = pend_series["no_added_mass"]
    s1, s2 = t1 <= 40, t2 <= 40
    a.plot(t1[s1], x1[s1], color=COL["blue"], lw=2, label="panel inertia, Ca = 0.5")
    a.plot(t2[s2], x2[s2], color=COL["gray"], lw=1.2, label="no added mass")
    p = res["pendulum"]["ca0.5"]
    a.set_xlabel("time [s]"); a.set_ylabel("sphere x [m]")
    a.set_ylim(-1.0, 1.45)
    a.set_title(f"Buoyant pendulum: T = {p['T_sim']:.3f} s (analytic {p['T_analytic']:.3f} s)", loc="left",
                fontsize=10)
    a.legend(frameon=False, fontsize=8, loc="upper right", ncol=2)
    fig.savefig(path, dpi=130)
    print("figure:", path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default=str(ROOT / "docs" / "assets"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    res = {}
    t0 = time.perf_counter()
    print("A. Keulegan & Carpenter (1958) cylinders")
    res["kc1958"], rec = case_kc(args.quick)
    print("B. Reynolds-number law")
    res["reynolds"], re_rows = case_re()
    print("C. panel inertia vs analytic / Capytaine")
    res["panel_inertia"], exc_rows = case_panel_inertia(args.quick)
    print("D. buoyant sphere pendulum")
    res["pendulum"], pend = case_pendulum()
    res["runtime_s"] = time.perf_counter() - t0
    print(json.dumps(res, indent=1))
    tag = "_quick" if args.quick else ""
    (out / f"validation_coefficients{tag}.json").write_text(json.dumps(res, indent=1))
    make_figure(rec, re_rows, exc_rows, pend, res, out / f"validation_coefficients{tag}.png")


if __name__ == "__main__":
    main()
