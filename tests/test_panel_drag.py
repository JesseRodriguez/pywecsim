"""Panel-wise Morison drag with relative fluid velocity (``body.panelDrag``, PanelDragPlugin)."""
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from wecsim import bodyClass, simulationClass, waveClass
from wecsim.core.advanced import (PanelDragPlugin, fluid_kinematics, merge_panels, morison_wave_constants,
                                  panel_drag_force)

RHO, G = 1025.0, 9.81
REF = Path(__file__).resolve().parents[2] / "ref/WEC-Sim/examples/RM3"


# ------------------------------------------------------------------------------ helpers
def box_panels(L=(4.0, 3.0, 2.0), n=8):
    """Closed box centred on the origin, each face split into n x n quads (centroid, normal, area)."""
    C, N, A = [], [], []
    for ax in range(3):
        o1, o2 = [k for k in range(3) if k != ax]
        s1 = (np.arange(n) + 0.5) / n * L[o1] - L[o1] / 2
        s2 = (np.arange(n) + 0.5) / n * L[o2] - L[o2] / 2
        g1, g2 = np.meshgrid(s1, s2, indexing="ij")
        for sgn in (-1.0, 1.0):
            c = np.zeros((n * n, 3))
            c[:, ax] = sgn * L[ax] / 2
            c[:, o1], c[:, o2] = g1.ravel(), g2.ravel()
            nv = np.zeros((n * n, 3)); nv[:, ax] = sgn
            C.append(c); N.append(nv); A.append(np.full(n * n, L[o1] * L[o2] / n ** 2))
    return np.vstack(C), np.vstack(N), np.concatenate(A)


def cylinder_panels(a=2.0, draft=3.0, nth=720, nz=6):
    """Vertical cylinder wall (z in [-draft, 0]) + bottom disk; CG at the origin."""
    dth = 2 * np.pi / nth
    th = (np.arange(nth) + 0.5) * dth
    z = -(np.arange(nz) + 0.5) / nz * draft
    T, Z = np.meshgrid(th, z, indexing="ij")
    rc = a * np.cos(dth / 2)
    C = np.stack([rc * np.cos(T.ravel()), rc * np.sin(T.ravel()), Z.ravel()], 1)
    N = np.stack([np.cos(T.ravel()), np.sin(T.ravel()), 0 * T.ravel()], 1)
    A = np.full(C.shape[0], 2 * a * np.sin(dth / 2) * draft / nz)
    Cb = np.array([[0.0, 0.0, -draft]]); Nb = np.array([[0.0, 0.0, -1.0]]); Ab = np.array([np.pi * a * a])
    return np.vstack([C, Cb]), np.vstack([N, Nb]), np.concatenate([A, Ab])


def make_wave(kind="noWave", H=2.0, T=8.0, depth=200.0, direction=0.0, rampTime=0.0):
    simu = simulationClass(); simu.endTime = 10.0; simu.setup()
    w = waveClass(kind); w.height = H; w.period = T; w.bem["range"] = [0.1, 5.0]
    w.waterDepth = depth; w.direction = [direction]
    w.setup(None, None, rampTime, 0.1, simu.maxIt, simu.time, G, RHO)
    return w


def make_plugin(panels, cfg, wave=None, rampTime=0.0):
    b = bodyClass()
    b.geometry.center, b.geometry.norm, b.geometry.area = panels
    b.panelDrag = cfg
    model = SimpleNamespace(bodies=[b], waves_list=[wave or make_wave()],
                            simu=SimpleNamespace(rho=RHO, gravity=G, rampTime=rampTime))
    p = PanelDragPlugin(0)
    p.setup(model)
    return p, model


def ctx_at(t, r=(0.0, 0.0, 0.0), R=np.eye(3), v=(0.0, 0.0, 0.0), w=(0.0, 0.0, 0.0)):
    kin = SimpleNamespace(r=[np.asarray(r, float)], R=[np.asarray(R, float)],
                          v=[np.asarray(v, float)], w=[np.asarray(w, float)])
    return SimpleNamespace(t=t, kin=kin, major=True)


def drag(p, model, ctx):
    p.major_update(model, ctx)
    (bi, cat, F), = p.forces(model, ctx)
    assert bi == 0 and cat == "mv"
    return -F                       # force applied on the body (mv is logged with a minus sign)


# ------------------------------------------------------------------------------ 1. analytic
@pytest.mark.parametrize("side,factor", [("both", 2.0), ("upstream", 1.0)])
def test_box_translation_still_water(side, factor):
    """Box half submerged, constant velocity in x: F = -1/2 rho Cd A v|v| (A counted twice for 'both')."""
    Lx, Ly, Lz = 4.0, 3.0, 2.0
    cd = [1.1, 0.9, 1.3]
    p, m = make_plugin(box_panels((Lx, Ly, Lz)), {"cd": cd, "wetted": "mean", "side": side})
    v = 1.5
    F = drag(p, m, ctx_at(0.0, v=(v, 0, 0)))
    Aw = Ly * Lz / 2                                   # frontal wetted (projected) area
    assert F[0] == pytest.approx(-0.5 * RHO * cd[0] * factor * Aw * v * abs(v), rel=1e-12)
    assert np.allclose(F[1:3], 0, atol=1e-8)
    # moment about the CG: drag acts on the lower half (centre of pressure at z = -Lz/4) -> My
    assert F[4] == pytest.approx(F[0] * (-Lz / 4), rel=1e-12)
    # heave downwards: only the bottom face is projected in z
    F = drag(p, m, ctx_at(0.0, v=(0, 0, -0.7)))
    assert F[2] == pytest.approx(0.5 * RHO * cd[2] * Lx * Ly * 0.49, rel=1e-12)
    assert np.allclose(F[[0, 1, 3, 4, 5]], 0, atol=1e-8)


def test_box_rotated_body_frame_coefficients():
    """Cd and projected areas are body-frame quantities: yaw the box 90 deg, move along World x."""
    Lx, Ly, Lz = 4.0, 3.0, 2.0
    cd = [1.1, 0.9, 1.3]
    p, m = make_plugin(box_panels((Lx, Ly, Lz)), {"cd": cd, "wetted": "mean", "side": "upstream"})
    Rz = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    F = drag(p, m, ctx_at(0.0, R=Rz, v=(2.0, 0, 0)))
    # World x is body -y: face of area Lx*Lz/2 and coefficient cd_y
    assert F[0] == pytest.approx(-0.5 * RHO * cd[1] * Lx * Lz / 2 * 4.0, rel=1e-12)
    assert np.allclose(F[1:3], 0, atol=1e-8)


@pytest.mark.parametrize("formulation", ["relative", "paper"])
def test_cylinder_yaw_rotation(formulation):
    """Vertical cylinder spinning about z: Mz = -(4/3) rho Cd w|w| a^4 d (panel integral)."""
    a, d, cd, om = 2.0, 3.0, 0.8, 0.6
    p, m = make_plugin(cylinder_panels(a, d), {"cd": [cd, cd, 1.0], "wetted": "mean",
                                               "formulation": formulation})
    F = drag(p, m, ctx_at(0.0, w=(0, 0, om)))
    assert F[5] == pytest.approx(-4.0 / 3.0 * RHO * cd * om * abs(om) * a ** 4 * d, rel=1e-4)
    assert np.allclose(F[:5], 0, atol=1e-6 * abs(F[5]))


# ------------------------------------------------------------------------------ 2. relative velocity
def test_fixed_body_regular_wave_single_panel():
    """Body held fixed in a regular wave: force = CdA u|u| at the panel, in phase with u."""
    wv = make_wave("regular", H=2.0, T=8.0, depth=200.0, direction=30.0)
    c = np.array([[1.0, -0.5, -3.0]]); n = np.array([[0.6, 0.0, -0.8]]); A = np.array([2.0])
    cd = np.array([1.0, 1.2, 0.7])
    p, m = make_plugin((c, n, A), {"cd": cd, "update": "continuous"}, wave=wv)
    rc = np.array([0.5, 0.2, -1.0])
    w_, k_, a_, b_ = wv.omega, wv.wavenumber, wv.amplitude, np.deg2rad(30.0)
    Fx = []
    ux = []
    for t in np.linspace(0, 8, 17):
        F = drag(p, m, ctx_at(t, r=rc))
        x = c[0] + rc
        ph = w_ * t - k_ * (x[0] * np.cos(b_) + x[1] * np.sin(b_))
        e = np.cosh(k_ * (x[2] + 200)) / np.cosh(k_ * 200)
        es = np.sinh(k_ * (x[2] + 200)) / np.cosh(k_ * 200)
        uh = a_ * e * np.cos(ph) * G * k_ / w_
        u = np.array([uh * np.cos(b_), uh * np.sin(b_), -a_ * es * np.sin(ph) * G * k_ / w_])
        Fh = 0.5 * RHO * cd * np.abs(n[0]) * A[0] * u * np.linalg.norm(u)
        assert np.allclose(F[:3], Fh, rtol=1e-10, atol=1e-10)
        assert np.allclose(F[3:], np.cross(c[0], Fh), rtol=1e-10, atol=1e-10)
        Fx.append(F[0]); ux.append(u[0])
    assert np.all(np.sign(Fx) == np.sign(ux))


def test_fluid_kinematics_matches_morison_regular():
    wv = make_wave("regular", H=1.0, T=6.0, depth=1000.0)
    kind, wave, cur = morison_wave_constants(wv)
    pts = np.array([[0.0, 0.0, -2.0], [5.0, 1.0, -7.0]])
    u, dudt, eta = fluid_kinematics(pts, 1.7, kind, wave, cur, G, 0.0)
    ph = wv.omega * 1.7 - wv.wavenumber * pts[:, 0]
    assert np.allclose(eta, wv.amplitude * np.cos(ph))
    assert np.allclose(u[:, 0], wv.amplitude * G * wv.wavenumber / wv.omega * np.exp(wv.wavenumber * pts[:, 2])
                       * np.cos(ph), rtol=1e-9)
    assert np.allclose(dudt[:, 0], -wv.amplitude * G * wv.wavenumber * np.exp(wv.wavenumber * pts[:, 2])
                       * np.sin(ph), rtol=1e-9)


# ------------------------------------------------------------------------------ 3. formulations
def test_paper_equals_relative_for_pure_translation():
    rng = np.random.default_rng(3)
    c, n, A = box_panels(n=4)
    R = np.linalg.qr(rng.normal(size=(3, 3)))[0]
    R *= np.sign(np.linalg.det(R))
    u = rng.normal(size=(c.shape[0], 3))
    CdA = rng.random((c.shape[0], 3))
    wet = rng.random(c.shape[0]) > 0.3
    v = rng.normal(size=3)
    Fr, _ = panel_drag_force(R, np.zeros(3), v, np.zeros(3), c, CdA, u, wet, "relative")
    Fp, _ = panel_drag_force(R, np.zeros(3), v, np.zeros(3), c, CdA, u, wet, "paper")
    assert np.allclose(Fr, Fp, rtol=1e-13, atol=1e-12)
    # ... and differ once the body rotates
    w = rng.normal(size=3)
    Fr, _ = panel_drag_force(R, np.zeros(3), v, w, c, CdA, u, wet, "relative")
    Fp, _ = panel_drag_force(R, np.zeros(3), v, w, c, CdA, u, wet, "paper")
    assert not np.allclose(Fr, Fp)


def test_merge_panels_preserves_projected_area():
    c, n, A = box_panels(n=10)
    c2, n2, A2 = merge_panels(c, n, A, 100)
    assert c2.shape[0] <= 100
    assert np.allclose(A2.sum(0), (np.abs(n) * A[:, None]).sum(0))
    assert np.allclose(np.linalg.norm(n2, axis=1), 1.0)


# ------------------------------------------------------------------------------ 4. RM3 smoke run
@pytest.mark.skipif(not (REF / "hydroData/rm3.h5").exists(), reason="WEC-Sim reference not available")
def test_rm3_smoke_dissipative():
    from wecsim import constraintClass, ptoClass, wecSim
    H5 = str(REF / "hydroData/rm3.h5")

    def model(panel):
        simu = simulationClass(); simu.rampTime = 10; simu.endTime = 40; simu.dt = 0.1; simu.verbose = 0
        waves = waveClass("regular"); waves.height = 2.5; waves.period = 8.0
        body = [bodyClass(H5), bodyClass(H5)]
        body[0].geometryFile = str(REF / "geometry/float.stl")
        body[0].mass = "equilibrium"; body[0].inertia = [20907301, 21306090.66, 37085481.11]
        body[1].mass = "equilibrium"; body[1].inertia = [94419614.57, 94407091.24, 28542224.82]
        if panel:
            body[0].panelDrag = {"cd": [1.0, 1.0, 1.0]}
        c = constraintClass("Constraint1", "Floating (3DOF)", "world", 2); c.location = [0, 0, 0]
        p = ptoClass("PTO1", "Translational PTO", 2, 1); p.location = [0, 0, 0]; p.damping = 1.2e6
        return wecSim(simu, waves, body, constraint=[c], pto=[p])

    t0 = time.perf_counter(); base = model(False); tb = time.perf_counter() - t0
    t0 = time.perf_counter(); out = model(True); tp = time.perf_counter() - t0
    b = out.bodies[0]
    F = np.asarray(b.forcePanelDrag)
    assert F.shape == (len(b.time), 6)
    assert np.allclose(b.forceMorisonAndViscous, -F)
    assert np.all(np.asarray(b.wettedPanelsPanelDrag) > 0)
    late = np.asarray(b.time).ravel() > 20
    # power of the drag force on the motion relative to the fluid: always <= 0 (dissipative)
    assert np.mean(np.asarray(b.powerPanelDrag)[late]) < 0
    # drag reduces the heave response of the float
    zb = np.ptp(np.asarray(base.bodies[0].position)[late, 2])
    zp = np.ptp(np.asarray(b.position)[late, 2])
    assert zp < zb
    assert tp < 6 * tb + 2.0


def test_fluid_kinematics_irregular_fast_path():
    """Vectorised (single-precision phase remainder) irregular path vs the double-precision sum."""
    from wecsim.core.advanced import current_velocity, wave_kinematics
    rng = np.random.default_rng(1)
    nw = 200
    w = np.linspace(0.2, 3.5, nw)
    for h, k in ((200.0, w ** 2 / G), (25.0, 1.3 * w ** 2 / G)):
        wave = dict(A=rng.random(nw) * 0.01, w=w, dw=np.full(nw, w[1] - w[0]), k=k, h=h,
                    dir=np.array([0.0, 40.0]), phase=rng.random((nw, 2)) * 6, spread=np.array([0.7, 0.3]))
        pos = rng.normal(size=(300, 3)) * 5 + np.array([40.0, -15.0, 0.0])
        pos[:, 2] = -np.abs(pos[:, 2])
        cur = (0.3, 20.0, 50.0, 1)
        u, a, eta = fluid_kinematics(pos, 133.0, "irregular", wave, cur, G, 10.0)
        fl, eta2 = wave_kinematics("irregular", 133.0, pos, wave, G, 10.0, per_dir_phase=True, with_eta=True)
        u2 = current_velocity(pos[:, 2], 133.0, cur, 10.0) + sum(f[0] for f in fl)
        a2 = sum(f[1] for f in fl)
        assert np.abs(u - u2).max() < 1e-5 * np.abs(u2).max()
        assert np.abs(a - a2).max() < 1e-5 * np.abs(a2).max()
        assert np.abs(eta - eta2).max() < 1e-5 * np.abs(eta2).max()
