"""Panel-wise Morison inertia: Froude-Krylov + added mass on the mesh (PanelInertiaPlugin)."""
from types import SimpleNamespace

import numpy as np
import pytest

from wecsim import bodyClass, constraintClass, simulationClass, waveClass, wecSim
from wecsim.core.advanced import (PanelInertiaPlugin, dynamic_pressure, fluid_kinematics, morison_wave_constants,
                                  panel_added_mass)

RHO, G = 1025.0, 9.81


def icosphere(R=1.0, level=3):
    """Triangulated sphere (outward normals): (center, normal, area) of the faces and the volume."""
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
    V = np.array(V) * R
    F = np.array(F)
    cr = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    area = 0.5 * np.linalg.norm(cr, axis=1)
    n = cr / (2 * area[:, None])
    c = V[F].mean(1)
    n = n * np.sign(np.einsum("ij,ij->i", n, c))[:, None]
    vol = (area * np.einsum("ij,ij->i", n, c)).sum() / 3
    return (c, n, area), vol


def make_wave(kind="regular", H=1.0, T=8.0, depth=1000.0, direction=0.0):
    simu = simulationClass(); simu.endTime = 10.0; simu.setup()
    w = waveClass(kind); w.height = H; w.period = T; w.bem["range"] = [0.1, 5.0]
    w.waterDepth = depth; w.direction = [direction]
    if kind == "irregular":
        w.spectrumType = "PM"; w.phaseSeed = 1
    w.setup(None, None, 0.0, 0.1, simu.maxIt, simu.time, G, RHO)
    return w


def make_plugin(panels, cfg, wave, zc=-10.0):
    b = bodyClass()
    b.geometry.center, b.geometry.norm, b.geometry.area = panels
    b.centerGravity = [0.0, 0.0, zc]
    b.panelInertia = cfg
    model = SimpleNamespace(bodies=[b], waves_list=[wave], simu=SimpleNamespace(rho=RHO, gravity=G, rampTime=0.0))
    p = PanelInertiaPlugin(0)
    p.setup(model)
    return p


# ------------------------------------------------------------------------------ added mass
def test_sphere_added_mass_matrix():
    panels, vol = icosphere(1.0, 3)
    M, V, C, CI = panel_added_mass(*panels, 0.5, RHO, rotation="normal")
    assert V.sum() == pytest.approx(vol, rel=1e-12)
    assert np.allclose(M[:3, :3], 0.5 * RHO * vol * np.eye(3), rtol=1e-12)
    # mesh volume within 2 % of the sphere -> Ca = 0.5 potential-flow value of 0.5 rho 4/3 pi R^3
    assert M[0, 0] == pytest.approx(0.5 * RHO * 4 / 3 * np.pi, rel=0.02)
    assert np.allclose(M, M.T, atol=1e-9 * M[0, 0])
    assert np.allclose(M[:3, 3:], 0, atol=1e-9 * M[0, 0])               # symmetric body about the CG
    # spinning sphere: ~zero added inertia with the normal (Eq. 6.38) scaling (DSA AT063), but not
    # with the rigid lumped lever arm (Eq. 6.35)
    Mf = panel_added_mass(*panels, 0.5, RHO, rotation="full")[0]
    assert Mf[3, 3] > 0.05 * M[0, 0]
    assert abs(M[3, 3]) < 1e-2 * Mf[3, 3]
    assert np.all(np.linalg.eigvalsh(0.5 * (Mf + Mf.T)) > -1e-9 * M[0, 0])


def test_offset_cg_coupling_matches_point_mass():
    """CG offset from the sphere centre by d: the added mass acts at the centre -> coupling d x."""
    panels, vol = icosphere(1.0, 2)
    d = np.array([0.0, 0.0, 2.0])
    c, n, a = panels
    M = panel_added_mass(c + d, n, a, 1.0, RHO, apex=d, rotation="full")[0]
    m = RHO * vol
    assert np.allclose(M[:3, 3:], -m * np.array([[0, -2, 0], [2, 0, 0], [0, 0, 0]]), rtol=1e-12, atol=1e-6)
    assert M[3, 3] == pytest.approx(m * 4.0 + M[5, 5], rel=1e-9)
    # tetrahedron second moments: 2/5 m R^2 up to the coarse (320-face) mesh and in-panel spread
    assert M[5, 5] == pytest.approx(0.4 * m, rel=0.05)


# ------------------------------------------------------------------------------ fluid loading
@pytest.mark.parametrize("kind", ["regular", "irregular"])
def test_dynamic_pressure_gradient_is_fluid_acceleration(kind):
    wv = make_wave(kind, depth=30.0 if kind == "regular" else 1000.0)
    k_, wave, cur = morison_wave_constants(wv)
    x0 = np.array([3.0, -2.0, -4.0])
    h = 1e-4
    grad = np.zeros(3)
    for j in range(3):
        e = np.zeros(3); e[j] = h
        pp = dynamic_pressure(np.array([x0 + e, x0 - e]), 37.3, k_, wave, RHO, G, 0.0)
        grad[j] = (pp[0] - pp[1]) / (2 * h)
    _, a, _ = fluid_kinematics(x0[None, :], 37.3, k_, wave, cur, G, 0.0)
    assert np.allclose(-grad, RHO * a[0], rtol=1e-5, atol=1e-6 * np.abs(RHO * a).max())


@pytest.mark.parametrize("fk", ["pressure", "volume"])
def test_submerged_sphere_wave_force_long_wave_limit(fk):
    """Small submerged sphere in a long wave: F = (1 + Ca) rho V du/dt (Morison with Cm = 1.5)."""
    panels, vol = icosphere(1.0, 3)
    wv = make_wave("regular", H=1.0, T=10.0)
    p = make_plugin(panels, {"ca": 0.5, "froude_krylov": fk}, wv)
    kind, wave, cur = morison_wave_constants(wv)
    for t in np.linspace(0, 10, 7):
        F = p.excitation(t, np.eye(3), np.array([0.0, 0.0, -10.0]))
        _, a, _ = fluid_kinematics(np.array([[0.0, 0.0, -10.0]]), t, kind, wave, cur, G, 0.0)
        ref = 1.5 * RHO * vol * a[0]
        assert np.allclose(F[:3], ref, rtol=0, atol=0.01 * 1.5 * RHO * vol * np.abs(a).max() + 1e-9)
        assert np.allclose(F[3:], 0, atol=1e-6 * np.abs(F[:3]).max() + 1e-9)


def test_panel_inertia_config_errors():
    panels, _ = icosphere(1.0, 1)
    wv = make_wave("noWave")
    with pytest.raises(ValueError, match="ca"):
        make_plugin(panels, {"froude_krylov": "pressure"}, wv)
    with pytest.raises(ValueError, match="unknown"):
        make_plugin(panels, {"ca": 1, "foo": 2}, wv)
    with pytest.raises(ValueError, match="below z = 0"):
        make_plugin(panels, {"ca": 1}, wv, zc=5.0)
    c, n, a = panels
    with pytest.raises(ValueError, match="outward"):
        make_plugin((c, -n, a), {"ca": 1}, wv)


# ------------------------------------------------------------------------------ full solver
def test_neutral_sphere_follows_fluid_particles():
    """Neutrally buoyant small sphere, (m + Ca rho V) a = (1 + Ca) rho V du/dt  =>  a = du/dt."""
    panels, vol = icosphere(1.0, 2)
    zc = -8.0
    simu = simulationClass(); simu.rampTime = 10; simu.endTime = 40; simu.dt = 0.02; simu.verbose = 0; simu.rho = RHO
    waves = waveClass("regular"); waves.height = 1.0; waves.period = 10.0; waves.waterDepth = 1000.0
    waves.bem["range"] = [0.1, 5.0]
    b = bodyClass()
    b.name = "sphere"; b.mass = RHO * vol; b.volume = vol
    b.inertia = [0.4 * RHO * vol] * 3; b.centerGravity = [0.0, 0.0, zc]
    b.geometry.center, b.geometry.norm, b.geometry.area = panels
    b.panelInertia = {"ca": 0.5}
    c = constraintClass("c1", "Floating (3DOF)", "world", 1); c.location = [0, 0, zc]
    out = wecSim(simu, waves, [b], [c], None, response=False)
    body = out["bodies"][0]
    t = np.asarray(body["time"]).ravel()
    late = t > 25
    w = 2 * np.pi / 10.0
    k = w * w / G
    U = 0.5 * w * np.exp(k * zc)
    vx = np.asarray(body["velocity"])[late, 0]
    vz = np.asarray(body["velocity"])[late, 2]
    assert 0.5 * np.ptp(vx) == pytest.approx(U, rel=0.03)
    assert 0.5 * np.ptp(vz) == pytest.approx(U, rel=0.03)
    # logged forces: excitation + added mass, and the added-mass force is -M a
    fam = np.asarray(body["forcePanelAddedMass"])
    acc = np.asarray(body["acceleration"])
    assert np.allclose(fam[:, 0], -0.5 * RHO * vol * acc[:, 0], rtol=1e-9, atol=1e-6)
    assert np.allclose(np.asarray(body["forceAddedMass"])[:, :3], -fam[:, :3], rtol=1e-9, atol=1e-6)
