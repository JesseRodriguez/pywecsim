"""Rigid-body seabed contact (body.seabedContact, core.seabed) vs analytic solutions."""
import math
import warnings
from types import SimpleNamespace

import numpy as np
import pytest

from wecsim.core.advanced import auto_plugins
from wecsim.core.postprocess import build_output
from wecsim.core.seabed import (FlatSeabed, GridSeabed, PlaneSeabed, SeabedContactPlugin, cluster_points,
                                damping_for_restitution, friction_factor, make_seabed, seabed_contact_forces,
                                spring_dashpot_impact)
from wecsim.core.solver import ForcePlugin, WecSimModel
from wecsim.objects.body import bodyClass
from wecsim.objects.connections import constraintClass
from wecsim.objects.simulation import simulationClass
from wecsim.waves import waveClass

G, M = 9.81, 1000.0


# ------------------------------------------------------------------------------ geometry
def test_plane_and_grid_seabed_agree():
    pl = PlaneSeabed.from_angle(-30.0, 10.0, 30.0)
    x, y = np.linspace(-50, 50, 6), np.linspace(-50, 50, 5)
    X, Y = np.meshgrid(x, y, indexing="ij")
    gr = GridSeabed(x, y, pl.query(X, Y)[0])
    q = np.random.default_rng(0).uniform(-45, 45, (50, 2))
    z1, n1 = pl.query(q[:, 0], q[:, 1])
    z2, n2 = gr.query(q[:, 0], q[:, 1])
    assert np.allclose(z1, z2) and np.allclose(n1, n2)
    assert np.allclose(np.linalg.norm(n1, axis=1), 1.0)
    # rises towards 30 deg: normal tilts the other way, slope angle 10 deg
    assert math.degrees(math.acos(n1[0, 2])) == pytest.approx(10.0)
    assert np.allclose(n1[0, :2] / np.linalg.norm(n1[0, :2]), -np.array([math.cos(math.pi / 6), math.sin(math.pi / 6)]))
    # outside the grid in x: nearest edge value, no x-slope (y-slope kept)
    z, n = gr.query(np.array([1e3]), np.array([0.0]))
    assert z[0] == pytest.approx(gr.query(np.array([50.0]), np.array([0.0]))[0][0]) and n[0, 0] == 0.0 and n[0, 1] != 0.0


def test_grid_seabed_moordyn_file_roundtrip(tmp_path):
    gr = GridSeabed([0, 10, 30], [-5, 5], [[-20, -21], [-22, -23], [-25, -26.5]])
    p = gr.to_moordyn(tmp_path / "sf.txt")
    g2 = GridSeabed.from_moordyn(p)
    assert np.allclose(g2.x, gr.x) and np.allclose(g2.y, gr.y) and np.allclose(g2.z, gr.z)
    assert isinstance(make_seabed(str(p)), GridSeabed)
    assert make_seabed(-12.0).z == -12.0
    assert make_seabed(None, SimpleNamespace(waterDepth=40.0)).z == -40.0
    with pytest.raises(ValueError):
        make_seabed(None, SimpleNamespace(waterDepth=np.inf))


# ------------------------------------------------------------------------------ contact law
def test_contact_law_normal_damping_and_friction():
    sb = FlatSeabed(0.0)
    p = np.array([[0, 0, 0.1], [0, 0, -0.01], [0, 0, -0.01], [0, 0, -0.01]])
    v = np.array([[0, 0, 0], [0, 0, -1.0], [0, 0, 5.0], [0.5, 0, 0]])
    F, d, c = seabed_contact_forces(p, v, 2.0, sb, K=1e5, C1=1e3, mu=0.4, vdz=1.0)
    assert np.all(F[0] == 0) and not c[0]
    assert F[1, 2] == pytest.approx(2.0 * (1e5 * 0.01 + 1e3 * 1.0))
    assert F[2, 2] == 0.0 and not c[2]                            # no adhesion when pulling out fast
    assert F[3, 2] == pytest.approx(2e3) and F[3, 0] == pytest.approx(-0.4 * 2e3 * 0.5)   # dead zone
    assert friction_factor(2.0, 1.0) == 1.0 and friction_factor(0.5, 1.0, "tanh") == pytest.approx(math.tanh(0.5))
    with pytest.raises(ValueError):
        friction_factor(1.0, 1.0, "stribeck")


def test_contact_on_slope_is_normal_to_plane():
    a = math.radians(15)
    sb = PlaneSeabed.from_angle(0.0, 15.0)
    F, d, _ = seabed_contact_forces(np.array([[0.0, 0, -0.1]]), np.zeros((1, 3)), 1.0, sb, K=1.0)
    assert d[0] == pytest.approx(0.1 * math.cos(a))
    assert F[0] == pytest.approx(0.1 * math.cos(a) * np.array([-math.sin(a), 0, math.cos(a)]))


def test_spring_dashpot_impact_closed_forms():
    k, m = 4e5, 10.0
    assert spring_dashpot_impact(1.0, k, 0.0, m)["e"] == pytest.approx(1.0, abs=1e-10)
    for e in (0.3, 0.6, 0.9):
        c = damping_for_restitution(e, k, m)
        assert spring_dashpot_impact(2.0, k, c, m, clipped=False)["e"] == pytest.approx(e, rel=1e-9)
        assert spring_dashpot_impact(2.0, k, c, m, clipped=True)["e"] > e   # earlier separation, less loss
    assert spring_dashpot_impact(1.0, k, 0.0, m)["t_contact"] == pytest.approx(math.pi * math.sqrt(m / k))


def test_cluster_points_preserves_area():
    rng = np.random.default_rng(1)
    c, a = rng.uniform(-1, 1, (500, 3)), rng.uniform(0.1, 1, 500)
    c2, a2 = cluster_points(c, a, 40)
    assert len(a2) <= 40 and a2.sum() == pytest.approx(a.sum())


# ------------------------------------------------------------------------------ end to end
class ConstantForce(ForcePlugin):
    def __init__(self, F6):
        self.F6 = np.asarray(F6, float)

    def forces(self, model, ctx):
        return [(0, "ext", self.F6)]


def run(contact, endTime, dt, cg=(0, 0, 0), extra=None, panels=None):
    simu = simulationClass(); simu.endTime, simu.dt, simu.rampTime = endTime, dt, 0.0; simu.setup()
    b = bodyClass(None); b.nonHydro = 1; b.mass = M; b.inertia = [500.0, 500.0, 500.0]
    b.centerGravity = np.asarray(cg, float); b.centerBuoyancy = b.centerGravity.copy(); b.volume = 0.0
    if panels is not None:
        b.geometry.center, b.geometry.norm, b.geometry.area = panels
    b.dragForcePre(1025.0)
    b.seabedContact = contact
    c = constraintClass("free", "Floating (6DOF)", base="world", follower=1); c.location = list(cg)
    wv = waveClass("noWave")
    plugins = auto_plugins(simu, [wv], [b])
    assert sum(isinstance(p, SeabedContactPlugin) for p in plugins) == 1
    if extra is not None:
        plugins.append(ConstantForce(extra))
    model = WecSimModel(simu, [wv], [b], [c], [], [], plugins=plugins)
    return build_output(model, model.run())["bodies"][0]


def test_no_plugin_without_seabed_contact():
    b = bodyClass(None); b.nonHydro = 1
    assert not any(isinstance(p, SeabedContactPlugin) for p in auto_plugins(None, [waveClass("noWave")], [b]))


@pytest.mark.parametrize("mu", [0.2, 0.5])
def test_coulomb_block_on_slope(mu):
    """Slide: a = -g (sin a - mu cos a); stick (tan a < mu): dead-zone creep v = -v_dz tan a / mu."""
    alpha, vdz = math.radians(20.0), 1e-2
    K = M * (2 * math.pi * 20.0) ** 2
    pen = M * G * math.cos(alpha) / K
    sb = PlaneSeabed.from_angle(pen / math.cos(alpha), 20.0)
    o = run(dict(stiffness=K, damping=1.4 * math.sqrt(K * M), mu=mu, vdz=vdz, points=[[0, 0, 0]], seabed=sb),
            1.2, 1e-3)
    t = o["time"]
    s = o["position"][:, 0] * math.cos(alpha) + o["position"][:, 2] * math.sin(alpha)
    sel = t > 0.4
    if mu < math.tan(alpha):
        a = 2 * np.polyfit(t[sel], s[sel], 2)[0]
        assert a == pytest.approx(-G * (math.sin(alpha) - mu * math.cos(alpha)), rel=1e-6)
    else:
        v = np.polyfit(t[sel], s[sel], 1)[0]
        assert v == pytest.approx(-vdz * math.tan(alpha) / mu, rel=1e-6)
    assert np.all(o["contactPointsSeabed"][1:] == 1)
    assert o["forceSeabedContact"][-1, 2] > 0


def _box_panels(L=(2.0, 2.0, 1.0), n=3):
    C, N, A = [], [], []
    for ax in range(3):
        o1, o2 = [k for k in range(3) if k != ax]
        s1 = (np.arange(n) + 0.5) / n * L[o1] - L[o1] / 2
        s2 = (np.arange(n) + 0.5) / n * L[o2] - L[o2] / 2
        g1, g2 = np.meshgrid(s1, s2, indexing="ij")
        for sgn in (-1.0, 1.0):
            c = np.zeros((n * n, 3)); c[:, ax] = sgn * L[ax] / 2
            c[:, o1], c[:, o2] = g1.ravel(), g2.ravel()
            nv = np.zeros((n * n, 3)); nv[:, ax] = sgn
            C.append(c); N.append(nv); A.append(np.full(n * n, L[o1] * L[o2] / n ** 2))
    return np.vstack(C), np.vstack(N), np.concatenate(A)


@pytest.mark.parametrize("ratio", [0.8, 1.5])
def test_box_mesh_stick_slip_under_horizontal_force(ratio):
    mu, vdz = 0.3, 1e-2
    K = M * (2 * math.pi * 15.0) ** 2 / 4.0
    pen = M * G / (K * 4.0)
    F = ratio * mu * M * G
    o = run(dict(stiffness=K, damping=1.4 * math.sqrt(K * 4.0 * M) / 4.0, mu=mu, vdz=vdz,
                 seabed=FlatSeabed(-0.5 + pen)), 1.0, 1e-3, extra=[F, 0, 0, 0, 0, 0], panels=_box_panels())
    t, x = o["time"], o["position"][:, 0]
    sel = t > 0.4
    if ratio < 1:
        assert o["velocity"][-1, 0] == pytest.approx(vdz * ratio, rel=1e-6)     # creep only
    else:
        assert 2 * np.polyfit(t[sel], x[sel], 2)[0] == pytest.approx((F - mu * M * G) / M, rel=1e-6)
    assert o["contactPointsSeabed"][-1] == 9                                    # bottom panels only
    assert o["forceSeabedContact"][-1, 2] == pytest.approx(M * G, rel=1e-6)


def test_drop_bounce_restitution():
    K = M * (2 * math.pi * 10.0) ** 2
    C = 2 * 0.2 * math.sqrt(K * M)
    h0, dt = 0.5, 1e-4
    o = run(dict(stiffness=K, damping=C, points=[[0, 0, 0]], seabed=0.0), 0.42, dt, cg=(0, 0, h0))
    v0 = math.sqrt(2 * G * h0)
    cp, vz = o["contactPointsSeabed"], o["velocity"][:, 2]
    i = np.argmax(cp > 0)
    j = i + np.argmax(cp[i:] == 0)
    e_sim = (vz[j] + G * dt / 2) / v0
    ref = spring_dashpot_impact(v0, K, C, M, g=G)
    assert e_sim == pytest.approx(ref["e"], abs=2e-3)
    assert (j - i) * dt == pytest.approx(ref["t_contact"], abs=2 * dt)


def test_step_size_warnings():
    simu = simulationClass(); simu.endTime, simu.dt = 1.0, 0.01; simu.setup()
    b = bodyClass(None); b.nonHydro = 1; b.mass = M; b.inertia = [1.0, 1.0, 1.0]
    b.seabedContact = dict(stiffness=1e9, mu=0.5, vdz=1e-4, points=[[0, 0, 0]], seabed=-10.0)
    p = SeabedContactPlugin(0)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        p.setup(SimpleNamespace(bodies=[b], waves_list=[waveClass("noWave")], simu=simu))
    msgs = " ".join(str(x.message) for x in w)
    assert "under-resolved" in msgs and "regularisation is stiff" in msgs
    b.seabedContact = dict(stiffnes=1.0)
    with pytest.raises(ValueError, match="unknown seabedContact keys"):
        p.setup(SimpleNamespace(bodies=[b], waves_list=[waveClass("noWave")], simu=simu))
