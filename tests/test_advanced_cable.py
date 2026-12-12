"""Cables (cableClass + calcCableTens.m; Translational PTO Actuation Force between drag bodies)."""
import numpy as np
import pytest

from wecsim.objects.cable import calc_cable_tension, cableClass


# --- WEC-Sim tests/cableTensionTest.m -------------------------------------------------------
K, C, L, L0, V = 10.0, 100.0, 2.0, 1.0, 2.0


@pytest.mark.parametrize("pos,taut", [(2.0, True), (0.9, False), (-4.0, True), (-1.9, False), (-0.9, False)])
def test_cable_tension_law(pos, taut):
    T = calc_cable_tension(K, C, L, L0, pos, V)
    expected = -K * (abs(pos + L0) - L) - C * V if taut else 0.0
    assert T == expected


def test_cable_class_defaults():
    a = {"location": np.array([0.0, 0.0, -28.0])}
    b = {"location": np.array([0.0, 0.0, -10.0])}
    c = cableClass("Cable", a, b)
    c.stiffness, c.cableLength = 1e6, 17.8
    c.preprocess(1000.0, 1)
    assert np.allclose(c.location, [0, 0, -19])                   # halfway
    assert c.preTension == pytest.approx(1e6 * 0.2)               # from cableLength
    assert c.volume == pytest.approx(c.mass / 1000.0)
    assert np.allclose(c.base["centerGravity"], a["location"])


def test_buoyant_body_on_cable_reaches_static_stretch():
    from wecsim.core.solver import WecSimModel
    from wecsim.objects.body import bodyClass
    from wecsim.objects.connections import constraintClass
    from wecsim.objects.simulation import simulationClass
    from wecsim.waves import waveClass
    rho, g = 1000.0, 9.81
    simu = simulationClass(); simu.endTime, simu.dt, simu.rampTime = 40.0, 0.01, 0.0; simu.setup()
    b = bodyClass(None); b.nonHydro = 1; b.mass = 1000.0; b.inertia = [500.0, 500.0, 500.0]
    b.centerGravity = np.array([0, 0, -10.0]); b.centerBuoyancy = b.centerGravity.copy(); b.volume = 2.0
    b.linearDamping = np.diag([2e3] * 6)
    b.dragForcePre(rho)
    bottom = constraintClass("Cable_Bottom", "Spherical", base="world", follower=None); bottom.location = [0, 0, -20]
    top = constraintClass("Cable_Top", "Spherical", base=None, follower=1); top.location = [0, 0, -10]
    cab = cableClass("Cable", bottom, top)
    cab.stiffness, cab.damping = 1e5, 2e4
    cab.quadDrag["cd"] = np.array([1.0, 1, 1, 0, 0, 0]); cab.quadDrag["area"] = np.array([0.1, 0.1, 0.1, 0, 0, 0])
    bottom.follower = cab
    top.base = cab
    model = WecSimModel(simu, [waveClass("noWave")], [b], [bottom, top], [], [], cables=[cab])
    from wecsim.core.postprocess import build_output
    out = build_output(model, model.run())
    co = out["cables"][0]
    delta = (rho * 2.0 - 1000.0) * g / 1e5
    assert co["position"][-1, 2] == pytest.approx(delta, rel=1e-3)
    assert co["forceActuation"][-1, 2] == pytest.approx(-(rho * 2.0 - 1000.0) * g, rel=1e-3)
    assert out["bodies"][0]["position"][-1, 2] == pytest.approx(-10.0 + delta, abs=1e-4)
    # slack phase never pushes
    assert np.all(co["forceActuation"][:, 2] <= 0)
