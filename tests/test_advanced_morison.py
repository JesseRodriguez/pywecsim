"""Morison element force (regWaveMorison.m / irregWaveMorison.m / noWaveMorison.m)."""
import numpy as np
import pytest

from wecsim.core.advanced import morison_force

RHO, G = 1025.0, 9.81


def elem(cd=(1.0, 1.2, 0.8), ca=(1.0, 0.9, 0.5), area=(300.0, 250.0, 78.5), vol=2356.0, r=(0, 0, 0), z=(0, 0, 1)):
    return dict(rgME=np.array([r], float), z=np.array([z], float), cd=np.array([cd], float),
                ca=np.array([ca], float), area=np.array([area], float), VME=np.array([vol], float))


def reg_wave(A=1.0, T=8.0, h=1000.0, beta=0.0):
    w = 2 * np.pi / T
    return dict(A=A, w=w, k=w ** 2 / G, h=h, dir=np.array([beta]))


NOCUR = (0.0, 0.0, 0.0, 3)


def fluid(wave, t, p):
    A, w, k, b = wave["A"], wave["w"], wave["k"], np.deg2rad(wave["dir"][0])
    ph = w * t - k * (p[0] * np.cos(b) + p[1] * np.sin(b))
    e = np.exp(k * p[2])
    u = A * e * np.cos(ph) * G * k / w
    V = np.array([u * np.cos(b), u * np.sin(b), -A * e * np.sin(ph) * G * k / w])
    a = -A * e * np.sin(ph) * G * k
    Ac = np.array([a * np.cos(b), a * np.sin(b), -A * e * np.cos(ph) * G * k])
    return V, Ac


@pytest.mark.parametrize("t", [0.0, 1.3, 5.1])
def test_option1_fixed_body_deep_water(t):
    me = elem()
    wave = reg_wave(beta=30.0)
    disp = np.array([0, 0, -10.0, 0, 0, 0])
    F = morison_force(1, "regular", t, disp, np.zeros(6), np.zeros(6), me, wave, NOCUR, RHO, G, 0.0)
    V, Ac = fluid(wave, t, disp[:3])
    cd, ca, ar = me["cd"][0], me["ca"][0], me["area"][0]
    vol = me["VME"][0]
    Fh = 0.5 * RHO * cd * ar * np.abs(V) * V + RHO * vol * ca * Ac + RHO * vol * Ac
    assert np.allclose(F[:3], Fh, rtol=1e-12)
    assert np.allclose(F[3:], 0)


def test_option2_vertical_cylinder():
    me = elem(cd=(1.0, 0.3, 0), ca=(1.0, 0.2, 0), area=(300.0, 50.0, 0))
    wave = reg_wave(beta=0.0)
    disp = np.array([2.0, 0, -8.0, 0, 0, 0])
    t = 2.2
    F = morison_force(2, "regular", t, disp, np.zeros(6), np.zeros(6), me, wave, NOCUR, RHO, G, 0.0)
    V, Ac = fluid(wave, t, disp[:3])
    vol = me["VME"][0]
    Fx = 0.5 * RHO * 1.0 * 300 * abs(V[0]) * V[0] + RHO * vol * 1.0 * Ac[0] + RHO * vol * Ac[0]
    Fz = 0.5 * RHO * 0.3 * 50 * abs(V[2]) * V[2] + RHO * vol * 0.2 * Ac[2] + RHO * vol * Ac[2]
    assert np.allclose(F[:3], [Fx, 0, Fz], rtol=1e-12, atol=1e-9)


def test_dry_element_and_moment_arm():
    me = elem(r=(3.0, 0, 0))
    wave = reg_wave()
    disp = np.array([0, 0, 1.0, 0, 0, 0])            # element above the free surface
    assert np.allclose(morison_force(1, "regular", 1.0, disp, np.zeros(6), np.zeros(6), me, wave, NOCUR, RHO, G, 0), 0)
    disp = np.array([0, 0, -5.0, 0, 0, 0])
    F = morison_force(1, "regular", 1.0, disp, np.zeros(6), np.zeros(6), me, wave, NOCUR, RHO, G, 0)
    assert np.allclose(F[3:], np.cross([3.0, 0, 0], F[:3]))


def test_nowave_current_and_body_motion():
    me = elem(ca=(0, 0, 0))
    disp = np.array([0, 0, -5.0, 0, 0, 0])
    vel = np.array([0.5, 0, 0, 0, 0, 0])
    cur = (1.5, 0.0, 0.0, 0)                          # uniform current along +x
    F = morison_force(1, "noWave", 50.0, disp, vel, np.zeros(6), me, {}, cur, RHO, G, 0.0)
    assert np.isclose(F[0], 0.5 * RHO * 1.0 * 300 * 1.0 * 1.0)
    # current ramped with the WEC-Sim ramp
    F2 = morison_force(1, "noWave", 25.0, disp, vel, np.zeros(6), me, {}, cur, RHO, G, 100.0)
    U = 1.5 * 0.5 * (1 + np.cos(np.pi + np.pi * 0.25))
    assert np.isclose(F2[0], 0.5 * RHO * 300 * abs(U - 0.5) * (U - 0.5))
    # option 2 noWave ignores the current: pure drag on the moving body
    me2 = elem(cd=(1.0, 0.0, 0), ca=(0, 0, 0), area=(300.0, 0, 0))
    F3 = morison_force(2, "noWave", 50.0, disp, vel, np.zeros(6), me2, {}, cur, RHO, G, 0.0)
    assert np.isclose(F3[0], -0.5 * RHO * 300 * 0.25)


def test_irregular_single_component_equals_regular():
    me = elem()
    reg = reg_wave(A=0.8, beta=20.0)
    dw = 0.01
    irr = dict(A=np.array([reg["A"] ** 2 / dw]), w=np.array([reg["w"]]), k=np.array([reg["k"]]), h=reg["h"],
               dw=np.array([dw]), phase=np.zeros((1, 1)), spread=np.array([1.0]), dir=reg["dir"])
    disp = np.array([1.0, 2.0, -6.0, 0.02, -0.01, 0.1])
    vel = np.array([0.1, -0.2, 0.05, 0.01, 0.02, -0.03])
    acc = np.array([0.3, 0.1, -0.2, 0.0, 0.01, 0.02])
    for t in (3.0, 7.7):
        Fr = morison_force(1, "regular", t, disp, vel, acc, me, reg, NOCUR, RHO, G, 0.0)
        Fi = morison_force(1, "irregular", t, disp, vel, acc, me, irr, NOCUR, RHO, G, 0.0)
        assert np.allclose(Fr, Fi, rtol=1e-10)
