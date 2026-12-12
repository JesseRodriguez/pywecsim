"""Nonlinear buoyancy / Froude-Krylov on STL panels (nonLinearBuoyancy.m, nonFKForce.m)."""
import numpy as np

from wecsim.core.advanced import nonlinear_buoyancy, nonlinear_fk, wave_elevation_panels

RHO, G = 1000.0, 9.81


def box_mesh(L=4.0, B=2.0, H=6.0, n=40):
    """Closed box centred at the origin, outward normals; returns (centres, normals, areas)."""
    C, N, A = [], [], []
    ext = np.array([L, B, H]) / 2
    for ax in range(3):
        a1, a2 = [i for i in range(3) if i != ax]
        u = (np.arange(n) + 0.5) / n * 2 * ext[a1] - ext[a1]
        v = (np.arange(n) + 0.5) / n * 2 * ext[a2] - ext[a2]
        U, V = np.meshgrid(u, v)
        da = (2 * ext[a1] / n) * (2 * ext[a2] / n)
        for sgn in (-1, 1):
            c = np.zeros((U.size, 3)); c[:, a1] = U.ravel(); c[:, a2] = V.ravel(); c[:, ax] = sgn * ext[ax]
            nn = np.zeros_like(c); nn[:, ax] = sgn
            C.append(c); N.append(nn); A.append(np.full(U.size, da))
    return np.vstack(C), np.vstack(N), np.concatenate(A)


def test_equilibrium_and_heave_stiffness():
    c, n, a = box_mesh()
    cg = np.array([0.0, 0.0, -1.0])           # box spans z in [-4, 2]: draft 4 m
    vol = 4.0 * 2.0 * 4.0
    mass = RHO * vol
    F0, p = nonlinear_buoyancy(np.zeros(6), 0.0, c, n, a, RHO, G, cg, mass)
    assert abs(F0[2]) < 1e-6 * mass * G
    assert np.allclose(F0[[0, 1, 3, 4, 5]], 0, atol=1e-6 * mass * G)
    assert np.isclose(p.max(), RHO * G * 4.0)          # keel panels at z = -4
    dz = 0.3                                    # sink: extra buoyancy rho g Awp dz (restoring is subtracted)
    F1, _ = nonlinear_buoyancy(np.array([0, 0, -dz, 0, 0, 0]), 0.0, c, n, a, RHO, G, cg, mass)
    assert np.isclose(-F1[2], RHO * G * 8.0 * dz, rtol=2e-2)


def test_pitch_restoring_sign():
    c, n, a = box_mesh()
    cg = np.array([0.0, 0.0, -1.0])
    mass = RHO * 32.0
    F, _ = nonlinear_buoyancy(np.array([0, 0, 0, 0, 0.05, 0]), 0.0, c, n, a, RHO, G, cg, mass)
    # small-angle hydrostatics: applied moment -F(5) = -rho g V GM theta, GM = KB + BM - KG
    GM = 2.0 + (2.0 * 4.0 ** 3 / 12) / 32.0 - 3.0      # negative: this box is unstable in pitch
    assert np.isclose(-F[4], -RHO * G * 32.0 * GM * 0.05, rtol=2e-2)


def _wave(typeNum=10, A=1.0, T=8.0, h=np.inf):
    w = 2 * np.pi / T
    return dict(typeNum=typeNum, h=h, deep=True, A=np.array([A]), w=np.array([w]), dw=np.array([0.1]),
                k=np.array([w ** 2 / G]), phase=np.zeros((1, 1)), dir=np.array([0.0]), spread=np.array([1.0]))


def test_fk_correction_zero_mean_free_surface_regular():
    c, n, a = box_mesh()
    cg = np.array([0.0, 0.0, -1.0])
    f, wp, wpm = nonlinear_fk(np.array([0, 0, 0.2, 0, 0.01, 0]), 0.0, c, n, a, RHO, G, cg, _wave(), 3.0)
    assert np.allclose(f, 0) and np.allclose(wp, 0)          # quirk: nonlinearHydro=1 + regular -> 0


def test_fk_correction_vanishes_at_rest_below_crest():
    c, n, a = box_mesh()
    cg = np.array([0.0, 0.0, -1.0])
    wave = _wave(A=1e-3)
    elv = wave_elevation_panels(np.zeros(6), c, cg, wave, 2.0, 0.0)
    f, _, _ = nonlinear_fk(np.zeros(6), elv, c, n, a, RHO, G, cg, wave, 2.0)
    # body at rest, tiny wave: instantaneous and mean panel sets coincide -> tiny correction
    f_lin = np.abs(nonlinear_fk(np.zeros(6), elv, c, n, a, RHO, G, cg, wave, 2.0)[2]).max() * a.sum()
    assert np.abs(f[:3]).max() < 1e-3 * f_lin
