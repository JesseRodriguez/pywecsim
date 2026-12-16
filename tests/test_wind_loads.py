"""Wind field (wecsim.windfield) and wind loads on dry panels (body.windLoad, WindLoadPlugin)."""
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.signal import welch

from wecsim import bodyClass, simulationClass, waveClass
from wecsim.core.wind_loads import WindLoadPlugin
from wecsim.windfield import kaimal_psd, windFieldClass

RHO_AIR, G = 1.225, 9.81
REF = Path(os.environ.get("PYWECSIM_REF", Path(__file__).resolve().parents[2] / "ref")) / "WEC-Sim/examples/RM3"


def box_panels(L=(2.0, 2.0, 2.0), n=8):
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


def cylinder_panels(D=2.0, h=10.0, nth=720, nz=200):
    """Vertical cylinder wall centred on the origin (z in [-h/2, h/2]) plus end caps."""
    a = D / 2
    dth = 2 * np.pi / nth
    th = (np.arange(nth) + 0.5) * dth
    z = (np.arange(nz) + 0.5) / nz * h - h / 2
    T, Z = np.meshgrid(th, z, indexing="ij")
    C = np.stack([a * np.cos(T.ravel()), a * np.sin(T.ravel()), Z.ravel()], 1)
    N = np.stack([np.cos(T.ravel()), np.sin(T.ravel()), 0 * T.ravel()], 1)
    A = np.full(C.shape[0], a * dth * h / nz)
    caps_c = np.array([[0, 0, h / 2], [0, 0, -h / 2]]); caps_n = np.array([[0, 0, 1.0], [0, 0, -1.0]])
    return np.vstack([C, caps_c]), np.vstack([N, caps_n]), np.concatenate([A, [np.pi * a * a] * 2])


def make_wave(kind="noWave", H=2.0, T=8.0, depth=200.0, stokes=None):
    simu = simulationClass(); simu.endTime = 10.0; simu.setup()
    w = waveClass(kind); w.height = H; w.period = T; w.bem["range"] = [0.1, 5.0]
    w.waterDepth = depth; w.stokes = stokes
    w.setup(None, None, 0.0, 0.1, simu.maxIt, simu.time, G, 1025.0)
    return w


def make_plugin(panels, cfg, wave=None):
    b = bodyClass()
    b.geometry.center, b.geometry.norm, b.geometry.area = panels
    b.windLoad = cfg
    model = SimpleNamespace(bodies=[b], waves_list=[wave or make_wave()],
                            simu=SimpleNamespace(rho=1025.0, gravity=G, rampTime=0.0))
    p = WindLoadPlugin(0)
    p.setup(model)
    return p, model


def ctx_at(t, r=(0.0, 0.0, 0.0), R=np.eye(3), v=(0.0, 0.0, 0.0), w=(0.0, 0.0, 0.0)):
    kin = SimpleNamespace(r=[np.asarray(r, float)], R=[np.asarray(R, float)],
                          v=[np.asarray(v, float)], w=[np.asarray(w, float)])
    return SimpleNamespace(t=t, kin=kin, major=True)


def wind_force(p, model, ctx):
    (bi, cat, F), = p.forces(model, ctx)
    assert bi == 0 and cat == "ext"
    return F


# ------------------------------------------------------------------------------ analytic steady drag
def test_cube_in_uniform_wind_proteusds_at062():
    """ProteusDS AT062 analogue: 2x2x2 cube, 10 m/s: F = 1/2 rho V^2 A Cd (A = 4 m^2)."""
    wind = windFieldClass(speed=10.0, direction=0.0)
    p, m = make_plugin(box_panels(), {"wind": wind, "cd": [1.05, 1.05, 1.05]})
    F = wind_force(p, m, ctx_at(0.0, r=(0, 0, 20.0)))
    assert F[0] == pytest.approx(0.5 * RHO_AIR * 100 * 4.0 * 1.05, rel=1e-12)
    assert np.allclose(F[1:], 0, atol=1e-9)
    # 'both' counts the leeward face as well (twice the projected area)
    p2, m2 = make_plugin(box_panels(), {"wind": wind, "cd": [1.05] * 3, "side": "both"})
    assert wind_force(p2, m2, ctx_at(0.0, r=(0, 0, 20.0)))[0] == pytest.approx(2 * F[0], rel=1e-12)
    # wind direction 90 deg -> +y force; relative velocity: body moving with the wind reduces the drag
    wind90 = windFieldClass(speed=10.0, direction=90.0)
    p3, m3 = make_plugin(box_panels(), {"wind": wind90, "cd": [1.05] * 3})
    F3 = wind_force(p3, m3, ctx_at(0.0, r=(0, 0, 20.0), v=(0, 4.0, 0)))
    assert F3[1] == pytest.approx(0.5 * RHO_AIR * 36 * 4.0 * 1.05, rel=1e-12)


@pytest.mark.parametrize("profile,kw", [("log", {"z0": 0.001}), ("power", {"alpha": 0.12}),
                                        ("npd", {}), ("uniform", {})])
def test_vertical_cylinder_profile_proteusds_at072(profile, kw):
    """ProteusDS AT072-AT074 analogue: vertical cylinder centred at 50 m in a sheared mean wind:
    F = int 1/2 rho Cd D U(z)^2 dz."""
    D, h, zc, cd = 2.0, 10.0, 50.0, 0.8
    wind = windFieldClass(speed=12.0, profile=profile, **kw)
    p, m = make_plugin(cylinder_panels(D, h), {"wind": wind, "cd": [cd, cd, 1.0]})
    F = wind_force(p, m, ctx_at(0.0, r=(0, 0, zc)))
    Fx = quad(lambda z: 0.5 * RHO_AIR * cd * D * wind.mean_speed(z) ** 2, zc - h / 2, zc + h / 2)[0]
    My = quad(lambda z: 0.5 * RHO_AIR * cd * D * wind.mean_speed(z) ** 2 * (z - zc), zc - h / 2, zc + h / 2)[0]
    assert F[0] == pytest.approx(Fx, rel=2e-5)
    assert F[4] == pytest.approx(My, rel=1e-3, abs=1e-6 * Fx)


def test_floating_box_dry_part_only():
    """Box centred on the waterline: only the upper half is loaded; moment arm +Lz/4."""
    Lx, Ly, Lz, cd, U = 4.0, 3.0, 2.0, 1.2, 15.0
    wind = windFieldClass(speed=U)
    for dry in ("mean", "instantaneous"):
        p, m = make_plugin(box_panels((Lx, Ly, Lz), 10), {"wind": wind, "cd": [cd] * 3, "dry": dry})
        F = wind_force(p, m, ctx_at(0.0))
        assert F[0] == pytest.approx(0.5 * RHO_AIR * cd * Ly * Lz / 2 * U * U, rel=1e-12)
        assert F[4] == pytest.approx(F[0] * Lz / 4, rel=1e-12)


def test_dry_set_follows_stokes_crest():
    """With dry='instantaneous' the wet/dry split follows the incident (here Stokes) wave surface."""
    wv = make_wave("regular", H=4.0, T=8.0, depth=50.0, stokes={"order": 5})
    wind = windFieldClass(speed=10.0)
    p, m = make_plugin(box_panels((4.0, 3.0, 6.0), 120), {"wind": wind, "cd": [1.0] * 3}, wave=wv)
    nl = wv.nonlinearWave
    t_crest = 0.0                            # crest at x = 0 at t = 0
    t_trough = nl.T / 2
    F_crest = wind_force(p, m, ctx_at(t_crest))[0]
    F_trough = wind_force(p, m, ctx_at(t_trough))[0]
    q = 0.5 * RHO_AIR * 100 * 3.0
    # windward face at x = -2 m; 0.05 m panel rows
    eta_c, eta_t = nl.elevation(-2.0, 0, t_crest), nl.elevation(-2.0, 0, t_trough)
    assert F_crest == pytest.approx(q * (3.0 - eta_c), abs=q * 0.05)
    assert F_trough == pytest.approx(q * (3.0 - eta_t), abs=q * 0.05)
    assert eta_c > -eta_t


# ------------------------------------------------------------------------------ turbulence
def test_kaimal_spectrum_and_variance():
    U, I, zr = 11.0, 0.14, 10.0
    wind = windFieldClass(speed=U, refHeight=zr, spectrum="kaimal", turbulenceIntensity=I, nFreq=4000,
                          fMin=1e-3, fMax=2.0, seed=7).setup()
    # analytic variance of the Kaimal spectrum over [0, inf) is sigma^2 = (I U)^2; band-limited target:
    band = quad(lambda f: kaimal_psd(f, U, I * U, zr), wind.fMin, wind.fMax, limit=200)[0]
    full = quad(lambda f: kaimal_psd(f, U, I * U, zr), 0, np.inf, limit=200)[0]
    assert full == pytest.approx((I * U) ** 2, rel=1e-8)
    assert wind.band_variance() == pytest.approx(band, rel=0.01)
    dt = 0.2
    t = np.arange(0, 3 * 3600, dt)
    u = wind.gust(t)
    assert np.var(u) == pytest.approx(band, rel=0.03)
    assert abs(np.mean(u)) < 0.02 * I * U
    f, P = welch(u, fs=1 / dt, nperseg=2 ** 14)
    sel = (f > 0.01) & (f < 1.0)
    ratio = P[sel] / kaimal_psd(f[sel], U, I * U, zr)
    # band-averaged PSD within a few percent of the target
    for lo, hi in ((0.01, 0.05), (0.05, 0.2), (0.2, 1.0)):
        s = (f[sel] >= lo) & (f[sel] < hi)
        assert np.mean(ratio[s]) == pytest.approx(1.0, abs=0.08)


@pytest.mark.parametrize("spec", ["api", "ochi-shin", "froya"])
def test_other_spectra_variance(spec):
    wind = windFieldClass(speed=10.0, spectrum=spec, nFreq=3000, fMin=5e-4, fMax=1.0, seed=2).setup()
    band = quad(lambda f: float(wind.psd(f)), wind.fMin, wind.fMax, limit=400, points=[0.01, 0.1])[0]
    assert wind.band_variance() == pytest.approx(band, rel=0.02)
    if spec == "api":
        full = quad(lambda f: float(wind.psd(f)), 0, np.inf, limit=400)[0]
        assert full == pytest.approx(wind.sigma ** 2, rel=1e-6)


def test_turbulent_force_mean_and_ramp():
    wind = windFieldClass(speed=10.0, spectrum="kaimal", turbulenceIntensity=0.1, seed=3)
    p, m = make_plugin(box_panels(), {"wind": wind, "cd": [1.0] * 3})
    t = np.linspace(0, 1800, 3001)
    F = np.array([wind_force(p, m, ctx_at(tt, r=(0, 0, 10.0)))[0] for tt in t])
    ug = wind.speed_ref(t)
    assert np.allclose(F, 0.5 * RHO_AIR * 4.0 * ug * np.abs(ug), rtol=1e-12)
    m.simu.rampTime = 100.0
    p2 = WindLoadPlugin(0); p2.setup(m)
    assert wind_force(p2, m, ctx_at(0.0, r=(0, 0, 10.0)))[0] == 0.0


def test_windfield_input_checks():
    with pytest.raises(ValueError):
        windFieldClass(profile="cubic")
    with pytest.raises(ValueError):
        windFieldClass(spectrum="kaimal")              # needs turbulenceIntensity
    with pytest.raises(ValueError):
        windFieldClass(profile="npd", refHeight=20.0)
    b = bodyClass(); b.geometry.center, b.geometry.norm, b.geometry.area = box_panels()
    b.windLoad = {"wind": windFieldClass(5.0), "cd": 1.0, "bogus": 1}
    model = SimpleNamespace(bodies=[b], waves_list=[make_wave()], simu=SimpleNamespace(gravity=G, rampTime=0.0))
    with pytest.raises(ValueError, match="unknown"):
        WindLoadPlugin(0).setup(model)


# ------------------------------------------------------------------------------ full simulation
@pytest.mark.skipif(not (REF / "hydroData/rm3.h5").exists(), reason="WEC-Sim reference not available")
def test_rm3_fixed_float_wind_force_in_simulation():
    """End-to-end: RM3 float held fixed, steady wind: logged forceWind = 1/2 rho Cd A_dry,proj U^2."""
    from wecsim import constraintClass, wecSim
    from wecsim.core.wind_loads import body_panels
    H5 = str(REF / "hydroData/rm3.h5")
    simu = simulationClass(); simu.rampTime = 5; simu.endTime = 20; simu.dt = 0.1; simu.verbose = 0
    waves = waveClass("noWaveCIC")
    body = bodyClass(H5)
    body.geometryFile = str(REF / "geometry/float.stl")
    body.mass = "equilibrium"; body.inertia = [20907301, 21306090.66, 37085481.11]
    U, cd = 20.0, 1.0
    body.windLoad = {"wind": windFieldClass(speed=U, direction=0.0), "cd": [cd] * 3, "dry": "mean"}
    c = constraintClass("Constraint1", "Fixed", "world", 1); c.location = [0, 0, 0]
    out = wecSim(simu, waves, [body], constraint=[c])
    b = out.bodies[0]
    Fw = np.asarray(b.forceWind)
    late = np.asarray(b.time).ravel() > 6
    C, N, A = body_panels(body)
    cgz = np.asarray(body.centerGravity, float).ravel()[2]
    zc = C[:, 2] + cgz
    Aproj = np.sum((A * np.abs(N[:, 0]))[(zc > 0) & (N[:, 0] < 0)])
    assert np.allclose(Fw[late, 0], 0.5 * RHO_AIR * cd * Aproj * U * U, rtol=1e-6)
    assert np.all(np.asarray(b.dryPanelsWind)[late] > 0)
