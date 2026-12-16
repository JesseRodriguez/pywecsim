"""Nonlinear regular waves (wecsim.stokes): Fenton (1985) Stokes theory and Fourier stream function."""
import warnings
from types import SimpleNamespace

import numpy as np
import pytest

from wecsim import simulationClass, waveClass
from wecsim.core.advanced import fluid_kinematics, morison_wave_constants, nonlinear_fk, wave_elevation_panels
from wecsim.stokes import StokesWave, StreamFunctionWave, fenton_coefficients

G, RHO = 9.81, 1025.0

# Fenton (1985), Table 2, column 4: coefficients for d/L = 0.12 (kd = 0.753982...)
FENTON_TABLE2 = dict(A11=1.208490, A22=0.799840, A31=-9.105340, A33=0.368275, A42=-12.196150, A44=0.058723,
                     A51=108.467921, A53=-6.941756, A55=-0.074979, B22=2.502414, B31=-5.731666,
                     B42=-32.407508, B44=14.033758, B53=-103.445042, B55=37.200027, C0=0.798448,
                     C2=1.940215, C4=-12.970403, D2=-0.626215, D4=3.257104, E2=1.781926, E4=-11.573657)


def test_fenton_table2_coefficients():
    c = fenton_coefficients(2 * np.pi * 0.12)
    for key, val in FENTON_TABLE2.items():
        assert round(c[key], 6) == pytest.approx(val, abs=1.5e-6), key


def test_fenton_deep_water_limits():
    """Table 2, column 2 (kd -> inf): B22=1/2, B31=-3/8, B42=B44=1/3, B53=99/128, B55=125/384, C2=1/2..."""
    c = fenton_coefficients(np.inf)
    lim = dict(B22=0.5, B31=-3 / 8, B42=1 / 3, B44=1 / 3, B53=99 / 128, B55=125 / 384, C0=1.0, C2=0.5,
               C4=1 / 8, D2=-0.5, D4=0.25, E2=0.5, E4=0.25, a11=1.0)
    for key, val in lim.items():
        assert c[key] == pytest.approx(val, abs=1e-12), key


def _orders(order, kd=1.0, e1=0.01, e2=0.02, n=64):
    """Error orders n(j) of the Fourier components of the free-surface residuals (Fenton Eq. 21)."""
    d = 10.0
    k = kd / d
    out = []
    for e in (e1, e2):
        s = StokesWave(2 * e / k, d=d, order=order, k=k)
        _, rk = s.psi_residual(n)
        _, _, rd = s.surface_residuals(n)
        out.append((np.abs(np.fft.rfft(rk))[:8] / n, np.abs(np.fft.rfft(rd))[:8] / n))
    nk = np.log(out[1][0] / out[0][0]) / np.log(e2 / e1)
    nd = np.log(out[1][1] / out[0][1]) / np.log(e2 / e1)
    return nk, nd


def test_fenton_table3_error_orders():
    """Fifth order: residual harmonics j=0..7 have error orders 6,7,6,7,... (Fenton 1985, Table 3)."""
    nk, nd = _orders(5)
    expect = np.array([6, 7, 6, 7, 6, 7, 6, 7], float)
    assert np.allclose(nk, expect, atol=0.1)
    assert np.allclose(nd, expect, atol=0.1)


@pytest.mark.parametrize("order", [1, 2, 3, 4])
def test_residual_order_increases_with_order(order):
    nk, nd = _orders(order)
    # harmonics j <= 4 (higher ones are at round-off level for the low orders)
    assert nk[:5].min() > order + 1 - 0.1 and nd[:5].min() > order + 1 - 0.1


@pytest.mark.parametrize("d,T,crit", [(20.0, 6.0, 1), (200.0, 8.0, 2), (10.0, 8.0, 2)])
def test_fifth_order_vs_stream_function(d, T, crit):
    """Fifth-order Stokes vs Fourier stream function (N=32): error falls like eps^6 (x 2^5 per H doubling
    relative to H)."""
    errs = []
    for H in (0.25, 0.5):
        f = StreamFunctionWave(H, T, d, N=32, criterion=crit)
        s = StokesWave(H, T, d, order=5, criterion=crit)
        th = np.linspace(0, 2 * np.pi, 97)
        es, ef = s._eta(th), f._eta(th)
        z = np.minimum(es, ef)
        us, ws, _, _ = s._velocity2d(th, z)
        uf, wf, _, _ = f._velocity2d(th, z)
        errs.append((np.abs(es - ef).max() / H, np.abs(us + s.cE - uf - f.cE).max() / np.abs(uf).max(),
                     abs(s.k / f.k - 1)))
    for i in range(3):
        assert errs[0][i] < 1e-7
    # observed order (relative error ~ eps^5): ratio ~ 32; allow 16..64
    r = errs[1][0] / errs[0][0]
    assert 16 < r < 64


def test_stream_function_satisfies_boundary_conditions():
    f = StreamFunctionWave(3.0, 7.0, 15.0, N=24)
    _, rk, rd = f.surface_residuals(200)
    assert np.abs(rk).max() < 1e-9 and np.abs(rd).max() < 1e-9
    th = np.linspace(0, 2 * np.pi, 201)
    e = f._eta(th)
    assert e.max() - e.min() == pytest.approx(3.0, rel=1e-10)
    assert np.mean(e[:-1]) == pytest.approx(0.0, abs=1e-10)


@pytest.mark.parametrize("wave", [lambda: StokesWave(2.0, 7.0, 25.0, order=5, criterion=2),
                                  lambda: StreamFunctionWave(2.0, 7.0, 25.0, N=20)])
def test_pressure_satisfies_euler(wave):
    """-grad(p_dyn)/rho = Du/Dt (material acceleration) for the Bernoulli pressure of the series flow."""
    w = wave()
    rng = np.random.default_rng(3)
    pts = np.c_[rng.uniform(0, w.wavelength, 20), rng.uniform(-5, 5, 20), rng.uniform(-20, -0.5, 20)]
    t, h = 1.3, 1e-4
    grad = np.zeros_like(pts)
    for i in range(3):
        dp = np.zeros(3); dp[i] = h
        grad[:, i] = (w.dynamic_pressure(pts + dp, t, RHO) - w.dynamic_pressure(pts - dp, t, RHO)) / (2 * h)
    u, dudt, _ = w.kinematics(pts, t, include_mean=True)
    conv = np.zeros_like(pts)
    for i in range(3):
        dp = np.zeros(3); dp[i] = h
        du = (w.kinematics(pts + dp, t)[0] - w.kinematics(pts - dp, t)[0]) / (2 * h)
        conv += u[:, i:i + 1] * du
    Dudt = dudt + conv
    assert np.allclose(-grad / RHO, Dudt, atol=1e-6 * np.abs(Dudt).max())


def test_mean_flow_criteria():
    """Criterion 1 with cE=0 has no mean flow; criterion 2 with cS=0 has an Eulerian return flow and
    zero depth-averaged mass transport (closed wave tank)."""
    s1 = StokesWave(1.5, 6.0, 12.0, order=5, criterion=1, current=0.0)
    s2 = StokesWave(1.5, 6.0, 12.0, order=5, criterion=2, current=0.0)
    assert s1.cE == pytest.approx(0.0, abs=1e-14) and s1.cS > 0
    assert s2.cS == pytest.approx(0.0, abs=1e-14) and s2.cE < 0
    assert s2.c < s1.c                       # return flow slows the wave
    # Doppler: following current lengthens the wave
    s3 = StokesWave(1.5, 6.0, 12.0, order=5, criterion=1, current=0.5)
    assert s3.k < s1.k and s3.c == pytest.approx(s3.cE + s3.ubar)


def _make_wave(stokes, H=2.0, T=8.0, depth=30.0, direction=20.0, rampTime=5.0):
    simu = simulationClass(); simu.endTime = 10.0; simu.setup()
    w = waveClass("regular"); w.height = H; w.period = T; w.bem["range"] = [0.1, 5.0]; w.waterDepth = depth
    w.direction = [direction]
    w.stokes = stokes
    w.setup(None, None, rampTime, 0.1, simu.maxIt, simu.time, G, RHO)
    return w


def test_order1_reproduces_linear_airy():
    lin, s1 = _make_wave(None), _make_wave({"order": 1})
    assert np.array_equal(lin.waveAmpTime, s1.waveAmpTime) or np.allclose(lin.waveAmpTime, s1.waveAmpTime,
                                                                          atol=1e-14)
    pos = np.random.default_rng(0).normal(size=(40, 3)) * 5
    pos[:, 2] = -np.abs(pos[:, 2])
    for t in (2.0, 7.3):
        a = fluid_kinematics(pos, t, *morison_wave_constants(lin), G, 5.0)
        b = fluid_kinematics(pos, t, *morison_wave_constants(s1), G, 5.0)
        for x, y in zip(a, b):
            assert np.allclose(x, y, atol=1e-13)


def test_waveclass_stokes_alias_and_checks():
    w = waveClass("stokes")
    assert w.type == "regular" and w.stokes == {}
    assert waveClass("stokesCIC").type == "regularCIC"
    w = waveClass("irregular"); w.stokes = {"order": 3}
    w.height, w.period, w.spectrumType = 2.0, 8.0, "PM"
    with pytest.raises(ValueError, match="stokes"):
        w.checkInputs()
    w = waveClass("regular"); w.height, w.period = 1.0, 8.0; w.stokes = {"ordr": 3}
    with pytest.raises(ValueError, match="unknown"):
        w.checkInputs()


def test_stokes_elevation_in_waveclass():
    w = _make_wave({"order": 5}, H=6.0, rampTime=0.0)
    nl = w.nonlinearWave
    t = w.waveAmpTime[:, 0]
    assert np.allclose(w.waveAmpTime[:, 1], nl.elevation(0.0, 0.0, t))
    assert w.waveAmpTime[:, 1].max() > 3.0 > -w.waveAmpTime[:, 1].min()   # crest higher than trough
    X, Y = np.meshgrid(np.linspace(0, 100, 5), np.linspace(-10, 10, 3))
    assert np.allclose(w.waveElevationGrid(2.0, X, Y, 1, G), nl.elevation(X, Y, 2.0))


def test_validity_warnings_and_breaking():
    with pytest.raises(ValueError, match="breaking"):
        _make_wave({"order": 5}, H=12.0, T=6.0)
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        _make_wave({"order": 5, "allowBreaking": True}, H=12.0, T=6.0)
    assert any("breaking" in str(r.message) for r in rec)
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        _make_wave({"order": 5}, H=2.0, T=14.0, depth=8.0)        # long wave in shallow water
    msgs = " ".join(str(r.message) for r in rec)
    assert "Ursell" in msgs and "L/d" in msgs


def test_fourier_theory_option():
    w = _make_wave({"theory": "fourier", "nFourier": 20}, H=4.0, T=8.0)
    s = StreamFunctionWave(4.0, 8.0, 30.0, N=20, direction=20.0)
    assert w.nonlinearWave.k == pytest.approx(s.k, rel=1e-12)


def test_nonlinear_fk_uses_stokes_pressure():
    """Fixed, fully submerged small box: FK correction = (nonlinear - linear) FK; for order 1 it equals
    the panel integral of the quadratic Bernoulli term -1/2 rho |u'|^2 (the only nonlinear part)."""
    from tests.test_advanced_nonlinear import box_mesh
    c, n, a = box_mesh(L=2.0, B=2.0, H=2.0, n=12)
    cg = np.array([0.0, 0.0, -5.0])
    for order in (1, 5):
        w = _make_wave({"order": order}, H=3.0, T=7.0, depth=40.0, direction=0.0, rampTime=0.0)
        wd = dict(typeNum=10, h=40.0, deep=False, A=np.array([1.5]), w=np.array([w.omega]), dw=np.array([0.0]),
                  k=np.array([w.wavenumber]), phase=np.zeros((1, 1)), dir=np.array([0.0]), spread=np.array([1.0]),
                  nl=w.nonlinearWave)
        x = np.zeros(6)
        elv = wave_elevation_panels(x, c, cg, wd, 1.1, 0.0)
        f, wp, wpm = nonlinear_fk(x, elv, c, n, a, RHO, G, cg, wd, 1.1)
        if order == 1:
            pos = c + cg
            u, _, _ = w.nonlinearWave.kinematics(pos, 1.1)
            q = -0.5 * RHO * np.einsum("ij,ij->i", u, u)
            Fq = -(q[:, None] * n * a[:, None]).sum(0)
            assert np.allclose(f[:3], Fq, atol=1e-9 * np.abs(Fq).max())
        else:
            assert np.abs(f[:3]).max() > 0


# ------------------------------------------------------------------------------ end-to-end
def test_rm3_stokes_nonlinear_fk_smoke():
    """RM3 float+spar with nonlinear FK (nonlinearHydro=2) and panel drag in a 5th-order Stokes wave."""
    import os
    from pathlib import Path
    from wecsim import bodyClass, constraintClass, ptoClass, wecSim
    ref = Path(os.environ.get("PYWECSIM_REF", Path(__file__).resolve().parents[2] / "ref")) / "WEC-Sim/examples/RM3"
    if not (ref / "hydroData/rm3.h5").exists():
        pytest.skip("WEC-Sim reference not available")
    H5 = str(ref / "hydroData/rm3.h5")

    def run(stokes):
        simu = simulationClass(); simu.rampTime = 10; simu.endTime = 30; simu.dt = 0.1; simu.verbose = 0
        simu.nonlinearDt = 0.1
        waves = waveClass("regular"); waves.height = 4.0; waves.period = 8.0; waves.stokes = stokes
        body = [bodyClass(H5), bodyClass(H5)]
        body[0].geometryFile = str(ref / "geometry/float.stl"); body[0].nonlinearHydro = 2
        body[0].mass = "equilibrium"; body[0].inertia = [20907301, 21306090.66, 37085481.11]
        body[0].panelDrag = {"cd": [1.0, 1.0, 1.0], "max_panels": 400}
        body[1].geometryFile = str(ref / "geometry/plate.stl")
        body[1].mass = "equilibrium"; body[1].inertia = [94419614.57, 94407091.24, 28542224.82]
        c = constraintClass("Constraint1", "Floating (3DOF)", "world", 2); c.location = [0, 0, 0]
        p = ptoClass("PTO1", "Translational PTO", 2, 1); p.location = [0, 0, 0]; p.damping = 1.2e6
        return wecSim(simu, waves, body, constraint=[c], pto=[p])

    lin, st = run(None), run({"order": 5})
    zl = np.asarray(lin.bodies[0].position)[:, 2]
    zs = np.asarray(st.bodies[0].position)[:, 2]
    assert np.all(np.isfinite(zs))
    late = np.asarray(st.bodies[0].time).ravel() > 15
    assert np.ptp(zs[late]) == pytest.approx(np.ptp(zl[late]), rel=0.1)
    assert not np.allclose(zs, zl)
