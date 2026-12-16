"""wecsim.array.spectral: intercepted-power spectra, rebinning, redistribution, Kt."""
import numpy as np
import pytest

from wecsim.array import spectral as sp


def test_power_spectrum_parseval_and_frequency_placement():
    rng = np.random.default_rng(0)
    dt, n = 0.1, 4096
    t = np.arange(n) * dt
    f0 = 25 / (n * dt)                                   # on an FFT bin
    v = 1.3 * np.cos(2 * np.pi * f0 * t) + 0.2 * rng.standard_normal(n)
    F = -5.0 * v + 3.0 * np.sin(2 * np.pi * f0 * t)        # damper + reactive (zero mean power) part
    f, P = sp.power_spectrum(F, v, dt)
    assert P.sum() == pytest.approx(np.mean(F * v), rel=1e-12)
    k = np.argmin(np.abs(f - f0))
    assert P[k] == pytest.approx(-5.0 * 1.3 ** 2 / 2, rel=0.05)
    # multi-DOF: sum over columns
    F2 = np.column_stack([F, 2 * F]); v2 = np.column_stack([v, v])
    _, P2 = sp.power_spectrum(F2, v2, dt)
    assert np.allclose(P2, 3 * P)
    # odd length (no Nyquist bin)
    f, P = sp.power_spectrum(F[:-1], v[:-1], dt)
    assert P.sum() == pytest.approx(np.mean(F[:-1] * v[:-1]), rel=1e-12)


def test_swan_frequencies_and_rebin_conserves_power():
    fc = sp.swan_frequencies(0.03, 0.5, 36)
    assert fc.size == 37 and fc[0] == pytest.approx(0.03) and fc[-1] == pytest.approx(0.5)
    assert np.allclose(np.diff(np.log(fc)), np.log(0.5 / 0.03) / 36)
    e = sp.bin_edges(fc)
    assert np.all(np.diff(e) > 0) and np.all((fc > e[:-1]) & (fc < e[1:]))
    f = np.linspace(0, 1, 1001)
    P = np.exp(-((f - 0.1) / 0.02) ** 2)
    Pb = sp.rebin(f, P, fc)
    assert Pb.sum() == pytest.approx(P[1:].sum())
    dens = Pb / np.diff(e)
    assert abs(np.argmax(dens) - np.argmin(np.abs(fc - 0.1))) <= 1
    assert sp.rebin(f, P, fc, lump_ends=False).sum() < Pb.sum()


def test_redistribute_rules():
    cap = np.array([1.0, 1.0, 1.0, 1.0, 1.0])
    # excess split equally between both neighbours
    P = np.array([0.0, 0.2, 1.6, 0.2, 0.0])
    out = sp.redistribute(P, cap)
    assert np.allclose(out, [0.0, 0.5, 1.0, 0.5, 0.0])
    # one neighbour saturated -> all to the other; then outwards
    P = np.array([0.0, 0.0, 1.9, 1.0, 0.0])
    out = sp.redistribute(P, cap)
    assert out.sum() == pytest.approx(P.sum()) and np.all(out <= cap + 1e-12)
    assert np.allclose(out, [0.0, 0.9, 1.0, 1.0, 0.0])
    # both saturated -> nearest unsaturated bins further out, equally
    P = np.array([0.0, 1.0, 1.6, 1.0, 0.0])
    out = sp.redistribute(P, cap)
    assert np.allclose(out, [0.3, 1.0, 1.0, 1.0, 0.3])
    # total above capacity: everything capped, remainder reported
    out, info = sp.redistribute(np.full(5, 1.5), cap, return_info=True)
    assert np.allclose(out, cap) and info["unplaced"] == pytest.approx(2.5)
    # negative bins untouched
    out = sp.redistribute(np.array([-0.5, 1.2, 0.0]), np.ones(3))
    assert np.allclose(out, [-0.4, 1.0, 0.1]) and out.sum() == pytest.approx(0.7)


def test_group_velocity_limits():
    f = np.array([0.05, 0.1, 0.2])
    deep = sp.group_velocity(f, np.inf)
    assert np.allclose(deep, 9.81 / (4 * np.pi * f))
    assert np.allclose(sp.group_velocity(f, 5000.0), deep, rtol=1e-6)
    k = sp.wavenumber(2 * np.pi * np.array([0.005, 0.1, 1.0]), 10.0)
    assert np.allclose((2 * np.pi * np.array([0.005, 0.1, 1.0])) ** 2, 9.81 * k * np.tanh(k * 10.0))
    shallow = sp.group_velocity(np.array([0.005]), 10.0)
    assert shallow[0] == pytest.approx(np.sqrt(9.81 * 10.0), rel=0.01)


def test_incident_flux_matches_deep_water_formula():
    from wecsim.array.framework import pm_spectrum
    hs, tp = 2.0, 10.0
    f = np.linspace(0.01, 1.0, 4000)
    fc = sp.swan_frequencies(0.02, 0.8, 60)
    J = sp.incident_power_flux(fc, f, pm_spectrum(f, hs, tp), np.inf, rho=1025, g=9.81)
    Te = 0.858 * tp                                       # PM: Te = m_-1/m0
    Jref = 1025 * 9.81 ** 2 / (64 * np.pi) * hs ** 2 * Te
    assert J.sum() == pytest.approx(Jref, rel=0.01)


def test_transmission_coefficients():
    J = np.array([1.0, 2.0, 4.0, 2.0, 1.0])
    w = 10.0
    P = np.array([0.0, 10.0, 20.0, 5.0, 0.0])           # RCW = 0, .5, .5, .25, 0
    kt = sp.transmission_1d(P, J, w)
    assert np.allclose(kt, np.sqrt([1, 0.5, 0.5, 0.75, 1]))
    # excess is redistributed, never Kt < 0
    kt = sp.transmission_1d(np.array([0.0, 30.0, 0.0, 0.0, 0.0]), J, w)
    assert np.all((kt >= 0) & (kt <= 1)) and (1 - kt ** 2) @ (J * w) == pytest.approx(30.0)
    # 2-D proportional: removes exactly P_icp from the directional flux
    th = np.arange(-80, 81, 20.0)
    D = sp.cos2_spreading(th, 0.0); D /= D.sum()
    J2 = J[:, None] * D[None, :]
    kt2 = sp.transmission_2d(P, J2, w, th, method="proportional")
    removed = ((1 - kt2 ** 2) * J2 * w).sum(axis=1)
    assert np.allclose(removed, P)
    # 2-D cos2 (Zou et al.): equals proportional when the incident spreading is the same cos2
    kt3 = sp.transmission_2d(P, J2, w, th, method="cos2", theta_p_deg=0.0)
    assert np.allclose(kt3, kt2)


def test_cos2_spreading_normalised():
    th = np.linspace(-180, 180, 3601)
    for s in (2, 4, 10):
        D = sp.cos2_spreading(th, 30.0, s)
        assert np.trapezoid(D, np.deg2rad(th)) == pytest.approx(1.0, abs=1e-4)
    assert sp.cos2_spreading(np.array([0.0]), 0.0, 2)[0] == pytest.approx(2 / np.pi)


def test_intercepted_power_from_rm3_run_signs(ref):
    import contextlib, io, sys
    sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
    from _rm3_factory import rm3_model
    from wecsim import wecSim, waveClass
    m = rm3_model()
    w = waveClass("regular"); w.height = 2.0; w.period = 8.0
    m["waves"] = w
    m["pto"][0].damping = 1.2e6
    m["body"][0].quadDrag["drag"] = np.diag([0, 0, 1e6, 0, 0, 0])
    with contextlib.redirect_stdout(io.StringIO()):
        out = wecSim(**m)
    icp = sp.intercepted_power(out, t_start=30.0)
    pto = -out.ptos[0].powerInternalMechanics[:, 2]
    t = out.ptos[0].time.ravel()
    assert icp.mean["pto:PTO1"] == pytest.approx(pto[t >= 30].mean(), rel=1e-9)
    assert icp.mean["pto:PTO1"] > 0
    drag = [v for k, v in icp.mean.items() if k.startswith("drag")]
    assert len(drag) == 1 and drag[0] > 0                    # drag dissipates energy
    k = np.argmax(icp.total)
    assert icp.f[k] == pytest.approx(1 / 8.0, abs=0.01)       # power sits at the wave frequency
