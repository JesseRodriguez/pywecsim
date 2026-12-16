"""Currents and wave–current interaction (wecsim.currents; ProteusDS parity)."""
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

from wecsim import currents as cur
from wecsim.bemio.wavenumber import calc_wave_number
from wecsim.core.advanced import fluid_kinematics, morison_force, morison_wave_constants
from wecsim.waves import waveClass

G, RHO = 9.81, 1025.0
ROOT = Path(__file__).resolve().parents[1]


# ------------------------------------------------------------------ profiles
@pytest.mark.parametrize("opt", [0, 1, 2, 3])
def test_wecsim_struct_profile_identical(opt):
    tup = (1.3, 25.0, 30.0, opt)
    pz = np.linspace(-40, 2, 57)
    legacy = cur.current_velocity(pz, 37.0, tup, 100.0)
    prof = cur.current_velocity(pz, 37.0, cur.CurrentProfile.from_wecsim(tup), 100.0)
    assert np.array_equal(legacy, prof)


def test_profile_types():
    z = np.array([0.0, -5.0, -10.0, -20.0, -60.0])
    np.testing.assert_allclose(cur.CurrentProfile.uniform(1.0, 90).velocity(z)[:, 1], 1.0)
    np.testing.assert_allclose(cur.CurrentProfile.uniform(1.0, 90).velocity(z)[:, 0], 0.0, atol=1e-15)
    s = cur.CurrentProfile.step(2.0, 0.0, step_depth=7.0).velocity(z)[:, 0]
    np.testing.assert_allclose(s, [2, 2, 0, 0, 0])
    b = cur.CurrentProfile.step(2.0, 0.0, step_depth=7.0, where="bottom").velocity(z)[:, 0]
    np.testing.assert_allclose(b, [0, 0, 2, 2, 2])
    lin = cur.CurrentProfile.linear(1.0, 0.0, depth=20.0).velocity(z)[:, 0]
    np.testing.assert_allclose(lin, [1, 0.75, 0.5, 0, 0])
    pw = cur.CurrentProfile.power_law(1.0, 0.0, depth=40.0, percent_depth=50).velocity(z)[:, 0]
    np.testing.assert_allclose(pw, [1, 1, 1, 1.0, 0.0])
    assert cur.CurrentProfile.power_law(1.0, 0.0, depth=40.0, percent_depth=50).velocity([-30.0])[0, 0] == \
        pytest.approx(0.5 ** (1 / 7))
    tab = cur.CurrentProfile.table([[0, 1.0, 0], [10, 0.5, 90]])
    v = tab.velocity([-5.0, -20.0, 3.0])
    np.testing.assert_allclose(v[0], [0.5, 0.25, 0], atol=1e-15)  # component-wise interpolation
    np.testing.assert_allclose(v[1], [0, 0.5, 0], atol=1e-15)     # clamped below
    np.testing.assert_allclose(v[2], [1, 0, 0], atol=1e-15)       # clamped above


def test_time_varying_profile_at145_semantics():
    """ProteusDS AT145: profiles at t = 0, 1, 2 s and depths 0, 60 m, sampled at 30 and 90 m;
    linear in depth and time, clamped outside the defined bounds."""
    rows = [[0, 0, 1.0, 0], [0, 60, 0.0, 0],
            [1, 0, 2.0, 0], [1, 60, 1.0, 0],
            [2, 0, 0.0, 90], [2, 60, 0.0, 90]]
    p = cur.CurrentProfile.time_table(rows)
    assert p.time_varying and not p.ramp
    z = np.array([-30.0, -90.0])
    np.testing.assert_allclose(p.velocity(z, 0.0)[:, 0], [0.5, 0.0])
    np.testing.assert_allclose(p.velocity(z, 0.5)[:, 0], [1.0, 0.5])
    np.testing.assert_allclose(p.velocity(z, 1.5)[:, 0], [0.75, 0.5])
    np.testing.assert_allclose(p.velocity(z, -3.0)[:, 0], [0.5, 0.0])     # before first time
    np.testing.assert_allclose(p.velocity(z, 10.0), 0.0, atol=1e-15)     # after last time


def test_proteusds_file_reader(tmp_path):
    f = tmp_path / "current.dat"
    f.write_text("# time depth speed heading\n0 0 10 0\n0 5 5 0\n0 10 0 0\n2.5 0 0 0\n2.5 10 0 0\n5 0 1 90\n5 10 1 90\n")
    p = cur.CurrentProfile.from_proteusds_file(f)
    np.testing.assert_allclose(p.velocity([0.0, -5.0, -10.0], 0.0)[:, 0], [10, 5, 0])
    np.testing.assert_allclose(p.velocity([-7.0], 5.0)[0], [0, 1, 0], atol=1e-12)
    np.testing.assert_allclose(p.velocity([0.0], 1.25)[0, 0], 5.0)


def test_ramp_applied_like_wecsim():
    p = cur.CurrentProfile.uniform(2.0)
    u = cur.current_velocity(np.array([-1.0]), 25.0, p, 100.0)
    assert u[0, 0] == pytest.approx(2.0 * 0.5 * (1 + np.cos(np.pi + np.pi * 0.25)))
    p.ramp = False
    assert cur.current_velocity(np.array([-1.0]), 25.0, p, 100.0)[0, 0] == 2.0


# ------------------------------------------------------------------ dispersion
def test_doppler_deep_water_closed_form_and_blocking():
    w = 0.9
    tau = np.array([-0.24, -0.1, 0.0, 0.3, 1.0])
    U = tau * G / w
    k, sig, bl = cur.doppler_wavenumber(np.full(5, w), U)
    k0 = w * w / G
    ana = np.where(tau == 0, 1.0, (np.sqrt(1 + 4 * tau) - 1) ** 2 / (4 * np.where(tau == 0, 1, tau) ** 2))
    np.testing.assert_allclose(k / k0, ana, rtol=1e-12)
    np.testing.assert_allclose(sig, np.sqrt(G * k), rtol=1e-12)
    assert not bl.any()
    kf, _, _ = cur.doppler_wavenumber(np.full(5, w), U, h=1e5)   # numerical root, kh >> 1
    np.testing.assert_allclose(kf, k, rtol=1e-10)
    _, _, b2 = cur.doppler_wavenumber([w, w], np.array([-0.2501, -0.2499]) * G / w)
    assert list(b2) == [True, False]


@pytest.mark.parametrize("h", [5.0, 20.0, 80.0])
def test_doppler_finite_depth(h):
    w = np.linspace(0.3, 3.0, 40)
    k0, _, _ = cur.doppler_wavenumber(w, 0.0, h)
    np.testing.assert_allclose(k0, calc_wave_number(w, h, G, 0), rtol=1e-10)
    for U in (-0.8, 0.6):
        k, sig, bl = cur.doppler_wavenumber(w, U, h)
        ok = ~bl
        np.testing.assert_allclose(sig[ok] ** 2, G * k[ok] * np.tanh(k[ok] * h), rtol=1e-10)
        np.testing.assert_allclose(w[ok], sig[ok] + k[ok] * U, rtol=1e-12)
        assert np.all(np.sign(k[ok] - k0[ok]) == -np.sign(U))   # following: longer, opposing: shorter
        if bl.any():   # blocking boundary: cg(k) = -U at the last unblocked frequency (approx.)
            assert U < 0 and bl[-1] and not bl[0]


def test_reference_current_weighted_vs_exact_linear_shear():
    h, U0 = 20.0, 1.0
    prof = cur.CurrentProfile.linear(U0, 0.0, depth=h)
    w = np.linspace(0.5, 2.2, 12)
    kex = cur.linear_shear_wavenumber(w, U0, U0 / h, h)
    Uw = cur.reference_current(prof, 0.0, h, omega=w, mode="weighted")
    k, _, _ = cur.doppler_wavenumber(w, Uw, h)
    assert np.max(np.abs(k / kex - 1)) < 2e-3
    assert cur.reference_current(prof, 0.0, h, mode="surface") == pytest.approx(1.0)
    assert cur.reference_current(prof, 0.0, h, mode="depthAverage") == pytest.approx(0.5, rel=1e-6)
    assert cur.reference_current(prof, 90.0, h, mode=(2.0, 0.0)) == pytest.approx(0.0, abs=1e-15)


# ------------------------------------------------------------------ waveClass integration
def _regular(U=None, interaction=False, T=8.0, h=30.0, cdir=0.0, **kw):
    wv = waveClass("regular")
    wv.period, wv.height, wv.waterDepth = T, 1.0, h
    if U is not None:
        wv.currentProfile = cur.CurrentProfile.uniform(U, cdir)
    wv.waveCurrentInteraction = interaction
    for k_, v_ in kw.items():
        setattr(wv, k_, v_)
    t = np.arange(0, 40, 0.1)
    wv.setup(np.array([0.1, 3.0]), None, 10.0, 0.1, t.size - 1, t, G, RHO)
    return wv


def test_interaction_off_is_unchanged():
    a, b = _regular(), _regular(U=1.0, interaction=False)
    assert a.wavenumber == b.wavenumber
    assert np.array_equal(a.waveAmpTime, b.waveAmpTime)
    assert b.intrinsicOmega is None


def test_regular_wave_doppler_kinematics():
    U, T, h, A = -1.0, 8.0, 30.0, 0.5
    wv = _regular(U=U, interaction=True)
    w = 2 * np.pi / T
    k, sig, _ = cur.doppler_wavenumber(w, U, h)
    assert wv.wavenumber == pytest.approx(k[0], rel=1e-14)
    assert wv.intrinsicOmega == pytest.approx(sig[0], rel=1e-14)
    assert wv.wavenumberNoCurrent == pytest.approx(calc_wave_number(w, h, G, 0))
    ref = _regular()
    assert np.array_equal(wv.waveAmpTime, ref.waveAmpTime)     # elevation at the origin unchanged
    kind, wave, current = morison_wave_constants(wv)
    assert wave["sigma"] == wv.intrinsicOmega
    z = -4.0
    tt = np.linspace(20, 20 + T, 400, endpoint=False)
    u = np.array([fluid_kinematics(np.array([[0, 0, z]]), t, kind, wave, current, G, 10.0)[0][0] for t in tt])
    ux = u[:, 0] - U
    amp = 2 * np.abs(np.mean(ux * np.exp(-1j * w * tt)))
    kk = k[0]
    assert amp == pytest.approx(A * G * kk / sig[0] * np.cosh(kk * (z + h)) / np.cosh(kk * h), rel=1e-10)


def test_excitation_frequency_option():
    wv = _regular(U=1.0, interaction=True, currentExcitation="intrinsic")
    assert wv.intrinsicOmega < wv.omega
    with pytest.raises(ValueError):
        _regular(U=1.0, interaction=True, currentExcitation="bogus")


def test_irregular_blocking_zeroes_components():
    wv = waveClass("irregular")
    wv.height, wv.period, wv.spectrumType = 2.0, 6.0, "PM"
    wv.bem.option, wv.bem.count = "Traditional", 60
    wv.waterDepth = 50.0
    wv.currentProfile = cur.CurrentProfile.uniform(2.0, 180.0)      # opposing, 2 m/s
    wv.waveCurrentInteraction = True
    t = np.arange(0, 50, 0.1)
    with pytest.warns(UserWarning, match="blocked"):
        wv.setup(np.linspace(0.2, 3.0, 30), None, 10.0, 0.1, t.size - 1, t, G, RHO)
    bl = wv.currentBlocked
    assert bl.any() and not bl.all()
    assert np.all(np.asarray(wv.amplitude)[bl] == 0)
    wb = G / (4 * 2.0)                     # deep-ish water blocking frequency ~ g/(4|U|)
    assert np.all(wv.omega[bl] > 0.95 * wb)


def test_interaction_requires_single_direction():
    wv = waveClass("regular")
    wv.period, wv.height, wv.waterDepth, wv.direction = 8.0, 1.0, 30.0, np.array([0.0, 30.0])
    wv.spread = np.array([0.5, 0.5])
    wv.currentProfile = cur.CurrentProfile.uniform(1.0)
    wv.waveCurrentInteraction = True
    t = np.arange(0, 10, 0.1)
    with pytest.raises(NotImplementedError):
        wv.setup(np.array([0.1, 3.0]), None, 10.0, 0.1, t.size - 1, t, G, RHO)


# ------------------------------------------------------------------ Morison drag in sheared current
@pytest.mark.parametrize("name", ["linear", "power"])
def test_morison_cylinder_sheared_current_vs_analytic(name):
    D, Cd, h, Lc, U0, n = 2.0, 1.0, 40.0, 30.0, 1.5, 300
    if name == "linear":
        prof = cur.CurrentProfile.linear(U0, 0.0, depth=h)
        I = U0 ** 2 * h / 3 * (1 - (1 - Lc / h) ** 3)
    else:
        prof = cur.CurrentProfile.power_law(U0, 0.0, depth=h)
        I = U0 ** 2 * h * 7 / 9 * (1 - (1 - Lc / h) ** (9 / 7))
    dz = Lc / n
    zc = -Lc + dz * (np.arange(n) + 0.5)
    me = dict(rgME=np.c_[np.zeros(n), np.zeros(n), zc], z=np.tile([0, 0, 1.0], (n, 1)),
              cd=np.tile([Cd, Cd, 0.0], (n, 1)), ca=np.zeros((n, 3)), area=np.tile([D * dz, D * dz, 0], (n, 1)),
              VME=np.zeros(n))
    F = morison_force(1, "noWave", 0.0, np.zeros(6), np.zeros(6), np.zeros(6), me, {}, prof, RHO, G, 0.0)
    assert F[0] == pytest.approx(0.5 * RHO * Cd * D * I, rel=2e-5)


# ------------------------------------------------------------------ MoorDyn
_MD = """--------------------- MoorDyn Input File ------------------------------------
test line
----------------------- LINE TYPES ------------------------------------------
TypeName   Diam    Mass/m     EA     BA/-zeta    EI    Cd     Ca    CdAx    CaAx
(name)     (m)     (kg/m)     (N)    (N-s/-)     (N-m^2) (-)  (-)   (-)     (-)
line       0.1     30.0       1e7    -1.0        0     1.2    1.0   0.0     0.0
---------------------------- BODIES -----------------------------------------------------
ID   Attachment  X0     Y0    Z0     r0      p0     y0     Mass  CG*   I*      Volume   CdA*   Ca
(#)     (-)      (m)    (m)   (m)   (deg)   (deg)  (deg)   (kg)  (m)  (kg-m^2)  (m^3)   (m^2)  (-)
1       Coupled   30     0     -5    0        0      0      0.0   0    0         0       0      0
---------------------- POINTS --------------------------------
ID   Attachment   X     Y     Z     Mass  Volume  CdA   CA
(#)   (-)        (m)   (m)   (m)    (kg)  (m^3)  (m^2) (-)
1     Fixed      0     0    -40     0     0      0     0
2     Body1      0     0     0      0     0      0     0
---------------------- LINES --------------------------------------
ID   LineType   AttachA  AttachB  UnstrLen  NumSegs   Outputs
(#)   (name)     (#)      (#)       (m)       (-)      (-)
1     line       1        2         50        16       -
---------------------- OPTIONS -----------------------------------------
0.002    dtM
50       WtrDpth
1025     rho
9.81     g
1        disableOutTime
----------------------- OUTPUTS -----------------------------------------
END
------------------------- need this line --------------------------------------
"""


def test_write_moordyn_current_files(tmp_path):
    src = tmp_path / "lines.txt"
    src.write_text(_MD)
    p = cur.write_moordyn_current(cur.CurrentProfile.step(1.0, 90.0, step_depth=10.0), src, tmp_path / "a", 50.0)
    txt = Path(p).read_text()
    assert "1          Currents" in txt and src.read_text() == _MD     # original untouched
    data = np.loadtxt(tmp_path / "a" / "current_profile.txt", skiprows=3)
    assert np.all(np.diff(data[:, 0]) > 0) and data[0, 0] == -50 and data[-1, 0] == 0
    np.testing.assert_allclose(np.interp(-9.0, data[:, 0], data[:, 2]), 1.0)
    np.testing.assert_allclose(np.interp(-11.0, data[:, 0], data[:, 2]), 0.0, atol=1e-12)
    # ramped -> dynamic table, re-setting the option in place
    p2 = cur.write_moordyn_current(cur.CurrentProfile.uniform(0.5), p, tmp_path / "a", 50.0, t_end=20.0, rampTime=10.0)
    lines = Path(tmp_path / "a" / "current_profile_dynamic.txt").read_text().splitlines()
    z = np.array(lines[4].split(), float)
    rows = np.array([ln.split() for ln in lines[6:]], float)
    assert rows[0, 0] == 0 and rows[-1, 0] > 20.0
    np.testing.assert_allclose(rows[0, 1:1 + z.size], 0.0)
    i = np.argmin(abs(rows[:, 0] - 5.0))
    np.testing.assert_allclose(rows[i, 1], 0.5 * 0.5 * (1 + np.cos(np.pi + np.pi * rows[i, 0] / 10)))
    t2 = Path(p2).read_text()
    assert t2.count("Currents") == 1 and "2          Currents" in t2


def test_moordyn_coupler_line_in_current_vs_shooting(tmp_path):
    md = pytest.importorskip("moordyn")  # noqa: F841
    from wecsim.mooring import make_mooring_models
    from wecsim.objects.mooring import mooringClass
    from wecsim.objects.simulation import simulationClass
    sys.path.insert(0, str(ROOT / "examples" / "validation" / "currents"))
    from cable_shooting import solve_cable

    (tmp_path / "Mooring").mkdir()
    (tmp_path / "Mooring" / "lines.txt").write_text(_MD)
    simu = simulationClass()
    simu.dt, simu.rampTime, simu.endTime, simu.caseDir = 0.5, 10.0, 60.0, str(tmp_path)
    m = mooringClass("mooring1")
    m.moorDyn, m.moorDynInputFile, m.location = 1, "Mooring/lines.txt", np.array([30.0, 0.0, -5.0])
    m.moorDynCurrent = True
    wv = waveClass("noWave")
    wv.waterDepth = 50.0
    wv.currentProfile = cur.CurrentProfile.uniform(1.0, 90.0)
    (mm,) = make_mooring_models([m], simu, wv)
    z = np.zeros(6)
    pose = np.r_[30.0, 0.0, -5.0, 0, 0, 0]
    mm.initialize(0.0, pose)
    assert Path(mm.coupler.path).parent.name == "pywecsim_current"
    for k in range(int(simu.endTime / simu.dt) + 1):
        mm.major_update(k * simu.dt, pose, z)
    F = mm.force(simu.endTime, pose, z)
    mm.finalize()
    A = np.pi * 0.1 ** 2 / 4
    ref = solve_cable((0, 0, -40.0), (30, 0, -5.0), 50.0, (30.0 - RHO * A) * G, 1e7, 0.1, RHO, 1.2, 0.0,
                      lambda zz: np.array([0.0, 1.0, 0.0]))
    T_L = ref["T"][-1]
    # force on the body = -T(L) minus the half-segment end-node weight/drag lumped at the fairlead
    assert F[1] > 100.0                     # the line, swept downstream (+y), pulls the body towards +y
    assert np.linalg.norm(F[:3] + T_L) < 0.01 * np.linalg.norm(T_L)        # measured: 0.13 %
