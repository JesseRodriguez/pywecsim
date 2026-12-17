"""Linear potential-flow array truth (wecsim.array.linear): theory limits, energy balance,
free-surface conventions, array symmetry / q-factor."""
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("capytaine")
from scipy.special import h1vp, hankel1, jv, jvp  # noqa: E402

from wecsim.array import linear as L  # noqa: E402

RHO, G = 1000.0, 9.81


def _optimal_controls(arr):
    """Complex-conjugate control (per frequency) for a single heaving body."""
    ds = arr.data
    M, K = arr.local_mass_stiffness()
    A = ds.added_mass.values[:, 0, 0]
    B = ds.radiation_damping.values[:, 0, 0]
    w = ds.omega.values
    return B[:, None, None], (w ** 2 * (M[0, 0] + A) - K[0, 0])[:, None, None]


@pytest.fixture(scope="module")
def sphere1():
    arr = L.ArrayBEM(L.sphere_device(1.0, resolution=(30, 60)), [[0.0, 0.0]], [1.8, 2.6, 3.4],
                     [0.0, 40.0])
    arr.solve(n_jobs=1)
    return arr


def test_capture_width_limit_heaving_sphere(sphere1):
    """(a) optimal (complex-conjugate) control: capture width -> lambda/2pi (axisymmetric heave)."""
    Bopt, Kopt = _optimal_controls(sphere1)
    r = L.solve_response(sphere1, pto_damping=Bopt, pto_stiffness=Kopt)
    lam = 2 * np.pi / r.wavenumber.values
    ratio = r.capture_width.values[:, :, 0] / (lam / (2 * np.pi))[:, None]
    np.testing.assert_allclose(ratio, 1.0, atol=0.04)
    # independent of the heading (axisymmetric body)
    np.testing.assert_allclose(ratio[:, 0], ratio[:, 1], rtol=1e-4)
    assert r.power.values.min() > 0


def test_energy_balance_single(sphere1):
    """(b) PTO power = far-field energy flux deficit (Kochin / optical theorem)."""
    Bopt, Kopt = _optimal_controls(sphere1)
    for kw in ({"pto_damping": Bopt, "pto_stiffness": Kopt}, {"pto_damping": np.array([[4000.0]])},
               {"pto_damping": np.array([[2000.0]]), "viscous_damping": np.array([[1500.0]])}):
        r = L.solve_response(sphere1, **kw)
        eb = L.energy_balance(sphere1, r)
        # O(panel size) BEM discretisation: 2.7% / 1.8% / 1.4% for 400 / 900 / 1600 panels
        assert np.all(np.abs(eb.rel_error.values) < 0.03), eb.rel_error.values
        np.testing.assert_allclose(eb.P_radiated_far_field, eb.P_radiated_bem, rtol=0.025)
    # fixed (no PTO, motions zero with huge stiffness): scattered energy balances the cross term
    r = L.solve_response(sphere1, pto_stiffness=np.array([[1e12]]))
    eb = L.energy_balance(sphere1, r)
    assert np.all(np.abs(eb.P_far_field.values) < 0.025 * eb.P_scattered.values)


@pytest.mark.parametrize("method", ["direct", "indirect"])
def test_energy_balance_finite_depth_two_bodies(method):
    arr = L.ArrayBEM(L.sphere_device(1.0, resolution=(24, 48), pto_damping=3000.0), [[0, 0], [4.0, 3.0]],
                     [1.0, 2.0], [20.0], water_depth=6.0, method=method)
    arr.solve(n_jobs=1)
    r = L.solve_response(arr)
    eb = L.energy_balance(arr, r)
    assert np.all(np.abs(eb.rel_error.values) < 0.04), eb.rel_error.values


@pytest.fixture(scope="module")
def bottom_cylinder():
    h = 3.0
    dev = L.cylinder_device(1.0, water_depth=h, resolution=(3, 32, 10))
    arr = L.ArrayBEM(dev, [[0.0, 0.0]], [2.0, 3.5], [0.0], water_depth=h)
    arr.solve(n_jobs=1)
    return arr


def _maccamy_fuchs(k, a, x, y, nmax=40):
    r, t = np.hypot(x, y), np.arctan2(y, x)
    return sum((1 if m == 0 else 2) * 1j ** m * (jv(m, k * r) - jvp(m, k * a) / h1vp(m, k * a) * hankel1(m, k * r))
               * np.cos(m * t) for m in range(nmax))


def test_free_surface_convention_maccamy_fuchs(bottom_cylinder):
    """(c) eta_I + eta_D around a bottom-mounted cylinder vs the MacCamy-Fuchs series (exp(-i w t))."""
    arr = bottom_cylinder
    th = np.linspace(0, np.pi, 7)
    R, T = np.meshgrid([1.3, 2.0, 4.0, 7.0], th)
    pts = np.column_stack([(R * np.cos(T)).ravel(), (R * np.sin(T)).ravel()])
    fs = arr.free_surface_transfer(pts)
    # incident wave agrees with capytaine's own Airy-wave helper
    import capytaine as cpt
    from capytaine.bem.airy_waves import airy_waves_free_surface_elevation
    for i, w in enumerate(fs.omega.values):
        pb = cpt.DiffractionProblem(body=arr.body, omega=float(w), wave_direction=0.0, water_depth=arr.water_depth)
        np.testing.assert_allclose(fs.eta_incident.values[i, 0], airy_waves_free_surface_elevation(pts, pb),
                                   atol=1e-10)
        eta = fs.eta_incident.values[i, 0] + fs.eta_diffraction.values[i, 0]
        ref = _maccamy_fuchs(float(arr.data.wavenumber[i]), 1.0, pts[:, 0], pts[:, 1])
        assert np.max(np.abs(eta - ref)) < 0.03 * np.max(np.abs(ref))
        assert np.max(np.abs(eta - np.conj(ref))) > 0.2  # the opposite time convention fails


def test_diffraction_lee_reduction_and_upwave_standing_wave(bottom_cylinder):
    arr = bottom_cylinder
    x_up = -np.linspace(1.2, 8.0, 120)
    pts = np.column_stack([np.r_[x_up, [1.3, 1.6]], np.zeros(122)])
    fs = arr.free_surface_transfer(pts)
    i = 1  # ka ~ 1.7
    eta = np.abs(fs.eta_incident.values[i, 0] + fs.eta_diffraction.values[i, 0])
    up, lee = eta[:120], eta[120:]
    assert np.all(lee < 0.92)                      # shadow zone (MacCamy-Fuchs: ~0.86-0.88)
    assert up.max() > 1.2 and up.min() < 0.85      # partial standing wave upwave
    # modulation wavelength ~ lambda/2
    k = float(arr.data.wavenumber[i])
    mx = np.nonzero((up[1:-1] > up[:-2]) & (up[1:-1] > up[2:]))[0]
    spacing = np.median(np.diff(x_up[mx + 1]))
    assert abs(abs(spacing) - np.pi / k) < 0.15 * np.pi / k


def test_radiated_wave_outgoing_and_amplitude(sphere1):
    """(c) radiation field: phase increases as +k r (outgoing, exp(i(kr - wt))) and its far-field amplitude
    carries the radiated power 0.5 w^2 B |xi|^2 (unit-displacement convention; no extra -i w factor)."""
    ds = sphere1.data
    r = np.linspace(40.0, 48.0, 81)
    pts = np.column_stack([r * np.cos(0.3), r * np.sin(0.3)])
    fs = sphere1.free_surface_transfer(pts)
    for i, w in enumerate(ds.omega.values):
        e = fs.eta_radiation.values[i, 0]
        k = float(ds.wavenumber[i])
        dphase = np.gradient(np.unwrap(np.angle(e)), r)
        np.testing.assert_allclose(dphase.mean(), k, rtol=0.01)
        B = float(ds.radiation_damping.values[i, 0, 0])
        cg = G / (2 * w)
        amp_theory = np.sqrt(w ** 2 * B / (2 * np.pi * r * RHO * G * cg))
        np.testing.assert_allclose(np.abs(e), amp_theory, rtol=0.02)


def test_disturbance_far_field_tends_to_one(sphere1):
    arr = L.ArrayBEM(sphere1.device, [[0.0, 0.0]], sphere1.omega, np.arange(-60, 61, 30.0))
    arr._templates = sphere1._templates
    arr.solve(n_jobs=1)
    r = L.solve_response(arr, pto_damping=4000.0 * np.ones((1, 1)), pto_stiffness=np.zeros((1, 1)))
    spec = L.directional_spectrum(arr.omega, arr.wave_directions, Hs=1.0, Tp=2 * np.pi / 2.6, spreading=2)
    assert abs(float(spec.sum()) - spec.attrs["m0"]) < 1e-12
    np.testing.assert_allclose(spec.sum("omega").values / float(spec.sum()), np.array([0.125, 0.75, 1, 0.75, 0.125]) / 2.75)
    pts = np.array([[3.0, 0.0], [250.0, 0.0], [0.0, 250.0], [-250.0, 0.0]])
    fld = L.wave_field(r, arr.free_surface_transfer(pts))
    kd = L.disturbance_coefficient(fld, spec).values
    assert kd[0] < 0.97                            # just behind the device
    assert np.all(np.abs(kd[1:] - 1) < 0.01), kd
    assert np.all(np.isfinite(L.eta_power_transfer(fld).values))
    # points inside the waterplane are masked
    fs_in = arr.free_surface_transfer(np.array([[0.2, 0.1]]))
    assert np.isnan(fs_in.eta_diffraction.values).all()


@pytest.fixture(scope="module")
def two_sphere_setup():
    dev = L.sphere_device(1.0, resolution=(16, 32), pto_damping=3500.0)
    w = np.array([2.2, 2.8, 3.4])
    dirs = [-30.0, 0.0, 30.0]
    iso = L.ArrayBEM(dev, [[0, 0]], w, dirs)
    iso.solve(n_jobs=1)
    return dev, w, dirs, iso


def test_two_device_symmetry(two_sphere_setup):
    dev, w, dirs, iso = two_sphere_setup
    pos = np.array([[0.0, 0.0], [3.0, 4.0]])
    a1 = L.ArrayBEM(dev, pos, w, dirs)
    a1._templates = iso._templates
    a1.solve(n_jobs=1)
    a2 = L.ArrayBEM(dev, pos[::-1], w, dirs)
    a2._templates = iso._templates
    a2.solve(n_jobs=1)
    p1 = L.solve_response(a1).power.values
    p2 = L.solve_response(a2).power.values
    np.testing.assert_allclose(p1.sum(-1), p2.sum(-1), rtol=1e-6)
    np.testing.assert_allclose(p1, p2[..., ::-1], rtol=1e-6)
    spec = L.directional_spectrum(w, a1.wave_directions, Hs=1.0, Tp=2.3, spreading=2)
    q, Pd, Pi = L.q_factor(L.solve_response(a1), L.solve_response(iso), spec)
    assert q > 0 and abs(q - 1) > 1e-3   # interactions matter at close spacing


def test_q_factor_large_separation(two_sphere_setup):
    dev, w, dirs, iso = two_sphere_setup
    a = L.ArrayBEM(dev, [[0.0, -150.0], [0.0, 150.0]], w, dirs)
    a._templates = iso._templates
    a.solve(n_jobs=1, check_wavelength=False)
    spec = L.directional_spectrum(w, a.wave_directions, Hs=1.0, Tp=2.3, spreading=2)
    q, Pd, Pi = L.q_factor(L.solve_response(a), L.solve_response(iso), spec)
    assert abs(q - 1) < 0.02, q
    np.testing.assert_allclose(Pd.values, Pi, rtol=0.03)


def test_cache_roundtrip(tmp_path, two_sphere_setup):
    dev, w, dirs, iso = two_sphere_setup
    f = tmp_path / "arr.nc"
    a = L.ArrayBEM(dev, [[0.0, 0.0], [5.0, 0.0]], w[:1], [0.0])
    a._templates = iso._templates
    a.solve(cache=f, n_jobs=1)
    b = L.ArrayBEM(dev, [[0.0, 0.0], [5.0, 0.0]], w[:1], [0.0])
    b._templates = iso._templates
    b.solve(cache=f)
    assert b.data.attrs["config_hash"] == a.data.attrs["config_hash"]
    pts = np.array([[10.0, 3.0], [-4.0, 2.0]])
    np.testing.assert_allclose(b.free_surface_transfer(pts).eta_radiation, a.free_surface_transfer(pts).eta_radiation)
    np.testing.assert_allclose(L.solve_response(b).xi, L.solve_response(a).xi)


RM3_GEOM = Path(__file__).resolve().parents[2] / "ref" / "WEC-Sim" / "examples" / "RM3" / "geometry"


@pytest.mark.slow
def test_rm3_two_device_energy_balance():
    if not RM3_GEOM.exists():
        pytest.skip("WEC-Sim RM3 geometry not available")
    dev = L.rm3_device(RM3_GEOM)
    arr = L.ArrayBEM(dev, [[0, 0], [0, 100.0]], [0.4, 0.6, 0.9], [0.0, 30.0], water_depth=65.0)
    arr.solve(check_wavelength=False)
    r = L.solve_response(arr)
    assert np.all(r.power.values > 0)
    eb = L.energy_balance(arr, r)
    assert np.all(np.abs(eb.rel_error.values) < 0.02), eb.rel_error.values
    # (the 0.1 m thin heave plate needs the direct method: the indirect (source) formulation
    # violates the energy balance by tens of % at low frequency)
    iso = arr.isolated()
    iso.solve(check_wavelength=False)
    assert abs(float(L.solve_response(iso).power.values[1, 0, 0]) / float(r.power.values[1, 0].mean()) - 1) < 0.3


def test_finite_depth_field_expansions_match_bem_green_function():
    """Cylindrical-harmonic / panel-wise eigen-expansion field == solver Green function (finite depth)."""
    arr = L.ArrayBEM(L.sphere_device(1.0, resolution=(16, 32)), [[0, 0], [6.0, 3.0]], [0.8, 2.0], [0.0, 40.0],
                     water_depth=5.0)
    arr.solve(n_jobs=1)
    rng = np.random.default_rng(0)
    pts = rng.uniform(-10, 30, (300, 2))
    fe = arr.free_surface_transfer(pts, field_method="eigen")
    fb = arr.free_surface_transfer(pts, field_method="bem")
    for v in ("eta_diffraction", "eta_radiation"):
        err = np.nanmax(np.abs(fe[v].values - fb[v].values)) / np.nanmax(np.abs(fb[v].values))
        assert err < 0.01, (v, err)


def test_device_orientation_flipped_hinge():
    """``orientations``: a hinged float rotated by 180 deg in head seas equals the unrotated float in
    following seas (excitation, radiation), and the free-surface field rotates with it."""
    from wecsim.bem import BodySpec
    import capytaine as cpt
    mesh = cpt.mesh_sphere(radius=0.5, center=(0.0, 0.0, 0.0), resolution=(10, 20)).immersed_part()
    dev = L.DeviceSpec([BodySpec(mesh=mesh, name="f", dofs=["Pitch"], rotation_center=(1.5, 0.0, 0.8),
                                 cg=(0.0, 0.0, -0.2), mass=100.0, inertia=np.array([[300.0]]), lid=False)])
    w = [1.5, 2.5]
    flipped = L.ArrayBEM(dev, [[0.0, 0.0]], w, [0.0], orientations=[180.0], lid=False)
    plain = L.ArrayBEM(dev, [[0.0, 0.0]], w, [180.0], lid=False)
    a, b = flipped.solve(n_jobs=1), plain.solve(n_jobs=1)
    np.testing.assert_allclose(a.added_mass.values, b.added_mass.values, rtol=1e-6)
    np.testing.assert_allclose(a.radiation_damping.values, b.radiation_damping.values, rtol=1e-6)
    np.testing.assert_allclose(a.excitation_force.values, b.excitation_force.values, rtol=1e-6)
    assert flipped.config_hash() != L.ArrayBEM(dev, [[0.0, 0.0]], w, [0.0], lid=False).config_hash()
    pts = np.array([[3.0, 1.0], [-2.5, -2.0]])
    fa = flipped.free_surface_transfer(pts)
    fb = plain.free_surface_transfer(-pts)       # rotate the points with the device
    np.testing.assert_allclose(fa.eta_radiation.values, fb.eta_radiation.values, rtol=1e-6, atol=1e-10)
    assert flipped.isolated(0).orientations[0] == 180.0


def test_device_orientation_two_devices_finite_depth_mirror():
    """Two copies of a non-axisymmetric, off-centre hinged body at headings 0 and 180 in finite depth:
    the layout is its own mirror image (x -> -x), so head-sea and following-sea results swap between
    the devices; the eigen-expansion field equals the solver Green-function field."""
    from wecsim.bem import BodySpec
    import capytaine as cpt
    box = cpt.mesh_parallelepiped(size=(0.8, 0.5, 0.6), center=(0.35, 0.0, -0.3), resolution=(6, 4, 4),
                                  name="box").immersed_part()
    dev = L.DeviceSpec([BodySpec(mesh=box, name="f", dofs=["Pitch"], rotation_center=(1.2, 0.0, 0.5),
                                 cg=(0.35, 0.0, -0.3), mass=100.0, inertia=np.array([[200.0]]), lid=False)])
    arr = L.ArrayBEM(dev, [[-2.0, 0.0], [2.0, 0.0]], [1.6, 2.4], [0.0, 180.0], water_depth=3.0,
                     orientations=[0.0, 180.0], lid=False)
    ds = arr.solve(n_jobs=1)
    F = ds.excitation_force.transpose("omega", "wave_direction", "influenced_dof").values
    A = ds.added_mass.transpose("omega", "radiating_dof", "influenced_dof").values
    np.testing.assert_allclose(F[:, 0, 0], F[:, 1, 1], rtol=1e-5)
    np.testing.assert_allclose(F[:, 0, 1], F[:, 1, 0], rtol=1e-5)
    np.testing.assert_allclose(A[:, 0, 0], A[:, 1, 1], rtol=1e-5)
    np.testing.assert_allclose(A[:, 0, 1], A[:, 1, 0], rtol=1e-5)
    pts = np.array([[0.0, 1.5], [3.5, -2.0], [-6.0, 4.0], [8.0, 1.0]])
    fe = arr.free_surface_transfer(pts, field_method="eigen")
    fb = arr.free_surface_transfer(pts, field_method="bem")
    for v in ("eta_diffraction", "eta_radiation"):
        err = np.nanmax(np.abs(fe[v].values - fb[v].values)) / np.nanmax(np.abs(fb[v].values))
        assert err < 0.02, (v, err)      # the tabulated finite-depth Green function is good to ~1 %
    fm = arr.free_surface_transfer(pts * np.array([-1.0, 1.0]), field_method="eigen")
    np.testing.assert_allclose(fe.eta_diffraction.values[:, 0], fm.eta_diffraction.values[:, 1], rtol=1e-4, atol=1e-8)
    np.testing.assert_allclose(fe.eta_radiation.values[:, 0], fm.eta_radiation.values[:, 1], rtol=1e-4, atol=1e-8)
    with pytest.raises(ValueError):
        arr.isolated()
    assert arr.isolated(1).orientations[0] == 180.0
