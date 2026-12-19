"""Body-specific incident waves (bodyClass.setIncidentWave, array.linear.solve_response(incident=...)).

* Feeding each body the incident wave of a uniform wave *as seen at a reference point*, with that
  reference point declared, reproduces the single-global-wave result (spectral waves exactly,
  elevationImport to the IRF discretisation).
* A per-body amplitude scale changes the excitation linearly.
* Independent check (sign, finite-depth wavenumber, heading): a body BEM-solved at an offset point
  r, driven by a wave defined at r, gets the excitation of the same body BEM-solved at the origin
  and driven by that wave there (separate Capytaine runs; h = 25 m, beta = 30 deg).
* Frequency domain: per-device complex incident amplitudes (the same independent check, and
  superposition).
"""
from __future__ import annotations

import os
import warnings

import numpy as np
import pytest

pytest.importorskip("capytaine")
os.environ.setdefault("CAPYTAINE_PROGRESS_BAR", "False")

XB = [(0.0, 0.0), (7.0, 2.5)]       # body centres (x, y)
DEPTH = 25.0


@pytest.fixture(scope="module")
def two_body_h5(tmp_path_factory):
    """Two coarse floating spheres, b2b BEM, with radiation and excitation IRFs."""
    import capytaine as cpt
    from wecsim import bemio
    from wecsim.bem import BodySpec, mesh as M, run_bem, save_wecsim_nc
    cpt.set_logging("ERROR")
    d = tmp_path_factory.mktemp("inc")
    specs = [BodySpec(mesh=M.sphere(1.0, faces_max_radius=0.35), name=f"s{i}", mesh_origin="global",
                      translation=(x, y, 0.0), cg=(x, y, 0.0), symmetry=False)
             for i, (x, y) in enumerate(XB)]
    ds = run_bem(specs, omega=np.linspace(0.3, 3.0, 28), wave_directions=[0.0], water_depth=DEPTH,
                 infinite_frequency=True, n_jobs=1)
    nc = save_wecsim_nc(ds, d / "two.nc")
    hydro = bemio.read_capytaine(str(nc))
    hydro = bemio.radiation_irf(hydro, 25.0)
    hydro = bemio.excitation_irf(hydro, 25.0)
    h5 = d / "two.h5"
    bemio.write_bemio_h5(hydro, h5)
    return str(h5)


def _model(h5, waves, incident=None, end=60.0, dt=0.05):
    from wecsim import bodyClass, ptoClass, simulationClass
    simu = simulationClass()
    simu.startTime, simu.endTime, simu.dt, simu.rampTime = 0.0, end, dt, 10.0
    simu.explorer, simu.verbose, simu.b2b = "off", 0, 1
    simu.cicEndTime = 20.0
    bodies, ptos = [], []
    for j, (x, y) in enumerate(XB):
        b = bodyClass(h5)
        b.mass = "equilibrium"
        b.inertia = [2000.0, 2000.0, 2000.0]
        if incident is not None and incident[j] is not None:
            b.setIncidentWave(*incident[j])
        bodies.append(b)
        p = ptoClass(f"p{j}", "Translational PTO", base="world", follower=j + 1)
        p.location = [x, y, 0.0]
        p.damping = 4000.0
        p.stiffness = 0.0
        ptos.append(p)
    return simu, waves, bodies, ptos


def _run(h5, waves, incident=None, **kw):
    from wecsim.run import wecSim
    simu, waves, bodies, ptos = _model(h5, waves, incident, **kw)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = wecSim(simu, [waves], bodies, None, ptos, None, response=True)
    return out, bodies


def _irregular(phase=None):
    from wecsim import waveClass
    w = waveClass("irregular")
    w.height, w.period, w.spectrumType, w.gamma = 1.0, 5.0, "JS", 3.3
    w.bem.option, w.bem.count, w.bem.range = "Traditional", 40, [0.4, 2.8]
    w.phaseSeed = 3
    if phase is not None:
        w.phase = phase
    return w


def _heave(out):
    return np.column_stack([np.asarray(out.bodies[j].position)[:, 2] for j in range(len(XB))])


def test_irregular_propagated_phases_reproduce_uniform(two_body_h5):
    base_w = _irregular()
    out0, b0 = _run(two_body_h5, base_w)
    ph0, k = np.asarray(base_w.phase), np.asarray(base_w.wavenumber).ravel()
    inc = [(_irregular(ph0 - k[:, None] * x), (x, y)) for (x, y) in XB]   # wave direction 0
    out1, b1 = _run(two_body_h5, _irregular(), inc)
    z0, z1 = _heave(out0), _heave(out1)
    assert np.std(z0) > 1e-3
    np.testing.assert_allclose(z1, z0, rtol=0, atol=1e-10 * np.abs(z0).max())
    # the shift really acts: without the reference point the far body is driven wrongly
    out2, _ = _run(two_body_h5, _irregular(), [None, (_irregular(ph0 - k[:, None] * XB[1][0]), None)])
    assert np.abs(_heave(out2)[:, 1] - z0[:, 1]).max() > 0.1 * np.abs(z0[:, 1]).max()


def _elev_components():
    rng = np.random.default_rng(7)
    w = np.linspace(0.6, 2.4, 25)
    return w, 0.05 * rng.uniform(0.5, 1.0, w.size), rng.uniform(0, 2 * np.pi, w.size)


def _elev_record(x, t, scale=1.0):
    from wecsim.bemio.wavenumber import calc_wave_number
    w, a, ph = _elev_components()
    k = calc_wave_number(w, DEPTH, 9.81)
    eta = scale * np.sum(a[:, None] * np.cos(w[:, None] * t[None, :] + ph[:, None] - k[:, None] * x), 0)
    return np.column_stack([t, eta])


def _elev_wave(x=0.0, scale=1.0, end=60.0):
    from wecsim import waveClass
    w = waveClass("elevationImport")
    w.elevationFile = _elev_record(x, np.arange(0.0, end + 1.0, 0.01), scale)
    return w


def test_elevation_import_reference_origin_reproduces_stored_irf(two_body_h5):
    out0, b0 = _run(two_body_h5, _elev_wave())
    out1, b1 = _run(two_body_h5, _elev_wave(), [(_elev_wave(), (0.0, 0.0)), (_elev_wave(), (0.0, 0.0))])
    for j in range(2):
        f0 = b0[j].hydroForce["hf1"].userDefinedFe
        f1 = b1[j].hydroForce["hf1"].userDefinedFe
        np.testing.assert_allclose(f1, f0, rtol=0, atol=1e-9 * np.abs(f0).max())
    np.testing.assert_allclose(_heave(out1), _heave(out0), rtol=0, atol=1e-9 * np.abs(_heave(out0)).max())


def test_elevation_import_propagated_record_reproduces_uniform(two_body_h5):
    """The record of the uniform wave at each body centre, declared there, gives the excitation of
    the uniform wave to within the IRF method's own discretisation error (IRF truncated at
    +-25 s, band-limited to the BEM range): both are compared with the exact frequency-domain
    excitation of the same wave components."""
    out0, b0 = _run(two_body_h5, _elev_wave())
    inc = [(_elev_wave(x), (x, y)) for (x, y) in XB]
    out1, b1 = _run(two_body_h5, _elev_wave(), inc)
    w, a, ph = _elev_components()
    t = np.arange(0.0, 60.0 + 1e-9, 0.05)
    n = slice(int(25 / 0.05), int(35 / 0.05))       # full IRF support, after the ramp
    for j in range(2):
        hd = b0[j].hydroData[0]
        bw = np.asarray(hd.simulation_parameters.w).ravel()
        ex = hd.hydro_coeffs.excitation
        X = 1000.0 * 9.81 * (np.interp(w, bw, ex.re[2, 0]) + 1j * np.interp(w, bw, ex.im[2, 0]))
        Fex = np.real(np.sum((a * X)[:, None] * np.exp(1j * (w[:, None] * t[None] + ph[:, None])), 0))[n]
        f0 = b0[j].hydroForce["hf1"].userDefinedFe[n, 2]
        f1 = b1[j].hydroForce["hf1"].userDefinedFe[n, 2]
        e0 = np.abs(f0 - Fex).max() / np.abs(Fex).max()
        e1 = np.abs(f1 - Fex).max() / np.abs(Fex).max()
        # the IRF method's own error here (truncation at +-25 s of a band-limited kernel) is 1.6 % for
        # the uniform record; the per-body record must not be worse
        assert e0 < 0.025 and e1 < 0.025, (j, e0, e1)
        assert np.abs(f1 - f0).max() < 0.025 * np.abs(Fex).max()
    z0, z1 = _heave(out0), _heave(out1)
    sel = slice(int(25 / 0.05), int(55 / 0.05))
    assert np.abs(z1[sel] - z0[sel]).max() < 0.035 * np.abs(z0[sel]).max()


def test_per_body_amplitude_scale_is_linear(two_body_h5):
    _, b0 = _run(two_body_h5, _elev_wave(), end=30.0)
    for s in (0.5, 1.7):
        inc = [(_elev_wave(scale=s), None), None]
        _, b1 = _run(two_body_h5, _elev_wave(), inc, end=30.0)
        f0 = b0[0].hydroForce["hf1"].userDefinedFe
        np.testing.assert_allclose(b1[0].hydroForce["hf1"].userDefinedFe, s * f0, rtol=0, atol=1e-12 * np.abs(f0).max())
        np.testing.assert_array_equal(b1[1].hydroForce["hf1"].userDefinedFe, b0[1].hydroForce["hf1"].userDefinedFe)
    # spectral: a per-body wave of 2.5x the height (same phases) gives 2.5x the excitation
    from types import SimpleNamespace
    from wecsim.core.hydro import Excitation
    w0 = _irregular()
    _run(two_body_h5, w0, end=20.0)                  # sets up w0 (its phases are reused)
    w2 = _irregular(np.asarray(w0.phase))
    w2.height = 2.5
    _, bs = _run(two_body_h5, _irregular(), [(w2, (1.0, -2.0)), None], end=20.0)
    w1 = _irregular(np.asarray(w0.phase))
    _, bt = _run(two_body_h5, _irregular(), [(w1, (1.0, -2.0)), None], end=20.0)
    simu = SimpleNamespace(rampTime=0.0)
    e_s, e_t = Excitation(bs[0], [w2], simu), Excitation(bt[0], [w1], simu)
    for t in (3.0, 11.0, 17.5):
        np.testing.assert_allclose(e_s(t), 2.5 * e_t(t), rtol=1e-10, atol=1e-10 * np.abs(e_t(t)).max())


def test_incident_wave_validation(two_body_h5):
    from wecsim import waveClass
    reg = waveClass("regular")
    reg.height, reg.period = 1.0, 6.0
    with pytest.raises(ValueError, match="regular"):
        _run(two_body_h5, reg, [(_irregular(), None), None], end=5.0)
    w = _irregular()
    with pytest.raises(ValueError, match="separate"):
        _run(two_body_h5, w, [(w, None), None], end=5.0)
    w = _irregular()
    with pytest.raises(ValueError, match="own incidentWave"):
        _run(two_body_h5, _irregular(), [(w, None), (w, None)], end=5.0)


# --------------------------------------------------------------------------- independent check
BETA = 30.0
R_OFF = (7.0, 2.5)


@pytest.fixture(scope="module")
def offset_h5(tmp_path_factory):
    """The same sphere BEM-solved twice, separately: at the origin and at ``R_OFF`` (h = 25 m, 30 deg)."""
    import capytaine as cpt
    from wecsim import bemio
    from wecsim.bem import BodySpec, mesh as M, run_bem, save_wecsim_nc
    cpt.set_logging("ERROR")
    d = tmp_path_factory.mktemp("off")
    out = []
    for tag, (x, y) in (("o", (0.0, 0.0)), ("r", R_OFF)):
        spec = BodySpec(mesh=M.sphere(1.0, faces_max_radius=0.35), name="s", mesh_origin="global",
                        translation=(x, y, 0.0), cg=(x, y, 0.0), symmetry=False)
        ds = run_bem([spec], omega=np.linspace(0.3, 3.0, 28), wave_directions=[BETA], water_depth=DEPTH, n_jobs=1)
        h = bemio.read_capytaine(str(save_wecsim_nc(ds, d / f"{tag}.nc")))
        h = bemio.excitation_irf(bemio.radiation_irf(h, 25.0), 25.0)
        bemio.write_bemio_h5(h, d / f"{tag}.h5")
        out.append(str(d / f"{tag}.h5"))
    return out


def _offset_wave(kind):
    from wecsim import waveClass
    w = waveClass(kind)
    w.direction = BETA
    if kind == "irregular":                 # long waves (Tp 10 s, kh ~ 1.3 at the peak): finite depth matters
        w.height, w.period, w.spectrumType, w.gamma = 1.0, 10.0, "JS", 3.3
        w.bem.option, w.bem.count, w.bem.range = "Traditional", 40, [0.4, 2.8]
        w.phaseSeed = 3
    else:
        t = np.arange(0.0, 41.0, 0.01)
        w.elevationFile = _elev_record(0.0, t)
    return w


def _offset_excitation(h5, kind, reference):
    """Excitation force history (t = 0...40 s) of the single sphere in ``h5`` with the wave of
    ``kind`` defined at ``reference`` (None: the global wave, defined at the origin)."""
    from types import SimpleNamespace
    from wecsim import bodyClass, simulationClass
    from wecsim.core.hydro import Excitation
    from wecsim.run import initialize
    simu = simulationClass()
    simu.startTime, simu.endTime, simu.dt, simu.rampTime = 0.0, 40.0, 0.05, 0.0
    simu.explorer, simu.verbose, simu.cicEndTime = "off", 0, 20.0
    b = bodyClass(h5)
    b.mass, b.inertia = "equilibrium", [1e3, 1e3, 1e3]
    w = _offset_wave(kind)
    if reference is not None:
        w = b.setIncidentWave(_offset_wave(kind), reference).incidentWave
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        initialize(simu, [_offset_wave(kind) if reference is not None else w], b)
    if kind == "elevationImport":
        return b.hydroForce["hf1"].userDefinedFe
    e = Excitation(b, [w], SimpleNamespace(rampTime=0.0))
    return np.array([e(t) for t in np.arange(0.0, 40.0, 0.37)])


@pytest.mark.parametrize("kind", ["irregular", "elevationImport"])
def test_offset_body_matches_origin_body(offset_h5, kind):
    """Independent of the code's phase convention: two separate BEM solutions.  A wrong sign, a
    deep-water wavenumber (kh ~ 0.9 at 0.6 rad/s here) or a missing heading projection fails."""
    h_o, h_r = offset_h5
    F0 = _offset_excitation(h_o, kind, None)
    Fr = _offset_excitation(h_r, kind, R_OFF)
    scale = np.abs(F0).max(0)
    err = np.abs(Fr - F0).max(0) / scale
    assert err.max() < 1e-3, err            # measured: 2e-5 ... 1.1e-4 (BEM mesh translation)
    # controls: the same comparison without re-referencing, and with the deep-water wavenumber
    Fn = _offset_excitation(h_r, kind, (0.0, 0.0))
    assert (np.abs(Fn - F0).max(0) / scale).min() > 0.5
    from wecsim.objects import body as B
    orig = B.bodyClass._referencePhase

    def deep(k, direction_deg, ref):        # k -> omega^2/g, from the finite-depth k
        k = np.atleast_1d(np.asarray(k, float))
        return orig(k * np.tanh(k * DEPTH), direction_deg, ref)
    try:
        B.bodyClass._referencePhase = staticmethod(deep)
        Fd = _offset_excitation(h_r, kind, R_OFF)
    finally:
        B.bodyClass._referencePhase = staticmethod(orig)
    assert (np.abs(Fd - F0).max(0) / scale).max() > 10 * err.max()


def test_recomputed_excitation_irf(offset_h5):
    """The re-referenced excitation IRF directly (no time-domain convolution): the origin body's
    kernel equals the offset body's kernel re-referenced to its position, and reference (0, 0)
    reproduces the stored kernel exactly."""
    from wecsim import bodyClass
    from wecsim.bemio.h5io import read_bemio_h5

    def kernel(h5, ref, deep=0):
        b = bodyClass(h5)
        b.number = 1
        b.loadHydroData(read_bemio_h5(h5, 1, 0), 1)
        K = b._shiftedExcitationIRF(1, ref, BETA, 1000.0, 9.81, DEPTH, deep)[:, 0, :]
        return K, np.asarray(b._hd(1).hydro_coeffs.excitation.impulse_response_fun.f, float)[:, 0, :] * 1000.0 * 9.81

    h_o, h_r = offset_h5
    K0, stored = kernel(h_o, (0.0, 0.0))
    np.testing.assert_allclose(K0, stored, rtol=0, atol=1e-12 * np.abs(stored).max())
    Kr, _ = kernel(h_r, R_OFF)
    err = np.abs(Kr - K0).max(1) / np.abs(K0).max(1)
    assert err.max() < 1e-3, err                     # measured: <= 1.7e-4
    Kd, _ = kernel(h_r, R_OFF, deep=1)                # deep-water k at h = 25 m
    assert (np.abs(Kd - K0).max(1) / np.abs(K0).max(1)).max() > 10 * err.max()


# --------------------------------------------------------------------------- frequency domain
@pytest.fixture(scope="module")
def two_spheres_fd():
    from wecsim.array import linear as L
    arr = L.ArrayBEM(L.sphere_device(1.0, resolution=(10, 20), pto_damping=3000.0), [[0.0, 0.0], [4.0, 3.0]],
                     [1.6, 2.4], [0.0, 30.0], water_depth=DEPTH)
    arr.solve(n_jobs=1)
    return arr


def test_fd_offset_device_matches_origin_device():
    """Independent check of the FD re-referencing: one device solved at the origin and, separately,
    at an offset point; driven by unit amplitude at its own position the offset device must move
    like the origin device in the uniform wave (finite depth, 30 deg)."""
    from wecsim.array import linear as L
    dev = L.sphere_device(1.0, resolution=(10, 20), pto_damping=3000.0)
    a0 = L.ArrayBEM(dev, [[0.0, 0.0]], [0.8, 1.6, 2.4], [BETA], water_depth=DEPTH)
    a0.solve(n_jobs=1)
    ar = L.ArrayBEM(dev, [list(R_OFF)], [0.8, 1.6, 2.4], [BETA], water_depth=DEPTH)
    ar._templates = a0._templates
    ar.solve(n_jobs=1)
    x0 = L.solve_response(a0).xi.values
    xr = L.solve_response(ar, incident=np.ones(1)).xi.values
    np.testing.assert_allclose(xr, x0, rtol=1e-3, atol=1e-3 * np.abs(x0).max())
    assert np.abs(L.solve_response(ar).xi.values - x0).max() > 0.3 * np.abs(x0).max()   # control
    with pytest.raises(ValueError):
        L.wave_field(L.solve_response(ar, incident=np.ones(1)), None)
    # uniform amplitudes reproduce the default response
    r0 = L.solve_response(ar)
    r1 = L.solve_response(ar, incident=L.device_incident_phase(ar))
    np.testing.assert_allclose(r1.xi.values, r0.xi.values, rtol=1e-12, atol=1e-14 * np.abs(r0.xi.values).max())


def test_fd_per_device_amplitude_is_linear(two_spheres_fd):
    from wecsim.array import linear as L
    arr = two_spheres_fd
    E = L.device_incident_phase(arr)
    a = np.array([1.0, 0.0])
    b = np.array([0.0, 1.0])
    ra = L.solve_response(arr, incident=E * a)
    rb = L.solve_response(arr, incident=E * b)
    r0 = L.solve_response(arr)
    np.testing.assert_allclose(ra.xi.values + rb.xi.values, r0.xi.values, rtol=1e-10,
                               atol=1e-13 * np.abs(r0.xi.values).max())
    s = np.array([1.0, 1.3 * np.exp(0.4j)])
    rs = L.solve_response(arr, incident=E * s)
    np.testing.assert_allclose(rs.xi.values, ra.xi.values + s[1] * rb.xi.values, rtol=1e-10,
                               atol=1e-13 * np.abs(r0.xi.values).max())
