"""wecsim.array.framework: row-by-row WEC/SWAN coupling (Zou et al. 2024 models)."""
from pathlib import Path

import numpy as np
import pytest

from wecsim.array import spectral as sp
from wecsim.array.framework import (ArrayStudy, Device, DeviceRun, DirectionalSpectrum,
                                    make_multidirectional_h5, pm_spectrum, power_quality)
from wecsim.array.swan import SwanSpectralGrid, find_swan

try:
    find_swan()
    HAVE_SWAN = True
except FileNotFoundError:
    HAVE_SWAN = False
needs_swan = pytest.mark.skipif(not HAVE_SWAN, reason="SWAN executable not available")
H5 = Path(__file__).resolve().parents[2] / "ref/WEC-Sim/examples/RM3/hydroData/rm3.h5"


def test_directional_spectrum_parametric_and_mat(tmp_path):
    d = DirectionalSpectrum.parametric(2.0, 9.0, 30.0, 2.0, f=np.linspace(0.01, 1.0, 2000),
                                       theta=np.arange(-177.5, 180, 5.0))
    assert d.hs == pytest.approx(2.0, rel=0.01)
    assert d.mean_direction == pytest.approx(30.0, abs=0.5)
    r = d.resample(theta=np.arange(2.5, 360, 5.0))
    assert r.hs == pytest.approx(d.hs, rel=1e-3)
    import scipy.io as sio
    p = d.write_fulldir_mat(tmp_path / "s.mat")
    m = sio.loadmat(p)
    assert np.allclose(np.trapezoid(m["spread"] * 0 + m["spread"], dx=np.deg2rad(5.0), axis=1)[m["spectrum"].ravel() > 1e-6], 1.0, atol=0.03)


def test_power_quality_metrics():
    t = np.linspace(0, 100, 10001)
    P = 100 + 50 * np.sin(2 * np.pi * 0.1 * t)
    q = power_quality(t, P)
    assert q["mean"] == pytest.approx(100, rel=1e-3)
    assert q["P2A"] == pytest.approx(1.5, rel=1e-3)
    assert q["CoV"] == pytest.approx(50 / np.sqrt(2) / 100, rel=1e-3)
    assert q["APG"] == pytest.approx(50 * 2 * np.pi * 0.1 * 2 / np.pi, rel=1e-2)


class _SyntheticDevice(Device):
    """Absorbs a fixed fraction of the incident flux crossing its width in each frequency bin
    (no time-domain simulation) -- isolates the coupling logic."""

    def __init__(self, frac, width, fc):
        super().__init__(builder=None, width=width, name="syn")
        self.frac, self.fc = frac, fc

    def simulate(self, spectrum, position=(0.0, 0.0), base_phase=None, depth=np.inf, g=9.81,
                 workdir=None, quantiles=None, phase=None):
        J = spectrum.flux(self.fc, depth)
        Jn = (J * np.clip(np.cos(np.deg2rad(spectrum.theta)), 0, None)[None, :]).sum(axis=1)
        P = self.frac * Jn * self.width
        icp = sp.InterceptedPower(f=self.fc.copy(), components={"pto": P}, mean={"pto": float(P.sum())})
        t = np.linspace(0, 10, 11)
        return DeviceRun(tuple(position), spectrum, None, icp, t, np.full(t.size, P.sum()),
                         np.ones(t.size, bool), rho=1025.0)


@needs_swan
def test_row_by_row_coupling_with_synthetic_devices(tmp_path):
    spg = SwanSpectralGrid(0.04, 0.4, 24, 36)
    dev = _SyntheticDevice(0.5, 40.0, spg.frequencies)
    dev.analysis_time = 300.0
    pos = [[300.0, 500.0], [300.0, 700.0], [420.0, 500.0]]          # 2 rows; device 2 behind 0
    st = ArrayStudy(dev, pos, hs=2.0, tp=9.0, depth=200.0, spectral=spg, dx=20.0,
                    workdir=tmp_path, verbose=False)
    assert st.rows == [[0, 1], [2]]
    hi = st.run_high()
    # the first row sees the undisturbed sea, the device behind the first row a reduced one
    assert hi.spectra[0].hs == pytest.approx(hi.spectra[1].hs, rel=0.01)
    assert hi.spectra[2].hs < 0.97 * hi.spectra[0].hs
    p0 = hi.runs[0].intercepted.total_mean
    assert hi.runs[2].intercepted.total_mean < p0
    # energy-conserving: Kt removes (1-Kt^2) of the normal flux = the intercepted power
    assert np.nanmax(hi.disturbance()[2]) > 5
    mid = st.run_mid()
    # attenuation-only: device 2 sees (1 - frac) of the energy in the bins its leader absorbed
    assert mid.spectra[2].hs < hi.spectra[2].hs            # no recovery -> larger deficit
    low = st.run_low()
    assert np.allclose(low.device_power, low.device_power[0], rtol=0.02)
    assert st.q_factor(hi) < 1 and st.q_factor(mid) < st.q_factor(hi)


@needs_swan
@pytest.mark.slow
@pytest.mark.skipif(not H5.exists(), reason="WEC-Sim reference data not available")
def test_rm3_pair_high_fidelity(tmp_path):
    from wecsim import bodyClass, constraintClass, ptoClass, simulationClass

    h5 = str(make_multidirectional_h5(H5, tmp_path / "rm3_md.h5"))

    def builder(waves):
        simu = simulationClass(); simu.verbose = 0
        body = [bodyClass(h5), bodyClass(h5)]
        body[0].mass = "equilibrium"; body[0].inertia = [20907301, 21306090.66, 37085481.11]
        body[1].mass = "equilibrium"; body[1].inertia = [94419614.57, 94407091.24, 28542224.82]
        c = constraintClass("Constraint1", "Floating (3DOF)", "world", 2); c.location = [0, 0, 0]
        p = ptoClass("PTO1", "Translational PTO", 2, 1); p.location = [0, 0, 0]; p.damping = 1.2e6
        return dict(simu=simu, body=body, constraint=[c], pto=[p])

    dev = Device(builder, width=20.0, name="rm3", ramp_time=50.0, analysis_time=300.0)
    st = ArrayStudy(dev, [[200.0, 500.0], [280.0, 500.0]], hs=2.5, tp=8.0, depth=200.0,
                    spectral=SwanSpectralGrid(0.04, 0.4, 24, 36), dx=10.0, workdir=tmp_path,
                    verbose=False)
    hi = st.run_high()
    assert hi.spectra[1].hs < hi.spectra[0].hs
    r0 = hi.runs[0]
    # intercepted power spectrum is consistent with the mean absorbed power
    assert r0.intercepted.total.sum() == pytest.approx(r0.intercepted.total_mean, rel=1e-9)
    assert r0.intercepted.total_mean == pytest.approx(r0.mean_power, rel=1e-6)
    assert 0 <= hi.kt[0].min() and hi.kt[0].max() <= 1


def test_fulldir_fluid_kinematics_consistent_with_elevation(tmp_path):
    """Panel drag in full directional seas: kinematics use sqrt(A dw dTheta) like the elevation."""
    from wecsim.core.advanced import fluid_kinematics, morison_wave_constants
    d = DirectionalSpectrum.parametric(2.0, 9.0, 20.0, 2.0, f=np.arange(10, 150) / 300.0,
                                       theta=np.arange(-67.5, 110, 5.0))
    w = d.to_waves(tmp_path / "s.mat")
    w.phaseSeed = 1                       # deterministic phases (phaseSeed 0 = arbitrary random)
    t = np.arange(0, 300, 0.5)
    w.setup(np.linspace(0.02, 5.2, 260), np.inf, 0.0, 0.5, len(t) - 1, t, 9.81, 1025.0)
    kind, wave, cur = morison_wave_constants(w)
    assert kind == "fullDir"
    eta = np.array([fluid_kinematics(np.zeros((1, 3)), ti, kind, wave, cur, 9.81, 0.0)[2][0] for ti in t])
    assert np.allclose(eta, w.waveAmpTime[:, 1], atol=1e-4 * np.abs(eta).max())
    assert 4 * np.std(eta) == pytest.approx(2.0, rel=0.15)
    # deep-water surface velocity magnitude ~ omega * eta
    u = np.array([fluid_kinematics(np.array([[0, 0, -0.01]]), ti, kind, wave, cur, 9.81, 0.0)[0][0] for ti in t])
    assert np.std(u[:, 2]) == pytest.approx(np.std(np.gradient(eta, t)), rel=0.1)


def test_single_summation_preserves_omni_and_distribution():
    d = DirectionalSpectrum.parametric(2.0, 9.0, 0.0, 2.0, f=np.arange(10, 300) / 600.0,
                                       theta=np.arange(-87.5, 90, 5.0))
    u = np.random.default_rng(0).random(d.f.size)
    s = d.single_summation(u)
    assert np.allclose(s.omni, d.omni)
    assert np.all((s.S > 0).sum(axis=1) <= 1)
    # directions follow D(theta): mean |theta| over components ~ that of cos^2 (32.7 deg)
    j = np.argmax(s.S, axis=1)[d.omni > 0]
    D = (d.S * d.dtheta).sum(0)
    assert np.mean(np.abs(d.theta[j])) == pytest.approx(np.sum(np.abs(d.theta) * D) / D.sum(), abs=5)


def test_single_summation_phases_are_paired_across_models(tmp_path):
    """The phase of each frequency at a device is that of the incident-sea component propagated
    to the device, whatever direction bin a (disturbed) spectrum assigns to the frequency."""
    from wecsim.array import spectral as sp2
    spg = SwanSpectralGrid(0.04, 0.4, 24, 36)
    dev = _SyntheticDevice(0.5, 40.0, spg.frequencies)
    dev.analysis_time = 300.0
    st = ArrayStudy(dev, [[300.0, 500.0], [420.0, 650.0]], hs=2.0, tp=9.0, depth=200.0,
                    spectral=spg, dx=20.0, workdir=tmp_path, verbose=False)
    ph = st._phase(1)
    assert np.allclose(ph, ph[:, :1])                       # same phase in every direction bin
    k = sp2.wavenumber(2 * np.pi * st.device_frequencies, 200.0)
    a = np.deg2rad(st.reference_direction)
    expect = st.base_phase[np.arange(k.size), st._jref] - k * (420.0 * np.cos(a) + 650.0 * np.sin(a))
    assert np.allclose(ph[:, 0], expect)
