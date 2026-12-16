"""Validation of the frequency-resolved intercepted power (Luczko et al. 2018 method).

For a linear WEC (RM3, linear PTO damping) the absorbed power carried by each wave component
is known exactly from the frequency-domain equations of motion built from the same BEM data.
With wave components on the FFT frequencies of the analysis window, the time-domain estimate
(FFT of PTO force and velocity) must reproduce it bin by bin.
"""
import contextlib
import io
from pathlib import Path

import numpy as np
import pytest

from wecsim import bodyClass, constraintClass, ptoClass, simulationClass, waveClass, wecSim
from wecsim.array import spectral as sp
from wecsim.array.framework import pm_spectrum

H5 = Path(__file__).resolve().parents[2] / "ref/WEC-Sim/examples/RM3/hydroData/rm3.h5"
pytestmark = pytest.mark.skipif(not H5.exists(), reason="WEC-Sim reference data not available")


def _rm3_relative_velocity_rao(w, bpto, b2b=False):
    """Complex relative heave velocity (float - spar) per unit wave amplitude, heave-only
    two-body frequency-domain model from rm3.h5 (b2b=False matches WEC-Sim's default)."""
    from wecsim.bemio.h5io import read_h5_to_struct

    with contextlib.redirect_stdout(io.StringIO()):
        h = read_h5_to_struct(H5)
    rho, g = 1000.0, 9.81
    idx = [2, 8]
    out = []
    for wi in np.atleast_1d(w):
        A = np.array([[np.interp(wi, h.w, h.A[i, j]) for j in idx] for i in idx]) * rho
        B = np.array([[np.interp(wi, h.w, h.B[i, j]) for j in idx] for i in idx]) * rho * wi
        if not b2b:
            A, B = np.diag(np.diag(A)), np.diag(np.diag(B))
        Fe = np.array([np.interp(wi, h.w, h.ex_re[i, 0]) + 1j * np.interp(wi, h.w, h.ex_im[i, 0])
                       for i in idx]) * rho * g
        M = np.diag(rho * np.asarray(h.Vo))
        K = np.diag([h.Khs[2, 2, 0], h.Khs[2, 2, 1]]) * rho * g
        Z = -wi ** 2 * (M + A) + 1j * wi * (B + bpto * np.array([[1, -1], [-1, 1]])) + K
        X = np.linalg.solve(Z, Fe)
        out.append(1j * wi * (X[0] - X[1]))
    return np.array(out)


def test_intercepted_power_spectrum_matches_frequency_domain(tmp_path):
    bpto, T, ramp = 1.2e6, 600.0, 100.0
    f = np.arange(np.ceil(0.03 * T), np.floor(0.5 * T) + 1) / T
    rng = np.random.default_rng(3)
    np.savetxt(tmp_path / "spec.txt",
               np.column_stack([f, pm_spectrum(f, 2.5, 8.0), 2 * np.pi * rng.random(f.size)]))
    simu = simulationClass(); simu.rampTime = ramp; simu.endTime = ramp + T; simu.dt = 0.1
    simu.verbose = 0
    waves = waveClass("spectrumImport"); waves.spectrumFile = str(tmp_path / "spec.txt")
    body = [bodyClass(str(H5)), bodyClass(str(H5))]
    body[0].mass = "equilibrium"; body[0].inertia = [20907301, 21306090.66, 37085481.11]
    body[1].mass = "equilibrium"; body[1].inertia = [94419614.57, 94407091.24, 28542224.82]
    c = constraintClass("Constraint1", "Floating (3DOF)", "world", 2); c.location = [0, 0, 0]
    p = ptoClass("PTO1", "Translational PTO", 2, 1); p.location = [0, 0, 0]; p.damping = bpto
    with contextlib.redirect_stdout(io.StringIO()):
        out = wecSim(simu, waves, body, [c], [p])
    icp = sp.intercepted_power(out, t_start=ramp, t_end=ramp + T - 0.05)
    # Parseval: spectrum sums to the time-averaged absorbed power
    assert icp.total.sum() == pytest.approx(icp.total_mean, rel=1e-10)
    w = np.asarray(waves.omega).ravel()
    a2 = np.asarray(waves.amplitude).ravel() * np.asarray(waves.dOmega, float).ravel()
    Pk = 0.5 * bpto * np.abs(_rm3_relative_velocity_rao(w, bpto)) ** 2 * a2
    assert icp.total_mean == pytest.approx(Pk.sum(), rel=0.01)
    fc = sp.swan_frequencies(0.04, 0.4, 30)
    Ptd, Pfd = icp.binned(fc), sp.rebin(w / 2 / np.pi, Pk, fc)
    m = Pfd > 0.05 * Pfd.max()
    assert np.max(np.abs(Ptd[m] / Pfd[m] - 1)) < 0.015
    # and B2B coupling (ignored by WEC-Sim by default) matters at low frequency
    Pk_b2b = 0.5 * bpto * np.abs(_rm3_relative_velocity_rao(w, bpto, b2b=True)) ** 2 * a2
    assert np.max(np.abs(sp.rebin(w / 2 / np.pi, Pk_b2b, fc)[m] / Pfd[m] - 1)) > 0.05
