"""Generalized body modes (flexible barge, WEC-Sim_Applications/Generalized_Body_Modes).

Steady-state regular-wave response of the coupled rigid (surge/heave/pitch) + 4 GBM system is
compared with the frequency-domain solution using the same hydrodynamic coefficients."""
import numpy as np
import pytest

APP = "WEC-Sim_Applications/Generalized_Body_Modes/hydroData/WAMIT/barge.out"


@pytest.fixture(scope="module")
def barge_h5(ref, tmp_path_factory):
    src = ref / APP
    if not src.exists():
        pytest.skip("barge WAMIT output not available")
    from wecsim.bemio.h5io import write_bemio_h5
    from wecsim.bemio.irf import excitation_irf, radiation_irf
    from wecsim.bemio.read_wamit import read_wamit
    h = excitation_irf(radiation_irf(read_wamit(src), 100, None, None, None, 20), 100, None, None, None, 30)
    return str(write_bemio_h5(h, tmp_path_factory.mktemp("gbm") / "barge.h5"))


def test_gbm_regular_matches_frequency_domain(barge_h5):
    from wecsim.objects.body import _spline, bodyClass
    from wecsim.objects.connections import constraintClass
    from wecsim.objects.simulation import simulationClass
    from wecsim.run import wecSim
    from wecsim.waves import waveClass
    simu = simulationClass(); simu.rampTime, simu.endTime, simu.dt, simu.verbose = 30, 130, 0.05, 0
    waves = waveClass("regular"); waves.height, waves.period = 2, 8
    b = bodyClass(barge_h5); b.mass = "equilibrium"; b.inertia = [6.667e7, 2.167e9, 2.167e9]
    c = constraintClass("Constraint1", "Floating (3DOF)", base="world", follower=1); c.location = [0, 0, 0]
    out = wecSim(simu, waves, [b], [c], response=False)
    bo = out["bodies"][0]
    t = bo["time"]; s = t > 90
    w = 2 * np.pi / 8
    hf, hd = b._hf(1), b._hd(1)
    bw = np.asarray(hd.simulation_parameters.w).ravel()
    A = _spline(bw, np.asarray(hd.hydro_coeffs.added_mass.all) * 1000, w)[:10, :10]
    B = _spline(bw, np.asarray(hd.hydro_coeffs.radiation_damping.all) * 1000 * bw, w)[:10, :10]
    K = np.asarray(hf.linearHydroRestCoef)[:10, :10].copy()
    M = np.zeros((10, 10)); M[:3, :3] = b.mass * np.eye(3); M[3:6, 3:6] = np.diag(b.inertia)
    g = hd.gbm
    M[6:, 6:] += np.asarray(g.mass); K[6:, 6:] += np.asarray(g.stiffness)
    C = np.zeros((10, 10)); C[6:, 6:] = np.asarray(g.damping)
    sel = [0, 2, 4, 6, 7, 8, 9]
    X = np.linalg.solve((-w ** 2 * (M + A) + 1j * w * (B + C) + K)[np.ix_(sel, sel)],
                        (hf.fExt.re[:10] + 1j * hf.fExt.im[:10])[sel] * 1.0)
    sim = np.c_[bo["position"][s][:, [0, 2, 4]], bo["positionGBM"][s]]
    MM = np.c_[np.cos(w * t[s]), np.sin(w * t[s]), np.ones(s.sum())]
    for j in range(len(sel)):
        cc = np.linalg.lstsq(MM, sim[:, j], rcond=None)[0]
        z = cc[0] - 1j * cc[1]
        assert abs(z - X[j]) < 0.02 * abs(X[j]) + 1e-6, (sel[j] + 1, z, X[j])
