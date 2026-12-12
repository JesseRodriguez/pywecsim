import numpy as np
import pytest

from wecsim.mcr import build_mcr, wecSimMCR, wecSimPCT

from ._rm3_factory import H5, rm3_model


def test_build_mcr_matches_wecsim_ordering():
    mcr = build_mcr(rm3_model())
    assert mcr["header"] == ["waves.height", "waves.period", "pto(1).damping", "pto(1).stiffness"]
    c = mcr["cases"].astype(float)
    assert c.shape == (8, 4)
    # heights vary slowest within the (H,T) block like the MATLAB double loop
    assert np.allclose(c[:4, :2], [[1, 7], [1, 9], [2, 7], [2, 9]])
    assert np.allclose(c[:4, 2], 1e6) and np.allclose(c[4:, 2], 2e6)


def test_mcr_serial_equals_parallel(ref):
    a = wecSimMCR(rm3_model)
    b = wecSimPCT(rm3_model, n_jobs=4)
    pa = [r["summary"]["PTO1"] for r in a]
    pb = [r["summary"]["PTO1"] for r in b]
    assert np.allclose(pa, pb)
    # power scales ~ H^2 at fixed period & damping
    assert pa[2] / pa[0] == pytest.approx(4.0, rel=0.05)
