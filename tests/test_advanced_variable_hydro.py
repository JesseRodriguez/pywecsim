"""Variable hydrodynamics (hydroForce.hf<k> switching, convolutionIntegralSurface.m)."""
from pathlib import Path

import numpy as np
import pytest

from wecsim.core.hydro import ConvolutionRadiation, ConvolutionSurface

RM3 = Path(__file__).resolve().parents[2] / "ref/WEC-Sim/examples/RM3/hydroData/rm3.h5"


def test_convolution_surface_kernel_per_history_row():
    rng = np.random.default_rng(1)
    t = np.arange(0, 2.0001, 0.1)
    K1, K2 = rng.normal(size=(len(t), 6, 6)), rng.normal(size=(len(t), 6, 6))
    cs = ConvolutionSurface([K1, K2], t, 6, 1)
    c1, c2 = ConvolutionRadiation(K1, t, 6), ConvolutionRadiation(K2, t, 6)
    vs = rng.normal(size=(30, 6))
    idx = [1] * 10 + [2] * 20
    for n, (v, k) in enumerate(zip(vs, idx)):
        cs.major_update(n * 0.1, v, k)
        c1.major_update(n * 0.1, v); c2.major_update(n * 0.1, v)
    # after 20 steps with index 2 the whole 21-sample window uses K2 except the oldest row
    w = np.full(len(t), 0.1); w[0] = w[-1] = 0.05
    hist = vs[::-1][:len(t)]
    rows_k = np.array(idx[::-1][:len(t)])
    F = sum(w[r] * (K1 if rows_k[r] == 1 else K2)[r] @ hist[r] for r in range(len(t)))
    assert np.allclose(cs.FH[0], F)
    assert not np.allclose(cs.FH[0], c2.FH[0])


def _rm3(files_b1, vh_fn=None, end=40.0):
    from wecsim.objects.body import bodyClass
    from wecsim.objects.connections import constraintClass, ptoClass
    from wecsim.objects.simulation import simulationClass
    from wecsim.run import wecSim
    from wecsim.waves import waveClass
    simu = simulationClass(); simu.endTime, simu.dt, simu.rampTime, simu.verbose = end, 0.1, 20, 0
    waves = waveClass("regularCIC"); waves.height, waves.period = 2.5, 8
    b = [bodyClass(files_b1), bodyClass(str(RM3))]
    b[0].mass = "equilibrium"; b[0].inertia = [20907301, 21306090.66, 37085481.11]
    b[1].mass = "equilibrium"; b[1].inertia = [94419614.57, 94407091.24, 28542224.82]
    if vh_fn is not None:
        b[0].variableHydro["option"] = 1
        b[0].variableHydro["hydroForceIndexFunction"] = vh_fn
    c = constraintClass("Constraint1", "Floating (3DOF)", base="world", follower=2); c.location = [0, 0, 0]
    p = ptoClass("PTO1", "Translational PTO", base=2, follower=1); p.location = [0, 0, 0]; p.damping = 1.2e6
    return wecSim(simu, waves, b, [c], [p], response=False)


@pytest.mark.skipif(not RM3.exists(), reason="rm3.h5 not available")
def test_switching_between_identical_sets_is_transparent():
    ref = _rm3(str(RM3))
    out = _rm3([str(RM3), str(RM3)], vh_fn=lambda t, d, v, prev: 1 + int(t // 7) % 2)
    idx = out["bodies"][0]["hydroForceIndex"]
    assert set(np.unique(idx)) == {1, 2}
    assert np.allclose(out["bodies"][0]["position"], ref["bodies"][0]["position"], rtol=0, atol=1e-12)
