"""End-to-end comparison against WEC-Sim's own regression outputs (tests/RegressionTests/*_org.mat).

RM3 (2-body point absorber, translational constraint + translational PTO): body heave must match
WEC-Sim to < 0.2 % relative RMS after the ramp. These runs use MATLAB-exact random phases
(Threefry, phaseSeed=1), the WEC-Sim added-mass split with transport delay, and the
pchip-extrapolated convolution integral.

OSWEC with directional spreading needs 1500 Threefry draws of which only the first 500 are known
exactly, so only statistics are compared there.
"""
import numpy as np
import pytest
import scipy.io as sio

from wecsim.objects.body import bodyClass
from wecsim.objects.connections import constraintClass, ptoClass
from wecsim.objects.simulation import simulationClass
from wecsim.run import wecSim
from wecsim.waves import waveClass

RM3_CASES = ["regular", "regularCIC", "regularSS", "irregularCIC", "irregularSS"]


def _rm3(ref, case):
    h5 = str(ref / "WEC-Sim/examples/RM3/hydroData/rm3.h5")
    simu = simulationClass(); simu.rampTime = 100; simu.endTime = 200; simu.dt = 0.1; simu.verbose = 0
    if case.startswith("irr"):
        waves = waveClass("irregular"); waves.height = 2.5; waves.period = 8
        waves.spectrumType = "PM"; waves.phaseSeed = 1; simu.cicEndTime = 20
    else:
        waves = waveClass("regular" if case == "regular" else "regularCIC"); waves.height = 2.5; waves.period = 8
    if case.endswith("SS"):
        simu.stateSpace = 1
    body = [bodyClass(h5), bodyClass(h5)]
    body[0].mass = "equilibrium"; body[0].inertia = [20907301, 21306090.66, 37085481.11]
    body[1].mass = "equilibrium"; body[1].inertia = [94419614.57, 94407091.24, 28542224.82]
    c = constraintClass("Constraint1", "Translational", "world", 2); c.location = [0, 0, 0]
    p = ptoClass("PTO1", "Translational PTO", 2, 1); p.location = [0, 0, 0]; p.damping = 1.2e6
    return wecSim(simu, waves, body, [c], [p], response=False)


@pytest.mark.parametrize("case", RM3_CASES)
def test_rm3_matches_wecsim(ref, case):
    folder = "IrregularWaves" if case.startswith("irr") else "RegularWaves"
    org = ref / f"WEC-Sim/tests/RegressionTests/{folder}/{case}/{case}_org.mat"
    if not org.exists():
        pytest.skip("regression data missing")
    out = _rm3(ref, case)
    r = sio.loadmat(str(org), squeeze_me=True, struct_as_record=False)["output"]
    for i in range(2):
        a = out["bodies"][i]["position"]
        b = r.bodies[i].position
        assert np.allclose(a[0], b[0], atol=1e-9)
        t = out["bodies"][i]["time"]
        sel = t >= 100
        d = (a[:, 2] - a[0, 2]) - (b[:, 2] - b[0, 2])
        rel = np.sqrt(np.mean(d[sel] ** 2)) / np.std(b[sel, 2])
        assert rel < 2e-3, f"{case} body{i+1}: rel rms diff {rel:.4%}"


def test_oswec_spread_statistics(ref):
    org = ref / "WEC-Sim/tests/RegressionTests/IrregularWaves/irregularSpread_OSWEC/irregularSpread_OSWEC_org.mat"
    if not org.exists():
        pytest.skip("regression data missing")
    h5 = str(ref / "WEC-Sim/examples/OSWEC/hydroData/oswec.h5")
    simu = simulationClass(); simu.rampTime = 100; simu.endTime = 200; simu.dt = 0.1; simu.cicEndTime = 30
    simu.verbose = 0
    waves = waveClass("irregular"); waves.height = 2.5; waves.period = 8; waves.spectrumType = "PM"
    waves.direction = [0, 30, 90]; waves.spread = [0.1, 0.2, 0.7]; waves.phaseSeed = 1
    body = [bodyClass(h5), bodyClass(h5)]
    body[0].mass = 127000; body[0].inertia = [1.85e6] * 3
    body[1].mass = 999; body[1].inertia = [999] * 3
    c = constraintClass("Constraint1", "Fixed", "world", 2); c.location = [0, 0, -10]
    p = ptoClass("PTO1", "Rotational PTO", 2, 1); p.location = [0, 0, -8.9]; p.damping = 12000
    with pytest.warns(Warning):
        out = wecSim(simu, waves, body, [c], [p], response=False)
    r = sio.loadmat(str(org), squeeze_me=True, struct_as_record=False)["output"]
    a = out["bodies"][0]["position"][:, 4]
    b = r.bodies[0].position[:, 4]
    sel = out["bodies"][0]["time"] >= 100
    assert abs(np.std(a[sel]) / np.std(b[sel]) - 1) < 0.03
    assert np.corrcoef(a[sel], b[sel])[0, 1] > 0.7
    # base is fixed
    assert np.abs(out["bodies"][1]["position"] - out["bodies"][1]["position"][0]).max() < 1e-12
