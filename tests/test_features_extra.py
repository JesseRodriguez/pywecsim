"""Actuation-motion PTOs, Universal PTO, bodyClass.setInitDisp, implicit solvers, save flags."""
import numpy as np
import pytest

from wecsim import bodyClass, constraintClass, ptoClass, simulationClass, waveClass, wecSim


def _rm3_float(ref, solver="ode4"):
    h5 = str(ref / "WEC-Sim/examples/RM3/hydroData/rm3.h5")
    simu = simulationClass(); simu.rampTime = 10; simu.endTime = 30; simu.dt = 0.05
    simu.verbose = 0; simu.solver = solver
    waves = waveClass("noWaveCIC")
    b = bodyClass(h5); b.mass = "equilibrium"; b.inertia = [20907301, 21306090.66, 37085481.11]
    return simu, waves, b


def test_translational_actuation_motion(ref):
    simu, waves, b = _rm3_float(ref)
    p = ptoClass("PTO1", "Translational PTO Actuation Motion", "world", 1); p.location = [0, 0, -0.72]
    w = 0.8
    p.motion = lambda t: (0.5 * np.sin(w * t), 0.5 * w * np.cos(w * t), -0.5 * w * w * np.sin(w * t))
    out = wecSim(simu, waves, [b], None, [p], response=False)
    t = out["ptos"][0]["time"]
    z = out["ptos"][0]["position"][:, 2]
    assert np.max(np.abs(z - 0.5 * np.sin(w * t))) < 2e-3
    # actuation force ~ restoring + inertia (+ radiation): heave stiffness * amplitude order
    fa = out["ptos"][0]["forceActuation"][:, 2]
    k33 = 1000 * 9.81 * np.pi * 10 ** 2
    assert 0.3 * k33 * 0.5 < np.max(np.abs(fa)) < 3 * k33 * 0.5


def test_rotational_actuation_motion_sign(ref):
    h5 = str(ref / "WEC-Sim/examples/OSWEC/hydroData/oswec.h5")
    simu = simulationClass(); simu.rampTime = 5; simu.endTime = 10; simu.dt = 0.05; simu.verbose = 0; simu.cicEndTime = 30
    waves = waveClass("noWaveCIC")
    body = [bodyClass(h5), bodyClass(h5)]
    body[0].mass = 127000; body[0].inertia = [1.85e6] * 3
    body[1].mass = 999; body[1].inertia = [999] * 3
    c = constraintClass("Constraint1", "Fixed", "world", 2); c.location = [0, 0, -10]
    p = ptoClass("PTO1", "Rotational PTO Actuation Motion", 2, 1); p.location = [0, 0, -8.9]
    # Simulink input is the joint angle about -Y => WEC-Sim pitch = -input
    p.motion = lambda t: (0.1 * np.sin(t), 0.1 * np.cos(t), -0.1 * np.sin(t))
    out = wecSim(simu, waves, body, [c], [p], response=False)
    t = out["ptos"][0]["time"]
    assert np.max(np.abs(out["ptos"][0]["position"][:, 4] + 0.1 * np.sin(t))) < 2e-3
    assert np.max(np.abs(out["bodies"][0]["position"][:, 4] + 0.1 * np.sin(t))) < 2e-3


def test_universal_pto_decay(ref):
    simu, waves, b = _rm3_float(ref)
    b.initial["axis"], b.initial["angle"] = [1, 0, 0], np.deg2rad(2.0)
    p = ptoClass("PTO1", "Universal PTO", "world", 1); p.location = [0, 0, -0.72]
    p.stiffness = 0.0; p.damping = 5e4   # N*m/(deg/s)
    out = wecSim(simu, waves, [b], None, [p], response=False)
    roll = out["ptos"][0]["position"][:, 3]
    assert np.all(np.isfinite(roll))
    assert np.abs(roll[-1]) < np.abs(roll).max()       # damped
    assert np.any(out["ptos"][0]["forceInternalMechanics"][:, 3] != 0)


def test_body_setInitDisp_matches_matlab_formula():
    b = bodyClass("x.h5")
    b.setInitDisp([0, 0, -2.0], [[0, 1, 0, np.pi / 2]], [1.0, 0, 0])
    # rotating r=(0,0,-2) by +90 deg about y gives (-2,0,0): displacement (-2,0,2) + (1,0,0)
    assert np.allclose(b.initial["displacement"], [-1.0, 0, 2.0])
    assert np.allclose(np.abs(b.initial["axis"]), [0, 1, 0]) and np.isclose(b.initial["angle"], np.pi / 2)


@pytest.mark.parametrize("solver", ["ode1be", "ode14x"])
def test_implicit_solvers_run(ref, solver):
    simu, waves, b = _rm3_float(ref, solver)
    simu.endTime = 5
    b.initial["displacement"] = [0, 0, 0.2]
    c = constraintClass("Constraint1", "Translational", "world", 1); c.location = [0, 0, -0.72]
    out = wecSim(simu, waves, [b], [c], None, response=False)
    z = out["bodies"][0]["position"][:, 2]
    assert np.all(np.isfinite(z)) and np.abs(z - z[0]).max() > 0.05


def test_save_flags(ref, tmp_path):
    simu, waves, b = _rm3_float(ref)
    simu.endTime = 2; simu.caseDir = str(tmp_path); simu.saveStructure = 1; simu.saveText = 1
    c = constraintClass("Constraint1", "Translational", "world", 1); c.location = [0, 0, -0.72]
    wecSim(simu, waves, [b], [c], None)
    files = {p.name for p in (tmp_path / "output").rglob("*")}
    assert any(f.endswith("_output.mat") for f in files) and any(f.endswith(".h5") for f in files)
    assert len(files) > 3
