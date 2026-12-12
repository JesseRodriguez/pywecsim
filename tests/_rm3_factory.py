"""Picklable model factory used by the MCR tests."""
from pathlib import Path

from wecsim import bodyClass, constraintClass, ptoClass, simulationClass, waveClass

H5 = str(Path(__file__).resolve().parents[2] / "ref/WEC-Sim/examples/RM3/hydroData/rm3.h5")


def rm3_model():
    simu = simulationClass(); simu.rampTime = 20; simu.endTime = 60; simu.dt = 0.1; simu.verbose = 0
    waves = waveClass("regular"); waves.height = [1.0, 2.0]; waves.period = [7.0, 9.0]
    body = [bodyClass(H5), bodyClass(H5)]
    body[0].mass = "equilibrium"; body[0].inertia = [20907301, 21306090.66, 37085481.11]
    body[1].mass = "equilibrium"; body[1].inertia = [94419614.57, 94407091.24, 28542224.82]
    c = constraintClass("Constraint1", "Floating (3DOF)", "world", 2); c.location = [0, 0, 0]
    p = ptoClass("PTO1", "Translational PTO", 2, 1); p.location = [0, 0, 0]
    p.damping = [1.0e6, 2.0e6]
    return dict(simu=simu, waves=waves, body=body, constraint=[c], pto=[p])
