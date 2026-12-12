"""Model factories shared by the tutorial notebooks.

They live in a module (not in the notebook) so that ``wecSimPCT`` can send them to worker
processes: a parallel run needs a *picklable* factory, i.e. a top-level function, optionally
wrapped in ``functools.partial``.
"""
from __future__ import annotations

import warnings

from _style import REF
from wecsim import bodyClass, constraintClass, ptoClass, simulationClass, waveClass

RM3 = REF / "WEC-Sim/examples/RM3"
SPHERE_H5 = REF / "WEC-Sim_Applications/_Common_Input_Files/Sphere/hydroData/sphere.h5"
SPHERE_STL = REF / "WEC-Sim_Applications/_Common_Input_Files/Sphere/geometry/sphere.stl"
# deep water as in the BEM data, stated explicitly: keeps worker processes from printing WEC-Sim's
# 'Infinite water depth specified in BEM ...' notice for every case
DEEP = float("inf")
warnings.filterwarnings("ignore", message="Because water depth is specified")


def rm3_model(height=2.5, period=8.0, wave_type="irregular", damping=1.2e6, end_time=300.0,
              ramp_time=50.0, dt=0.1, phase_seed=1):
    """RM3 (examples/RM3/wecSimInputFile.m) as a model dict for wecSimMCR.

    ``height``/``period``/``damping`` may be lists: exactly as in a WEC-Sim input file, wecSimMCR
    then runs every combination (MCR option 1).
    """
    simu = simulationClass()
    simu.rampTime, simu.endTime, simu.dt, simu.cicEndTime, simu.verbose = ramp_time, end_time, dt, 30, 0
    waves = waveClass(wave_type)
    waves.height, waves.period, waves.waterDepth = height, period, DEEP
    if wave_type == "irregular":
        waves.spectrumType = "PM"
        waves.phaseSeed = phase_seed
    h5 = str(RM3 / "hydroData/rm3.h5")
    body = [bodyClass(h5), bodyClass(h5)]
    body[0].geometryFile = str(RM3 / "geometry/float.stl")
    body[0].mass = "equilibrium"
    body[0].inertia = [20907301, 21306090.66, 37085481.11]
    body[1].geometryFile = str(RM3 / "geometry/plate.stl")
    body[1].mass = "equilibrium"
    body[1].inertia = [94419614.57, 94407091.24, 28542224.82]
    constraint = [constraintClass("Constraint1", "Floating (3DOF)", base="world", follower=2)]
    constraint[0].location = [0, 0, 0]
    pto = [ptoClass("PTO1", "Translational PTO", base=2, follower=1)]
    pto[0].damping = damping
    pto[0].location = [0, 0, 0]
    return dict(simu=simu, waves=waves, body=body, constraint=constraint, pto=pto)


def sphere_model(height=2.5, period=9.6664, end_time=200.0, ramp_time=50.0, dt=0.01,
                 pto_type="Translational PTO Actuation Force", damping=0.0):
    """The heaving sphere of WEC-Sim_Applications/Controls (PTO to the seabed)."""
    simu = simulationClass()
    simu.rampTime, simu.endTime, simu.dt, simu.verbose = ramp_time, end_time, dt, 0
    waves = waveClass("regular")
    waves.height, waves.period, waves.waterDepth = height, period, DEEP
    body = bodyClass(str(SPHERE_H5))
    body.geometryFile = str(SPHERE_STL)
    body.mass = "equilibrium"
    body.inertia = [20907301, 21306090.66, 37085481.11]
    pto = ptoClass("PTO1", pto_type, base="world", follower=1)
    pto.stiffness, pto.damping, pto.location = 0, damping, [0, 0, 0]
    return dict(simu=simu, waves=waves, body=[body], constraint=[], pto=[pto])


def _controller_plugins(model):
    from wecsim.controls import from_wecsim_controller
    return [from_wecsim_controller(model["namespace"]["controller"][0], model["pto"][0])]


def sphere_controlled(controller: dict, end_time=150.0, **kw):
    """Sphere + a WEC-Sim style ``controller(1)`` struct, e.g. ``{'latching': {'latchTime': 2.4, ...}}``.

    The struct lives in ``model['namespace']`` so MCR headers such as
    ``'controller(1).latching.latchTime'`` work exactly as in WEC-Sim_Applications/Controls; the
    controller plugin is built *after* the case values were applied (``model['plugins']`` callable).
    """
    import copy

    m = sphere_model(end_time=end_time, **kw)
    m["namespace"] = {"controller": [copy.deepcopy(controller)]}
    m["plugins"] = _controller_plugins
    return m


def controller_power(out, t_from=100.0):
    """MCR summary: mean controller power F·v (heave) after ``t_from`` (W; negative = absorbed)."""
    import numpy as np

    p = out["ptos"][0]
    t = np.asarray(p["time"]).ravel()
    pw = np.asarray(p["forceActuation"])[:, 2] * np.asarray(p["velocity"])[:, 2]
    return {"meanPower": float(pw[t >= t_from].mean()),
            "maxAbsForce": float(np.abs(np.asarray(p["forceActuation"])[t >= t_from, 2]).max())}
