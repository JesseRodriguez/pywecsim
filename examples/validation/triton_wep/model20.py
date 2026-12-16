"""pywecsim model of the Triton 1:20 Wave Energy Prize model (MASK basin, 6.1 m deep).

Bodies (one Capytaine BEM with interactions, see ``bem20.py``):

1. surface float: linear radiation/diffraction + linear hydrostatics, drag-only Morison
   elements (relative velocity) at mid-draft;
2. heave plate (annular trough, its water moving with it): BEM added mass/damping/excitation,
   drag-only Morison elements around the ring.

Both are free (Floating 6DOF).  Plugins (shared with the 1:30 model, ``triton_common``):

* ``TendonPTOPlugin``: three tension-only tethers hull fairlead -> plate gusset, each in series
  with its PTO (identified per run: air spring F0 + k s, power-law damper C sign(v)|v|^n,
  end stops at +-125 mm payout); the payout s is a state of the massless sheave;
* ``QuasiStaticMooringPlugin``: three legs at 120 deg (upper line, surface line float, lower
  line to the anchors of TP Table 4), solved quasi-statically at every major step;
* ``StaticBalancePlugin``: constant wrenches that make the drawing pose an equilibrium with the
  measured still-water tether and mooring tensions (residuals reported in the results).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import mesh20 as mb  # noqa: E402
import triton_common as tc  # noqa: E402


def morison_plate(p, cd_heave=3.0, cd_horiz=1.5, n=12):
    """Drag-only elements (Ca = 0, VME = 0: the inertia is in the BEM) around the plate ring."""
    th = np.arange(n) * 2 * np.pi / n
    cg = np.asarray(p["plate"]["cg"])
    zc = p["plate"]["z_top"] - 4 * mb.PLATE_A / (3 * np.pi)
    rg = np.column_stack([p["plate"]["dx"] + mb.PLATE_RM * np.cos(th) - cg[0], mb.PLATE_RM * np.sin(th),
                          np.full(n, zc - cg[2])])
    A_plan = np.pi * ((mb.PLATE_RM + mb.PLATE_B) ** 2 - (mb.PLATE_RM - mb.PLATE_B) ** 2)
    A_side = 2 * (mb.PLATE_RM + mb.PLATE_B) * mb.PLATE_A
    area = np.tile([A_side / n, A_side / n, A_plan / n], (n, 1))
    cd = np.tile([cd_horiz, cd_horiz, cd_heave], (n, 1))
    return {"option": 1, "cd": cd, "ca": np.zeros((n, 3)), "area": area, "VME": np.zeros(n),
            "rgME": rg, "z": np.tile([0.0, 0.0, 1.0], (n, 1))}


def morison_float(p, cd=(1.0, 1.0, 1.0)):
    """Drag-only elements on the hull: 4 quadrant elements at mid-draft (surge/sway/heave drag;
    the heave drag of the quadrants also damps roll and pitch)."""
    cg = np.asarray(p["float"]["cg"])
    xy = np.array([[0.35, 0.28], [0.35, -0.28], [-0.35, 0.28], [-0.35, -0.28]])
    rg = np.column_stack([xy[:, 0] - cg[0], xy[:, 1] - cg[1], np.full(4, -0.12 - cg[2])])
    A_x = 1.146 * 0.288 * 0.6          # projected underwater areas (flared sections, ~60 % fill)
    A_y = 1.496 * 0.288 * 0.6
    A_z = p["float"]["Awp"]
    area = np.tile([A_x / 4, A_y / 4, A_z / 4], (4, 1))
    return {"option": 1, "cd": np.tile(cd, (4, 1)), "ca": np.zeros((4, 3)), "area": area, "VME": np.zeros(4),
            "rgME": rg, "z": np.tile([0.0, 0.0, 1.0], (4, 1))}


def tendon_plugin(p, damper="power", endstops=True, k_t=None, friction=True, inertia=True, friction_scale=1.0):
    pto = p["pto"]
    if damper == "linear":
        dampers = [tc.damper_pair("linear", c=c) for c in pto["linear"]]
    else:
        dampers = [tc.damper_pair("power", **d) for d in pto["power"]]
    es = pto["endstop"]
    k_es, x0 = (es["k"], es["x0"]) if endstops else (0.0, 1e9)
    t = p["tendons"]
    fr = pto.get("friction")
    fkw = {}
    if fr is not None and friction:
        fkw["friction"] = dict(Fc=np.asarray(fr["Fc"]) * friction_scale, c_v=np.asarray(fr["c_v"]) * friction_scale,
                               v_eps=fr["v_eps"])
    if fr is not None and inertia:
        fkw["inertia"] = fr["m"]
    return tc.TendonPTOPlugin(t["fairlead"], t["padeye"], pto["F0"], pto["k"], k_t or t["k_t"], dampers,
                              endstop_k=k_es, endstop_x0=x0, **fkw)


def mooring_plugin(p, k_upper=None):
    """Three legs; the lower line keeps its documented length (11.37 m) and the upper one is set
    so that the quasi-static equilibrium reproduces the measured still-water tension."""
    m = p["mooring"]
    legs = []
    for A, F, T0 in zip(np.asarray(m["anchors"]), np.asarray(m["fairleads"]), m["static_tension"]):
        leg = tc.MooringLeg(A, k_upper or m["k_upper"], m["k_lower"], m["upper"], m["lower"], m["buoy_volume"],
                            m["buoy_diameter"], m["buoy_mass"], p["rho"], p["g"],
                            buoy_guess=lambda hd, _u=m["upper"], _h=-A[2]: (hd - _u, _h))
        tc.calibrate_leg_tension(leg, F, max(T0, 0.5), Lu_range=(3.0, 8.0))
        legs.append(leg)
    return tc.QuasiStaticMooringPlugin(legs, m["fairleads"])


def build_case(p, h5, stl, wave_file, t_end, dt=0.01, ramp=20.0, cd_plate=(3.0, 1.5), cd_float=(1.0, 1.0, 1.0),
               damper="power", endstops=True, k_t=None, k_upper=None, inertia_swap=False, direction=180.0):
    from wecsim import bodyClass, constraintClass, simulationClass, waveClass
    simu = simulationClass()
    simu.startTime, simu.endTime, simu.dt, simu.rampTime = 0.0, float(t_end), dt, ramp
    simu.cicEndTime = 15.0
    simu.stateSpace = 1
    simu.addedMassMethod = "implicit"
    simu.rho, simu.gravity = p["rho"], p["g"]
    simu.verbose = 0
    waves = waveClass("spectrumImport")
    waves.spectrumFile = str(wave_file)
    waves.waterDepth = p["depth"]
    waves.direction = direction
    bf = bodyClass(str(h5))
    bf.geometryFile = str(stl[0])
    bf.mass = p["float"]["mass"]
    I = list(p["float"]["inertia"])
    bf.inertia = [I[1], I[0], I[2]] if inertia_swap else I
    bf.morisonElement = morison_float(p, cd_float)
    bp = bodyClass(str(h5))
    bp.geometryFile = str(stl[1])
    bp.mass = p["plate"]["mass"]
    bp.inertia = list(p["plate"]["inertia"])
    bp.morisonElement = morison_plate(p, *cd_plate)
    c1 = constraintClass("c1", "Floating (6DOF)", base="world", follower=1)
    c1.location = list(p["float"]["cg"])
    c2 = constraintClass("c2", "Floating (6DOF)", base="world", follower=2)
    c2.location = list(p["plate"]["cg"])
    tendon = tendon_plugin(p, damper=damper, endstops=endstops, k_t=k_t)
    moor = mooring_plugin(p, k_upper=k_upper)
    return dict(simu=simu, waves=waves, body=[bf, bp], constraint=[c1, c2], plugins=[tendon, moor])


def run_case(case):
    from wecsim import wecSim
    tendon, moor = case["plugins"]
    bal = tc.StaticBalancePlugin(tendon, moor)
    out = wecSim(case["simu"], case["waves"], case["body"], case["constraint"], [], plugins=[tendon, moor, bal])
    return out, bal, moor
