"""pywecsim model of the Triton 1:30 tank model (floating configuration, WT16-18).

Bodies (one Capytaine BEM, interactions included, see ``bem_triton.py``):

1. surface float: linear radiation/diffraction + linear hydrostatics, Morison drag elements
   (relative velocity) for viscous damping;
2. reaction ring: BEM added mass/damping/excitation (2.08 m deep in 2.7 m of water the ring
   still sees ~50 % of the surface pressure at Tp = 3.5 s), Morison drag (relative velocity,
   coefficients from D5 Figs. 6 and 8).

Both are free (Floating 6DOF).  Two plugins couple them:

* :class:`TendonPTOPlugin`: three tension-only tendons between the hull fairleads and the ring
  padeyes, each in series with its PTO.  The PTO payout ``s`` (= r_sheave * theta) is a state:
  the tendon (stiffness ``k_t``) carries ``T = k_t max(d - L0 - s, 0)`` and the massless
  sheave balances it with the identified spring, shear-thinning damper and end stop,
  ``T = F0 + k s + F_d(s_dot) + F_e(s)``, i.e. ``s_dot = F_d^-1(T - F0 - k s - F_e(s))``.
  A slack tendon (T = 0) lets the spring reel the sheave in.
* :class:`QuasiStaticMooringPlugin`: bow and stern legs (upper line + steel spring, surface
  line float, lower line + rubber spring to an anchor on the floor), solved quasi-statically
  every step for the line-float position; tension-only.

Static balance: the model starts in the drawing geometry with the *measured* still-water tendon
tensions.  The residual static wrench on each body (from the reconstructed hull's centre of
buoyancy, the undocumented exact CoG and attachment points) is cancelled by a constant
correction wrench, reported in ``model_params.json`` (``static_correction``).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import triton_common as tc  # noqa: E402
import triton_params as tp  # noqa: E402
from triton_common import carreau, endstop_force, point_kin as _point_kin  # noqa: E402,F401
from wave_reconstruction import reconstruct  # noqa: E402


# ------------------------------------------------------------------------------ PTO / mooring (shared blocks)
def CarreauInverse(c0, vc, n, vmax=5.0):
    """v = F_d^-1(F) of the Carreau damper (kept for backwards compatibility)."""
    return tc.TableInverse(lambda v: carreau(v, c0, vc, n), vmax=vmax)


class TendonPTOPlugin(tc.TendonPTOPlugin):
    """Three tendons float -> ring with the identified PTO laws of ``model_params.json``."""

    def __init__(self, p, endstops=True, damper="carreau", c_linear=None, friction=True, inertia=True,
                 friction_scale=1.0):
        self.p = p
        t, pto = p["tendons"], p["pto"]
        if damper == "linear":
            dampers = [tc.damper_pair("linear", c=c) for c in np.asarray(c_linear, float)]
        else:
            dampers = [tc.damper_pair("carreau", **cp) for cp in pto["carreau"]]
        es = pto["endstop"]
        k_es, x0_es = (float(es["k"]), float(es["x0"])) if endstops else (0.0, 1e9)
        fr = pto.get("friction")
        fkw = {}
        if fr is not None and friction:
            fkw["friction"] = dict(Fc=np.asarray(fr["Fc"]) * friction_scale, c_v=np.asarray(fr["c_v"]) * friction_scale,
                                   v_eps=fr["v_eps"])
        if fr is not None and inertia:
            fkw["inertia"] = fr["m"]
        super().__init__(t["fairlead"], t["ring_attach"], pto["F0"], pto["k"], t["k_t"], dampers,
                         endstop_k=k_es, endstop_x0=x0_es, **fkw)


MooringLeg = tc.MooringLeg


class QuasiStaticMooringPlugin(tc.QuasiStaticMooringPlugin):
    """Bow and stern legs on the float: unstretched lengths give the measured still-water tension
    with the line float at its drawing position (2.25 m from the WEC) floating at the surface."""

    def __init__(self, p, pretension=None):
        self.p = p
        m = p["mooring"]
        pre = np.asarray(pretension if pretension is not None else m["static_tension"], float)
        xF, xb, xa, H = m["fairlead_x"], m["buoy_x"], m["anchor_x"], p["depth"]
        legs, fair = [], []
        for sgn, T0 in zip((1.0, -1.0), pre):
            leg = tc.MooringLeg([sgn * xa, 0.0, -H], m["k_upper"], m["k_lower"], 1.0, 1.0, m["buoy_volume"],
                                m["buoy_diameter"], m["buoy_mass"], p["rho"], p["g"],
                                buoy_guess=lambda hd, _d=xb - xF, _H=H: (hd - _d, _H))
            tc.calibrate_leg(leg, np.array([sgn * xF, 0.0, 0.0]), np.array([sgn * xb, 0.0, 0.0]), T0)
            legs.append(leg)
            fair.append([sgn * xF, 0.0, 0.0])
        super().__init__(legs, fair)


# ------------------------------------------------------------------------------ build / run
def morison_ring(p, cd_heave=3.0, cd_horiz=5.0, n=12):
    """Drag-only Morison elements (VME = 0, Ca = 0: inertia is in the BEM) around the ring."""
    th = np.arange(n) * 2 * np.pi / n
    r = tp.RING_R_ATTACH
    cg = np.asarray(p["ring"]["cg"])
    zc = tp.mb.RING_BOTTOM + tp.mb.RING_H / 2
    rg = np.column_stack([p["ring"]["dx"] + r * np.cos(th) - cg[0], r * np.sin(th), np.full(n, zc - cg[2])])
    A_plan = np.pi * (tp.mb.RING_RO ** 2 - tp.mb.RING_RI ** 2)
    A_side = 2 * tp.mb.RING_RO * tp.mb.RING_H
    area = np.tile([A_side / n, A_side / n, A_plan / n], (n, 1))
    cd = np.tile([cd_horiz, cd_horiz, cd_heave], (n, 1))
    return {"option": 1, "cd": cd, "ca": np.zeros((n, 3)), "area": area, "VME": np.zeros(n),
            "rgME": rg, "z": np.tile([0.0, 0.0, 1.0], (n, 1))}


def morison_float(p, cd=(1.0, 1.0, 1.0)):
    """Drag-only Morison elements on the hull: 4 quadrant elements at mid-draft (surge/sway/heave
    drag; the heave drag of the quadrants also damps roll and pitch)."""
    cg = np.asarray(p["float"]["cg"])
    xy = np.array([[0.25, 0.19], [0.25, -0.19], [-0.25, 0.19], [-0.25, -0.19]])
    z = -0.08
    rg = np.column_stack([xy[:, 0] - cg[0], xy[:, 1] - cg[1], np.full(4, z - cg[2])])
    A_x = 0.767 * 0.192 * 0.6        # projected underwater areas (V-sections) [m^2]
    A_y = 1.0 * 0.192 * 0.6
    A_z = p["float"]["Awp"]
    area = np.tile([A_x / 4, A_y / 4, A_z / 4], (4, 1))
    return {"option": 1, "cd": np.tile(cd, (4, 1)), "ca": np.zeros((4, 3)), "area": area, "VME": np.zeros(4),
            "rgME": rg, "z": np.tile([0.0, 0.0, 1.0], (4, 1))}


def spectrum_file(run, t0, t1, path, src=1, fmin=0.07, fmax=2.0, t_pre=100.0):
    """spectrumImport file (f [Hz], S [m^2/Hz], phase [rad]) whose sum of cosines reproduces the
    reconstructed incident wave at the WEC over [t0, t1), shifted to simulation time t_pre."""
    t, e, f, E = reconstruct(run, t0, t1, src=src)
    tc.write_spectrum_file(f, E, t.size, path, t_pre, fmin, fmax)
    return t, e


def build_case(name, p, h5, wave_file, t_end, dt=0.01, ramp=20.0, cd_ring=(3.0, 5.0), cd_float=(1.0, 1.0, 1.0),
               endstops=True, damper="carreau", c_linear=None, k_t=None, pretension=None):
    from wecsim import bodyClass, constraintClass, simulationClass, waveClass
    if k_t is not None:
        p = json.loads(json.dumps(p))
        p["tendons"]["k_t"] = k_t
    simu = simulationClass()
    simu.startTime, simu.endTime, simu.dt, simu.rampTime = 0.0, float(t_end), dt, ramp
    simu.cicEndTime = 10.0
    simu.stateSpace = 1
    simu.addedMassMethod = "implicit"
    simu.rho, simu.gravity = p["rho"], p["g"]
    simu.verbose = 0
    waves = waveClass("spectrumImport")
    waves.spectrumFile = str(wave_file)
    waves.waterDepth = p["depth"]
    waves.direction = 180.0
    bf = bodyClass(str(h5))
    bf.geometryFile = str(Path(h5).parent / "float.stl")
    bf.mass = p["float"]["mass"]
    bf.inertia = list(p["float"]["inertia"])
    bf.morisonElement = morison_float(p, cd_float)
    br = bodyClass(str(h5))
    br.geometryFile = str(Path(h5).parent / "ring.stl")
    br.mass = p["ring"]["mass"]
    br.inertia = list(p["ring"]["inertia"])
    br.morisonElement = morison_ring(p, *cd_ring)
    c1 = constraintClass("c1", "Floating (6DOF)", base="world", follower=1)
    c1.location = list(p["float"]["cg"])
    c2 = constraintClass("c2", "Floating (6DOF)", base="world", follower=2)
    c2.location = list(p["ring"]["cg"])
    tendon = TendonPTOPlugin(p, endstops=endstops, damper=damper, c_linear=c_linear)
    moor = QuasiStaticMooringPlugin(p, pretension=pretension)
    return dict(simu=simu, waves=waves, body=[bf, br], constraint=[c1, c2], plugins=[tendon, moor])


StaticBalancePlugin = tc.StaticBalancePlugin


def run_case(case):
    from wecsim import wecSim
    tendon, moor = case["plugins"]
    bal = StaticBalancePlugin(tendon, moor)
    out = wecSim(case["simu"], case["waves"], case["body"], case["constraint"], [], plugins=[tendon, moor, bal])
    return out, bal
