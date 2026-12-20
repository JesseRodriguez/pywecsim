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
            if inertia == "implicit":            # backward Euler in the payout rate (stable)
                fkw["inertia_scheme"] = "implicit"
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
    zc = tp.mb.RING_BOTTOM + tp.mb.RING_H / 2 + p["ring"].get("dz", 0.0)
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
    z = -0.08 + p["float"].get("dz", 0.0)
    rg = np.column_stack([xy[:, 0] - cg[0], xy[:, 1] - cg[1], np.full(4, z - cg[2])])
    A_x = 0.767 * 0.192 * 0.6        # projected underwater areas (V-sections) [m^2]
    A_y = 1.0 * 0.192 * 0.6
    A_z = p["float"]["Awp"]
    area = np.tile([A_x / 4, A_y / 4, A_z / 4], (4, 1))
    return {"option": 1, "cd": np.tile(cd, (4, 1)), "ca": np.zeros((4, 3)), "area": area, "VME": np.zeros(4),
            "rgME": rg, "z": np.tile([0.0, 0.0, 1.0], (4, 1))}


def spectrum_file(run, t0, t1, path, src=1, fmin=0.07, fmax=2.0, t_pre=100.0, scale=1.0):
    """spectrumImport file (f [Hz], S [m^2/Hz], phase [rad]) whose sum of cosines reproduces the
    reconstructed incident wave at the WEC over [t0, t1), shifted to simulation time t_pre.
    ``scale`` multiplies the wave amplitudes (small-amplitude checks)."""
    t, e, f, E = reconstruct(run, t0, t1, src=src)
    if scale != 1.0:
        E, e = E * scale, e * scale
    tc.write_spectrum_file(f, E, t.size, path, t_pre, fmin, fmax)
    return t, e


def ring_added_mass(h5_dir):
    """BEM heave / surge added mass of the ring at the reference frequency (``bem_info.json``)."""
    info = json.loads((Path(h5_dir) / "bem_info.json").read_text())
    return info["ring_added_mass_heave"], info["ring_added_mass_surge"]


def morison_ring_kc(p, law="triton_d5_heave", surge_law="triton_d5_surge", cd_horiz=5.0, cd_scale=1.0,
                    ca_scale=1.0, added_mass=None, n=12, area="annulus"):
    """Ring drag from published heave-plate laws, evaluated per element from the instantaneous KC
    (``wecsim.core.heave_plate``): 12 heave elements (plan area, Cd(KC) of ``law`` on the heave
    axis, KC = 2 pi a / OD), 12 horizontal elements (side area 2 OD h, Cd(KC) of ``surge_law``,
    or the constant ``cd_horiz`` if None) and, if ``ca_scale != 1``, 12 inertia-only elements that
    scale the BEM added mass by ``ca_scale`` (no Froude-Krylov term: the excitation is in the BEM).
    ``cd_scale`` multiplies every drag coefficient (uncertainty studies)."""
    from wecsim.core.heave_plate import heave_plate_coefficients
    th = np.arange(n) * 2 * np.pi / n
    r = tp.RING_R_ATTACH
    cg = np.asarray(p["ring"]["cg"])
    zc = tp.mb.RING_BOTTOM + tp.mb.RING_H / 2 + p["ring"].get("dz", 0.0)
    rg = np.column_stack([p["ring"]["dx"] + r * np.cos(th) - cg[0], r * np.sin(th), np.full(n, zc - cg[2])])
    OD = 2 * tp.mb.RING_RO
    # heave reference area: the annulus (default) or the full disc of diameter OD (3.0x larger).
    # D5 does not state which one its Cd refers to (see the validation page, WP1).
    A_plan = np.pi * (tp.mb.RING_RO ** 2 - (0.0 if area == "disc" else tp.mb.RING_RI ** 2))
    A_side = 2 * tp.mb.RING_RO * tp.mb.RING_H
    z0 = np.zeros((n, 3))
    sets = [dict(rg=rg, cd=np.tile([0.0, 0.0, 3.0 * cd_scale], (n, 1)), ca=z0, area=np.tile([0, 0, A_plan / n], (n, 1)),
                 V=np.zeros(n)),
            dict(rg=rg, cd=np.tile([cd_horiz * cd_scale, cd_horiz * cd_scale, 0.0], (n, 1)), ca=z0,
                 area=np.tile([A_side / n, A_side / n, 0.0], (n, 1)), V=np.zeros(n))]
    coef = [heave_plate_coefficients(OD, law, axes=(0, 0, 1), cd_scale=cd_scale, elements=range(n))]
    if surge_law:
        coef.append(heave_plate_coefficients(OD, surge_law, axes=(1, 1, 0), cd_scale=cd_scale,
                                             elements=range(n, 2 * n)))
    if ca_scale != 1.0:
        A33, A11 = added_mass
        V = tp.RING_DRY_MASS / 1000.0 - p["ring"]["net_weight"] / (1000.0 * 9.81)   # displaced (solid) volume
        V = max(V, 1e-3)
        dca = (ca_scale - 1.0) * np.array([A11, A11, A33]) / (1000.0 * V)
        sets.append(dict(rg=rg, cd=z0, ca=np.tile(dca, (n, 1)), area=z0, V=np.full(n, V / n)))
    cat = lambda k: np.concatenate([st[k] for st in sets])  # noqa: E731
    m = len(sets) * n
    return {"option": 1, "cd": cat("cd"), "ca": cat("ca"), "area": cat("area"), "VME": cat("V"), "rgME": cat("rg"),
            "z": np.tile([0.0, 0.0, 1.0], (m, 1)), "coefficients": coef, "froudeKrylov": 0}


PANEL_CD = (1.0, 1.0, 1.9)


CLOSED_MESHES = {   # watertight float meshes (rows: n_side below the chine, n_top in the freeboard)
    "coarse": dict(nx=32, n_side=6, n_bot=3, n_top=3, n_deck=4),
    "medium": dict(nx=48, n_side=8, n_bot=4, n_top=4, n_deck=6),
    "fine": dict(nx=96, n_side=24, n_bot=8, n_top=16, n_deck=12),
}


def write_closed_float_stl(p, out_dir, coarse=False, mesh=None):
    """Watertight float STL (relative to the CoG) for panel drag / nonlinear hydro.  ``mesh`` is a
    key of :data:`CLOSED_MESHES` (default: ``coarse`` if ``coarse`` else ``medium``)."""
    mesh = mesh or ("coarse" if coarse else "medium")
    kw = CLOSED_MESHES[mesh]
    path = Path(out_dir) / ("float_closed_coarse.stl" if mesh == "coarse" else
                            "float_closed.stl" if mesh == "medium" else f"float_closed_{mesh}.stl")
    P = tp.mb.float_closed_panels(p["float"]["q"], **kw) + np.array([0.0, 0.0, p["float"].get("dz", 0.0)])
    tc.write_stl(P, path, shift=-np.asarray(p["float"]["cg"]), name="float")
    return path


def build_case(name, p, h5, wave_file, t_end, dt=0.01, ramp=20.0, cd_ring=(3.0, 5.0), cd_float=(1.0, 1.0, 1.0),
               endstops=True, damper="carreau", c_linear=None, k_t=None, pretension=None,
               pto_friction=False, pto_inertia=False, friction_scale=1.0,
               ring_drag="constant", ring_law="triton_d5_heave", ring_surge_law="triton_d5_surge",
               ring_cd_scale=1.0, ring_ca_scale=1.0,
               float_drag="morison", panel_cd=PANEL_CD, float_cd_scale=1.0,
               nonlinear=0, nonlinear_dt=0.0, inertia_scale=(1.0, 1.0, 1.0), float_stl=None, ring_stl=None,
               mooring=None, float_mesh=None, ring_area="annulus", b2b=1):
    """pywecsim case of the 1:30 model.  The defaults are the original (pre-WP1-4) model; the
    options switch on PTO friction/inertia (WP4), nonlinear hydrostatics + Froude-Krylov on the
    float (``nonlinear`` = 1 or 2, WP3), KC-dependent ring drag (``ring_drag='kc'``) and panel drag
    on the float (``float_drag='panel'``) (WP1), and scale factors for the uncertainty ensemble.
    ``mooring`` overrides the mooring plugin (submerged configuration).  ``nonlinear_dt`` is the
    update interval of the nonlinear forces (held in between); the default updates them every
    time step: the earlier 0.05 s hold lags the hydrostatic stiffness and inflates the response
    (``wp3_checks.py``).  ``b2b`` = 1 (default) keeps the float-ring cross-body radiation terms
    of the coupled BEM (added mass, damping, radiation IRF); ``b2b=0`` drops them (the setting of
    every run before the b2b fix, kept as the ``*_b2b0`` variants)."""
    from wecsim import bodyClass, constraintClass, simulationClass, waveClass
    if k_t is not None:
        p = json.loads(json.dumps(p))
        p["tendons"]["k_t"] = k_t
    cache = Path(h5).parent
    simu = simulationClass()
    simu.startTime, simu.endTime, simu.dt, simu.rampTime = 0.0, float(t_end), dt, ramp
    simu.cicEndTime = 10.0
    simu.stateSpace = 1
    simu.addedMassMethod = "implicit"
    simu.rho, simu.gravity = p["rho"], p["g"]
    simu.verbose = 0
    simu.b2b = int(b2b)
    if nonlinear:
        simu.nonlinearDt = max(dt, nonlinear_dt)
    waves = waveClass("spectrumImport")
    waves.spectrumFile = str(wave_file)
    waves.waterDepth = p["depth"]
    waves.direction = 180.0
    bf = bodyClass(str(h5))
    if float_stl is None:
        float_stl = (write_closed_float_stl(p, cache, coarse=bool(nonlinear) or float_drag == "panel", mesh=float_mesh)
                     if (nonlinear or float_drag == "panel") else cache / "float.stl")
    bf.geometryFile = str(float_stl)
    bf.mass = p["float"]["mass"]
    bf.inertia = list(np.asarray(p["float"]["inertia"]) * np.asarray(inertia_scale))
    if float_drag == "panel":
        bf.panelDrag = dict(cd=list(np.asarray(panel_cd, float) * float_cd_scale), side="upstream",
                            wetted="instantaneous", update="step", max_panels=200)
    else:
        bf.morisonElement = morison_float(p, tuple(np.asarray(cd_float, float) * float_cd_scale))
    bf.nonlinearHydro = int(nonlinear)
    br = bodyClass(str(h5))
    br.geometryFile = str(ring_stl or cache / "ring.stl")
    br.mass = p["ring"]["mass"]
    br.inertia = list(p["ring"]["inertia"])
    if ring_drag == "kc":
        br.morisonElement = morison_ring_kc(p, ring_law, ring_surge_law, cd_horiz=cd_ring[1], cd_scale=ring_cd_scale,
                                            ca_scale=ring_ca_scale, added_mass=ring_added_mass(cache), area=ring_area)
    else:
        br.morisonElement = morison_ring(p, cd_ring[0] * ring_cd_scale, cd_ring[1] * ring_cd_scale)
    c1 = constraintClass("c1", "Floating (6DOF)", base="world", follower=1)
    c1.location = list(p["float"]["cg"])
    c2 = constraintClass("c2", "Floating (6DOF)", base="world", follower=2)
    c2.location = list(p["ring"]["cg"])
    tendon = TendonPTOPlugin(p, endstops=endstops, damper=damper, c_linear=c_linear, friction=pto_friction,
                             inertia=pto_inertia, friction_scale=friction_scale)
    moor = mooring if mooring is not None else QuasiStaticMooringPlugin(p, pretension=pretension)
    return dict(simu=simu, waves=waves, body=[bf, br], constraint=[c1, c2], plugins=[tendon, moor])


StaticBalancePlugin = tc.StaticBalancePlugin


def run_case(case):
    from wecsim import wecSim
    tendon, moor = case["plugins"]
    bal = StaticBalancePlugin(tendon, moor)
    out = wecSim(case["simu"], case["waves"], case["body"], case["constraint"], [], plugins=[tendon, moor, bal])
    return out, bal
