"""All Triton model parameters, with their source.

Sources: D6 = tank test plan + drawings, D9 = tank test report, D10 = content model,
"waves" = D6_Tank_Test_Plan_Waves.xlsx (test log), "data" = the WT16-18 records (still-water
segment before the waves arrive, or the PTO identification of ``pto_identification.py``).
Body frame: x towards the bow (upwave), z up, origin at the float outline centre on the static
waterline.  The waves therefore travel towards -x (``waves.direction = 180``).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import mesh_builder as mb
import triton_data as td

RHO, G = 1000.0, 9.81           # fresh water (D10: 1000 kg/m^3, 15 degC)
ASSETS = Path(__file__).resolve().parents[3] / "docs/assets/triton"

# ---- float (D6 sheet 3, waves log)
FLOAT_MASS = 25.426 + 1.0       # waves log J40: dry weight 25.426 kg + 1 kg trim ballast in the sump
FLOAT_CG_DRAWING = np.array([-0.0175, 0.0036, -0.0193])   # D6 sheet 3 (25.1 kg configuration)
SUMP_Z = -0.15                  # assumed height of the 1 kg trim ballast (not documented)
FLOAT_INERTIA = np.array([1.18, 2.25, 3.13])               # D6 sheet 3, about the CoG [kg m^2]

# ---- tendon attachment points (not dimensioned; measured off D6 sheets 3 and 6, see docs)
FAIRLEAD_XY = np.array([[0.355, 0.0], [-0.290, 0.250], [-0.290, -0.250]])   # bow, port, stbd
RING_R_ATTACH = 0.550           # mid-wall radius of the ring (OD 1210 / ID 990)
RING_ATTACH_ANGLES = np.deg2rad([0.0, 120.0, -120.0])
RING_EYE_HEIGHT = 0.069         # padeyes above the ring top (289 - 220 mm, D6 sheet 2)
RING_COG_ABOVE_BOTTOM = 0.115   # D6 sheet 3
RING_INERTIA_DRY = np.array([10.95, 10.95, 17.90])         # D6 sheet 3
RING_DRY_MASS = 73.0            # D6 test plan p.4

# ---- tendons
TENDON_STIFFNESS = 4.0e4        # N/m, 2 mm UHMWPE line + load cell + shackles over ~1.7 m (estimate)

# ---- mooring (D6 sheet 4, D9 Table 1)
MOOR_FAIRLEAD_X = 0.535         # mooring eyes at the hull ends (1070 mm eye to eye), on the waterline
MOOR_BUOY_X = 2.25              # subsurface/line float positions (4.5 m circle)
MOOR_ANCHOR_X = 10.0            # anchors on the 20 m circle, on the flume floor
MOOR_K_UPPER = 1.1 * 175.127    # steel spring 1.1 lb/in [N/m]
MOOR_K_LOWER = 0.2 * 175.127    # rubber cord 0.2 lb/in [N/m]
MOOR_BUOY_VOLUME = 0.0015       # m^3
MOOR_BUOY_DIAMETER = 0.11       # assumed (vertical cylinder; not documented)
MOOR_BUOY_MASS = 0.15           # assumed [kg]


def hull_z_at(x, y, q):
    """Hull surface height at plan position (x, y) of the reconstructed float."""
    b = float(mb.half_beam(x))
    zk = float(mb.keel_depth(x))
    bb = mb.BOTTOM_RATIO * b
    ay = abs(y)
    if ay <= bb:
        return zk
    t = 1 - ((ay - bb) / (b - bb)) ** q
    return zk * t


def static_from_data(data=td.DEFAULT_DATA):
    """Still-water means averaged over WT16-18."""
    st = [td.static_values(td.load_run(n, data)) for n in td.RUNS]
    return dict(moor=np.mean([s["moor"] for s in st], 0).tolist(),
                F_tether=np.mean([s["F_tether"] for s in st], 0).tolist(),
                F_spring=np.mean([s["F_spring"] for s in st], 0).tolist())


def build(data=td.DEFAULT_DATA, pto_json=None, write=True):
    pto = json.loads(Path(pto_json or ASSETS / "pto_identification.json").read_text())["summary"]
    st = static_from_data(data)
    tn = ("bow", "port", "stbd")
    F0 = np.array([pto[t]["F0"] for t in tn])                 # static tension = spring preload
    k_spring = np.array([pto[t]["k"] for t in tn])
    carreau = [pto[t]["carreau_pooled"] for t in tn]
    es = pto["endstop_bow_pooled"]["upper"]
    fric = [pto[t].get("friction_pooled") for t in tn]

    # float CoG including the trim ballast
    m0 = FLOAT_MASS - 1.0
    cg_f = (m0 * FLOAT_CG_DRAWING + 1.0 * np.array([0.0, 0.0, SUMP_Z])) / FLOAT_MASS
    # ring attachment (padeye) height and ring CoG
    z_ring_bottom = mb.RING_BOTTOM
    z_attach = z_ring_bottom + mb.RING_H + RING_EYE_HEIGHT
    z_cg_ring = z_ring_bottom + RING_COG_ABOVE_BOTTOM

    # iterate: hull fullness q (sets the fairlead heights) <-> target volume (needs tendon angles)
    q = 1.12
    for _ in range(6):
        zf = np.array([hull_z_at(x, y, q) for x, y in FAIRLEAD_XY])
        P_f = np.column_stack([FAIRLEAD_XY, zf])
        # ring x-offset: horizontal equilibrium of the ring under the three static tensions
        dx_ring = 0.0
        for _ in range(50):
            P_r = np.column_stack([dx_ring + RING_R_ATTACH * np.cos(RING_ATTACH_ANGLES),
                                   RING_R_ATTACH * np.sin(RING_ATTACH_ANGLES), np.full(3, z_attach)])
            d = P_f - P_r
            L = np.linalg.norm(d, axis=1)
            Fx = np.sum(F0 * d[:, 0] / L)
            dx_ring += Fx / np.sum(F0 / L)
        u = d / L[:, None]                       # unit vectors ring -> float
        Tz = float(np.sum(F0 * u[:, 2]))         # vertical pull of the tendons on the float
        target_volume = (FLOAT_MASS * G + Tz) / (RHO * G)
        q = mb.solve_fullness(target_volume)
    hs = mb.hydrostatics(mb.float_panels(q))

    # ring mass: hydrodynamic envelope volume (trapped water moves with the ring) + net weight
    V_ring = mb.closed_volume(mb.ring_panels())
    ring_mass = RHO * V_ring + Tz / G
    trapped = ring_mass - RING_DRY_MASS
    ro, ri, h = mb.RING_RO, mb.RING_RI, mb.RING_H
    Izz_w = trapped * (ro ** 2 + ri ** 2) / 2
    Ixx_w = trapped * ((ro ** 2 + ri ** 2) / 4 + h ** 2 / 12)
    ring_inertia = RING_INERTIA_DRY + np.array([Ixx_w, Ixx_w, Izz_w])

    p = dict(
        rho=RHO, g=G, depth=td.DEPTH,
        float=dict(mass=FLOAT_MASS, cg=cg_f.tolist(), inertia=FLOAT_INERTIA.tolist(), q=q,
                   volume=hs["volume"], cb=[hs["xb"], 0.0, hs["zb"]], Awp=hs["Awp"]),
        ring=dict(mass=ring_mass, trapped_water=trapped, cg=[dx_ring, 0.0, z_cg_ring], dx=dx_ring,
                  inertia=ring_inertia.tolist(), envelope_volume=V_ring, net_weight=Tz),
        tendons=dict(fairlead=P_f.tolist(), ring_attach=P_r.tolist(), length=L.tolist(),
                     static_tension=F0.tolist(), k_t=TENDON_STIFFNESS,
                     measured_static_tether=st["F_tether"], measured_static_spring=st["F_spring"]),
        pto=dict(k=k_spring.tolist(), F0=F0.tolist(),
                 carreau=[dict(c0=c["c0"], vc=c["vc"], n=c["n"]) for c in carreau],
                 # sheave/chain friction and inertia from the load-cell force balance (WP4)
                 friction=(None if any(f is None for f in fric) else
                           dict(Fc=[f["Fc"] for f in fric], c_v=[f["c_v"] for f in fric],
                                v_eps=[f["v_eps"] for f in fric], m=[f["m"] for f in fric])),
                 endstop=dict(k_theta=es["k"], theta0_deg=es["theta0_deg"],
                              k=es["k"] / td.R_SHEAVE, x0=td.R_SHEAVE * np.deg2rad(es["theta0_deg"]))),
        mooring=dict(fairlead_x=MOOR_FAIRLEAD_X, buoy_x=MOOR_BUOY_X, anchor_x=MOOR_ANCHOR_X,
                     k_upper=MOOR_K_UPPER, k_lower=MOOR_K_LOWER, buoy_volume=MOOR_BUOY_VOLUME,
                     buoy_diameter=MOOR_BUOY_DIAMETER, buoy_mass=MOOR_BUOY_MASS,
                     static_tension=st["moor"]),
    )
    if write:
        ASSETS.mkdir(parents=True, exist_ok=True)
        (ASSETS / "model_params.json").write_text(json.dumps(p, indent=1))
    return p


if __name__ == "__main__":
    import pprint
    pprint.pprint(build())


def pto_block_from_run(pid, run, base_pto):
    """The ``pto`` block of ``model_params.json`` identified on one calibration run only
    (spring k and preload, Carreau damper, friction and inertia of ``pid['runs'][run]``), for
    cross-validation on the other runs.  The end-stop law is taken from ``base_pto``: it cannot be
    identified from a single run (WT16 has 9 contact samples), and it only affects the extremes."""
    tn = ("bow", "port", "stbd")
    tt = pid["runs"][run]["tendons"]
    fr = [tt[t]["friction"] for t in tn]
    out = dict(base_pto)
    out.update(k=[tt[t]["spring"]["k"] for t in tn], F0=[tt[t]["spring"]["F0"] for t in tn],
               carreau=[{q: tt[t]["damper"]["carreau"][q] for q in ("c0", "vc", "n")} for t in tn],
               friction=dict(Fc=[f["Fc"] for f in fr], c_v=[f["c_v"] for f in fr],
                             v_eps=[f["v_eps"] for f in fr], m=[f["m"] for f in fr]),
               calibration_run=run)
    return out
