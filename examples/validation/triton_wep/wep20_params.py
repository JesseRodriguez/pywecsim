"""All Triton 1:20 (Wave Energy Prize, MHKDR 200) model parameters, with their source.

Sources: TP = Oscilla_Test_Plan.docx (Table 1 PTO kinematics, Table 2 mass properties, Table 3
tether lengths, Table 4 mooring anchors, Figs. 20-21 and 24-25 drawings), LOG = run log
("Oscilla MASK_Test Runs.xlsx") and the notes of the results workbook, DATA = the still-water
segment of each run or ``pto20.py``.

Orientation (from the data, see ``docs/validation/triton_wep.md``): the squared end of the hull,
which carries the single PTO (tether 1) and the single mooring line (line 1, anchor A), faces
the waves.  During the waves the float drifts towards -x_NP while tether 1 sits at +x_NP, and
the tension of line 1 rises (it is the up-wave line).  Body frame: x towards that bow, y to port,
z up, origin at the centre of the plan outline on the SWL; the waves travel towards -x
(``waves.direction = 180``).  Tether 2 is on the port side (payout2 - payout3 is in phase with
the measured roll), tether 3 on starboard.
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
import wep20_data as wd  # noqa: E402

RHO, G = 1000.0, 9.81            # MASK: fresh water
ASSETS = HERE.parents[2] / "docs/assets/triton_wep"

# ---- float (TP Table 2, "1:20 scale (target)"; no as-built values were published)
FLOAT_MASS = 95.0
FLOAT_ZG = -0.288 + 0.280        # VCG 280 mm above the bottom, draft 288 mm
FLOAT_XG_DOC = -0.105            # "105 mm behind centre" (equal to the documented LCB)
FLOAT_INERTIA = np.array([16.1, 12.5, 16.86])   # roll, pitch, yaw about the CoG [kg m^2]

# ---- PTO / tether attachment points (sheave axles digitised from TP Fig. 24)
FAIRLEAD_XY = np.array([[0.534, 0.0], [-0.401, 0.392], [-0.401, -0.392]])   # bow, port, stbd
TETHER_LENGTH = {75.0: 2.59, 37.5: 1.30}       # TP Table 3 (1:20 scale) [m]
K_TETHER = 5.0e4                 # N/m: 3 mm Amsteel (EA ~ 2e5 N) over ~2.6 m + load cell, shackles (estimate)
THETA_STOP = np.deg2rad(121.0)   # end stops (spot checks: +121.4 / -122.8 deg)
K_ENDSTOP = 1.0e5                # N/m at the tether: air cylinder bottoming (stiff; assumed)

# ---- heave plate (TP Table 2, Fig. 25)
PLATE_DRY_MASS = 148.75 + 70.325          # underwater mass + buoyancy [kg]
PLATE_STRUCT_VOLUME = 0.070325            # m^3 (buoyancy 70.3 kg)
PLATE_INERTIA_DRY = np.array([66.38, 66.38, 108.4])
PLATE_VCG_ABOVE_BOTTOM = 0.1514
PLATE_ATTACH_ANGLES = np.deg2rad([0.0, 120.0, -120.0])    # 3 gussets at 120 deg on the rim

# ---- mooring (TP Section 6.1, Table 4, Fig. 20-21)
ANCHORS = np.array([[15.1, 0.0, -6.10], [-6.2, 13.8, -6.10], [-6.2, -13.8, -6.25]])
MOOR_FAIRLEADS = np.array([[mb.X_BOW, 0.0, 0.0], [-0.437, 0.570, 0.0], [-0.437, -0.570, 0.0]])
MOOR_UPPER = 5.0                 # "~5 m" upper line (re-solved from the still-water tension)
MOOR_LOWER = 11.37               # lower line (TP Table 4)
BUOY_V = np.pi * 0.05 ** 2 * 0.1966       # foam cylinder 100 x 196.6 mm (Fig. 21)
BUOY_D = 0.100
BUOY_MASS = 0.30                 # assumed (foam + aluminium hardware)
K_LINE = 2.0e4                   # 7/64" Amsteel + load cell [N/m] (estimate)
K_BUNGEE = 300.0                 # bungee in series from Test 16 on (LOG); stiffness not documented

# ---- NaturalPoint origin marker (TP Table 5: hard-mounted LED 0.806 m from the bow on the
# centreline; the four taped markers are ~0.2 m lower; height above the SWL is estimated)
NP_MARKER = np.array([mb.X_BOW - 0.806, 0.0, 0.30])


def tether_pct(test):
    """Tether length setting from the LOG notes: 75 % in Tests 1-7, 37.5 % from Test 8,
    75 % from Test 12, 37.5 % from Test 19, 75 % from Test 24."""
    if 8 <= test <= 11 or 19 <= test <= 23:
        return 37.5
    return 75.0


def _pto_json():
    return json.loads((ASSETS / "pto_identification.json").read_text())


def float_geometry(F_tether_total=None, pid=None):
    """Depth scale of the hull from the mean floating weight over the identified runs."""
    pid = pid or _pto_json()
    tot = F_tether_total or np.mean([r["static_total_tether"] for r in pid["runs"].values()])
    V = (FLOAT_MASS * G + tot) / (RHO * G)
    s = mb.solve_depth_scale(V)
    return s, mb.hydrostatics(mb.float_panels(s)), V


def build(test, pid=None, geom=None, write=False):
    pid = pid or _pto_json()
    run = pid["runs"][str(test)]
    names = ("bow", "port", "stbd")
    F0 = np.array([run["pto"][n]["static_tether"] for n in names])
    k_spring = np.array([run["pto"][n]["spring"]["k"] for n in names])
    damp = [run["pto"][n]["damper"]["power"] for n in names]
    s, hs, V = geom or float_geometry(pid=pid)
    pct = tether_pct(test)
    L = TETHER_LENGTH[pct]

    # fairleads on the hull bottom
    zf = np.array([-mb.hull_depth_at(x, y, s) for x, y in FAIRLEAD_XY])
    P_f = np.column_stack([FAIRLEAD_XY, zf])
    # plate: top plane z_top with the mean tether length L, x offset from the horizontal balance
    dx = 0.0
    z_top = float(np.mean(zf)) - L
    for _ in range(60):
        P_r = np.column_stack([dx + mb.PLATE_RM * np.cos(PLATE_ATTACH_ANGLES), mb.PLATE_RM * np.sin(PLATE_ATTACH_ANGLES),
                               np.full(3, z_top)])
        d = P_f - P_r
        Lj = np.linalg.norm(d, axis=1)
        dx += np.sum(F0 * d[:, 0] / Lj) / np.sum(F0 / Lj)
        z_top += float(np.mean(Lj) - L)
    u = d / Lj[:, None]
    Tz = float(np.sum(F0 * u[:, 2]))
    # float CoG: x from the still-water pitch balance with the reconstructed hull
    Tx_mom = float(np.sum(F0 * u[:, 2] * P_f[:, 0]))
    xg = (RHO * G * hs["volume"] * hs["xb"] - Tx_mom) / (FLOAT_MASS * G)
    # plate rigid body = envelope (with trapped water) + net weight
    plate_mesh = mb.plate_panels(z_top)
    V_env = tc.closed_volume(plate_mesh)
    m_plate = RHO * V_env + Tz / G
    m_w = m_plate - PLATE_DRY_MASS
    zc_dry = z_top - mb.PLATE_A + PLATE_VCG_ABOVE_BOTTOM
    zc_w = z_top - 4 * mb.PLATE_A_IN / (3 * np.pi)
    zg_plate = (PLATE_DRY_MASS * zc_dry + m_w * zc_w) / m_plate
    I_plate = PLATE_INERTIA_DRY + m_w * np.array([mb.PLATE_RM ** 2 / 2, mb.PLATE_RM ** 2 / 2, mb.PLATE_RM ** 2])
    # mooring
    k_upper = 1.0 / (1.0 / K_LINE + 1.0 / K_BUNGEE) if test >= 16 else K_LINE
    p = dict(
        test=test, sea=run["sea"], rho=RHO, g=G, depth=wd.DEPTH, tether_pct=pct,
        float=dict(mass=FLOAT_MASS, cg=[xg, 0.0, FLOAT_ZG], cg_doc=[FLOAT_XG_DOC, 0.0, FLOAT_ZG],
                   inertia=FLOAT_INERTIA.tolist(), depth_scale=s, target_volume=V, **hs),
        plate=dict(mass=m_plate, trapped_water=m_w, cg=[dx, 0.0, zg_plate], dx=dx, z_top=z_top, inertia=I_plate.tolist(),
                   envelope_volume=V_env, net_weight=Tz),
        tendons=dict(fairlead=P_f.tolist(), padeye=P_r.tolist(), length=Lj.tolist(), static_tension=F0.tolist(),
                     k_t=K_TETHER),
        pto=dict(k=k_spring.tolist(), F0=F0.tolist(), power=[dict(C=d_["C"], n=d_["n"]) for d_ in damp],
                 linear=[run["pto"][n]["damper"]["linear"]["c"] for n in names],
                 endstop=dict(k=K_ENDSTOP, x0=wd.R_SHEAVE * THETA_STOP),
                 # sheave/fairlead friction and PTO inertia from this run's force balance (WP4)
                 friction=(dict(Fc=[run["pto"][n]["friction"]["Fc"] for n in names],
                                c_v=[run["pto"][n]["friction"]["c_v"] for n in names],
                                v_eps=[run["pto"][n]["friction"]["v_eps"] for n in names],
                                m=[run["pto"][n]["friction"]["m"] for n in names])
                           if all("friction" in run["pto"][n] for n in names) else None)),
        mooring=dict(anchors=ANCHORS.tolist(), fairleads=MOOR_FAIRLEADS.tolist(), upper=MOOR_UPPER, lower=MOOR_LOWER,
                     k_upper=k_upper,
                     k_lower=K_LINE, buoy_volume=BUOY_V, buoy_diameter=BUOY_D, buoy_mass=BUOY_MASS,
                     static_tension=run["static_mooring"]),
        np_marker=NP_MARKER.tolist(),
    )
    if write:
        ASSETS.mkdir(parents=True, exist_ok=True)
        (ASSETS / f"model_params_T{test}.json").write_text(json.dumps(p, indent=1))
    return p


def build_all(tests, write=True):
    pid = _pto_json()
    geom = float_geometry(pid=pid)
    out = {str(t): build(t, pid, geom) for t in tests}
    if write:
        ASSETS.mkdir(parents=True, exist_ok=True)
        (ASSETS / "model_params.json").write_text(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    import pto20
    ps = build_all(pto20.TESTS)
    for t, p in ps.items():
        print(t, p["sea"], p["tether_pct"], "xg", round(p["float"]["cg"][0], 4), "s", round(p["float"]["depth_scale"], 4),
              "plate m", round(p["plate"]["mass"], 1), "mw", round(p["plate"]["trapped_water"], 1), "dx", round(p["plate"]["dx"], 3),
              "ztop", round(p["plate"]["z_top"], 3), "zg", round(p["plate"]["cg"][2], 3), "fair", np.round(p["tendons"]["fairlead"], 3).tolist())
