"""Reader for the Oscilla Power Triton 1:50 Wave Energy Prize tests (MHKDR submission 187).

UMaine Harold Alfond W2 basin (30 x 9 x 5 m), January 2016.  ``Unprocessed Data/R <case> Oscilla.csv``
holds four time bases side by side (comma + tab separated):

==========================  ===============================================================
wave (128 Hz)               ``t_wave``, ``eta`` (N, 2): wave probes #1, #2 [m]
position (64 Hz)            ``t_pos``, ``pos`` (N, 6): float surge, sway, heave [m], roll,
                            pitch, yaw [deg] (body #1)
PTO (~125 Hz)               ``t_pto``, ``vel`` / ``force`` / ``power`` (N, 3): kinematic [m/s],
                            dynamic [N] and power [W] of PTO #1..3
additional (~125 Hz)        ``t_add``, stern / bow mooring [N], pressures [kPa],
                            ``tension`` / ``spring`` [N], ``lvdt`` [mm] (N, 3) per arm
==========================  ===============================================================

Known defect (verified in ``wep50.py``): in the 0 deg / inverse-steepness-80 set the motion
columns of M2-M5 hold the motion of the next case (M5 and M6 are identical), so the float
motions are taken from the steepness-40 runs only.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

DEFAULT_DATA = Path("/Users/scsl/Documents/WECStuff/data/triton_wep/1to50/extracted/1 - Data")
CACHE = Path(__file__).resolve().parent / "_cache"
# nominal regular waves (model scale, from the SSTF "Weighting" sheet: full-scale T, H / scale)
SCALE = 50.0
FULL_T = {"M1": 6.5, "M2": 7.5, "M3": 9.5, "M4": 10.5, "M5": 12.5, "M6": 13.5, "M7": 14.5}
POLY = {"P1": "Test Hs=1.75, Tp=5.8", "P2": "Test Hs=2.5, Tp=8.95", "P3": "Test Hs=5.2, Tp=15.5",
        "P4": "Test Hs=2.7, Tp=12.5", "P5": "Test Hs=1.35, Tp=11.4"}


def case_file(case, data=DEFAULT_DATA, processed=False):
    """``case`` like 'M3 s 40, 0' or 'P2'."""
    name = POLY.get(case, case)
    pre = "P" if processed else "R"
    sub = "Processed Data" if processed else "Unprocessed Data"
    return Path(data) / sub / f"{pre} {name} Oscilla.csv"


def _parse(path):
    with open(path, "r", errors="replace") as f:
        head = [h.strip() for h in f.readline().split(",")]
        f.readline()
        rows = []
        for line in f:
            parts = [p.strip() for p in line.split(",")]
            rows.append(parts[:len(head)])
    head = [h for h in head]
    ncol = len(head)
    arr = np.full((len(rows), ncol), np.nan)
    for i, r in enumerate(rows):
        for j, v in enumerate(r):
            if v:
                try:
                    arr[i, j] = float(v)
                except ValueError:
                    pass
    return head, arr


@dataclass
class Case50:
    name: str
    t_wave: np.ndarray
    eta: np.ndarray
    t_pos: np.ndarray
    pos: np.ndarray
    t_pto: np.ndarray
    vel: np.ndarray
    force: np.ndarray
    power: np.ndarray
    t_add: np.ndarray = None
    moor: np.ndarray = None
    tension: np.ndarray = None
    spring: np.ndarray = None
    lvdt: np.ndarray = None
    raw: dict = field(default_factory=dict, repr=False)


def load_case(case, data=DEFAULT_DATA, cache=True):
    key = case.replace(" ", "_").replace(",", "")
    cp = CACHE / f"wep50_{key}.npz"
    if cache and cp.exists():
        d = dict(np.load(cp))
    else:
        head, a = _parse(case_file(case, data))
        col = {h: i for i, h in enumerate(head)}

        def g(*names):
            return np.column_stack([a[:, col[n]] for n in names])

        def clean(t, *x):
            ok = np.isfinite(t)
            return [t[ok]] + [y[ok] for y in x]

        d = {}
        d["t_wave"], d["eta"] = clean(a[:, col["Wave Time"]], g("Wave Probe #1", "Wave Probe #2"))
        d["t_pos"], d["pos"] = clean(a[:, col["Position Time"]], g(*[f"{m} Position Body #1" for m in
                                                                      ("Surge", "Sway", "Heave", "Roll", "Pitch", "Yaw")]))
        d["t_pto"], d["vel"], d["force"], d["power"] = clean(
            a[:, col["PTO Time"]], g(*[f"Kinematic PTO #{i}" for i in (1, 2, 3)]),
            g(*[f"Dynamic PTO #{i}" for i in (1, 2, 3)]), g(*[f"Power PTO #{i}" for i in (1, 2, 3)]))
        tcol = [h for h in head if h.startswith("Time- Additional")]
        if tcol:
            lv = [h for h in head if h.startswith("LVDT")]
            d["t_add"], d["moor"], d["tension"], d["spring"], d["lvdt"] = clean(
                a[:, col[tcol[0]]], g("Stern Mooring Load Cell", "Bow Mooring Load Cell"),
                g("Tension LC Arm 1 CH26", "Tension LC Arm 2 CH27", "Tension LC Arm 3 CH25"),
                g("Spring LC Arm 1 CH28", "Spring LC Arm 2 CH30", "Spring LC Arm 3 CH29"), g(*lv))
        CACHE.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cp, **d)
    return Case50(name=case, **{k: d.get(k) for k in ("t_wave", "eta", "t_pos", "pos", "t_pto", "vel", "force", "power",
                                                        "t_add", "moor", "tension", "spring", "lvdt")}, raw=d)
