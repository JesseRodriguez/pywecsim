"""Reader for the Oscilla Power Triton 1:20 Wave Energy Prize tank tests (MHKDR submission 200).

Carderock MASK basin, September 2016, water depth 20 ft (6.1 m), fresh water.  The data are
*not* distributed with pywecsim; download the MHKDR 200 zips ("2-1/2-2 Test_Data LabVIEW",
"2-3/2-4 Test_Data NaturalPoint") and pass the folder that contains the extracted
``2-1 - Test_Data, Runlist, LabVIEW 1`` etc. with ``--data``.

LabVIEW ``SPOT #n.dat`` (tab-separated ASCII, 50 Hz, engineering units after the file's own
calibration; columns are matched by name):

==================  =========================================================================
``t``               time [s]
``torque``          (N, 3) damper torque [N m] (load cell x 176.3 mm torque arm)
``theta``           (N, 3) sheave rotation [rad] (incremental encoder, 2540 counts/rev)
``F_spring``        (N, 3) air-spring load cell [N] (sign flipped: compression positive)
``F_tether``        (N, 3) tether tension at the heave plate [N] (load cell in kg x g)
``moor``            (N, 3) mooring tensions [N] (load cells in lb), lines 1..3
``eta``             (N, 15) wave gauges OSSI-01..15 [m] (inches, mean of the pre-wave
                    still-water segment removed, **sign inverted**: the logged OSSI channels
                    are positive downwards - every gauge has negative skewness, -0.1 to -0.3
                    in IWS1/IWS2, and the model response is in anti-phase with the logged
                    elevation in every channel, tether tensions included)
``P_pto``           (N, 3) PTO power recorded by the DAQ [W]
==================  =========================================================================

Tether / PTO numbering: 1 = the single (bow) PTO on the squared end of the hull, 2 and 3 = the
two PTOs at the rounded end (see ``wep20_params``).  Tether payout ``x = R_SHEAVE * theta``.

NaturalPoint ``Oscilla_spot<n>.csv`` (50 Hz; right-handed, Y up): rigid-body position of its
origin marker and quaternion; :func:`load_natpoint` returns time [s] and the pose.
Parsed files are cached as ``_cache/spot<n>.npz`` next to this script.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

DEFAULT_DATA = Path("/Users/scsl/Documents/WECStuff/data/triton_wep/1to20/extracted")
CACHE = Path(__file__).resolve().parent / "_cache"
G = 9.81
LB = 4.4482216
INCH = 0.0254
R_SHEAVE = 0.11895 / 2          # sheave diameter 118.95 mm (test plan Table 1)
DEPTH = 6.096                   # 20 ft
# MHKDR "Results Test #" -> LabVIEW spot number (Oscilla MASK_Test Runs.xlsx)
TEST_TO_SPOT = {1: 8, 2: 10, 3: 11, 4: 12, 5: 13, 6: 14, 7: 15, 8: 16, 9: 17, 10: 18, 11: 19,
                12: 20, 13: 21, 14: 22, 15: 23, 16: 24, 17: 25, 18: 26, 19: 27, 20: 28, 21: 29,
                22: 30, 23: 31, 24: 32, 25: 33, 26: 34, 27: 35}
# nominal JONSWAP sea states (test plan Table 4; results workbook "Test Results")
SEAS = {"IWS1": (0.117, 1.63, 1.0), "IWS2": (0.132, 2.20, 1.0), "IWS3": (0.268, 2.58, 1.0),
        "IWS4": (0.103, 2.84, 1.0), "IWS5": (0.292, 3.41, 1.0), "IWS6": (0.163, 3.69, 1.0)}
TEST_SEA = {1: "IWS2", 4: "IWS1", 6: "IWS2", 8: "IWS4", 15: "IWS2", 16: "IWS2", 17: "IWS1",
            19: "IWS4", 24: "IWS2"}
# headline numbers of the official analysis (DataAnalysisResults_Oscilla_Final_r1.xlsx)
OFFICIAL_POWER = {1: 5.837, 4: 5.524, 6: 5.634, 8: 2.875, 15: 5.872, 16: 5.651, 17: 5.581,
                  19: 2.914, 24: 4.100}
OFFICIAL_ENDSTOPS = {1: 0, 4: 0, 6: 0, 8: 0, 15: 0, 16: 0, 17: 0, 19: 1, 24: 0}


def _labview_path(spot, data):
    data = Path(data)
    for sub in ("2-1 - Test_Data, Runlist, LabVIEW 1/LabVIEW data", "2-2 - Test_Data, LabVIEW 2/LabVIEW Data"):
        p = data / sub / f"SPOT #{spot}.dat"
        if p.exists():
            return p
    raise FileNotFoundError(f"SPOT #{spot}.dat not found under {data}")


def _natpoint_path(spot, data):
    data = Path(data)
    for sub in ("2-3 - Test_Data NaturalPoint 1/NaturalPoint data", "2-4 - Test_Data NaturalPoint 2/NaturalPoint Data"):
        p = data / sub / f"Oscilla_spot{spot}.csv"
        if p.exists():
            return p
    return None


def read_labview(path):
    """Parse a LabVIEW SPOT file: returns (channel names, units, data array)."""
    names = units = None
    rows = []
    with open(path, "r", errors="replace") as f:
        for line in f:
            parts = line.rstrip("\r\n").split("\t")
            key = parts[0]
            if key == "CHANNEL NAME":
                names = parts[1:]
            elif key == "ENG UNITS":
                units = parts[1:]
            elif key == "DATA" or (key == "" and len(parts) > 10 and parts[1].strip()):
                rows.append(parts[1:1 + len(names)])
    arr = np.array([[float(v) if v.strip() not in ("", "NA") else np.nan for v in r] for r in rows])
    return names, units, arr


def read_natpoint(path):
    """Rigid-body pose (time, x, y, z, qx, qy, qz, qw) per frame; NaN when not tracked."""
    out = []
    with open(path, "r", errors="replace", newline="") as f:
        for row in csv.reader(f):
            if not row or row[0] != "frame":
                continue
            t = float(row[2])
            ntrk = int(row[3])
            if ntrk >= 1:
                v = [float(x) for x in row[5:12]]
            else:
                v = [np.nan] * 7
            out.append([t] + v)
    return np.asarray(out)


@dataclass
class WepRun:
    test: int
    spot: int
    t: np.ndarray
    torque: np.ndarray
    theta: np.ndarray
    F_spring: np.ndarray
    F_tether: np.ndarray
    moor: np.ndarray
    eta: np.ndarray
    P_pto: np.ndarray
    np_t: np.ndarray = None
    np_pose: np.ndarray = None
    raw: dict = field(default_factory=dict, repr=False)

    @property
    def dt(self):
        return float(self.t[1] - self.t[0])

    @property
    def sea(self):
        return TEST_SEA.get(self.test)

    @property
    def x_pto(self):
        return R_SHEAVE * self.theta

    @property
    def omega(self):
        return np.gradient(self.theta, self.dt, axis=0)

    @property
    def v_pto(self):
        return R_SHEAVE * self.omega

    def window(self, t0, t1):
        return (self.t >= t0) & (self.t < t1)


def load_run(test, data=DEFAULT_DATA, cache=True):
    spot = TEST_TO_SPOT[test]
    cp = CACHE / f"spot{spot}.npz"
    if cache and cp.exists():
        d = dict(np.load(cp))
    else:
        names, units, a = read_labview(_labview_path(spot, data))
        col = {n.strip(): i for i, n in enumerate(names)}
        g = lambda *ks: np.column_stack([a[:, col[k]] for k in ks])  # noqa: E731
        d = dict(t=a[:, col["Time"]],
                 torque=g("PTO Torque1", "PTO Torque2", "PTO Torque3"),
                 theta=np.deg2rad(g("Encoder1", "Encoder2", "Encoder3")),
                 F_spring=-G * g("Spring1 Force", "Spring2 Force", "Spring3 Force"),
                 F_tether=G * g("HP1 Force", "HP2 Force", "HP3 Force"),
                 moor=LB * np.column_stack([a[:, i] for n, i in col.items() if n.startswith("Moor")]),
                 eta=INCH * g(*[f"OSSI-{i:02d}" for i in range(1, 16)]),
                 P_pto=g("PTO1", "PTO2", "PTO3"),
                 np_xy=g("NP Xpos", "NP Ypos"), wm_ttl=a[:, col["WM TTL"]])
        npp = _natpoint_path(spot, data)
        if npp is not None:
            nd = read_natpoint(npp)
            d["np_t"], d["np_pose"] = nd[:, 0], nd[:, 1:]
        CACHE.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cp, **d)
    r = WepRun(test=test, spot=spot, t=d["t"], torque=d["torque"], theta=d["theta"], F_spring=d["F_spring"],
               F_tether=d["F_tether"], moor=d["moor"], eta=d["eta"], P_pto=d["P_pto"],
               np_t=d.get("np_t"), np_pose=d.get("np_pose"), raw=d)
    # wave gauges: remove the still-water level of the first 60 s (waves arrive later) and
    # flip the sign (the logged channels are positive downwards, see the module docstring)
    r.eta = -(r.eta - np.nanmean(r.eta[r.t < 60], axis=0))
    return r


def main():
    ap = argparse.ArgumentParser(description="Parse and summarise MHKDR 200 runs")
    ap.add_argument("--data", default=str(DEFAULT_DATA))
    ap.add_argument("--tests", type=int, nargs="+", default=sorted(TEST_SEA))
    a = ap.parse_args()
    for tn in a.tests:
        r = load_run(tn, a.data)
        print(tn, r.spot, r.sea, r.t.size, r.t[-1], "NP" if r.np_t is not None else "-")


if __name__ == "__main__":
    main()
