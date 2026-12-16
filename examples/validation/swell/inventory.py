"""Inventory of the SWELL files: variables, sizes, durations per layout and sea state, measured wave
heights (Test 1) and the PTO characterisation files.  Writes ``docs/assets/swell/inventory.json``.

    python -I inventory.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import swell_common as sc  # noqa: E402


def main():
    import scipy.io as sio
    inv = {"layouts": {}, "motors": {}, "sea_states": {}}
    for L, devs in sc.LAYOUTS.items():
        rows = {}
        for s in sc.SEA_STATES:
            f = sc.DATA / "Tests" / L / s.file
            info = sio.whosmat(f)
            names = sorted(n for n, *_ in info)
            shp = {n: list(sh) for n, sh, _ in info}
            nt = shp["time"][1]
            tests = ["T1"] + (["T2"] if "excitationTorque_WE" in names else []) + \
                    (["T3"] if "angularPos_UM" in names else []) + \
                    (["T4-P"] if "angularPos_CM_P" in names else []) + (["T4-PI"] if "angularPos_CM_PI" in names else [])
            assert shp.get("excitationTorque_WE", [len(devs)])[0] == len(devs), (L, s.name)
            rows[s.name] = {"n_t": nt, "duration_s": round((nt - 1) / sc.FS, 2), "tests": tests,
                            "n_variables": len(names)}
        inv["layouts"][L] = {"devices": devs, "files": rows}
    for s in sc.SEA_STATES:
        d = sc.load("L0", s)
        eta = d["waveElevation_UD"]
        t = d["time"]
        sel = t > 0.2 * t[-1]
        hm0 = 4 * eta[:, sel].std(axis=1)
        inv["sea_states"][s.name] = {"kind": s.kind, "period_s": s.period, "height_nominal_m": s.height,
                                     "gamma": s.gamma, "Hm0_probe_mean_m": float(hm0.mean()),
                                     "Hm0_probe_spread_pct": float(100 * hm0.std() / hm0.mean())}
    for dev in range(1, 6):
        io = sc.load_motor(dev, "IO_tests")
        fr = sc.load_motor(dev, "Friction_tests")
        inv["motors"][f"D{dev}"] = {"IO_tests": {k: len(v) for k, v in io.items()},
                                    "Friction_tests": {k: len(v) for k, v in fr.items()}}
    sc.save_json(inv, "inventory.json")
    for L, v in inv["layouts"].items():
        print(L, v["devices"], {k: "+".join(r["tests"]) for k, r in v["files"].items() if "T4-P" in r["tests"]})
    for k, v in inv["sea_states"].items():
        print(k, v)


if __name__ == "__main__":
    main()
