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


def sync_check():
    """Peak normalised cross-correlation (and its lag) of the control probe WP14 between the Test-1
    record and every other run of each file: flags records whose Test-1 run is not the same wave."""
    out = {}
    for L in sc.LAYOUTS:
        for s in sc.SEA_STATES:
            d = sc.load(L, s)
            x = d["waveElevation_UD"][sc.CONTROL_PROBE - 1]
            x = x - x.mean()
            row = {}
            for r in sc.RUNS:
                k = f"waveElevation_{r}"
                if k not in d:
                    continue
                y = d[k][sc.CONTROL_PROBE - 1]
                y = y - y.mean()
                X, Y = np.fft.rfft(x, 2 * len(x)), np.fft.rfft(y, 2 * len(x))
                c = np.fft.irfft(X * np.conj(Y))
                c = np.concatenate([c[-(len(x) - 1):], c[:len(x)]]) / np.sqrt((x * x).sum() * (y * y).sum())
                i = int(np.argmax(c))
                row[r] = {"peak_corr": float(c[i]), "lag_s": float((i - (len(x) - 1)) / sc.FS)}
            if s.name not in ("ISS2_1",):
                for r, v in sc.run_delays(d, s).items():
                    row[r]["wp14_delay_s"] = v
            out[f"{L}/{s.name}"] = row
    return out


def main():
    import scipy.io as sio
    inv = {"layouts": {}, "motors": {}, "sea_states": {}}
    for L, devs in sc.LAYOUTS.items():
        rows = {}
        for s in sc.SEA_STATES:
            f = sc._data_dir() / "Tests" / L / s.file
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
    inv["sync_check_WP14"] = sync_check()
    bad = {k: v for k, v in inv["sync_check_WP14"].items() if any(r["peak_corr"] < 0.9 for r in v.values())}
    inv["sync_anomalies"] = bad
    dl = [(r["wp14_delay_s"], k) for k, v in inv["sync_check_WP14"].items() for r in v.values() if "wp14_delay_s" in r]
    by_wn = {s.name: float(np.median([r["wp14_delay_s"] for k, v in inv["sync_check_WP14"].items()
                                      if k.endswith(s.name) for r in v.values() if "wp14_delay_s" in r]))
             for s in sc.WHITE}
    inv["wp14_delays"] = {"min_s": min(dl)[0], "max_s": max(dl)[0], "min_case": min(dl)[1], "max_case": max(dl)[1],
                          "median_by_white_noise_level_s": by_wn}
    print("WP14 run offsets", inv["wp14_delays"])
    print("records whose Test-1 run does not match the other runs:", sorted(bad))
    sc.save_json(inv, "inventory.json")
    for L, v in inv["layouts"].items():
        print(L, v["devices"], {k: "+".join(r["tests"]) for k, r in v["files"].items() if "T4-P" in r["tests"]})
    for k, v in inv["sea_states"].items():
        print(k, v)


if __name__ == "__main__":
    main()
