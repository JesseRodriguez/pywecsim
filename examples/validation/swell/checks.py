"""Reproducible versions of the one-number checks quoted in docs/validation/swell.md.

1. SHA-256 of every downloaded file against the Mendeley metadata (``meta.json`` + ``folders.json``
   from the public API, fetched if absent next to the SWELL folder).
2. Device-channel timing: spread of the excitation phase (torque / Test-1 elevation at the device
   centre) across WNSS1-3, as published and after shifting the device channels with the WP14 lag.
3. Hinge projection: the 6-dof time-domain BEM (timedomain.py) projected onto the hinge rotation
   vs the 1-dof BEM (K, A, B, F at 4-8 rad/s).  Needs the layer-e ``.h5``/``.nc`` of D1.
4. The ISS2-1 Test-1 mix-up: WP14 correlation of the ISS2-1 Test-1 record with the ISS2-2 Test-3 run.

    python -I checks.py
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import urllib.request
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import swell_common as sc  # noqa: E402

API = "https://data.mendeley.com/public-api/datasets/n34wcksmts"


def _meta(name, url):
    f = sc._data_dir().parent / name
    if not f.exists():
        with urllib.request.urlopen(url, timeout=60) as r:
            f.write_bytes(r.read())
    return json.loads(f.read_text())


def sha256_check():
    meta = _meta("meta.json", API)
    folders = {x["id"]: x for x in _meta("folders.json", API + "/folders/2")}

    def path(fid):
        parts = []
        while fid in folders:
            parts.append(folders[fid]["name"])
            fid = folders[fid].get("parent_id")
        return Path(*reversed(parts))            # starts with "SWELL"

    bad, n = [], 0
    for x in meta["files"]:
        f = sc._data_dir().parent / path(x["folder_id"]) / x["filename"]
        n += 1
        if not f.exists() or hashlib.sha256(f.read_bytes()).hexdigest() != x["content_details"]["sha256_hash"]:
            bad.append(str(f))
    return {"files": n, "mismatched_or_missing": bad, "version": meta.get("version"),
            "licence": meta.get("data_licence", {}).get("short_name")}


def timing_check(cases=(("L0", 1), ("L8", 5), ("L4", 1), ("L4", 2), ("L7", 3), ("L7", 5))):
    out = {}
    for L, dev in cases:
        j = sc.LAYOUTS[L].index(dev)
        row = {}
        for shifted in (False, True):
            ph = []
            for s in sc.WHITE:
                d = sc.load(L, s)
                if shifted:
                    tau = sc.run_delays(d, s)["WE"]
                    d["excitationTorque_WE"] = sc.shift(d["excitationTorque_WE"], tau)
                sel = d["time"] > 10
                w, H, _ = sc.cross_tf(d["waveElevation_UD"][sc.CENTRE_PROBE[dev] - 1][sel],
                                      d["excitationTorque_WE"][j][sel])
                m = (w > 4) & (w < 9)
                ph.append(np.angle(H[m]))
            ph = np.unwrap(np.array(ph), axis=0)
            row["shifted" if shifted else "published"] = float(np.degrees(np.median(ph.std(0))))
        out[f"{L}_D{dev}"] = row
    return out


def hinge_check():
    import bem
    import timedomain as td
    if not td.h5_path([1]).with_suffix(".nc").exists():
        return {"skipped": "run layer_e.py first (builds the 6-dof BEM of D1)"}
    hp = td.hinge_projection([1])
    r = bem.hydro([1])
    w = np.linspace(4, 8, 9)
    A6 = bem.interp_c(w, hp["omega"], hp["A"][:, 0, 0])
    B6 = bem.interp_c(w, hp["omega"], hp["B"][:, 0, 0])
    F6 = bem.interp_c(w, hp["omega"], hp["F"][:, 0])
    A1 = bem.interp_c(w, r["omega"], r["A"][:, 0, 0])
    B1 = bem.interp_c(w, r["omega"], r["B"][:, 0, 0])
    F1 = bem.interp_c(w, r["omega"], r["F"][:, 0])
    return {"K_6dof_projected": float(hp["K"][0, 0]), "K_1dof": float(r["K"]), "M_projected": float(hp["M"][0, 0]),
            "max_rel_diff_A": float(np.max(np.abs(A6 / A1 - 1))), "max_rel_diff_B": float(np.max(np.abs(B6 / B1 - 1))),
            "max_rel_diff_F": float(np.max(np.abs(F6 / F1 - 1)))}


def iss2_check():
    def xc(x, y):
        x = x - x.mean()
        y = y - y.mean()
        c = np.correlate(x, y, "full") / np.sqrt((x * x).sum() * (y * y).sum())
        i = int(np.argmax(c))
        return float(c[i]), float((i - (len(x) - 1)) / sc.FS)
    d1, d2 = sc.load("L0", "ISS2_1"), sc.load("L0", "ISS2_2")
    p = sc.CONTROL_PROBE - 1
    c12 = xc(d1["waveElevation_UD"][p], d2["waveElevation_UM"][p])
    c11 = xc(d1["waveElevation_UD"][p], d1["waveElevation_UM"][p])
    return {"T1(ISS2_1) vs T3(ISS2_2)": {"peak_corr": c12[0], "lag_s": c12[1]},
            "T1(ISS2_1) vs T3(ISS2_1)": {"peak_corr": c11[0], "lag_s": c11[1]}}


def main():
    res = {"timing_excitation_phase_spread_deg": timing_check(), "hinge_projection": hinge_check(),
           "iss2_1_test1": iss2_check()}
    if os.environ.get("SWELL_SKIP_SHA") != "1":
        res["sha256"] = sha256_check()
    sc.save_json(res, "checks.json")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
