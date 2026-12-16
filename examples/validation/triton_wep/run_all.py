"""Run the whole Triton Wave Energy Prize validation chain (see docs/validation/triton_wep.md).

    python examples/validation/triton_wep/run_all.py [--data20 DIR] [--data50 DIR] [--jobs 11] [--quick]

1. parse the 1:20 runs, PTO identification per run      -> pto_identification.{json,png}
2. wave-gauge layout and gauge-to-gauge checks           -> wave_reconstruction.{json,png}
3. model parameters per run (masses, geometry, statics)  -> model_params.json
4. float/plate meshes + Capytaine BEM (75 %, 37.5 %)     -> _cache/triton20_L*.h5, float_mesh.{json,png}
5. pilot runs -> dx0, 8 runs + sensitivity variants      -> comparison.json, spectra/timeseries/summary pngs
6. 1:50 regular waves vs the Froude-scaled model         -> wep50.{json,png}

``--quick`` skips the sensitivity variants.  Raw data are never written to; parsed data, meshes,
BEM files and simulations go to ``_cache/`` (git-ignored).
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data20", default="/Users/scsl/Documents/WECStuff/data/triton_wep/1to20/extracted")
    ap.add_argument("--data50", default="/Users/scsl/Documents/WECStuff/data/triton_wep/1to50/extracted/1 - Data")
    ap.add_argument("--out", default=str(REPO / "docs/assets/triton_wep"))
    ap.add_argument("--jobs", type=int, default=11)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    py = sys.executable
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO / "src") + ((":" + env["PYTHONPATH"]) if env.get("PYTHONPATH") else "")
    env.setdefault("OMP_NUM_THREADS", "1")
    run = lambda *args: subprocess.run([py, *map(str, args)], cwd=HERE, env=env, check=True)  # noqa: E731
    run("-I", "pto20.py", "--data", a.data20, "--out", a.out)
    run("-I", "wave20.py", "--data", a.data20, "--out", a.out)
    run("-I", "wep20_params.py")
    run("bem20.py")
    run("-c", "import json, mesh20 as mb, wep20_params as wp; "
              "p = json.loads((wp.ASSETS / 'model_params.json').read_text())['15']; s = p['float']['depth_scale']; "
              "mb.figure(mb.float_panels(s), s, wp.ASSETS); env, shell = mb.plate_volumes(); "
              "(wp.ASSETS / 'float_mesh.json').write_text(json.dumps(dict(depth_scale=s, plate_envelope_volume=env, "
              "plate_shell_volume=shell, **mb.hydrostatics(mb.float_panels(s))), indent=1))")
    variants = ["base"] if a.quick else ["base", "cd_half", "cd_double", "linear", "kt_soft", "inertia_swap", "g9",
                                          "no_bungee"]
    run("compare20.py", "--data", a.data20, "--out", a.out, "--jobs", a.jobs, "--variants", *variants)
    run("wep50.py", "--data", a.data50, "--out", a.out, "--jobs", min(a.jobs, 8))


if __name__ == "__main__":
    main()
