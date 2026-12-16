"""Run the whole Triton validation chain (see docs/validation/triton.md).

    python examples/validation/triton/run_all.py [--data DIR] [--jobs 8] [--quick]

1. PTO identification from the load cells           -> pto_identification.{json,png}
2. incident-wave reconstruction checks               -> wave_reconstruction.{json,png}
3. model parameters (masses, geometry, static loads) -> model_params.json
4. hull mesh + Capytaine BEM (float + ring)          -> _cache/triton.h5, float_mesh.{json,png}
5. pywecsim runs WT16-18 + sensitivity variants      -> comparison.json, spectra/timeseries/summary pngs

``--quick`` runs only the three base cases (no sensitivity variants).
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", default="/Users/scsl/Documents/WECStuff/data/triton_mhkdr302")
    ap.add_argument("--out", default=str(REPO / "docs/assets/triton"))
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    py = sys.executable
    env = dict(__import__("os").environ)
    env["PYTHONPATH"] = str(REPO / "src") + ((":" + env["PYTHONPATH"]) if env.get("PYTHONPATH") else "")
    env.setdefault("OMP_NUM_THREADS", "1")
    run = lambda *args: subprocess.run([py, *map(str, args)], cwd=HERE, env=env, check=True)  # noqa: E731
    run("pto_identification.py", "--data", a.data, "--out", a.out)
    run("wave_reconstruction.py", "--data", a.data, "--out", a.out)
    run("-c", f"import triton_params as tp; tp.build({a.data!r})")
    run("bem_triton.py")
    run("-c", "import json, mesh_builder as mb, triton_params as tp; "
              "p = json.loads((tp.ASSETS / 'model_params.json').read_text()); "
              "q = p['float']['q']; mb.figure(mb.float_panels(q), q, tp.ASSETS); "
              "(tp.ASSETS / 'float_mesh.json').write_text(json.dumps(dict(q=q, **mb.hydrostatics(mb.float_panels(q))), indent=1))")
    variants = ["base"] if a.quick else ["base", "wg1", "cd_half", "cd_double", "linear_d10", "linear_fit",
                                          "kt_soft", "no_endstop"]
    run("compare.py", "--data", a.data, "--out", a.out, "--jobs", a.jobs, "--variants", *variants)


if __name__ == "__main__":
    main()
