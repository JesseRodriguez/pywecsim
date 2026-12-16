"""Run the whole SWELL array validation chain (see docs/validation/swell.md).

    python examples/validation/swell/run_all.py [--data DIR] [--jobs 10] [--skip-td]

1. inventory.py   file/variable inventory, measured wave heights      -> inventory.json
2. pto.py         motor force tracking, friction, Test-4 control law   -> pto.{json,png}
3. bem.py         Capytaine BEM of every layout (hinge-rotation dof)   -> _cache/bem_*.nc
4. layer_a.py     single-device excitation / impedance / RAO; identifies dK, dI, B_v from
                  D1/L0/WNSS2 only                                     -> layer_a.json, model_params.json
5. layer_b.py     diffracted field at the probes (Test 2 - Test 1)    -> layer_b.{json,png}
6. layer_c.py     radiated field at the probes (Test 3 - Test 2)      -> layer_c.{json,png}
7. layer_d.py     array interaction ratios (excitation, motion)       -> layer_d.{json,png}
8. walls.py       image convergence, wall-mediated interaction, early/late windows -> walls.{json,png}
9. layer_e.py     pywecsim time-domain runs of Tests 3/4 (irregular)  -> layer_e.{json,png}

The raw data (Mendeley doi:10.17632/n34wcksmts.2, CC BY 4.0) are read from ``--data`` (default:
``$SWELL_DATA`` or /Users/scsl/Documents/WECStuff/data/swell/SWELL) and never written to.  BEM
files, probe transfer functions and simulations go to ``_cache/`` (git-ignored).  Scripts that read
the raw files run with ``python -I``.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", default=os.environ.get("SWELL_DATA", "/Users/scsl/Documents/WECStuff/data/swell/SWELL"))
    ap.add_argument("--jobs", type=int, default=10)
    ap.add_argument("--skip-td", action="store_true", help="skip the pywecsim time-domain runs (layer e)")
    a = ap.parse_args()
    env = dict(os.environ)
    env["SWELL_DATA"] = a.data
    env.setdefault("OMP_NUM_THREADS", "1")
    py = sys.executable

    def run(script, *args):
        cmd = [py, "-I", script, *map(str, args)]     # -I: the scripts read downloaded files
        print(">>", " ".join(cmd[1:]), flush=True)
        subprocess.run(cmd, cwd=HERE, env=env, check=True)

    run("inventory.py")
    run("pto.py")
    run("bem.py", "--jobs", a.jobs)
    run("layer_a.py")
    run("layer_b.py")
    run("layer_c.py")
    run("layer_d.py")
    run("walls.py")
    if not a.skip_td:
        run("layer_e.py", "--jobs", a.jobs)


if __name__ == "__main__":
    main()
