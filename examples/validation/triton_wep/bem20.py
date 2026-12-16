"""Capytaine BEM of the Triton 1:20 float + heave plate (h = 6.1 m, fresh water), one run per
tether-length setting (the plate sits 2.7 m deep at 75 % and 1.4 m deep at 37.5 %).

Both bodies are solved together (12 x 12 radiation coupling, interaction included), waves
towards -x (heading 180 deg).  Output: WEC-Sim BEMIO ``.h5`` (radiation IRF + state space +
excitation IRF) for ``bodyClass``.  The xz-plane symmetry is *not* exploited: with finite depth
and symmetric meshes Capytaine 2.x fails every problem (a reshape error in the symmetric
finite-depth Green function path); without it a solve takes ~45 s.

    python bem20.py [--tests 15 19] [--nw 60] [--coarse]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import mesh20 as mb  # noqa: E402
import triton_common as tc  # noqa: E402
import wep20_params as wp  # noqa: E402

CACHE = HERE / "_cache"
CONFIG_TEST = {75.0: 15, 37.5: 19}      # representative run of each tether setting


def h5_path(pct):
    return CACHE / f"triton20_L{int(round(pct * 10))}.h5"


def bem(test, nw=60, wmin=0.3, wmax=12.0, coarse=False, n_jobs=-1):
    from wecsim import bemio
    from wecsim.bem import BodySpec, run_bem, save_wecsim_nc
    p = json.loads((wp.ASSETS / "model_params.json").read_text())[str(test)]
    pct = p["tether_pct"]
    CACHE.mkdir(parents=True, exist_ok=True)
    kw = dict(nx=36, n_side=5, n_bot=4) if coarse else {}
    fp = mb.float_panels(p["float"]["depth_scale"], **kw)
    pp = mb.plate_panels(p["plate"]["z_top"], **(dict(n_theta=40, n_sec=10) if coarse else {}))
    pp = pp + np.array([p["plate"]["dx"], 0.0, 0.0])
    tag = f"L{int(round(pct * 10))}"
    tc.write_stl(fp, CACHE / f"float20_{tag}.stl", shift=-np.asarray(p["float"]["cg"]), name="float")
    tc.write_stl(pp, CACHE / f"plate20_{tag}.stl", shift=-np.asarray(p["plate"]["cg"]), name="plate")
    bodies = [BodySpec(mesh=tc.to_mesh(fp, "float"), name="float", cg=p["float"]["cg"], mass=p["float"]["mass"],
                       inertia=np.diag(p["float"]["inertia"]), symmetry=None, lid=True),
              BodySpec(mesh=tc.to_mesh(pp, "plate"), name="plate", cg=p["plate"]["cg"], mass=p["plate"]["mass"],
                       inertia=np.diag(p["plate"]["inertia"]), symmetry=None, lid=False)]
    w = np.linspace(wmin, wmax, nw)
    t0 = time.time()
    ds = run_bem(bodies, omega=w, wave_directions=[180.0], water_depth=p["depth"], rho=p["rho"], g=p["g"],
                 infinite_frequency=True, n_jobs=n_jobs)
    t_solve = time.time() - t0
    nc = save_wecsim_nc(ds, CACHE / f"triton20_{tag}.nc")
    hydro = bemio.read_capytaine(str(nc))
    hydro = bemio.radiation_irf(hydro, 15.0)
    hydro = bemio.radiation_irf_ss(hydro)
    hydro = bemio.excitation_irf(hydro, 15.0)
    h5 = bemio.write_bemio_h5(hydro, h5_path(pct))
    A = ds.added_mass.sel(omega=2.8, method="nearest")        # ~0.45 Hz, IWS2 peak
    am = lambda a, b: float(A.sel(radiating_dof=a, influenced_dof=b))  # noqa: E731
    info = dict(test=test, tether_pct=pct, t_solve=t_solve, n_omega=nw, omega_ref=float(A.omega),
                float_panels=int(len(fp)), plate_panels=int(len(pp)),
                plate_added_mass_heave=am("plate__Heave", "plate__Heave"),
                plate_added_mass_surge=am("plate__Surge", "plate__Surge"),
                float_added_mass_heave=am("float__Heave", "float__Heave"),
                float_added_mass_surge=am("float__Surge", "float__Surge"),
                float_added_inertia_pitch=am("float__Pitch", "float__Pitch"),
                float_plate_heave_coupling=am("float__Heave", "plate__Heave"),
                plate_envelope_volume=p["plate"]["envelope_volume"])
    info["plate_Ca_heave_envelope"] = info["plate_added_mass_heave"] / (p["rho"] * info["plate_envelope_volume"])
    (CACHE / f"bem_info_{tag}.json").write_text(json.dumps(info, indent=1))
    return h5, ds, info


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tests", type=int, nargs="+", default=list(CONFIG_TEST.values()))
    ap.add_argument("--nw", type=int, default=60)
    ap.add_argument("--coarse", action="store_true")
    a = ap.parse_args()
    for t in a.tests:
        h5, ds, info = bem(t, nw=a.nw, coarse=a.coarse)
        print(h5, json.dumps(info, indent=1), flush=True)


if __name__ == "__main__":
    main()
