"""Capytaine BEM of the Triton float + reaction ring (model scale, h = 2.7 m, fresh water).

Both bodies are solved together (12 x 12 radiation coupling, interaction included), with the
waves travelling towards -x (heading 180 deg: the bow faces the wave maker).  The output is a
WEC-Sim BEMIO ``.h5`` (radiation IRF + state space + excitation IRF) for ``bodyClass``.

    python bem_triton.py [--nw 70] [--out _cache]

The hull fullness ``q`` and the masses come from ``model_params.json`` (``triton_params.build()``).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

import mesh_builder as mb
import triton_params as tp

CACHE = Path(__file__).resolve().parent / "_cache"


def bem(nw=70, wmin=0.4, wmax=14.0, out=CACHE, params=None, n_jobs=-1, coarse=False):
    from wecsim import bemio
    from wecsim.bem import BodySpec, run_bem, save_wecsim_nc
    pj = tp.ASSETS / "model_params.json"
    p = params or (json.loads(pj.read_text()) if pj.exists() else tp.build(write=False))
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    kw = dict(nx=32, n_side=6, n_bot=2) if coarse else {}
    fl = mb.to_mesh(mb.float_panels(p["float"]["q"], **kw), "float")
    rg_p = mb.ring_panels(n_theta=48, n_r=2, n_z=4) if coarse else mb.ring_panels()
    rg_p = rg_p + np.array([p["ring"]["dx"], 0.0, 0.0])
    rg = mb.to_mesh(rg_p, "ring")
    # geometry files (relative to the CG, as WEC-Sim's geometry/*.stl) for bodyClass.geometryFile
    mb.write_stl(mb.float_panels(p["float"]["q"], **kw), out / "float.stl", shift=-np.asarray(p["float"]["cg"]))
    mb.write_stl(rg_p, out / "ring.stl", shift=-np.asarray(p["ring"]["cg"]))
    bodies = [
        BodySpec(mesh=fl, name="float", cg=p["float"]["cg"], mass=p["float"]["mass"],
                 inertia=np.diag(p["float"]["inertia"]), symmetry="auto", lid=True),
        BodySpec(mesh=rg, name="ring", cg=p["ring"]["cg"], mass=p["ring"]["mass"],
                 inertia=np.diag(p["ring"]["inertia"]), symmetry="auto", lid=False),
    ]
    w = np.linspace(wmin, wmax, nw)
    t0 = time.time()
    ds = run_bem(bodies, omega=w, wave_directions=[180.0], water_depth=tp.td.DEPTH, rho=tp.RHO, g=tp.G,
                 infinite_frequency=True, n_jobs=n_jobs)
    t_solve = time.time() - t0
    nc = save_wecsim_nc(ds, out / "triton.nc")
    hydro = bemio.read_capytaine(str(nc))
    hydro = bemio.radiation_irf(hydro, 10.0)
    hydro = bemio.radiation_irf_ss(hydro)
    hydro = bemio.excitation_irf(hydro, 10.0)
    h5 = bemio.write_bemio_h5(hydro, out / "triton.h5")
    A = ds.added_mass.sel(omega=2.0, method="nearest")    # ~0.3 Hz, mid-band
    am = lambda a, b: float(A.sel(radiating_dof=a, influenced_dof=b))  # noqa: E731
    info = dict(t_solve=t_solve, n_omega=nw, omega_ref=float(A.omega),
                float_panels=int(fl.nb_faces), ring_panels=int(rg.nb_faces),
                ring_added_mass_heave=am("ring__Heave", "ring__Heave"),
                ring_added_mass_surge=am("ring__Surge", "ring__Surge"),
                ring_added_inertia_pitch=am("ring__Pitch", "ring__Pitch"),
                float_added_mass_heave=am("float__Heave", "float__Heave"),
                float_added_mass_surge=am("float__Surge", "float__Surge"),
                float_ring_heave_coupling=am("float__Heave", "ring__Heave"),
                ring_envelope_volume=p["ring"]["envelope_volume"])
    info["ring_Ca_heave_envelope"] = info["ring_added_mass_heave"] / (tp.RHO * info["ring_envelope_volume"])
    info["ring_Ca_surge_envelope"] = info["ring_added_mass_surge"] / (tp.RHO * info["ring_envelope_volume"])
    (out / "bem_info.json").write_text(json.dumps(info, indent=1))
    return h5, ds, info


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--nw", type=int, default=70)
    ap.add_argument("--out", default=str(CACHE))
    ap.add_argument("--coarse", action="store_true")
    a = ap.parse_args()
    h5, ds, info = bem(nw=a.nw, out=a.out, coarse=a.coarse)
    print(h5, json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
