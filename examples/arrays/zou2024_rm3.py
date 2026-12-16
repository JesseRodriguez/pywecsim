"""Reproduce the RM3 array study of Zou et al. (2024) with pywecsim + SWAN.

Zou, Robertson, Roach, Mundon, Rosenberg & Penalba, "Wave energy converter arrays: A
methodology to assess performance considering the disturbed wave field", Renewable Energy 229
(2024) 120719 -- ProteusDS + SWAN.  Here ProteusDS is replaced by pywecsim, SWAN is mainline
SWAN 41.51 (frequency-direction dependent obstacle transmission, TRANS2D).

Layout: six RM3s in two rows of three (Zou et al. Sec. 4.1), PacWave sea states (Table 5),
Pierson-Moskowitz spectra with cos² spreading, mean direction 0° (+x).

Run (one sea state per process, all four in parallel by default)::

    python examples/arrays/zou2024_rm3.py --out results/zou_rm3            # ~20-30 min
    python examples/arrays/zou2024_rm3.py --seastates 2 --models high       # one case

Then ``python examples/arrays/plot_zou2024.py results/zou_rm3`` for the figures.

Differences from the paper, by design or for lack of information (see the docs page
"WEC arrays & SWAN" for the discussion):

* no mooring by default (the RM3 is held by a Floating (3DOF) constraint); ``--moordyn`` is not
  yet wired for arrays;
* viscous drag: panel-wise relative-velocity drag (Zou Eq. 12) on the float with ``--cd``
  (default 1.0, upstream faces; Zou do not report their coefficients);
* BEM: WEC-Sim's deep-water WAMIT ``rm3.h5`` (other headings by axisymmetric rotation) while
  SWAN and the wave kinematics use 70 m.  A Capytaine run at 70 m depth
  (``examples/arrays/rm3_h70.yaml``) is provided, but Capytaine 3.1's finite-depth Green function
  returns negative radiation damping above ~1.7 rad/s for these meshes, which makes the time
  domain unstable; set ``ZOU_FINITE_DEPTH_H5=1`` to use it anyway.  Finite depth changes the RM3
  heave damping by < 8 % above 0.5 rad/s;
* ``--zou-convention`` uses the paper's Kt normalisation (omnidirectional flux, nominal
  obstacle width) instead of pywecsim's energy-conserving one.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
SEA_STATES = [  # (Hs [m], Tp [s]) -- Zou et al. Sec. 4 / Table 5
    (1.65, 8.81),
    (4.33, 13.97),
    (1.96, 16.42),
    (2.19, 11.92),
]
LAYOUT = np.array([[200, 1000], [200, 724], [200, 1276], [440, 1000], [440, 724], [440, 1276]], float)


def _hydro(work: Path) -> tuple[str, float]:
    from wecsim.array.framework import make_multidirectional_h5

    h70 = HERE / "hydroData" / "rm3_h70.h5"
    if os.environ.get("ZOU_FINITE_DEPTH_H5") and h70.exists():
        src, depth = h70, 70.0
    else:
        ref = Path(os.environ.get("PYWECSIM_REF", REPO.parent / "ref"))
        src, depth = ref / "WEC-Sim/examples/RM3/hydroData/rm3.h5", 70.0
    out = work / f"{src.stem}_md.h5"
    if not out.exists():
        make_multidirectional_h5(src, out)
    return str(out), depth


def make_device(h5: str, pto_damping: float, cd: float, ramp: float, analysis: float):
    from wecsim import bodyClass, constraintClass, ptoClass, simulationClass
    from wecsim.array.framework import Device

    float_stl = str(Path(os.environ.get("PYWECSIM_REF", REPO.parent / "ref")) /
                    "WEC-Sim/examples/RM3/geometry/float.stl")

    def builder(waves):
        simu = simulationClass(); simu.verbose = 0
        body = [bodyClass(h5), bodyClass(h5)]
        body[0].mass = "equilibrium"; body[0].inertia = [20907301, 21306090.66, 37085481.11]
        body[1].mass = "equilibrium"; body[1].inertia = [94419614.57, 94407091.24, 28542224.82]
        if cd > 0:
            body[0].geometryFile = float_stl
            body[0].panelDrag = {"cd": [cd, cd, cd], "side": "upstream"}
        c = constraintClass("Constraint1", "Floating (3DOF)", "world", 2); c.location = [0, 0, 0]
        p = ptoClass("PTO1", "Translational PTO", 2, 1); p.location = [0, 0, 0]
        p.damping = pto_damping
        return dict(simu=simu, body=body, constraint=[c], pto=[p])

    return Device(builder, width=20.0, name="rm3", ramp_time=ramp, analysis_time=analysis)


def run_case(args_tuple):
    iss, models, opts = args_tuple
    from wecsim.array.framework import ArrayStudy
    from wecsim.array.swan import SwanSpectralGrid

    out = Path(opts["out"]) / f"ss{iss + 1}"
    out.mkdir(parents=True, exist_ok=True)
    h5, depth = _hydro(Path(opts["out"]))
    dev = make_device(h5, opts["pto_damping"], opts["cd"], opts["ramp"], opts["analysis"])
    hs, tp = SEA_STATES[iss]
    st = ArrayStudy(dev, LAYOUT, hs=hs, tp=tp, direction=0.0, spread_power=2.0, depth=depth,
                    spectral=SwanSpectralGrid(0.03, 0.5, 36, opts["ndir"]), dx=opts["dx"],
                    energy_conserving=not opts["zou"], seed=opts["seed"], workdir=out / "work")
    res = {"sea_state": [hs, tp], "depth": depth, "positions": LAYOUT.tolist(), "models": {}}
    t0 = time.time()
    iso = st.isolated()
    if "low" not in models:
        models = ["low"] + list(models)        # reference for the q-factor
    res["isolated_power"] = iso.mean_power
    res["isolated_intercepted"] = iso.intercepted.total_mean
    arrays = {}
    for m in models:
        r = getattr(st, f"run_{m}")()
        arrays[m] = r
        q = r.quality()
        res["models"][m] = dict(device_power=r.device_power.tolist(), array_power=r.array_power,
                                q_factor=st.q_factor(r),
                                q_factor_isolated=st.q_factor(r, "isolated"), quality=q,
                                incident_hs=[s.hs for s in r.spectra],
                                intercepted=[x.intercepted.total_mean for x in r.runs],
                                intercepted_components=[{k: v for k, v in x.intercepted.mean.items()}
                                                        for x in r.runs],
                                wall_time=r.wall_time)
        t, P = r.array_power_series()
        np.savez_compressed(out / f"{m}_series.npz", t=t, P=P,
                            Pdev=np.array([x.power[x.window] for x in r.runs]))
        if m == "high":
            x, y, d = r.disturbance()
            np.savez_compressed(out / "high_field.npz", x=x, y=y, disturbance=d,
                                hs=r.swan.hs, hs_free=r.swan_free.hs,
                                kt=np.array(r.kt), fc=st.spectral.frequencies,
                                theta=st.spectral.directions)
    res["wall_time"] = time.time() - t0
    (out / "summary.json").write_text(json.dumps(res, indent=1))
    return iss, res


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default="results/zou_rm3")
    ap.add_argument("--seastates", type=int, nargs="*", default=[1, 2, 3, 4], help="1-based")
    ap.add_argument("--models", nargs="*", default=["low", "mid", "high"])
    ap.add_argument("--pto-damping", type=float, default=9.87755e6, help="Zou Table 1 [N s/m]")
    ap.add_argument("--cd", type=float, default=1.0, help="float panel drag coefficient (0 = off)")
    ap.add_argument("--ramp", type=float, default=100.0)
    ap.add_argument("--analysis", type=float, default=600.0, help="analysed record length [s]")
    ap.add_argument("--dx", type=float, default=None, help="SWAN grid [m] (default L_p/10)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--ndir", type=int, default=36, help="SWAN directions (full circle)")
    ap.add_argument("--zou-convention", dest="zou", action="store_true")
    ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args()
    opts = dict(out=a.out, pto_damping=a.pto_damping, cd=a.cd, ramp=a.ramp, analysis=a.analysis,
                dx=a.dx, seed=a.seed, zou=a.zou, ndir=a.ndir)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "options.json").write_text(json.dumps(opts | {"models": a.models}, indent=1))
    _hydro(Path(a.out))   # build the multi-direction h5 once, before forking
    jobs = [(i - 1, a.models, opts) for i in a.seastates]
    with ProcessPoolExecutor(max_workers=min(a.jobs, len(jobs))) as ex:
        for iss, res in ex.map(run_case, jobs):
            print(f"\n=== sea state {iss + 1}: Hs={res['sea_state'][0]} Tp={res['sea_state'][1]} "
                  f"(isolated P = {res['isolated_power'] / 1e3:.1f} kW) ===")
            for m, r in res["models"].items():
                q = r["quality"]
                print(f"  {m:5s}: array P = {r['array_power'] / 1e6:.3f} MW  q = {r['q_factor']:.3f}  "
                      f"CoV = {q['CoV']:.3f}  P2A = {q['P2A']:.2f}  APG = {q['APG'] / 1e6:.3f} MW/s")


if __name__ == "__main__":
    main()
