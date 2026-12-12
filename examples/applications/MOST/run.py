"""WEC-Sim_Applications/MOST -- VolturnUS semi-submersible + IEA 15 MW turbine in turbulent wind.

Pipeline (all in Python):

1. ``mostData/mostIO.m``  -> :func:`wecsim.most.preprocess.mostIO` (TurbSim box -> ``WIND_8mps.mat``,
   turbine properties, blade/airfoil tables, steady states, Baseline/ROSCO controllers, aero LUTs).
2. the unmodified ``wecSimInputFile.m`` (+ ``SModel_VolturnUS.slx`` topology) is translated and run
   with the ``MOST_Lib`` *Wind turbine* block as a solver plugin
   (:func:`wecsim.most.run_most_case`): Baseline control, BEM aero loads, MooringNLStatic mooring.
3. comparison with the stored WEC-Sim run ``tests/turbulent/turbulent_org.mat`` (platform motions,
   rotor speed, blade pitch, power, generator torque, tower-base/top loads, wind speed).

The rated point of the ROSCO steady states is found by ``fmincon`` (SQP) in MATLAB; its result
is not reproducible to all digits by SciPy, and ``omega0`` (interpolated from it) differs from the
stored run by 0.27 %. ``omega0_from_org=True`` (default) takes the stored initial rotor speed so that
the comparison isolates the time-domain model; ``False`` runs the fully Python-generated case.
"""
import json
import math
import sys
import time
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "applications")))
from _common import app_dir, cli, savefig  # noqa: E402

APP = "MOST"
SLOW = True
SIGNALS = [  # (label, getter(out|org), unit)
    ("surge", lambda o: o["pos"][:, 0], "m"), ("sway", lambda o: o["pos"][:, 1], "m"),
    ("heave", lambda o: o["pos"][:, 2], "m"), ("roll", lambda o: np.degrees(o["pos"][:, 3]), "deg"),
    ("pitch", lambda o: np.degrees(o["pos"][:, 4]), "deg"), ("yaw", lambda o: np.degrees(o["pos"][:, 5]), "deg"),
    ("windSpeed_u", lambda o: o["wt"]["windSpeed"][:, 0], "m/s"),
    ("rotorSpeed", lambda o: o["wt"]["rotorSpeed"], "rpm"), ("bladePitch", lambda o: o["wt"]["bladePitch"], "deg"),
    ("turbinePower", lambda o: o["wt"]["turbinePower"], "MW"), ("genTorque", lambda o: o["wt"]["genTorque"] / 1e6, "MN m"),
    ("towerBaseFx", lambda o: o["wt"]["towerBaseLoad"][:, 0] / 1e6, "MN"),
    ("towerBaseMy", lambda o: o["wt"]["towerBaseLoad"][:, 4] / 1e6, "MN m"),
    ("towerTopMy", lambda o: o["wt"]["towerTopLoad"][:, 4] / 1e6, "MN m"),
    ("blade1RootMy", lambda o: o["wt"]["blade1RootLoad"][:, 4] / 1e6, "MN m"),
    ("mooringFx", lambda o: o["moor"][:, 0] / 1e6, "MN"),
]


def ensure_data(d: Path):
    md = d / "mostData"
    need = [md / "turbSim" / "WIND_8mps.mat", md / "windTurbine/control/Control_IEA15MW.mat",
            md / "windTurbine/control/SteadyStates_IEA15MW.mat",
            md / "windTurbine/turbine_properties/Properties_IEA15MW.mat",
            md / "windTurbine/turbine_properties/Bladedata_IEA15MW.mat"]
    if not all(p.exists() for p in need):
        from wecsim.most.preprocess import mostIO
        t = time.time()
        mostIO(md)
        print(f"mostIO: {time.time() - t:.1f} s")


def as_dict(out):
    W = out.windTurbine[0]
    return dict(t=np.asarray(W.time), pos=np.asarray(out.bodies[0].position),
                moor=np.asarray(out.mooring[0].forceMooring),
                wt={k: np.asarray(W[k]) for k in W.keys() if k not in ("name", "time")})


def load_org(d: Path):
    from wecsim.io.mcos import load_response_mat
    o = load_response_mat(d / "tests" / "turbulent" / "turbulent_org.mat")
    return dict(t=o["bodies"]["time"], pos=o["bodies"]["position"], moor=o["mooring"]["forceMooring"],
                wt={k: np.asarray(v) for k, v in o["windTurbine"].items() if k not in ("name", "time")})


def compare(py, org, t_from=0.0):
    """Per signal: rel. RMS difference (rms(py-org)/std(org)), max |diff|, and TestMOST.m metric
    max|(py-py0)-(org-org0)|, over t >= t_from on the common time base."""
    n = min(len(py["t"]), len(org["t"]))
    sel = py["t"][:n] >= t_from
    res = {}
    for name, g, unit in SIGNALS:
        a, b = g(py)[:n], g(org)[:n]
        d = a - b
        s = float(np.std(b[sel]))
        res[name] = dict(unit=unit, rel_rms=float(np.sqrt(np.mean(d[sel] ** 2)) / s) if s > 0 else float("nan"),
                         max_abs=float(np.max(np.abs(d[sel]))), std_org=s,
                         testmost=float(np.max(np.abs((a - a[0]) - (b - b[0]))[sel])))
    return res


def figures(py, org, outdir, show, tag=""):
    import matplotlib.pyplot as plt
    n = min(len(py["t"]), len(org["t"]))
    t = py["t"][:n]
    groups = {
        "platform_motions": ["surge", "heave", "pitch", "yaw"],
        "rotor": ["windSpeed_u", "rotorSpeed", "bladePitch", "turbinePower", "genTorque"],
        "loads": ["towerBaseFx", "towerBaseMy", "towerTopMy", "blade1RootMy", "mooringFx"],
    }
    lut = {s[0]: s for s in SIGNALS}
    paths = []
    for gname, names in groups.items():
        fig, axs = plt.subplots(len(names), 1, figsize=(10, 2.0 * len(names)), sharex=True)
        for ax, nm in zip(axs, names):
            _, g, unit = lut[nm]
            ax.plot(t, g(org)[:n], "k", lw=1.2, label="WEC-Sim (turbulent_org.mat)")
            ax.plot(t, g(py)[:n], "C1--", lw=0.9, label="pywecsim")
            ax.set_ylabel(f"{nm}\n[{unit}]", fontsize=8)
            ax.grid(alpha=0.3)
        axs[0].legend(fontsize=8, loc="upper right")
        axs[-1].set_xlabel("time [s]")
        fig.suptitle(f"MOST VolturnUS + IEA 15 MW, turbulent wind 8 m/s, JONSWAP Hs=4 m Tp=8 s{tag}")
        paths.append(savefig(fig, __file__, f"most_{gname}", outdir, show))
    # zoom on the start (transient, initial conditions)
    fig, axs = plt.subplots(3, 1, figsize=(10, 6), sharex=True)
    m = t <= min(100.0, t[-1])
    for ax, nm in zip(axs, ["rotorSpeed", "pitch", "towerBaseMy"]):
        _, g, unit = lut[nm]
        ax.plot(t[m], g(org)[:n][m], "k", lw=1.2, label="WEC-Sim")
        ax.plot(t[m], g(py)[:n][m], "C1--", lw=0.9, label="pywecsim")
        ax.set_ylabel(f"{nm} [{unit}]", fontsize=8); ax.grid(alpha=0.3)
    axs[0].legend(fontsize=8); axs[-1].set_xlabel("time [s]")
    paths.append(savefig(fig, __file__, "most_first100s", outdir, show))
    return paths


def main(short=False, outdir=None, show=False, end_time=None, omega0_from_org=True):
    from wecsim.most import run_most_case

    d = app_dir(APP)
    ensure_data(d)
    org = load_org(d)
    T = end_time if end_time is not None else (100.0 if short else 1000.0)

    def ov(case):
        case["simu"].endTime = T
        if omega0_from_org:
            case["windTurbine"][0].omega0 = float(org["wt"]["rotorSpeed"][0]) * math.pi / 30

    t0 = time.time()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = run_most_case(d, overrides=ov)
    wall = time.time() - t0
    py = as_dict(out)
    res = compare(py, org)
    print(f"MOST: {T:g} s simulated in {wall:.0f} s (omega0 from org: {omega0_from_org})")
    print(f"{'signal':>14} {'rel.rms':>9} {'max|d|':>10} {'TestMOST':>10} unit")
    for k, v in res.items():
        print(f"{k:>14} {v['rel_rms']:9.2e} {v['max_abs']:10.3e} {v['testmost']:10.3e} {v['unit']}")
    figures(py, org, outdir, show)
    od = Path(outdir) if outdir else Path(__file__).resolve().parent
    (od / "figures").mkdir(parents=True, exist_ok=True)
    (od / "figures" / "most_metrics.json").write_text(json.dumps(dict(end_time=T, wall=wall, metrics=res), indent=1))
    # sanity checks (see README for the full-length numbers)
    assert res["heave"]["rel_rms"] < 0.05 and res["pitch"]["rel_rms"] < 0.05
    assert res["rotorSpeed"]["rel_rms"] < 0.05 and res["towerBaseMy"]["rel_rms"] < 0.05
    return dict(end_time=T, wall_time=wall, **{f"{k}_rel_rms": v["rel_rms"] for k, v in res.items()})


if __name__ == "__main__":
    cli(main)
