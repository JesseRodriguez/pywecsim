"""End_Stops: RM3 with PTO end stops (Simscape prismatic-joint limits) at +-0.6 m stroke.

``pto(1).hardStops``: upper/lower limit 'on', bound +-0.6 m, stiffness 1e8 N/m, damping 0.
The input file also sets ``upper/lowerLimitTransitionRegion = 0.5`` - a field name that ptoClass
does not use (the real one is ``...TransitionRegionWidth``, default 1e-4 m), so, exactly as in
WEC-Sim, it has no effect. The case is run unmodified, then once more with the end stops
switched off to show their effect.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "applications")))
from _common import cli, load_case, run_case, savefig  # noqa: E402

APP = "End_Stops"


def main(short=False, outdir=None, show=False) -> dict:
    import matplotlib.pyplot as plt

    end_time = 150.0 if short else None
    res, runs = {}, {}
    for label in ("with end stops", "no end stops"):
        case = load_case(APP)
        hs = case["pto"][0].hardStops
        assert case["simu"].solver == "ode45" and hs["upperLimitTransitionRegionWidth"] == 1e-4
        if label == "no end stops":
            hs["upperLimitSpecify"] = hs["lowerLimitSpecify"] = "off"
        out = run_case(case, end_time=end_time)
        p = out.ptos[0]
        runs[label] = (np.asarray(p.time), np.asarray(p.position)[:, 2],
                       -np.asarray(p.powerInternalMechanics)[:, 2])
        assert np.all(np.isfinite(runs[label][1]))
    t, x, pw = runs["with end stops"]
    tf, xf, pwf = runs["no end stops"]
    k, bound = 1e8, 0.6
    f_stop = -k * np.clip(x - bound, 0, None) + k * np.clip(-bound - x, 0, None)

    # free stroke exceeds the limits; with end stops the stroke is held near +-0.6 m
    assert np.abs(xf).max() > 0.75, np.abs(xf).max()
    pen = np.abs(x).max() - bound
    assert 0.0 < pen < 0.15, pen                     # stiff (1e8 N/m) stop: small penetration
    assert np.abs(x).max() < np.abs(xf).max() - 0.1
    assert x.max() > bound and x.min() < -bound       # both stops are hit
    m = t >= 100.0
    res.update(max_stroke_endstops=float(np.abs(x).max()), max_stroke_free=float(np.abs(xf).max()),
               max_penetration=float(pen), max_endstop_force_MN=float(np.abs(f_stop).max() / 1e6),
               mean_power_endstops_kW=float(pw[m].mean() / 1e3),
               mean_power_free_kW=float(pwf[tf >= 100.0].mean() / 1e3))
    assert res["mean_power_endstops_kW"] < res["mean_power_free_kW"]   # less stroke -> less power

    fig, ax = plt.subplots(3, 1, figsize=(9, 8), sharex=True)
    ax[0].plot(tf, xf, "0.6", label="no end stops")
    ax[0].plot(t, x, "b", label="with end stops")
    for s in (bound, -bound):
        ax[0].axhline(s, color="r", ls="--", lw=0.8)
    ax[0].set_ylabel("PTO stroke [m]")
    ax[0].legend(loc="upper left")
    ax[1].plot(t, f_stop / 1e6, "r")
    ax[1].set_ylabel("End-stop force [MN]")
    ax[2].plot(tf, pwf / 1e3, "0.6", label="no end stops")
    ax[2].plot(t, pw / 1e3, "b", label="with end stops")
    ax[2].set_ylabel("PTO power [kW]")
    ax[2].set_xlabel("Time [s]")
    ax[2].legend(loc="upper left")
    for a in ax:
        a.grid(alpha=0.3)
    savefig(fig, __file__, "end_stops", outdir, show)
    return res


if __name__ == "__main__":
    cli(main)
