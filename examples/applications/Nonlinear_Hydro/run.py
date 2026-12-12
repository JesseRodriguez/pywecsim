"""WEC-Sim_Applications/Nonlinear_Hydro -- heaving ellipsoid with nonlinear buoyancy + Froude-Krylov.

One ``run.py`` for the four sub-cases (mirrors runNL.m + plotNL.m): ``ode4`` / ``ode45`` x
``Regular`` / ``RegularCIC``. ellipsoid.slx: Rigid Body, Fixed constraint (world), Translational
PTO (constraint -> body, joint-to-joint frame); no user blocks. ``body.nonlinearHydro = 2``
integrates hydrostatic and Froude-Krylov pressure over the instantaneous wetted surface of
``geometry/elipsoid.stl`` (at ``simu.nonlinearDt``), H = 4 m, T = 6 s.

Validation:

* ode4 and ode45, Regular and RegularCIC give the same steady response (plotNL.m overlays them);
* consistency of the nonlinear model with the linear BEM model: for a small wave (H = 0.4 m)
  nonlinear and linear (``nonlinearHydro = 0``) heave amplitudes agree within 2 %, and the
  equilibrium is preserved (no mean drift);
* for the app's steep wave the nonlinear model departs from linear theory: smaller amplitude
  and a downward mean set-down, as reported for this tutorial (Lawson et al., OMAE 2014).
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "applications")))
from _common import cli, load_case, run_case, savefig  # noqa: E402

APP = "Nonlinear_Hydro"
CASES = ["ode4/Regular", "ode45/Regular", "ode4/RegularCIC", "ode45/RegularCIC"]


def heave_fit(out, w, t0):
    b = out.bodies[0]
    sel = b.time >= t0
    t = b.time[sel]
    c = np.linalg.lstsq(np.c_[np.cos(w * t), np.sin(w * t), np.ones(t.size)], b.position[sel, 2], rcond=None)[0]
    return float(np.hypot(c[0], c[1])), float(c[2])


def main(short=False, outdir=None, show=False):
    import matplotlib.pyplot as plt

    end = 90.0 if short else None
    t_ss = 60.0 if short else 100.0
    outs, res = {}, {}
    for c in CASES:
        case = load_case(f"{APP}/{c}")
        assert case["body"][0].nonlinearHydro == 2
        assert case["simu"].solver == c.split("/")[0]
        outs[c] = run_case(case, end_time=end)
        assert np.all(np.isfinite(outs[c].bodies[0].position))
    w = 2 * np.pi / float(case["waves"].period)
    z0 = float(outs[CASES[0]].bodies[0].position[0, 2])
    fits = {c: heave_fit(o, w, t_ss) for c, o in outs.items()}
    for c, (a, m) in fits.items():
        print(f"{c:<18s} heave amplitude {a:.4f} m, mean {m - z0:+.4f} m")
        res[f"amp_{c.replace('/', '_')}"] = a
    amps = np.array([a for a, _ in fits.values()])
    assert np.ptp(amps) / amps.mean() < 0.01            # ode4/ode45, Regular/RegularCIC agree
    # ode45 output sampled on the same dt grid as ode4
    o4, o45 = outs["ode4/Regular"].bodies[0], outs["ode45/Regular"].bodies[0]
    n = min(len(o4.time), len(o45.time))
    dz = float(np.max(np.abs(o4.position[:n, 2] - o45.position[:n, 2])))
    res["max_diff_ode4_ode45"] = dz
    assert dz < 0.02 * amps.mean()

    # linear vs nonlinear (ode4 Regular)
    for H in (float(case["waves"].height), 0.4):
        r = {}
        for nl in (2, 0):
            cs = load_case(f"{APP}/ode4/Regular")
            cs["body"][0].nonlinearHydro = nl
            cs["waves"].height = H
            r[nl] = heave_fit(run_case(cs, end_time=end), w, t_ss)
        print(f"H = {H:4.2f} m: nonlinear amp {r[2][0]:.4f} m mean {r[2][1] - z0:+.4f} m | "
              f"linear amp {r[0][0]:.4f} m mean {r[0][1] - z0:+.4f} m")
        res[f"amp_nl_H{H:g}"], res[f"amp_lin_H{H:g}"] = r[2][0], r[0][0]
        res[f"mean_nl_H{H:g}"] = r[2][1] - z0
        if H < 1:
            assert abs(r[2][0] / r[0][0] - 1) < 0.02
            assert abs(r[2][1] - z0) < 0.01 * H
        else:
            assert r[2][0] < 0.95 * r[0][0]                # steep wave: nonlinear response smaller
            assert r[2][1] - z0 < -0.05                    # and a mean set-down
            assert abs(r[0][1] - z0) < 1e-3                # linear: no mean offset

    # ------------------------------------------------------------------------ plotNL.m
    lin = ["-", "--", "-", "--"]
    col = ["b", "b", "k", "k"]
    fig, ax = plt.subplots(figsize=(12, 5.5))
    for c, ls, cl, lab in zip(CASES, lin, col, ["ode4", "ode45", "ode4 CIC", "ode45 CIC"]):
        b = outs[c].bodies[0]
        ax.plot(b.time, b.position[:, 2], linestyle=ls, color=cl, label=lab)
    ax.set_title("Ellipsoid Heave Displacement")
    ax.set_ylabel("displacement (m)"); ax.set_xlabel("Time (s)")
    ax.legend(loc="upper right", ncol=4)
    savefig(fig, __file__, "plotNL", outdir, show)
    return res


if __name__ == "__main__":
    cli(main)
