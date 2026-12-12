"""Wave_Markers: wave-elevation markers (``waves.marker``) for the RM3 and OSWEC models.

Both sub-cases (RM3/, OSWEC/) share this run.py. ``waves.marker.location`` is a 5x5 grid
(-20:10:20 m); WEC-Sim evaluates the elevation at every marker (``waves.waveAmpTimeViz``) and
shows the markers in Mechanics Explorer. Here the marker elevations are checked against the
regular-wave solution eta = a cos(w t - k (x cos(b) + y sin(b))) and drawn as a 2-D snapshot,
and the plots of userDefinedFunctions.m are reproduced.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "applications")))
from _common import cli, load_case, run_case, savefig  # noqa: E402

APP = "Wave_Markers"
PLOTS = {  # userDefinedFunctions.m: (kind, body, dof)
    "RM3": [("response", 1, 3), ("response", 2, 3), ("forces", 1, 3), ("forces", 2, 3)],
    "OSWEC": [("forces", 1, 5), ("response", 1, 5), ("forces", 2, 1)],
}


def _wave(case):
    w = case["waves"]
    return w if not isinstance(w, (list, tuple)) and not hasattr(w, "__len__") else list(w)[0]


def run_one(sub, short, outdir, show):
    import matplotlib.pyplot as plt

    case = load_case(f"{APP}/{sub}")
    out = run_case(case, end_time=150.0 if short else None)
    waves = _wave(case)
    loc = np.asarray(waves.marker.location, float)
    assert loc.shape == (25, 2) and waves.marker.style == (1 if sub == "RM3" else 2)
    viz = np.asarray(waves.waveAmpTimeViz)
    t = viz[:, 0]
    assert viz.shape == (len(t), 26) and np.all(np.isfinite(viz))

    # marker elevations == ramped regular wave at the marker position (dispersion relation)
    g, h = case["simu"].gravity, float(waves.waterDepth)
    w, k, a = float(waves.omega), float(waves.wavenumber), float(waves.amplitude)
    kk = w ** 2 / g
    for _ in range(100):                       # finite-depth dispersion w^2 = g k tanh(k h)
        kk = w ** 2 / (g * np.tanh(kk * h))
    assert abs(k / kk - 1) < 1e-6, (k, kk)
    beta = np.radians(float(np.atleast_1d(waves.direction)[0]))
    m = t >= case["simu"].rampTime
    exact = a * np.cos(w * t[m, None] - k * (loc[:, 0] * np.cos(beta) + loc[:, 1] * np.sin(beta))[None, :])
    err = np.abs(viz[m, 1:] - exact).max() / a
    assert err < 1e-9, err
    i0 = int(np.where((loc[:, 0] == 0) & (loc[:, 1] == 0))[0][0])
    assert np.allclose(viz[:, i0 + 1], np.asarray(waves.waveAmpTime)[:, 1])

    body = out.bodies[0]
    dof = 2 if sub == "RM3" else 4
    resp = np.asarray(body.position)[:, dof]
    amp = 0.5 * np.ptp(resp[t >= t[-1] - 4 * waves.period])
    assert np.all(np.isfinite(resp)) and amp > 0
    if sub == "RM3":
        assert 0.5 * a < amp < 2.0 * a, amp   # float heave ~ wave amplitude at T = 8 s
    else:
        assert np.degrees(amp) < 60, np.degrees(amp)

    # userDefinedFunctions.m plots
    savefig(waves.plotElevation(case["simu"].rampTime), __file__, f"{sub}_elevation", outdir, show)
    for kind, nb, c in PLOTS[sub]:
        fig = out.plotResponse(nb, c) if kind == "response" else out.plotForces(nb, c)
        savefig(fig, __file__, f"{sub}_{kind}_body{nb}_dof{c}", outdir, show)

    # marker snapshot (stand-in for the Mechanics Explorer marker animation)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    it = int(np.argmin(np.abs(t - (t[-1] - 0.25 * waves.period))))
    sc = ax[0].scatter(loc[:, 0], loc[:, 1], c=viz[it, 1:], s=160, cmap="coolwarm", vmin=-a, vmax=a,
                       marker="o" if waves.marker.style == 1 else "s", edgecolors="k")
    fig.colorbar(sc, ax=ax[0], label="elevation [m]")
    ax[0].set_aspect("equal")
    ax[0].set_xlabel("x [m]")
    ax[0].set_ylabel("y [m]")
    ax[0].set_title(f"{sub}: marker elevations at t = {t[it]:.1f} s")
    for j in np.where(loc[:, 1] == 0)[0]:
        ax[1].plot(t, viz[:, j + 1], lw=0.8, label=f"x = {loc[j, 0]:g} m")
    ax[1].set_xlim(t[-1] - 3 * waves.period, t[-1])
    ax[1].set_xlabel("Time (s)")
    ax[1].set_ylabel("Marker elevation (m)")
    ax[1].legend(loc="upper right", fontsize=8)
    ax[1].grid(alpha=0.3)
    savefig(fig, __file__, f"{sub}_markers", outdir, show)
    return {f"{sub}_marker_max_err_rel": float(err), f"{sub}_response_amp": float(amp),
            f"{sub}_wavenumber": k}


def main(short=False, outdir=None, show=False) -> dict:
    res = {}
    for sub in ("RM3", "OSWEC"):
        res.update(run_one(sub, short, outdir, show))
    return res


if __name__ == "__main__":
    cli(main)
