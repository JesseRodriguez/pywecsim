"""Gallery figures that are too slow for the tutorial notebooks (≈ 2–3 min in total).

    python examples/tutorials/make_gallery_extras.py

Writes, in the tutorial style, to ``docs/assets/gallery/``:

* ``oswec_flap.png``         — WEC-Sim's OSWEC example (examples/OSWEC, run unmodified): flap geometry
  at three instants + pitch response and PTO power in a directionally spread sea.
* ``most_floating_wind.png`` — WEC-Sim_Applications/MOST: VolturnUS + IEA 15 MW turbine in turbulent
  wind, pywecsim vs the stored WEC-Sim run (first 200 s).

The other gallery images are produced by the notebooks themselves.
"""
from __future__ import annotations

import math
import os
import sys
import time
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _style import (BLUE, C, INK, INK2, ORANGE, REF, REFGREY, VIOLET, apply, gallery, quiet)  # noqa: E402


def oswec():
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    import wecsim
    from wecsim.core.rotations import euler_xyz_to_rotmat
    from wecsim.io.stl import read_stl

    case = REF / "WEC-Sim/examples/OSWEC"
    t0 = time.perf_counter()
    with quiet():
        out = wecsim.run_case(case)
    print(f"OSWEC: {time.perf_counter() - t0:.0f} s")
    flap, base = out.bodies[0], out.bodies[1]
    t = flap.time
    pitch = np.degrees(flap.position[:, 4])
    P = -out.ptos[0].powerInternalMechanics[:, 4]

    fig = plt.figure(figsize=(10.5, 4.2))
    gs = fig.add_gridspec(2, 2, width_ratios=[1, 1.6])
    ax3 = fig.add_subplot(gs[:, 0], projection="3d")
    ax3.computed_zorder = False
    V, F = read_stl(str(case / "geometry/flap.stl"))
    Vb, Fb = read_stl(str(case / "geometry/base.stl"))
    light = np.array([0.3, -0.6, 0.75]) / np.linalg.norm([0.3, -0.6, 0.75])

    def shade(P_, F_, color, alpha):
        n = np.cross(P_[F_[:, 1]] - P_[F_[:, 0]], P_[F_[:, 2]] - P_[F_[:, 0]])
        n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
        s = 0.5 + 0.5 * np.abs(n @ light)
        rgb = np.clip(np.array(matplotlib.colors.to_rgb(color))[None] * s[:, None] + 0.12 * (1 - s[:, None]), 0, 1)
        return np.column_stack([rgb, np.full(len(rgb), alpha)])

    pb = base.position[0]
    Pb = Vb + pb[:3]
    ax3.add_collection3d(Poly3DCollection(Pb[Fb], facecolors=shade(Pb, Fb, "#b9b7ae", 1.0), edgecolors="none", zorder=1))
    steady = t > 150
    k_hi, k_lo = np.argmax(np.where(steady, pitch, -np.inf)), np.argmin(np.where(steady, pitch, np.inf))
    hinge = np.array([0.0, 0.0, -8.9])
    for k, col, a, z in ((k_lo, BLUE, 0.45, 2), (k_hi, ORANGE, 0.45, 3), (int(np.argmin(np.abs(t - 200))), INK2, 1.0, 4)):
        p = flap.position[k]
        R = euler_xyz_to_rotmat(*p[3:])
        Pf = V @ R.T + p[:3]
        color = "#4f6d8a" if a == 1.0 else col
        ax3.add_collection3d(Poly3DCollection(Pf[F], facecolors=shade(Pf, F, color, a), edgecolors="none", zorder=z))
    xs = np.linspace(-14, 14, 2)
    X, Y = np.meshgrid(xs, xs)
    ax3.plot_surface(X, Y, 0 * X, color="#9ec5f4", alpha=0.12, linewidth=0, zorder=5)
    ax3.plot(*hinge[:, None], "o", color=INK, ms=3, zorder=6)
    ax3.set(xlim=(-14, 14), ylim=(-14, 14), zlim=(-11, 3))
    ax3.set_box_aspect((1, 1, 0.5), zoom=1.35)
    ax3.view_init(elev=6, azim=-84)
    ax3.set_axis_off()
    ax3.set_title("OSWEC flap: extreme pitch positions", loc="left")

    ax = fig.add_subplot(gs[0, 1])
    ax.plot(t, pitch, color=INK2, lw=1.1)
    ax.plot(t[k_hi], pitch[k_hi], "o", color=ORANGE, ms=5)
    ax.plot(t[k_lo], pitch[k_lo], "o", color=BLUE, ms=5)
    ax.set(ylabel="Flap pitch [deg]", xlim=(100, 400),
           title="Irregular sea Hs 2.5 m, Tp 8 s, spread over 0°/30°/90°")
    ax = fig.add_subplot(gs[1, 1], sharex=ax)
    ax.plot(t, P, color=VIOLET, lw=1.0)
    ax.axhline(P[t > 100].mean(), color=INK, lw=1, ls="--")
    ax.annotate(f"mean {P[t > 100].mean():.0f} W", (400, P[t > 100].mean()), xytext=(-4, 6),
                textcoords="offset points", ha="right", va="bottom", color=INK2,
                bbox=dict(fc="white", ec="none", alpha=0.85, pad=1))
    ax.set(xlabel="Time [s]", ylabel="PTO power [W]")
    gallery(fig, "oswec_flap")
    plt.close(fig)


def most(end_time=200.0):
    from wecsim.io.mcos import load_response_mat
    from wecsim.most import run_most_case

    d = REF / "WEC-Sim_Applications/MOST"
    org = load_response_mat(d / "tests" / "turbulent" / "turbulent_org.mat")
    w0 = float(np.asarray(org["windTurbine"]["rotorSpeed"])[0]) * math.pi / 30

    def ov(case):
        case["simu"].endTime = end_time
        case["windTurbine"][0].omega0 = w0

    t0 = time.perf_counter()
    with quiet():
        out = run_most_case(d, overrides=ov)
    print(f"MOST: {end_time:g} s in {time.perf_counter() - t0:.0f} s")
    W = out.windTurbine[0]
    t = np.asarray(W.time)
    n = len(t)
    to = np.asarray(org["bodies"]["time"]).ravel()[:n]
    ow = {k: np.asarray(v) for k, v in org["windTurbine"].items()}
    panels = [
        ("Hub-height wind speed [m/s]", np.asarray(W.windSpeed)[:, 0], ow["windSpeed"][:n, 0]),
        ("Rotor speed [rpm]", np.asarray(W.rotorSpeed).ravel(), ow["rotorSpeed"].ravel()[:n]),
        ("Turbine power [MW]", np.asarray(W.turbinePower).ravel(), ow["turbinePower"].ravel()[:n]),
        ("Platform pitch [deg]", np.degrees(np.asarray(out.bodies[0].position)[:, 4]),
         np.degrees(np.asarray(org["bodies"]["position"])[:n, 4])),
    ]
    fig, axs = plt.subplots(2, 2, figsize=(10.5, 4.8), sharex=True)
    for ax, (lab, py, ws), col in zip(axs.ravel(), panels, C):
        ax.plot(to, ws, color=REFGREY, lw=4, alpha=0.6, label="WEC-Sim (stored run)")
        ax.plot(t, py, color=col, lw=1.2, label="pywecsim")
        ax.set_title(lab)
    axs[0, 0].legend(loc="lower right")
    for ax in axs[1]:
        ax.set_xlabel("Time [s]")
    fig.suptitle("MOST · VolturnUS-S semi-sub + IEA 15 MW turbine, turbulent 8 m/s wind, JONSWAP Hs 4 m",
                 x=0.01, ha="left", fontweight="bold", fontsize=11)
    gallery(fig, "most_floating_wind")
    plt.close(fig)


if __name__ == "__main__":
    apply()
    warnings.simplefilter("ignore")
    os.chdir(Path(__file__).resolve().parent)
    oswec()
    if "--no-most" not in sys.argv:
        most()
