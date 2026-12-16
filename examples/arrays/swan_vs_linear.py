"""SWAN wake vs the linear potential-flow reference for the Zou et al. RM3 array.

Isolates SWAN's propagation/diffraction numerics: every obstacle removes exactly the power the
isolated linear device absorbs (capture width from ``linear_array_rm3.py``), with the
energy-conserving Kt; SWAN Hs ratios are compared with the linear disturbance coefficient Kd
(full array hydrodynamics) on the same points.

    python examples/arrays/swan_vs_linear.py results_<...>.npz [--out dir]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from wecsim.array import spectral as sp
from wecsim.array.framework import DirectionalSpectrum
from wecsim.array.swan import (SwanBoundary, SwanCase, SwanGrid, SwanObstacle, SwanSpectralGrid,
                               effective_width, obstacle_line, snap_obstacle, width_corrected_kt)

SEA_STATES = [(1.65, 8.81), (4.33, 13.97), (1.96, 16.42), (2.19, 11.92)]
WIDTH = 20.0


def grid_for(pos, dx, x_extent, y_extent):
    x0 = pos[:, 0].min() - (np.ceil((pos[:, 0].min() - x_extent[0]) / dx) + 0.5) * dx
    y0 = pos[:, 1].min() - (np.ceil((pos[:, 1].min() - y_extent[0]) / dx) + 0.5) * dx
    nx = int(np.ceil((x_extent[1] - x0) / dx))
    ny = int(np.ceil((y_extent[1] - y0) / dx))
    return SwanGrid(float(x0), float(y0), nx * dx, ny * dx, nx, ny)


def run_setting(lin, iss, dx, smnum, diffraction=True, ndir=36):
    hs, tp = SEA_STATES[iss]
    depth = float(lin["depth"])
    pos = lin["positions"]
    xs, ys = lin["x"], lin["y"]
    g = grid_for(pos, dx, (min(xs.min(), pos[:, 0].min()) - 300, xs.max() + 300),
                 (ys.min() - 300, ys.max() + 300))
    spg = SwanSpectralGrid(0.03, 0.5, 36, ndir)
    fc, th = spg.frequencies, spg.directions
    bnd = SwanBoundary(hs=hs, period=tp, direction=0.0, spread_power=2.0, shape="PM")
    opts = dict(diffraction=diffraction, diffraction_smnum=int(smnum))
    free = SwanCase(g, spg, depth=depth, boundary=bnd, points={"dev": pos}, **opts).run()
    # capture width of the isolated linear device (direction-independent for an axisymmetric
    # device: average over the computed headings), on the SWAN frequencies
    f_lin = lin["omega"] / (2 * np.pi)
    cw = np.interp(fc, f_lin, lin["capture_width_iso"].mean(axis=1), left=0.0, right=0.0)
    obstacles = []
    for i in range(len(pos)):
        spec = DirectionalSpectrum.from_swan(free, "dev", i)
        J = spec.flux(fc, depth)                     # (nf, ndir) on SWAN directions
        P = cw * J.sum(axis=1)                       # absorbed power per bin [W]
        kt = sp.transmission_2d(P, J, WIDTH, spec.theta, normal_deg=0.0)
        line = snap_obstacle(g, obstacle_line(*pos[i], WIDTH, 0.0))
        obstacles.append(SwanObstacle(line, width_corrected_kt(kt, WIDTH, effective_width(g, line))))
    res = SwanCase(g, spg, depth=depth, boundary=bnd, obstacles=obstacles, **opts).run()
    X, Y = np.meshgrid(xs, ys)
    ratio = (res.hs_at(X.ravel(), Y.ravel()) / free.hs_at(X.ravel(), Y.ravel())).reshape(X.shape)
    return ratio, float(np.nanmax(free.hs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("linear_npz")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    lin = dict(np.load(a.linear_npz))
    out = Path(a.out or Path(a.linear_npz).parent)
    lee = lin["lee_points"]
    xs, ys = lin["x"], lin["y"]
    ilee = [(int(np.argmin(np.abs(ys - p[1]))), int(np.argmin(np.abs(xs - p[0])))) for p in lee]
    summary = {}
    for iss, (hs, tp) in enumerate(SEA_STATES):
        L = 2 * np.pi / sp.wavenumber(2 * np.pi / tp, float(lin["depth"]))[0]
        dxA = L / 10
        settings = {
            "dx=L/10, smnum=5": (dxA, 5, True),
            "dx=10, smnum=5": (10.0, 5, True),
            "dx=10, smnum scaled": (10.0, max(5, round(5 * dxA / 10.0)), True),
            "dx=20, smnum scaled": (20.0, max(5, round(5 * dxA / 20.0)), True),
            "dx=10, no diffraction": (10.0, 5, False),
        }
        Kd = lin[f"ss{iss + 1}_Kd"]
        mask = np.isfinite(Kd)
        # wake region: behind the first row, within 300 m downstream
        X, Y = np.meshgrid(xs, ys)
        wake = mask & (X > lin["positions"][:, 0].min() + 10)
        summary[f"ss{iss + 1}"] = {}
        print(f"\nSS{iss + 1}: Hs={hs} Tp={tp} L={L:.0f} m | linear Kd at lee 20/120/215 m: "
              f"{[round(float(Kd[j, i]), 3) for j, i in ilee]}")
        for name, (dx, smn, diff) in settings.items():
            try:
                r, maxhs = run_setting(lin, iss, dx, smn, diff)
            except RuntimeError as e:
                print(f"  {name:24s}: SWAN failed ({str(e).splitlines()[1] if len(str(e).splitlines()) > 1 else e})")
                continue
            stable = maxhs < 1.1 * hs
            err = r[wake] - Kd[wake]
            rms = float(np.sqrt(np.nanmean(err ** 2)))
            dmin_s, dmin_l = float(np.nanmin(r[wake])), float(np.nanmin(Kd[wake]))
            lee_vals = [round(float(r[j, i]), 3) for j, i in ilee]
            summary[f"ss{iss + 1}"][name] = dict(dx=dx, smnum=smn, stable=stable, max_hs_free=maxhs,
                                                 rms_vs_linear=rms, min_ratio=dmin_s,
                                                 min_kd=dmin_l, lee=lee_vals)
            print(f"  {name:24s}: stable={stable!s:5s} max Hs(free)={maxhs:7.2f}  lee={lee_vals}  "
                  f"min={dmin_s:.3f} (lin {dmin_l:.3f})  RMS vs linear={rms:.4f}")
            np.save(out / f"swan_ratio_ss{iss + 1}_{name.replace(' ', '').replace(',', '_').replace('/', '')}.npy", r)
    (out / "swan_vs_linear.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
