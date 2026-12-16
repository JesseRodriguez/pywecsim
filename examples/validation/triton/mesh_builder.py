"""Triton 1:30 surface-float and reaction-ring panel meshes reconstructed from the drawings.

No CAD or offsets were published (MHKDR 302 has only the PDF drawing set D6), so the hull is a
parametric reconstruction from D6 sheet 1 ("Surface float dimensions", 1:10) and sheet 3
("Configuration 1: operational", 1:24), digitised from the rasterised sheets:

* body frame: x towards the bow (the single PTO tower), z up, origin at the centre of the
  hull outline on the static waterline (D6 sheet 3: "centroid of surface float at water line");
* waterplane: the plan outline of sheet 1 traced column by column: length 1.002 m, beam
  0.767 m; stern end an elliptic corner (semi-axes 0.265 m along x, 0.310 m along y), bow
  corners circular, R = 0.11 m;
* keel line (centreline depth) traced from the side view: flat at z = -0.192 m (the 192 mm
  static draft of sheet 3) for -0.386 < x < -0.06 m, rising to the waterline at the bow
  (z = -0.187, -0.164, -0.139, -0.106, -0.069, -0.025, 0 at x = -0.03, 0.08, 0.18, 0.27,
  0.36, 0.45, 0.50 m), and curving up to a 0.127 m deep rounded stern face at x = -0.50 m;
  the 13 mm keel step near x = -0.36 m (about 0.15 L) is ignored;
* sections: hard-chine V with the chine on the waterline (the mooring eyes, on the waterline
  in sheet 3, sit at the 767 mm beam in the end view) and a flat bottom whose half-width is
  0.274 x the local half-beam (105 mm / 383 mm at the deepest section, end view of sheet 1).
  The V sides are straight in the end view; a fullness exponent ``q`` (q = 1: straight sides,
  q > 1: convex sections) is the single free parameter, solved so that the displaced volume
  equals the measured floating weight (float mass + static tendon loads, see ``model.py``).

Reaction ring (sheet 2): annulus OD 1.210 m, ID 0.990 m, height 0.220 m (the rounded lower
outer edge is ignored), bottom 2.079 m below the waterline (sheet 3).  The ring is built from
3-D printed open-top cells (D9 p.4, D5 Fig. 2): the water inside moves with it, so its
hydrodynamic envelope is the full annulus and the trapped water is part of its rigid mass.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import triton_common as tc  # noqa: E402

# ------------------------------------------------------------------------------- float
L_HALF = 0.501            # half length of the outline [m]
B_HALF = 0.3835           # half beam (767 mm) [m]
STERN_AX, STERN_AY = 0.265, 0.310   # elliptic stern corners [m]
BOW_R = 0.11              # bow corner radius [m]
DRAFT = 0.192
BOTTOM_RATIO = 105.0 / 383.0
# keel line (x [m], z [m]) digitised from D6 sheet 1, side view
KEEL_X = np.array([-0.501, -0.493, -0.469, -0.442, -0.386, -0.060, -0.032, -0.009, 0.037, 0.083, 0.130,
                   0.176, 0.222, 0.269, 0.315, 0.361, 0.407, 0.454, 0.477, 0.501])
KEEL_Z = -np.array([0.127, 0.141, 0.164, 0.180, 0.192, 0.192, 0.1875, 0.183, 0.174, 0.164, 0.150,
                    0.139, 0.123, 0.106, 0.088, 0.069, 0.046, 0.025, 0.014, 0.0])


def half_beam(x):
    """Waterline half-beam b(x) of the plan outline."""
    x = np.asarray(x, float)
    b = np.full_like(x, B_HALF)
    # stern: ellipse corner centred at (-L + ax, B - ay)
    xs = -L_HALF + STERN_AX
    m = x < xs
    u = np.clip((xs - x[m]) / STERN_AX, 0, 1)
    b[m] = (B_HALF - STERN_AY) + STERN_AY * np.sqrt(np.clip(1 - u ** 2, 0, None))
    xb = L_HALF - BOW_R
    m = x > xb
    u = np.clip((x[m] - xb) / BOW_R, 0, 1)
    b[m] = (B_HALF - BOW_R) + BOW_R * np.sqrt(np.clip(1 - u ** 2, 0, None))
    return b


def keel_depth(x):
    from scipy.interpolate import PchipInterpolator
    return PchipInterpolator(KEEL_X, KEEL_Z)(np.clip(x, KEEL_X[0], KEEL_X[-1]))


def float_panels(q=1.0, nx=48, n_side=8, n_bot=4):
    """Quadrilateral panels (n, 4, 3) of the wetted hull (below z = 0), outward normals."""
    s = np.linspace(0, np.pi, nx + 1)
    xs = -L_HALF * np.cos(s)                     # cosine spacing: fine at the ends
    xs[0], xs[-1] = -L_HALF + 1e-9, L_HALF - 1e-9
    pts = []                                     # (nx+1, ns, 3) station points, port chine -> stbd chine
    for x in xs:
        b = float(half_beam(x))
        zk = float(keel_depth(x))
        bb = BOTTOM_RATIO * b
        t = np.linspace(0, 1, n_side + 1)        # 0 at the chine, 1 at the bottom corner
        ys = bb + (b - bb) * (1 - t) ** (1.0 / q)
        zs = zk * t
        side_p = np.column_stack([np.full_like(t, x), -ys, zs])
        yb = np.linspace(-bb, bb, n_bot + 1)[1:-1]
        bot = np.column_stack([np.full_like(yb, x), yb, np.full_like(yb, zk)])
        side_s = side_p[::-1].copy()
        side_s[:, 1] *= -1
        pts.append(np.vstack([side_p, bot, side_s]))
    P = np.asarray(pts)
    panels = []
    for i in range(nx):
        for j in range(P.shape[1] - 1):
            a, b_, c, d = P[i, j], P[i + 1, j], P[i + 1, j + 1], P[i, j + 1]
            panels.append([a, d, c, b_])
    # end caps (the stern is a 147 mm wide, 127 mm deep transom; the bow cap has ~zero area)
    ns = P.shape[1]
    for i, sgn in ((0, -1.0), (nx, 1.0)):
        S = P[i]
        for j in range((ns - 1) // 2):
            quad = np.array([S[j], S[j + 1], S[ns - 2 - j], S[ns - 1 - j]])
            nrm = np.cross(quad[2] - quad[0], quad[3] - quad[1])
            if nrm[0] * sgn < 0:
                quad = quad[::-1]
            panels.append(list(quad))
    panels = np.asarray(panels)
    # drop degenerate panels (zero area at the closed ends)
    area = panel_areas(panels)
    return panels[area > 1e-8]


# deck line above the waterline (side view of D6 sheet 1 and end view: the chine is on the
# waterline and the topsides are near-vertical up to a deck 0.077 m above the waterline aft of
# midships, falling to 0.051 m at the bow transom; the rounded deck edges are ignored)
DECK_X = np.array([-0.501, 0.0, 0.501])
DECK_Z = np.array([0.077, 0.077, 0.051])


def deck_height(x):
    return np.interp(x, DECK_X, DECK_Z)


def float_closed_panels(q=1.0, nx=48, n_side=8, n_bot=4, n_top=4, n_deck=6, deck=True):
    """Watertight hull: the wetted hull of :func:`float_panels` plus vertical topsides from the
    waterline to the deck line, the deck, and closed end faces (fan-triangulated quads with a
    repeated vertex).  Outward normals.  Used for nonlinear hydrostatics / Froude-Krylov and for
    the fully submerged (survival) configuration.  ``deck=False`` leaves the deck open."""
    s_ = np.linspace(0, np.pi, nx + 1)
    xs = -L_HALF * np.cos(s_)
    xs[0], xs[-1] = -L_HALF + 1e-9, L_HALF - 1e-9
    loops = []
    for x in xs:
        b = float(half_beam(x))
        zk = float(keel_depth(x))
        zd = float(deck_height(x))
        bb = BOTTOM_RATIO * b
        t = np.linspace(0, 1, n_side + 1)
        ys = bb + (b - bb) * (1 - t) ** (1.0 / q)
        zs = zk * t
        side_p = np.column_stack([np.full_like(t, x), -ys, zs])            # chine -> bottom corner
        yb = np.linspace(-bb, bb, n_bot + 1)[1:-1]
        bot = np.column_stack([np.full_like(yb, x), yb, np.full_like(yb, zk)])
        side_s = side_p[::-1].copy()
        side_s[:, 1] *= -1
        zt = np.linspace(zd, 0.0, n_top + 1)[:-1]                           # deck edge -> chine
        top_p = np.column_stack([np.full_like(zt, x), np.full_like(zt, -b), zt])
        top_s = top_p[::-1].copy()
        top_s[:, 1] *= -1
        yd = np.linspace(b, -b, n_deck + 1)[1:-1]
        dk = np.column_stack([np.full_like(yd, x), yd, np.full_like(yd, zd)])
        loop = np.vstack([top_p, side_p, bot, side_s, top_s] + ([dk] if deck else []))
        loops.append(loop)
    P = np.asarray(loops)                     # (nx+1, nloop, 3), each loop closed implicitly
    m = P.shape[1]
    panels = []
    for i in range(nx):
        for j in range(m if deck else m - 1):
            j2 = (j + 1) % m
            panels.append([P[i, j], P[i, j2], P[i + 1, j2], P[i + 1, j]])
    for i, sgn in ((0, -1.0), (nx, 1.0)):
        S = P[i]
        c = S.mean(0)
        for j in range(m if deck else m - 1):
            quad = np.array([c, S[j], S[(j + 1) % m], S[(j + 1) % m]])
            nrm = np.cross(quad[1] - quad[0], quad[2] - quad[0])
            if nrm[0] * sgn < 0:
                quad = np.array([c, S[(j + 1) % m], S[j], S[j]])
            panels.append(list(quad))
    panels = np.asarray(panels)
    n, cc, a = tc.panel_normals_centers(panels)
    keep = a > 1e-9
    panels = panels[keep]
    # orient outward (side panels): the enclosed volume must be positive
    if tc.closed_volume(panels) < 0:
        panels = panels[:, ::-1]
    return panels


panel_areas = tc.panel_areas


panel_normals_centers = tc.panel_normals_centers


def hydrostatics(panels, rho=1000.0, g=9.81):
    """Volume, centre of buoyancy and waterplane properties of an open hull (top at z = 0)."""
    n, c, a = panel_normals_centers(panels)
    ok = np.isfinite(n).all(1)
    n, c, a = n[ok], c[ok], a[ok]
    V = np.sum(c[:, 2] * n[:, 2] * a)            # closed with the z = 0 lid, which adds nothing
    xb = np.sum(0.5 * c[:, 0] ** 2 * n[:, 0] * a) / V
    zb = np.sum(0.5 * c[:, 2] ** 2 * n[:, 2] * a) / V
    # waterplane from the outline
    x = np.linspace(-L_HALF, L_HALF, 4001)
    b = half_beam(x)
    Awp = np.trapezoid(2 * b, x)
    xf = np.trapezoid(2 * b * x, x) / Awp
    Iyy = np.trapezoid(2 * b * (x - xf) ** 2, x)
    Ixx = np.trapezoid(2 * b ** 3 / 3, x)
    return dict(volume=float(V), xb=float(xb), zb=float(zb), Awp=float(Awp), xf=float(xf),
                Ixx_wp=float(Ixx), Iyy_wp=float(Iyy), K33=float(rho * g * Awp),
                wetted_area=float(a.sum()))


def solve_fullness(target_volume, **kw):
    from scipy.optimize import brentq
    f = lambda q: hydrostatics(float_panels(q, **kw))["volume"] - target_volume  # noqa: E731
    return brentq(f, 0.5, 4.0, xtol=1e-6)


# ------------------------------------------------------------------------------- ring
RING_RO, RING_RI, RING_H = 0.605, 0.495, 0.220
RING_BOTTOM = -2.079


def ring_panels(n_theta=72, n_r=3, n_z=6):
    """Closed annulus (rectangular cross-section), outward normals."""
    th = np.linspace(0, 2 * np.pi, n_theta + 1)
    zb, zt = RING_BOTTOM, RING_BOTTOM + RING_H
    rs = np.linspace(RING_RI, RING_RO, n_r + 1)
    zs = np.linspace(zb, zt, n_z + 1)
    # section loop (r, z), counter-clockwise in the (r, z) plane => outward normals
    loop = ([(r, zb) for r in rs[:-1]] + [(RING_RO, z) for z in zs[:-1]] +
            [(r, zt) for r in rs[::-1][:-1]] + [(RING_RI, z) for z in zs[::-1][:-1]])
    loop.append(loop[0])
    loop = np.asarray(loop)
    panels = []
    for i in range(n_theta):
        c0, s0, c1, s1 = np.cos(th[i]), np.sin(th[i]), np.cos(th[i + 1]), np.sin(th[i + 1])
        for k in range(len(loop) - 1):
            (r0, z0), (r1, z1) = loop[k], loop[k + 1]
            p00 = [r0 * c0, r0 * s0, z0]
            p01 = [r1 * c0, r1 * s0, z1]
            p11 = [r1 * c1, r1 * s1, z1]
            p10 = [r0 * c1, r0 * s1, z0]
            panels.append([p00, p10, p11, p01])
    return np.asarray(panels)


def ring_volume():
    return np.pi * (RING_RO ** 2 - RING_RI ** 2) * RING_H


closed_volume = tc.closed_volume


write_stl = tc.write_stl


to_mesh = tc.to_mesh


def figure(panels_f, q, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    fig = plt.figure(figsize=(14, 4.6))
    ax = fig.add_subplot(1, 3, 1, projection="3d")
    ax.add_collection3d(Poly3DCollection(panels_f, facecolor="0.8", edgecolor="k", lw=0.2))
    ax.set(xlim=(-0.55, 0.55), ylim=(-0.55, 0.55), zlim=(-0.5, 0.1), xlabel="x [m]", ylabel="y [m]")
    ax.set_box_aspect((1.1, 1.1, 0.6))
    ax.view_init(-20, -60)
    ax.set_title(f"reconstructed float hull (q = {q:.2f})")
    a2 = fig.add_subplot(1, 3, 2)
    x = np.linspace(-L_HALF, L_HALF, 400)
    a2.plot(x, keel_depth(x) * 1e3, "k", label="keel line (model)")
    a2.plot(KEEL_X, KEEL_Z * 1e3, "ro", ms=3, label="digitised (D6 sheet 1)")
    a2.axhline(0, color="b", lw=0.8)
    a2.set(xlabel="x [m] (bow +)", ylabel="z [mm]", title="side view: keel line")
    a2.legend(fontsize=8)
    a3 = fig.add_subplot(1, 3, 3)
    xo = np.concatenate([x, x[::-1], x[:1]])
    yo = np.concatenate([half_beam(x), -half_beam(x[::-1]), half_beam(x[:1])])
    a3.plot(xo, yo, "k")
    a3.set(xlabel="x [m]", ylabel="y [m]", title="waterplane outline")
    a3.set_aspect("equal")
    for a in (a2, a3):
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(Path(out) / "float_mesh.png", dpi=110)


def main():
    ap = argparse.ArgumentParser(description="Build the Triton float/ring meshes")
    ap.add_argument("--volume", type=float, default=None, help="target displaced volume [m^3]")
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[3] / "docs/assets/triton"))
    a = ap.parse_args()
    for q in (1.0, 1.25, 1.5):
        print("q", q, hydrostatics(float_panels(q)))
    print("ring envelope volume", ring_volume(), "closed-mesh", closed_volume(ring_panels()))
    if a.volume:
        q = solve_fullness(a.volume)
        hs = hydrostatics(float_panels(q))
        print("fullness for target", a.volume, "->", q, hs)
        figure(float_panels(q), q, a.out)
        with open(Path(a.out) / "float_mesh.json", "w") as f:
            json.dump(dict(q=q, **hs), f, indent=1)


if __name__ == "__main__":
    main()
