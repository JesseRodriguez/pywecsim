"""Triton 1:20 (Wave Energy Prize) surface float and heave plate panel meshes from the drawings.

No CAD was published.  The float is reconstructed from the mechanical drawing of the test plan
(Oscilla_Test_Plan.docx, Fig. 24, "dimensions in inches": plan 58.9 x 45.1 in, height 15.7 in,
flat keel 25.5 in long, 35 deg side flare in the end view), digitised at 9.16 px/in:

* body frame: x towards the **bow = the squared end carrying the single PTO and the single
  mooring line**, which faces the waves (see ``wep20_params``), z up, origin at the centre of
  the plan outline on the still-water line;
* waterplane: the plan outline (the rounded stern of radius ~0.31 m, bow corners of ~0.19 m);
  the hull sides are vertical above the waterline (the chine of the end view is on the SWL);
* keel line (side view, profile depth z_k(x)): flat at the 0.288 m operating draft from the
  stern corner to 25.5 in from the stern, then rising in a fair curve to 22 mm below the SWL at
  the bow transom; the stern is a near-vertical face with a ~0.1 m bilge radius;
* sections: below the SWL the hull is the intersection of the 35 deg flared sides, which start
  at the waterline outline, and the keel: depth(x, y) = min(z_k(x), tan(35 deg) (b(x) - |y|)).
  A single scale factor ``s`` on the depth (s = 1: drawing) is solved so that the displaced
  volume matches the measured floating weight (float mass + still-water tether pull).

Heave plate (Fig. 25 and the photo of Fig. 10): an annular trough of half-elliptic section, open
at the top: outer section 11.81 in deep x 5.91 in wide (half-ellipse, flat side up), on the
59.06 in mid-diameter circle (OD 64.94 in = 1.649 m, ID 53.15 in = 1.350 m).  The trough is
filled with water that moves with the plate, so the hydrodynamic body is the full half-ellipse
annulus (closed at the top) and the trapped water is rigid mass (as for the 1:30 ring).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import triton_common as tc  # noqa: E402

PX = 0.0254 / 9.16                 # m per pixel of the digitised drawing
X0_PX, YC_PX, WL_PX = 357.5, 286.5, 744.1   # outline centre (plan), centreline, SWL (side view)
TAN_FLARE = np.tan(np.deg2rad(35.0))
DRAFT = 0.288

# plan outline, half-beam [px] at column [px] (top edge of Fig. 24 plan view)
_PLAN = np.array([[88, 80], [90, 97.5], [94, 111.5], [98, 121.5], [102, 130.5], [106, 138], [110, 146.5],
                  [114, 149.5], [118, 155.5], [122, 159.5], [126, 163.5], [130, 167.5], [134, 171.5],
                  [138, 175.5], [140, 176.5], [160, 190.5], [180, 199.5], [200, 205.5], [560, 205.5],
                  [580, 197.5], [600, 183.5], [606, 176.5], [612, 168.5], [618, 158.5], [621, 151.5],
                  [624, 142.5], [627, 135.0]])
# keel profile, bottom [px] at column [px] (side view; image y grows downwards)
_KEEL = np.array([[88, 806], [91, 817], [94, 822], [97, 827], [100, 830], [103, 833], [106, 836], [109, 838],
                  [112, 840], [115, 842], [118, 844], [124, 846], [135, 848], [320, 848], [338, 845],
                  [362, 841], [386, 836], [410, 830], [434, 824], [458, 816], [482, 808], [506, 800],
                  [530, 790], [554, 780], [578, 769], [602, 757], [614, 752], [627, 752]])
PLAN_X = (_PLAN[:, 0] - X0_PX) * PX
PLAN_B = _PLAN[:, 1] * PX
KEEL_X = (_KEEL[:, 0] - X0_PX) * PX
KEEL_Z = (_KEEL[:, 1] - WL_PX) * PX          # depth below SWL [m], positive
X_STERN, X_BOW = PLAN_X[0], PLAN_X[-1]

# heave plate (Fig. 25, inches)
PLATE_RM = 59.06 / 2 * 0.0254      # radius of the section's axis circle (0.750 m)
PLATE_A = 11.81 * 0.0254           # depth of the half-ellipse (0.300 m)
PLATE_B = 5.91 / 2 * 0.0254        # radial semi-axis (0.075 m)
PLATE_A_IN = 10.04 * 0.0254        # inner (water-filled) half-ellipse depth
PLATE_B_IN = 3.54 / 2 * 0.0254     # inner radial semi-axis


def half_beam(x):
    from scipy.interpolate import PchipInterpolator
    return PchipInterpolator(PLAN_X, PLAN_B)(np.clip(x, X_STERN, X_BOW))


def keel_depth(x):
    from scipy.interpolate import PchipInterpolator
    return PchipInterpolator(KEEL_X, KEEL_Z)(np.clip(x, X_STERN, X_BOW))


def float_panels(s=1.0, nx=60, n_side=8, n_bot=6):
    """Wetted hull panels (n, 4, 3) below z = 0, outward normals.  ``s`` scales all depths."""
    u = np.linspace(0, np.pi, nx + 1)
    xs = X_STERN + (X_BOW - X_STERN) * (1 - np.cos(u)) / 2
    pts = []
    for x in xs:
        b = float(half_beam(x))
        zk = float(keel_depth(x)) * s
        yb = max(b - zk / (TAN_FLARE * s), 0.0)  # half-width of the flat bottom
        t = np.linspace(0, 1, n_side + 1)        # chine (waterline) -> bottom corner
        ys = b - (b - yb) * t
        zs = -np.minimum(TAN_FLARE * s * (b - ys), zk)
        side_p = np.column_stack([np.full_like(t, x), -ys, zs])
        ybot = np.linspace(-yb, yb, n_bot + 1)[1:-1]
        bot = np.column_stack([np.full_like(ybot, x), ybot, np.full_like(ybot, -zk)])
        side_s = side_p[::-1].copy()
        side_s[:, 1] *= -1
        pts.append(np.vstack([side_p, bot, side_s]))
    P = np.asarray(pts)
    panels = []
    for i in range(nx):
        for j in range(P.shape[1] - 1):
            a, b_, c, d = P[i, j], P[i + 1, j], P[i + 1, j + 1], P[i, j + 1]
            panels.append([a, d, c, b_])
    ns = P.shape[1]
    for i, sgn in ((0, -1.0), (nx, 1.0)):        # transoms (stern face, bow face)
        S = P[i]
        for j in range((ns - 1) // 2):
            quad = np.array([S[j], S[j + 1], S[ns - 2 - j], S[ns - 1 - j]])
            nrm = np.cross(quad[2] - quad[0], quad[3] - quad[1])
            if nrm[0] * sgn < 0:
                quad = quad[::-1]
            panels.append(list(quad))
    panels = np.asarray(panels)
    return panels[tc.panel_areas(panels) > 1e-9]


def hydrostatics(panels, rho=1000.0, g=9.81):
    V = tc.closed_volume(panels)
    cb = tc.centroid(panels)
    x = np.linspace(X_STERN, X_BOW, 4001)
    b = half_beam(x)
    Awp = np.trapezoid(2 * b, x)
    xf = np.trapezoid(2 * b * x, x) / Awp
    return dict(volume=V, xb=float(cb[0]), zb=float(cb[2]), Awp=float(Awp), xf=float(xf),
                Ixx_wp=float(np.trapezoid(2 * b ** 3 / 3, x)), Iyy_wp=float(np.trapezoid(2 * b * (x - xf) ** 2, x)),
                wetted_area=float(tc.panel_areas(panels).sum()), draft=float(-panels[:, :, 2].min()))


def solve_depth_scale(target_volume, **kw):
    from scipy.optimize import brentq
    return brentq(lambda s: tc.closed_volume(float_panels(s, **kw)) - target_volume, 0.6, 1.6, xtol=1e-6)


def hull_depth_at(x, y, s=1.0):
    """Depth (positive) of the hull bottom below the SWL at plan point (x, y)."""
    b = float(half_beam(x))
    return float(min(keel_depth(x) * s, TAN_FLARE * s * max(b - abs(y), 0.0)))


# ------------------------------------------------------------------------------ heave plate
def plate_section(n=16, a=PLATE_A, b=PLATE_B):
    """Closed (r - R_m, z) loop of the half-ellipse section, flat side at z = 0, counter-clockwise."""
    th = np.linspace(np.pi, 2 * np.pi, n + 1)            # lower half: r from -b to +b
    loop = [(b * np.cos(t), a * np.sin(t)) for t in th]
    top = np.linspace(b, -b, 5)[1:-1]
    loop += [(r, 0.0) for r in top]
    loop.append(loop[0])
    return np.asarray(loop)


def plate_panels(z_top, n_theta=72, n_sec=16):
    """Closed half-elliptic annulus with its flat top at z = z_top, outward normals."""
    sec = plate_section(n_sec)
    th = np.linspace(0, 2 * np.pi, n_theta + 1)
    panels = []
    for i in range(n_theta):
        c0, s0, c1, s1 = np.cos(th[i]), np.sin(th[i]), np.cos(th[i + 1]), np.sin(th[i + 1])
        for k in range(len(sec) - 1):
            (r0, z0), (r1, z1) = sec[k] + [PLATE_RM, z_top], sec[k + 1] + [PLATE_RM, z_top]
            panels.append([[r0 * c0, r0 * s0, z0], [r0 * c1, r0 * s1, z0], [r1 * c1, r1 * s1, z1], [r1 * c0, r1 * s0, z1]])
    P = np.asarray(panels)
    n, c, a = tc.panel_normals_centers(P)
    rad = np.column_stack([c[:, 0], c[:, 1], np.zeros(len(c))])
    rad /= np.linalg.norm(rad, axis=1)[:, None]
    # orient outwards w.r.t. the section centre (r = R_m, z = z_top - 0.4 a)
    ref = c - (PLATE_RM * rad + np.array([0, 0, z_top - 0.4 * PLATE_A]))
    flip = np.sum(n * ref, axis=1) < 0
    P[flip] = P[flip][:, ::-1]
    return P


def plate_volumes():
    """Envelope (half-ellipse annulus) and concrete-shell volumes [m^3]."""
    A_out = np.pi * PLATE_A * PLATE_B / 2
    A_in = np.pi * PLATE_A_IN * PLATE_B_IN / 2
    return 2 * np.pi * PLATE_RM * A_out, 2 * np.pi * PLATE_RM * (A_out - A_in)


def figure(panels_f, s, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    fig = plt.figure(figsize=(15, 4.8))
    ax = fig.add_subplot(1, 4, 1, projection="3d")
    ax.add_collection3d(Poly3DCollection(panels_f, facecolor="0.8", edgecolor="k", lw=0.15))
    ax.set(xlim=(-0.8, 0.8), ylim=(-0.8, 0.8), zlim=(-0.5, 0.1), xlabel="x [m] (bow +)", ylabel="y [m]")
    ax.set_box_aspect((1.6, 1.6, 0.6))
    ax.view_init(-25, -60)
    ax.set_title(f"reconstructed float (depth scale s = {s:.3f})", fontsize=9)
    x = np.linspace(X_STERN, X_BOW, 400)
    a2 = fig.add_subplot(1, 4, 2)
    a2.plot(x, -keel_depth(x) * s * 1e3, "k", label="keel line (model)")
    a2.plot(KEEL_X, -KEEL_Z * 1e3, "ro", ms=3, label="digitised (Fig. 24)")
    a2.axhline(0, color="b", lw=0.8)
    a2.set(xlabel="x [m] (bow +)", ylabel="z [mm]", title="side view")
    a2.legend(fontsize=8)
    a3 = fig.add_subplot(1, 4, 3)
    xo = np.concatenate([x, x[::-1], x[:1]])
    yo = np.concatenate([half_beam(x), -half_beam(x[::-1]), half_beam(x[:1])])
    a3.plot(xo, yo, "k")
    a3.plot(PLAN_X, PLAN_B, "ro", ms=3)
    a3.set(xlabel="x [m]", ylabel="y [m]", title="waterplane outline")
    a3.set_aspect("equal")
    a4 = fig.add_subplot(1, 4, 4)
    sec = plate_section(40)
    a4.fill((sec[:, 0] + PLATE_RM) * 1e3, sec[:, 1] * 1e3, color="0.85", label="envelope (BEM)")
    si = plate_section(40, PLATE_A_IN, PLATE_B_IN)
    a4.fill((si[:, 0] + PLATE_RM) * 1e3, si[:, 1] * 1e3, color="C0", alpha=0.5, label="trapped water")
    a4.set(xlabel="r [mm]", ylabel="z [mm] (from plate top)", title="heave plate section (Fig. 25)")
    a4.set_aspect("equal")
    a4.legend(fontsize=8)
    for a in (a2, a3, a4):
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(Path(out) / "float_mesh.png", dpi=110)


def main():
    ap = argparse.ArgumentParser(description="Triton 1:20 meshes")
    ap.add_argument("--volume", type=float, default=None)
    a = ap.parse_args()
    for s in (0.9, 1.0, 1.1):
        print("s", s, hydrostatics(float_panels(s)))
    print("plate envelope / shell volume", plate_volumes(), "closed mesh", tc.closed_volume(plate_panels(-2.7)),
          "centroid", tc.centroid(plate_panels(-2.7)))
    if a.volume:
        s = solve_depth_scale(a.volume)
        print("depth scale for", a.volume, "->", s, hydrostatics(float_panels(s)))


if __name__ == "__main__":
    main()
