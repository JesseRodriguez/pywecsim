"""Free-surface transfer functions at the SWELL wave probes, with optional basin side walls.

``eta_D(omega, probe)`` per unit incident amplitude (phase referenced to the incident wave at the
global origin = D1 centre) and ``eta_R(omega, device, probe)`` per unit hinge rotation (rad, float up
positive) from :meth:`wecsim.array.linear.ArrayBEM.free_surface_transfer` (John's eigenfunction
expansion of the finite-depth Green function away from the floats).

Side walls (method of images, waves travelling parallel to the walls so the incident wave already
satisfies the wall condition): the scattered field of the image array at a probe equals the
scattered field of the real array at the mirrored probe, so

    eta_wall(p) = sum_g R^{n_g} eta(g p),

over the reflection group of the two walls truncated at ``order`` reflections, with an amplitude
reflection coefficient ``R`` per wall reflection (1 = rigid wall, 0 = absorbing).  This neglects
re-scattering of wall-reflected waves by the floats (the wall-mediated interaction), which
``walls.py`` quantifies separately with image floats inside the BEM.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bem  # noqa: E402
import swell_common as sc  # noqa: E402

PROBES = list(range(1, 15))


def image_points(points, order):
    """All wall images of ``points`` ``(n, 2)``: list of ``(points_image, n_reflections)``."""
    pts = np.asarray(points, float)
    out = [(pts, 0)]
    for sgn, shift, k in bem.image_offsets(order):
        q = pts.copy()
        q[:, 1] = sgn * pts[:, 1] + shift
        out.append((q, k))
    return out


def raw_transfer(devices, order: int = 0, probes=PROBES, cache=True):
    """Per-image-order transfer functions at the probes (no reflection weighting yet).

    Returns dict ``omega``, ``eta_I`` ``(nw, np)``, ``eta_D`` ``(K+1, nw, np)``, ``eta_R``
    ``(K+1, nw, n_dev, np)`` where index ``k`` sums all images with ``k`` reflections.
    """
    tag = bem.tag_for(devices) + f"_probes_order{order}"
    f = sc.CACHE / f"field_{tag}.npz"
    if cache and f.exists():
        z = np.load(f)
        return {k: z[k] for k in z.files}
    arr = bem.solve(list(devices), 0)
    pts = np.array([sc.PROBE_XY[p] for p in probes])
    imgs = image_points(pts, order)
    allp = np.vstack([q for q, _ in imgs])
    fs = arr.free_surface_transfer(allp, mask_inside=True)
    nw, npb = len(arr.omega), len(pts)
    eD = np.zeros((order + 1, nw, npb), complex)
    eR = np.zeros((order + 1, nw, len(devices), npb), complex)
    ed = fs.eta_diffraction.values[:, 0, :]
    er = fs.eta_radiation.values
    for i, (_, k) in enumerate(imgs):
        sl = slice(i * npb, (i + 1) * npb)
        eD[k] += ed[:, sl]
        eR[k] += er[:, :, sl]
    out = {"omega": arr.omega, "eta_I": fs.eta_incident.values[:, 0, :npb], "eta_D": eD, "eta_R": eR,
           "probes": np.array(probes)}
    if cache:
        sc.CACHE.mkdir(parents=True, exist_ok=True)
        np.savez(f, **out)
    return out


def transfer(raw, R: float = 0.0, order: int | None = None):
    """Wall-weighted transfer functions from :func:`raw_transfer`."""
    K = raw["eta_D"].shape[0] - 1 if order is None else order
    wgt = np.array([R ** k for k in range(K + 1)])
    eD = np.tensordot(wgt, raw["eta_D"][:K + 1], axes=(0, 0))
    eR = np.tensordot(wgt, raw["eta_R"][:K + 1], axes=(0, 0))
    return {"omega": raw["omega"], "eta_I": raw["eta_I"], "eta_D": eD, "eta_R": eR, "probes": raw["probes"]}


def time_limited_order(omega, t_avail):
    """Largest number of wall reflections whose extra path can be covered at the group velocity
    within ``t_avail`` seconds (the first image is ~2 x 6 m away, each further one +13 m)."""
    scalar = np.ndim(omega) == 0
    cg = sc.group_velocity(np.atleast_1d(omega))
    dist = cg * np.broadcast_to(t_avail, cg.shape)
    d1 = 2 * min(abs(sc.Y_WALL_POS), abs(sc.Y_WALL_NEG))
    n = np.where(dist < d1, 0, 1 + ((dist - d1) // sc.BASIN_WIDTH)).astype(int)
    return int(n[0]) if scalar else n
