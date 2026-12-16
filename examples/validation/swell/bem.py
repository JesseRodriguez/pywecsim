"""Capytaine BEM of the SWELL Wavestar floats (h = 0.9 m) through :class:`wecsim.array.ArrayBEM`.

Each device is the float alone (the arm stays out of the water) with one degree of freedom: the
rotation about the horizontal hinge axis through point A (Capytaine ``Pitch`` dof with
``rotation_center`` = A, 0.437 m from the float axis on the local +x side and 0.28 m above the
still-water level).  D1-D4 are this device rotated by 180 deg (hinge upwave), D5 is unrotated
(hinge downwave); see ``swell_common.DEVICE_HEADING``.  The dof is the rotation about the local +y
axis through A, which lifts the float for heading 0; ``rotated_z`` turns the axis with the device,
so for every device a positive dof value lifts the float.  Basin side walls are modelled
with mirror-image devices (``images``): an image moves exactly like its parent device, so its
radiation problem is the parent's.  Finite-depth problems are solved without mesh symmetry
(in our runs Capytaine failed every finite-depth problem with symmetric meshes).

    python bem.py [--layouts L0 L7 ...] [--images 0 1 2] [--jobs 8]
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import swell_common as sc  # noqa: E402

REG_OMEGA = sorted({2 * np.pi / s.period for s in sc.REGULAR})
OMEGA = np.unique(np.round(np.concatenate([np.arange(2.0, 12.01, 0.25), REG_OMEGA]), 6))


# ---------------------------------------------------------------------------
# geometry
# ---------------------------------------------------------------------------

def float_profile_wetted(n_z: int = 10):
    """``(z, r)`` of the wetted float profile, keel (z = -draft) to the still-water level."""
    zk, rk = sc.FLOAT_PROFILE[:, 0], sc.FLOAT_PROFILE[:, 1]
    # finer near the keel where r(z) is steep: cosine spacing in z
    s = 0.5 * (1 - np.cos(np.linspace(0, np.pi, n_z + 1)))
    zz = s * sc.DRAFT
    rr = np.interp(zz, zk, rk)
    rr[0] = 0.0
    return zz - sc.DRAFT, rr


def float_mesh(n_theta: int = 32, n_z: int = 10):
    """Axisymmetric quad mesh of the wetted float (device-local frame: float axis at x = y = 0)."""
    from wecsim.bem import mesh as _m
    cpt = _m._cpt()
    z, r = float_profile_wetted(n_z)
    th = np.linspace(0, 2 * np.pi, n_theta + 1)[:-1]
    verts, faces = [], []
    idx = {}
    for i, (zi, ri) in enumerate(zip(z, r)):
        if ri == 0.0:
            idx[(i, 0)] = len(verts)
            verts.append((0.0, 0.0, zi))
            for j in range(1, n_theta):
                idx[(i, j)] = idx[(i, 0)]
        else:
            for j, t in enumerate(th):
                idx[(i, j)] = len(verts)
                verts.append((ri * np.cos(t), ri * np.sin(t), zi))
    for i in range(len(z) - 1):
        for j in range(n_theta):
            jn = (j + 1) % n_theta
            # outward normal: (lower j, lower jn, upper jn, upper j) ordered clockwise seen from outside
            a, b, c, d = idx[(i, j)], idx[(i + 1, j)], idx[(i + 1, jn)], idx[(i, jn)]
            faces.append((a, b, c, d) if a != d else (a, b, c, c))
    mesh = cpt.Mesh(vertices=np.array(verts), faces=np.array(faces), name="float")
    n = np.asarray(mesh.faces_normals)
    c = np.asarray(mesh.faces_centers)
    if np.mean(np.sum(n[:, :2] * c[:, :2], axis=1)) < 0:      # make normals point into the fluid
        mesh = cpt.Mesh(vertices=np.array(verts), faces=np.array(faces)[:, ::-1], name="float")
    return mesh


def hinge_point(heading: float = 0.0):
    """Hinge A in the device-local frame of a device with ``heading`` (deg)."""
    c, s = np.cos(np.radians(heading)), np.sin(np.radians(heading))
    return np.array([sc.HINGE_DX * c, sc.HINGE_DX * s, sc.HINGE_DZ])


def hydrostatics(mesh=None):
    """Displaced volume, centre of buoyancy, waterplane inertia about the hinge axis, and the
    hinge-rotation stiffness ``K = rho g (I_wp,A + V z_B,A) - m g z_G,A`` (Nm/rad)."""
    z, r = float_profile_wetted(400)
    dz = np.diff(z)
    rm = 0.5 * (r[1:] + r[:-1])
    zm = 0.5 * (z[1:] + z[:-1])
    dV = np.pi * rm ** 2 * dz
    V = float(dV.sum())
    zB = float((dV * zm).sum() / V)
    R = float(r[-1])
    S = np.pi * R ** 2
    Iwp = S * (sc.HINGE_DX ** 2 + R ** 2 / 4)
    zB_A = zB - sc.HINGE_DZ
    m = sc.M_FLOAT + sc.M_ARM
    K = sc.RHO * sc.G * (Iwp + V * zB_A) - m * sc.G * sc.ZG_A
    return {"volume_m3": V, "displaced_mass_kg": sc.RHO * V, "zB_m": zB, "zB_rel_A_m": zB_A,
            "waterplane_radius_m": R, "Iwp_A_m4": Iwp, "K_hinge_Nm_per_rad": K,
            "K_terms": {"waterplane": sc.RHO * sc.G * Iwp, "buoyancy": sc.RHO * sc.G * V * zB_A,
                        "gravity": -m * sc.G * sc.ZG_A},
            "moment_balance_buoyancy_Nm": sc.RHO * sc.G * V * sc.HINGE_DX,
            "I_A_kg_m2": sc.I_FLOAT_A + sc.I_ARM_A}


def device_spec(n_theta: int = 32, n_z: int = 10):
    from wecsim.array.linear import DeviceSpec
    from wecsim.bem import BodySpec
    mesh = float_mesh(n_theta, n_z)
    A = hinge_point(0.0)
    body = BodySpec(mesh=mesh, name="float", cg=(0.0, 0.0, -0.05), dofs=["Pitch"], rotation_center=tuple(A),
                    mass=sc.M_FLOAT, inertia=np.array([[sc.I_FLOAT_A + sc.I_ARM_A]]), symmetry=False,
                    lid=False)
    return DeviceSpec(bodies=[body], name="wavestar", contact_rtol=0.0)


# ---------------------------------------------------------------------------
# wall images
# ---------------------------------------------------------------------------

def image_offsets(order: int, y_pos=sc.Y_WALL_POS, y_neg=sc.Y_WALL_NEG):
    """Images of a point ``y`` between two parallel walls, up to ``order`` reflections.

    Returns a list of ``(sign, shift, n_reflections)``: image ``y' = sign * y + shift``.
    """
    seen = {(1.0, 0.0): 0}
    front = [(1.0, 0.0)]
    for k in range(1, order + 1):
        nxt = []
        for sgn, shift in front:
            for w in (y_pos, y_neg):          # reflect y' = sgn*y + shift about the wall y = w
                im = (-sgn, round(2 * w - shift, 9))
                if im not in seen:
                    seen[im] = k
                    nxt.append(im)
        front = nxt
    out = [(sgn, shift, k) for (sgn, shift), k in seen.items() if k > 0]
    return sorted(out, key=lambda t: (t[2], t[1]))


def layout_positions(devices, images: int = 0):
    """Positions/headings of the real devices followed by their images; ``parent`` maps each body to
    its real device index."""
    pos, head, parent = [], [], []
    for i, d in enumerate(devices):
        pos.append(sc.DEVICE_XY[d])
        head.append(sc.DEVICE_HEADING[d])
        parent.append(i)
    for sgn, shift, _ in image_offsets(images):
        for i, d in enumerate(devices):
            x, y = sc.DEVICE_XY[d]
            pos.append((x, sgn * y + shift))
            head.append(sc.DEVICE_HEADING[d])      # y-mirror of a heading-0/180 device is itself
            parent.append(i)
    return np.array(pos), np.array(head), np.array(parent)


def cache_path(tag):
    return sc.CACHE / f"bem_{tag}.nc"


def array_bem(devices, images: int = 0, omega=OMEGA, n_theta: int = 32, n_z: int = 10):
    from wecsim.array.linear import ArrayBEM
    pos, head, parent = layout_positions(devices, images)
    arr = ArrayBEM(device_spec(n_theta, n_z), pos, omega, wave_directions=[0.0], water_depth=sc.DEPTH,
                   rho=sc.RHO, g=sc.G, lid=False, orientations=head)
    arr.parent = parent
    return arr


def tag_for(devices, images=0, n_theta=32, n_z=10):
    return "D" + "".join(map(str, devices)) + f"_img{images}_m{n_theta}x{n_z}"


def solve(devices, images=0, n_jobs=-1, n_theta=32, n_z=10, omega=OMEGA):
    arr = array_bem(devices, images, omega, n_theta, n_z)
    sc.CACHE.mkdir(parents=True, exist_ok=True)
    arr.solve(cache=cache_path(tag_for(devices, images, n_theta, n_z)), n_jobs=n_jobs)
    return arr


def reduce_images(arr):
    """Hydrodynamic coefficients of the real devices with images slaved to their parents.

    Returns dict with ``omega``, ``A``/``B`` ``(nw, n, n)`` (row: influenced real device, column:
    radiating real device incl. its images), ``F`` ``(nw, n)`` excitation moment per unit incident
    amplitude (phase referenced to the global origin = D1 centre)."""
    ds = arr.data
    par = arr.parent
    n = int(par.max()) + 1
    A = np.swapaxes(ds.added_mass.transpose("omega", "radiating_dof", "influenced_dof").values, 1, 2)
    B = np.swapaxes(ds.radiation_damping.transpose("omega", "radiating_dof", "influenced_dof").values, 1, 2)
    F = ds.excitation_force.transpose("omega", "wave_direction", "influenced_dof").values[:, 0, :]
    S = np.zeros((len(par), n))
    S[np.arange(len(par)), par] = 1.0          # body -> parent summation
    return {"omega": ds.omega.values, "A": A[:, :n, :] @ S, "B": B[:, :n, :] @ S, "F": F[:, :n],
            "S": S, "n_real": n}


def hydro(devices, images: int = 0, n_jobs: int = -1, **kw):
    """Solved (cached) BEM of a layout reduced to the real devices, plus the device mass and
    hydrostatic stiffness.  ``F_local`` is the excitation moment per unit incident amplitude *at
    each device centre* (``F exp(-i k X_dev)``)."""
    arr = solve(list(devices), images, n_jobs=n_jobs, **kw)
    r = reduce_images(arr)
    k = sc.wavenumber(r["omega"])
    X = np.array([sc.DEVICE_XY[d][0] for d in devices])
    r["F_local"] = r["F"] * np.exp(-1j * np.outer(k, X))
    r["k"] = k
    hs = hydrostatics()
    r["K"] = hs["K_hinge_Nm_per_rad"]
    r["I"] = hs["I_A_kg_m2"]
    r["devices"] = list(devices)
    r["arr"] = arr
    return r


def interp_c(w_new, w, y):
    """Linear interpolation of real/complex arrays along the first axis."""
    y = np.asarray(y)
    shp = y.shape[1:]
    yf = y.reshape(len(w), -1)
    w_new = np.atleast_1d(w_new)
    out = np.empty((len(w_new), yf.shape[1]), dtype=y.dtype)
    for j in range(yf.shape[1]):
        if np.iscomplexobj(yf):
            out[:, j] = np.interp(w_new, w, yf[:, j].real) + 1j * np.interp(w_new, w, yf[:, j].imag)
        else:
            out[:, j] = np.interp(w_new, w, yf[:, j])
    return out.reshape((-1,) + shp)


def impedance(r, w=None, B_visc=0.0, K_pto=0.0, B_pto=0.0, I_extra=0.0):
    """``Z(omega)`` ``(nw, n, n)`` with ``Z theta = tau`` (rotation about each hinge, float up > 0):
    ``-w^2 (I + A) - i w (B + B_visc + B_pto) + K + K_pto``."""
    w0 = r["omega"]
    w = w0 if w is None else np.atleast_1d(w)
    A = interp_c(w, w0, r["A"])
    B = interp_c(w, w0, r["B"])
    n = A.shape[1]
    E = np.eye(n)
    W = w[:, None, None]
    return -W ** 2 * ((r["I"] + I_extra) * E + A) - 1j * W * (B + (B_visc + B_pto) * E) + (r["K"] + K_pto) * E


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--layouts", nargs="*", default=list(sc.LAYOUTS))
    ap.add_argument("--images", nargs="*", type=int, default=[0])
    ap.add_argument("--jobs", type=int, default=-1)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    for L in a.layouts:
        for im in a.images:
            solve(sc.LAYOUTS[L], im, a.jobs)


if __name__ == "__main__":
    main()
