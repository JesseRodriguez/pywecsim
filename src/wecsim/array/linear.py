"""Linear potential-flow "truth" for WEC arrays (frequency domain, all interactions).

This module is the independent reference against which the WEC-Sim + SWAN array
coupling (Zou et al. 2024, Renew. Energy 229:120719; each WEC a SWAN obstacle with
``Kt(f,theta) = sqrt(1 - P_icp/P_inc)``) is checked, in the spirit of MILDwave-NEMOH
coupling (Verao Fernandez et al. 2019) and the SNL-SWAN vs WAMIT comparison of
McNatt, Porter & Ruehl (2020).

Pipeline
--------
1. :class:`DeviceSpec` - one WEC (one or more rigid bodies in device-local coordinates,
   linear PTO / mooring / viscous matrices on the device dofs).
2. :class:`ArrayBEM` - the device copied at ``positions``; one Capytaine multibody
   problem solved (direct method by default, layer densities kept) for all ``omega`` and wave
   directions; cached to netCDF.
3. :func:`solve_response` - complex motions ``xi(omega, beta)`` of the whole array, absorbed
   power per device for unit-amplitude waves, capture widths.
4. :meth:`ArrayBEM.free_surface_transfer` + :func:`wave_field` - complex free-surface
   elevation ``eta = eta_I + eta_D + sum_j xi_j eta_R,j`` on arbitrary points.
5. :func:`directional_spectrum`, :func:`spectral_power`, :func:`q_factor`,
   :func:`disturbance_coefficient` - irregular, short-crested seas (phase averaged).
6. :func:`energy_balance` - far-field (Kochin function) energy identity.

Conventions (Capytaine >= 2.2 / 3.x, verified in ``tests/test_array_linear.py``)
----------------------------------------------------------------------------
* Time dependence ``Re(X exp(-i omega t))``; incident wave
  ``eta_I = A exp(i k (x cos(beta) + y sin(beta)))`` (unit amplitude, zero phase at the
  global origin); ``beta = 0`` propagates towards +x.
* Radiation problems are solved for unit *displacement* amplitude of each dof
  (body boundary condition ``-i omega n.dof``; the radiation force is
  ``omega^2 A + i omega B``), so ``eta = eta_I + eta_D + sum_j xi_j eta_R,j`` with ``xi`` the
  displacement amplitude - no extra ``-i omega`` factor (checked against Capytaine 3.1's
  source and by the radiated-wave amplitude test). A field normalised by unit *velocity*
  would need ``(-i omega) xi`` instead: the origin of the "-j omega" phase/magnitude
  discrepancies discussed around Capytaine 2.2 / issue #431 - re-check if Capytaine changes.
* Equation of motion: ``[-omega^2 (M + A) - i omega (B + B_pto + B_visc) + K + K_pto + K_moor] xi = F_exc``.
* Mean absorbed power for unit wave amplitude: ``P = omega^2/2 Re(xi^H B_pto xi)``.
* Far field: with Capytaine's Kochin function ``H(theta)`` (``1/4pi`` included) of the total
  perturbation (diffracted + radiated) potential, the dissipated power is
  ``P = -[2 pi rho omega F(k,h) int |H|^2 dtheta + 2 pi rho g Re H(beta)]`` with
  ``F = 2 k cosh^2(kh) / (2kh + sinh(2kh))`` (``F = k`` in deep water).

Numerics
--------
* Direct (potential) BEM by default: thin elements such as the 0.1 m RM3 heave plate break the
  indirect (source) formulation (energy balance off by tens of %); with the direct method the
  field is ``phi = S (dphi/dn) - D phi`` from the panel values.
* Capytaine's tabulated Delhommeau Green function has wave-part errors of a few % for
  ``10 < kR < 100`` (i.e. at inter-device / field distances). Deep water therefore uses the
  Liang-Wu-Noblesse Green function; in finite depth the BEM solve uses (refined) Delhommeau but the
  free-surface field uses John's eigenfunction expansion (exact at all distances) away from the hulls.
"""
from __future__ import annotations

import hashlib
import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from ..bem import mesh as _mesh
from ..bem.solve import BodySpec, prepare_body, default_n_jobs

LOG = logging.getLogger(__name__)

__all__ = ["DeviceSpec", "ArrayBEM", "solve_response", "device_incident_phase", "wave_field", "disturbance_coefficient",
           "eta_power_transfer", "directional_spectrum", "spectral_power", "q_factor", "energy_balance",
           "kochin_from_sources", "kochin_from_densities", "relative_dof_matrix", "sphere_device", "cylinder_device", "rm3_device", "rm3_spar_mesh",
           "incident_energy_flux", "group_velocity", "far_field_factor"]


def _cpt():
    return _mesh._cpt()


# ---------------------------------------------------------------------------
# Device definition
# ---------------------------------------------------------------------------

@dataclass
class DeviceSpec:
    """One WEC of the array, defined in device-local coordinates (device reference at x=y=0).

    Parameters
    ----------
    bodies : list of :class:`wecsim.bem.BodySpec` (``dofs`` selects the rigid dofs kept, e.g.
        ``["Heave"]``; ``mass``/``inertia`` default to the displaced mass / Capytaine estimate).
    name : device name (dof names in the array are ``d<i>_<body>__<dof>``).
    pto_damping, pto_stiffness, mooring_stiffness, viscous_damping : ``(n, n)`` matrices on the
        device dofs (order: bodies, then each body's dofs), or ``(n_omega, n, n)`` arrays, or
        callables ``f(omega) -> (n, n)``. The PTO damping defines the absorbed power.
    extra_mass : optional ``(n, n)`` matrix added to the rigid-body mass matrix.
    contact_rtol : panels of one body lying on the surface of another body of the device (zero gap,
        e.g. the RM3 float inner wall against the spar column) are removed from both, with this
        tolerance relative to the device size (polygonal approximations of the same circle differ
        by ~1e-3); ``0`` disables. They bound no fluid and make the BEM ill-conditioned.
    """
    bodies: Sequence[BodySpec]
    name: str = "wec"
    pto_damping: Any = None
    pto_stiffness: Any = None
    mooring_stiffness: Any = None
    viscous_damping: Any = None
    extra_mass: Any = None
    contact_rtol: float = 2e-3

    def __post_init__(self):
        self.bodies = [b if isinstance(b, BodySpec) else BodySpec(**b) for b in self.bodies]
        names = [b.name for b in self.bodies]
        if len(set(names)) != len(names):
            raise ValueError(f"body names must be unique within a device, got {names}")


def _remove_contact_panels(prepared, rtol):
    cpt = _cpt()
    remove = {i: set() for i in range(len(prepared))}
    for i in range(len(prepared)):
        for j in range(i + 1, len(prepared)):
            ia, ib = _mesh.coincident_panels(prepared[i].body.mesh, prepared[j].body.mesh, rtol=rtol)
            remove[i].update(ia.tolist())
            remove[j].update(ib.tolist())
    for i, idx in remove.items():
        if not idx:
            continue
        pb = prepared[i]
        b = pb.body
        LOG.info("%s: removing %d contact panels (zero gap with another body)", b.name, len(idx))
        new = cpt.FloatingBody(mesh=_mesh.remove_faces(b.mesh, sorted(idx)), lid_mesh=b.lid_mesh, dofs=b.dofs,
                               center_of_mass=b.center_of_mass, mass=b.mass, name=b.name)
        new.inertia_matrix = b.inertia_matrix
        new.hydrostatic_stiffness = b.hydrostatic_stiffness
        pb.body = new


def relative_dof_matrix(dof_names: Sequence[str], a: str, b: str | None, value: float) -> np.ndarray:
    """``value * (e_a - e_b)(e_a - e_b)^T`` on ``dof_names`` (``b=None``: grounded, ``value e_a e_a^T``).

    E.g. ``relative_dof_matrix(["float__Heave", "spar__Heave"], "float__Heave", "spar__Heave", c)``
    is the RM3 relative-heave PTO damping of WEC-Sim's ``ptoClass``.
    """
    names = list(dof_names)
    e = np.zeros(len(names))
    e[names.index(a)] = 1.0
    if b is not None:
        e[names.index(b)] -= 1.0
    return value * np.outer(e, e)


def sphere_device(radius: float = 1.0, *, resolution=(12, 24), pto_damping: float = 0.0,
                  pto_stiffness: float = 0.0, dofs=("Heave",), name: str = "sphere", **kw) -> DeviceSpec:
    """Half-immersed (freely floating) sphere, heave-only by default (tests, theory checks)."""
    spec = BodySpec(mesh=_mesh.sphere(radius, (0, 0, 0), resolution=resolution), name=name, dofs=list(dofs))
    n = len(dofs)
    B = np.zeros((n, n))
    Kp = np.zeros((n, n))
    if "Heave" in dofs:
        i = list(dofs).index("Heave")
        B[i, i] = pto_damping
        Kp[i, i] = pto_stiffness
    return DeviceSpec([spec], name=name, pto_damping=B, pto_stiffness=Kp, **kw)


def cylinder_device(radius: float = 1.0, draft: float = 1.0, *, resolution=(4, 24, 6), dofs=("Heave",),
                    pto_damping: float = 0.0, water_depth: float | None = None, name: str = "cyl",
                    **kw) -> DeviceSpec:
    """Truncated vertical cylinder of given draft (``water_depth``: bottom-mounted, ``draft = depth``)."""
    if water_depth is not None:
        draft = water_depth
    length = draft + max(0.5, 0.2 * draft)
    m = _mesh.cylinder(radius, length, (0, 0, -draft + length / 2), resolution=resolution)
    spec = BodySpec(mesh=m, name=name, dofs=list(dofs))
    n = len(dofs)
    B = np.zeros((n, n))
    if "Heave" in dofs:
        i = list(dofs).index("Heave")
        B[i, i] = pto_damping
    return DeviceSpec([spec], name=name, pto_damping=B, **kw)


def rm3_spar_mesh(*, n_theta: int = 32, n_r_plate: int = 10, n_z_column: int = 12, z_plate: float = -29.9,
                  plate_thickness: float = 0.1, plate_radius: float = 15.0, column_radius: float = 3.0,
                  z_top: float = 1.0):
    """Structured (axisymmetric) panel mesh of the RM3 spar: 6 m column + 30 m x 0.1 m heave plate.

    Dimensions of WEC-Sim's ``plate.stl`` (global frame). The plate top/bottom polar grids are
    vertically aligned, which the BEM needs for a 0.1 m thick plate; ``n_r_plate`` must make
    ``column_radius`` a ring boundary (``plate_radius * i / n_r_plate``).
    """
    cpt = _cpt()
    plate = cpt.mesh_vertical_cylinder(radius=plate_radius, length=plate_thickness,
                                       center=(0, 0, z_plate - plate_thickness / 2), resolution=(n_r_plate, n_theta, 1))
    c = np.asarray(plate.faces_centers)
    keep = ~((np.abs(c[:, 2] - z_plate) < 1e-6) & (np.hypot(c[:, 0], c[:, 1]) < column_radius))
    plate = plate.extract_faces(np.nonzero(keep)[0])
    length = z_top - z_plate
    col = cpt.mesh_vertical_cylinder(radius=column_radius, length=length, center=(0, 0, z_plate + length / 2),
                                     resolution=(2, n_theta, n_z_column))
    c = np.asarray(col.faces_centers)
    col = col.extract_faces(np.nonzero((np.abs(c[:, 2] - z_plate) > 1e-6) & (np.abs(c[:, 2] - z_top) > 1e-6))[0])
    return plate.join_meshes(col, name="spar")


def rm3_device(geometry_dir: str | Path | None = None, *, pto_damping: float = 1.2e6, pto_stiffness: float = 0.0,
               dofs=("Heave",), float_panel: float = 4.0, spar: str = "structured", spar_panel: float = 6.0,
               spar_resolution: Mapping[str, int] | None = None,
               mooring_heave_stiffness: float = 0.0, name: str = "rm3") -> DeviceSpec:
    """WEC-Sim RM3 two-body point absorber (float + spar/plate), relative-heave linear PTO.

    ``geometry_dir`` is WEC-Sim's ``examples/RM3/geometry`` (``float.stl``, ``plate.stl``, written
    relative to the cg as in ``examples/bem/rm3.yaml``). The float is the STL refined to
    ``float_panel``; the spar is, by default, :func:`rm3_spar_mesh` (``spar="structured"``; the
    refined ``plate.stl`` (``spar="stl"``, ``spar_panel``) gives direction-dependent diffraction errors of
    up to 10% at coarse resolution because of the 0.1 m thin plate). ``pto_damping`` = 1.2e6 N s/m is
    the WEC-Sim RM3 default (Zou et al. 2024 use 9.87755e6). Masses: displaced mass (WEC-Sim
    ``'equilibrium'``). ``mooring_heave_stiffness`` optionally grounds the spar in heave.
    """
    if geometry_dir is None:
        raise ValueError("geometry_dir (WEC-Sim examples/RM3/geometry) is required for the float")
    gd = Path(geometry_dir)
    fl = BodySpec(mesh=gd / "float.stl", name="float", mesh_origin="cg", cg=(0, 0, -0.72),
                  max_panel_size=float_panel, dofs=list(dofs))
    if spar == "structured":
        sp = BodySpec(mesh=rm3_spar_mesh(**(spar_resolution or {})), name="spar", mesh_origin="global",
                      cg=(0, 0, -21.29), dofs=list(dofs))
    elif spar == "stl":
        sp = BodySpec(mesh=gd / "plate.stl", name="spar", mesh_origin="cg", cg=(0, 0, -21.29),
                      max_panel_size=spar_panel, dofs=list(dofs))
    else:
        raise ValueError("spar must be 'structured' or 'stl'")
    names = [f"float__{d}" for d in dofs] + [f"spar__{d}" for d in dofs]
    n = len(names)
    B = np.zeros((n, n))
    Kp = np.zeros((n, n))
    Km = np.zeros((n, n))
    if "Heave" in dofs:
        B = relative_dof_matrix(names, "float__Heave", "spar__Heave", pto_damping)
        Kp = relative_dof_matrix(names, "float__Heave", "spar__Heave", pto_stiffness)
        if mooring_heave_stiffness:
            Km = relative_dof_matrix(names, "spar__Heave", None, mooring_heave_stiffness)
    return DeviceSpec([fl, sp], name=name, pto_damping=B, pto_stiffness=Kp, mooring_stiffness=Km)


# ---------------------------------------------------------------------------
# Wave kinematics helpers
# ---------------------------------------------------------------------------

def _wavenumber(omega, h, g=9.81):
    omega = np.atleast_1d(np.asarray(omega, float))
    k0 = omega ** 2 / g
    if not np.isfinite(h):
        return k0
    k = np.where(k0 * h < 1, omega / np.sqrt(g * h), k0)  # Newton on w^2 = g k tanh(kh)
    for _ in range(100):
        f = g * k * np.tanh(k * h) - omega ** 2
        df = g * np.tanh(k * h) + g * k * h / np.cosh(k * h) ** 2
        k = k - f / df
    return k


def group_velocity(omega, k, h, g=9.81):
    omega = np.asarray(omega, float)
    k = np.asarray(k, float)
    if not np.isfinite(h):
        return g / (2 * omega)
    kh = k * h
    return omega / k / 2 * (1 + 2 * kh / np.sinh(2 * kh))


def incident_energy_flux(omega, k, h, rho=1000.0, g=9.81, amplitude=1.0):
    """Mean energy flux per unit crest width of a regular wave, ``rho g A^2 c_g / 2`` (W/m)."""
    return 0.5 * rho * g * amplitude ** 2 * group_velocity(omega, k, h, g)


def far_field_factor(k, h):
    """``F(k,h) = 2k cosh^2(kh)/(2kh + sinh 2kh)`` (``= k`` in deep water), see module docstring."""
    k = np.asarray(k, float)
    if not np.isfinite(h):
        return k
    kh = k * h
    with np.errstate(over="ignore"):
        F = 2 * k * np.cosh(kh) ** 2 / (2 * kh + np.sinh(2 * kh))
    return np.where(kh > 20, k, F)


def _cih(k, h, z):
    """``cosh(k(z+h))/cosh(kh)`` and its z-derivative (``exp(kz)`` in deep water)."""
    if np.isfinite(h) and k * h < 20:
        return np.cosh(k * (z + h)) / np.cosh(k * h), k * np.sinh(k * (z + h)) / np.cosh(k * h)
    e = np.exp(k * z)
    return e, k * e


def kochin_from_densities(face_centers, face_areas, single, k, h, theta, *, double=None, face_normals=None,
                          ref_point=(0.0, 0.0)):
    """Kochin function (Capytaine normalisation, ``1/4pi`` included) of layer densities on panels.

    The potential is ``phi = S single + D double`` (``S``: single layer ``int G``, ``D``: double layer
    ``int dG/dn_source``). Indirect method: ``single`` = source strengths, ``double`` = 0 (same formula as
    ``capytaine.post_pro.kochin.compute_kochin``); direct method: ``single`` = normal velocity
    (boundary condition), ``double`` = ``-phi`` on the panels. ``single``/``double`` : ``(..., nb_faces)``;
    returns ``(..., n_theta)``.
    """
    theta = np.atleast_1d(np.asarray(theta, float))
    c = np.asarray(face_centers, float)
    ex, ey = np.cos(theta), np.sin(theta)
    wbar = (c[:, :2] - np.asarray(ref_point, float)) @ np.vstack([ex, ey])
    cih, dcih = _cih(k, h, c[:, 2])
    E = np.exp(-1j * k * wbar)  # (faces, theta)
    A = np.asarray(face_areas, float)
    H = np.asarray(single) @ ((cih * A)[:, None] * E)
    if double is not None:
        n = np.asarray(face_normals, float)
        dZ = (-1j * k * (n[:, 0:1] * ex + n[:, 1:2] * ey) * cih[:, None] + (n[:, 2] * dcih)[:, None]) * E
        H = H + np.asarray(double) @ (A[:, None] * dZ)
    return H / (4 * np.pi)


def kochin_from_sources(face_centers, face_areas, sources, k, h, theta, ref_point=(0.0, 0.0)):
    """Kochin function of source distributions (indirect method), see :func:`kochin_from_densities`."""
    return kochin_from_densities(face_centers, face_areas, sources, k, h, theta, ref_point=ref_point)


def _evanescent_wavenumbers(k0, h, n):
    """First ``n`` roots ``k_m`` of ``k_m tan(k_m h) = -k0`` (``k_m h`` in ((m-1/2) pi, m pi))."""
    out = np.empty(n)
    for m in range(1, n + 1):
        lo, hi = (m - 0.5) * np.pi / h + 1e-12, m * np.pi / h - 1e-12
        x = 0.5 * (lo + hi)
        for _ in range(200):  # safeguarded Newton on f = k tan(kh) + k0
            f = x * np.tan(x * h) + k0
            df = np.tan(x * h) + x * h / np.cos(x * h) ** 2
            xn = x - f / df
            if f > 0:
                hi = x
            else:
                lo = x
            if not (lo < xn < hi):
                xn = 0.5 * (lo + hi)
            if abs(xn - x) < 1e-14 * max(1.0, x):
                x = xn
                break
            x = xn
        out[m - 1] = x
    return out


def _finite_depth_potential(pts, rmin, centers, areas, normals, single, double, k, k0, h, tol=1e-6):
    """Potential ``S single + D double`` at free-surface points, finite depth, John's eigen-expansion.

    Capytaine normalisation ``G = -(1/4pi) G_John`` with
    ``G_John = 2 pi i F cih(z) cih(zeta) H0(kR) + 4 sum_m C_m cos(k_m(z+h)) cos(k_m(zeta+h)) K0(k_m R)``
    (``F`` from :func:`far_field_factor`, ``cih(z) = cosh(k(z+h))/cosh(kh)``,
    ``C_m = (k_m^2 + k0^2)/(h(k_m^2 + k0^2) - k0)``); ``D`` uses ``dG/dn`` at the source point.
    One-point (centroid) quadrature per panel, valid for points farther than a few panel sizes.
    ``single``, ``double`` : ``(n_problems, n_faces)`` (``double`` may be None).
    """
    from scipy.special import hankel1, k0 as K0, k1 as K1
    dx = pts[:, None, 0] - centers[None, :, 0]
    dy = pts[:, None, 1] - centers[None, :, 1]
    R = np.maximum(np.hypot(dx, dy), 1e-12)
    zeta = centers[:, 2]
    cz, dcz = _cih(k, h, zeta)
    F = float(far_field_factor(k, h))
    H0 = hankel1(0, k * R)
    G = 2j * np.pi * F * H0 * cz[None, :]
    want_d = double is not None
    if want_d:
        nx, ny, nz = normals[:, 0][None, :], normals[:, 1][None, :], normals[:, 2][None, :]
        radial = (nx * dx + ny * dy) / R  # n_h . (x - xi)/R
        Dg = 2j * np.pi * F * (k * hankel1(1, k * R) * radial * cz[None, :] + H0 * nz * dcz[None, :])
    rm = max(float(np.min(rmin)), 1e-6)
    n_ev = int(min(400, np.ceil(np.log(1 / tol) * h / (np.pi * rm)) + 1))
    if n_ev > 0:
        for kmm in _evanescent_wavenumbers(k0, h, n_ev):
            Cm = 4 * (kmm ** 2 + k0 ** 2) / (h * (kmm ** 2 + k0 ** 2) - k0) * np.cos(kmm * h)
            arg = kmm * R
            mask = arg < 40
            if not mask.any():
                break
            t0 = np.zeros_like(R)
            t0[mask] = K0(arg[mask])
            cm, sm = np.cos(kmm * (zeta + h))[None, :], np.sin(kmm * (zeta + h))[None, :]
            G += Cm * cm * t0
            if want_d:
                t1 = np.zeros_like(R)
                t1[mask] = K1(arg[mask])
                Dg += Cm * (kmm * t1 * radial * cm - kmm * nz * sm * t0)
    A = areas[None, :] / (-4 * np.pi)
    phi = (G * A) @ np.asarray(single).T
    if want_d:
        phi = phi + (Dg * A) @ np.asarray(double).T
    return phi.T


def _multipole_potential(pts_rel, rel, areas, normals, single, double, k, k0, h, rho_max, tol=1e-7, cache=None, geom_key=None):
    """Like :func:`_finite_depth_potential` for one device, through Graf's addition theorem.

    ``H0(k|x-xi|) = sum_m H_m(kR) J_m(k rho) e^{im(alpha - alpha')}`` and the same with
    ``K0, K_m, I_m`` for the evanescent modes (``R > rho``): the device's panels are condensed into
    ``2M+1`` coefficients per mode and problem. The double-layer (normal derivative at the source)
    of the panel functions is taken by a central difference along the panel normal.
    ``pts_rel`` : points relative to the device centre; ``rel`` : panel centres relative to it.
    """
    from scipy.special import hankel1, jv, iv, kv
    R = np.hypot(pts_rel[:, 0], pts_rel[:, 1])
    al = np.arctan2(pts_rel[:, 1], pts_rel[:, 0])
    Rmin = float(R.min())
    ratio = max(rho_max / Rmin, 0.5)  # fixed bound in the usual case R > 2 rho: same M for all devices (cache)
    M = int(np.ceil(max(k * rho_max + 10, np.log(tol) / np.log(ratio) + 2)))
    M = min(M, 200)
    m = np.arange(-M, M + 1)
    mp = np.arange(0, M + 1)
    sgn = (-1.0) ** mp
    F = float(far_field_factor(k, h))
    eps = 1e-4 * max(rho_max, 1.0)

    def orders(x, f0, f1, kind):
        """``(n, 2M+1)`` Bessel-type functions of orders -M..M by stable upward recurrence:
        Hankel ``H_{m+1} = 2m/x H_m - H_{m-1}``, ``H_{-m} = (-1)^m H_m``; ``K_{m+1} = K_{m-1} + 2m/x K_m``, ``K_{-m} = K_m``."""
        out = np.empty((len(x), M + 1), dtype=np.result_type(f0, f1))
        out[:, 0], out[:, 1] = f0, f1
        for q in range(1, M):
            out[:, q + 1] = (2 * q / x) * out[:, q] + (-1 if kind == "H" else 1) * out[:, q - 1]
        neg = out[:, :0:-1] * (sgn[:0:-1] if kind == "H" else 1.0)
        return np.concatenate([neg, out], axis=1)

    def panel_fun(P, kind, kk):
        """(faces, 2M+1) values of the source-side functions at panel points P."""
        rho = np.hypot(P[:, 0], P[:, 1])
        a = np.arctan2(P[:, 1], P[:, 0])
        ph = np.exp(-1j * np.outer(a, m))
        if kind == "prop":
            cz = _cih(k, h, P[:, 2])[0]
            jp = jv(mp[None, :], k * rho[:, None])           # m >= 0; J_{-m} = (-1)^m J_m
            full = np.concatenate([(jp[:, :0:-1] * sgn[:0:-1]), jp], axis=1)
            return (cz[:, None] * full) * ph
        ip = iv(mp[None, :], kk * rho[:, None])              # I_{-m} = I_m
        full = np.concatenate([ip[:, :0:-1], ip], axis=1)
        return (np.cos(kk * (P[:, 2] + h))[:, None] * full) * ph

    geom_key = (hash(((np.round(rel, 6) + 0.0).tobytes(), np.round(areas, 6).tobytes())) if geom_key is None
                else geom_key, M, k)

    def kernels(kind, kk):
        key = (geom_key, kind, kk, double is not None)
        if cache is not None and key in cache:  # identical devices share their panel functions
            return cache[key]
        f = panel_fun(rel, kind, kk) * areas[:, None]
        fd = None
        if double is not None:
            fd = (panel_fun(rel + eps * normals, kind, kk) - panel_fun(rel - eps * normals, kind, kk)) / (2 * eps)
            fd = fd * areas[:, None]
        if cache is not None:
            cache[key] = (f, fd)
        return f, fd

    def coeffs(kind, kk=None):
        f, fd = kernels(kind, kk)
        c = np.asarray(single) @ f
        if fd is not None:
            c = c + np.asarray(double) @ fd
        return c  # (n_problems, 2M+1)

    E = np.exp(1j * np.outer(al, m))  # (points, 2M+1)
    c = coeffs("prop")
    kR = k * R
    Hm = orders(kR, hankel1(0, kR), hankel1(1, kR), "H")
    phi = (2j * np.pi * F) * ((Hm * E) @ c.T)
    n_ev = int(min(400, np.ceil(np.log(1 / 1e-6) * h / (np.pi * Rmin)) + 1))
    if n_ev > 0:
        for kmm in _evanescent_wavenumbers(k0, h, n_ev):
            if kmm * Rmin > 40:
                break
            Cm = 4 * (kmm ** 2 + k0 ** 2) / (h * (kmm ** 2 + k0 ** 2) - k0) * np.cos(kmm * h)
            c = coeffs("evan", kmm)
            sel = kmm * R < 40  # K_m(k_m R) ~ exp(-k_m R): negligible beyond
            x = kmm * R[sel]
            Km = orders(x, kv(0, x), kv(1, x), "K")
            phi[sel] += Cm * ((Km * E[sel]) @ c.T)
    return (phi / (-4 * np.pi)).T


# ---------------------------------------------------------------------------
# netCDF helpers (complex values)
# ---------------------------------------------------------------------------

def _split_complex(ds):
    out = ds.copy()
    for v in list(ds.data_vars):
        if np.iscomplexobj(ds[v].values):
            out[v + "__re"] = ds[v].real
            out[v + "__im"] = ds[v].imag
            out = out.drop_vars(v)
    return out


def _merge_complex(ds):
    out = ds.copy()
    for v in list(ds.data_vars):
        if v.endswith("__re") and v[:-4] + "__im" in ds:
            b = v[:-4]
            out[b] = ds[v] + 1j * ds[b + "__im"]
            out = out.drop_vars([v, b + "__im"])
    return out


# ---------------------------------------------------------------------------
# Array BEM
# ---------------------------------------------------------------------------

class ArrayBEM:
    """Multi-body Capytaine problem for an array of identical devices.

    Parameters
    ----------
    device : :class:`DeviceSpec`.
    positions : ``(N, 2)`` device (x, y) positions (m); the device-local frame is translated there.
    orientations : optional ``(N,)`` device headings in **degrees**: the device-local frame (bodies
        and their dofs) is rotated by this angle about the local vertical axis through the device
        reference point before being translated (e.g. 180 for a device mounted "flipped").
        The device dofs keep their local meaning, so device matrices apply unchanged.
    omega : wave angular frequencies (rad/s).
    wave_directions : wave headings in **degrees** (0 = towards +x), as :func:`wecsim.bem.run_bem`.
    water_depth : ``np.inf`` or depth (m).
    lid : irregular-frequency lid on the free surface (``True``/``False``).
    """

    def __init__(self, device: DeviceSpec, positions, omega, wave_directions=(0.0,), *,
                 water_depth: float = np.inf, rho: float = 1000.0, g: float = 9.81, lid: bool = True,
                 green_function: Any = "auto", method: str = "direct", orientations=None):
        if method not in ("direct", "indirect"):
            raise ValueError("method must be 'direct' or 'indirect'")
        self.method = method
        self.device = device
        self.green_function = green_function
        self.positions = np.atleast_2d(np.asarray(positions, float))[:, :2]
        if orientations is None:
            orientations = np.zeros(len(self.positions))
        self.orientations = np.broadcast_to(np.asarray(orientations, float), (len(self.positions),)).copy()
        self.omega = np.sort(np.atleast_1d(np.asarray(omega, float)))
        self.wave_directions = np.radians(np.atleast_1d(np.asarray(wave_directions, float)))
        self.water_depth = float(water_depth)
        self.rho, self.g, self.lid = float(rho), float(g), bool(lid)
        self.data = None
        self._body = None
        self._templates = None
        self._solver = None

    # ---- geometry --------------------------------------------------------
    @property
    def n_devices(self) -> int:
        return len(self.positions)

    def _prepare_templates(self):
        if self._templates is None:
            self._templates = [prepare_body(spec, rho=self.rho, g=self.g, water_depth=self.water_depth,
                                            lid=self.lid, omega_max=float(self.omega.max()))
                               for spec in self.device.bodies]
            if len(self._templates) > 1 and self.device.contact_rtol:
                _remove_contact_panels(self._templates, self.device.contact_rtol)
        return self._templates

    @property
    def local_dofs(self) -> list[str]:
        return [f"{pb.name}__{d}" for pb in self._prepare_templates() for d in pb.body.dofs]

    @property
    def dofs(self) -> list[str]:
        return [f"d{i}_{n}" for i in range(self.n_devices) for n in self.local_dofs]

    def device_of_dof(self) -> np.ndarray:
        return np.repeat(np.arange(self.n_devices), len(self.local_dofs))

    @property
    def body(self):
        """The Capytaine (multi)body of the whole array."""
        if self._body is None:
            cpt = _cpt()
            bodies = []
            for i, ((x, y), yaw) in enumerate(zip(self.positions, self.orientations)):
                for pb in self._prepare_templates():
                    b = pb.body.rotated_z(np.radians(yaw)) if yaw % 360.0 else pb.body
                    bodies.append(b.translated((x, y, 0.0), name=f"d{i}_{pb.name}"))
            self._body = cpt.Multibody(bodies)  # also for one body: dof names "<body>__<dof>"
        return self._body

    def local_mass_stiffness(self):
        """Device-level rigid-body mass and hydrostatic stiffness ``(n, n)`` (block diagonal over bodies)."""
        tps = self._prepare_templates()
        sizes = [len(pb.body.dofs) for pb in tps]
        n = sum(sizes)
        M = np.zeros((n, n))
        K = np.zeros((n, n))
        o = 0
        for pb, s in zip(tps, sizes):
            M[o:o + s, o:o + s] = np.asarray(pb.body.inertia_matrix)
            K[o:o + s, o:o + s] = np.asarray(pb.body.hydrostatic_stiffness)
            o += s
        if self.device.extra_mass is not None:
            M = M + np.asarray(self.device.extra_mass, float)
        return M, K

    def footprint_radius(self) -> float:
        """Horizontal radius of the devices' waterplane (points inside are masked in field outputs)."""
        r = 0.0
        for pb in self._prepare_templates():
            m = _mesh.merged(pb.body.mesh)
            V = np.asarray(m.vertices)
            near = np.abs(V[:, 2]) < 1e-3 * max(1.0, np.ptp(V[:, 2]))
            if near.any():
                r = max(r, float(np.hypot(V[near, 0], V[near, 1]).max()))
        return r

    def config_hash(self) -> str:
        tps = self._prepare_templates()
        cfg = {"positions": np.round(self.positions, 6).tolist(), "omega": np.round(self.omega, 10).tolist(),
               "dirs": np.round(self.wave_directions, 10).tolist(), "h": self.water_depth, "rho": self.rho,
               "g": self.g, "lid": self.lid, "method": self.method, "gf": str(self.green_function),
               "bodies": [[pb.name, int(pb.body.mesh.nb_faces), list(pb.body.dofs),
                           np.round(np.asarray(_mesh.merged(pb.body.mesh).faces_centers).sum(0), 6).tolist()]
                          for pb in tps]}
        if np.any(self.orientations % 360.0):
            cfg["orientations"] = np.round(self.orientations, 6).tolist()
        return hashlib.sha1(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:16]

    def isolated(self, device_index: int | None = None) -> "ArrayBEM":
        """The same device alone at the origin (same frequencies, directions, depth); with
        ``device_index``, oriented as that device of the array (default: heading 0)."""
        if device_index is None and np.any(self.orientations % 360.0):
            raise ValueError("the array has rotated devices: pass device_index to isolated() so the isolated "
                             "device has the same heading (a q-factor against a heading-0 device is wrong)")
        yaw = 0.0 if device_index is None else float(self.orientations[device_index])
        a = ArrayBEM(self.device, [[0.0, 0.0]], self.omega, np.degrees(self.wave_directions),
                     water_depth=self.water_depth, rho=self.rho, g=self.g, lid=self.lid,
                     green_function=self.green_function, method=self.method, orientations=[yaw])
        a._templates = self._templates
        return a

    # ---- solve -----------------------------------------------------------
    @property
    def solver(self):
        """BEM solver (``method``). ``green_function="auto"``: Liang-Wu-Noblesse in deep water
        (accurate at all kR; Capytaine's tabulated Delhommeau function has errors of up to ~5% in
        the wave part for 10 < kR < 100, i.e. exactly at inter-device distances), pywecsim's refined
        Delhommeau tabulation in finite depth."""
        if self._solver is None:
            from ..bem.solve import make_green_function
            gf = self.green_function
            if isinstance(gf, str) and gf == "auto":
                gf = _cpt().LiangWuNoblesseGF() if not np.isfinite(self.water_depth) else None
            self._solver = _cpt().BEMSolver(method=self.method, green_function=make_green_function(gf))
        return self._solver

    def solve(self, cache: str | Path | None = None, *, n_jobs: int | None = -1, progress_bar: bool = False,
              check_wavelength: bool = True):
        """Solve diffraction (all directions) + radiation (all dofs) at all frequencies.

        Layer densities on hull + lid are kept (direct method: boundary condition and potential;
        indirect: source strengths), so free-surface elevations and Kochin functions
        can be post-processed later (also after reloading the ``cache`` netCDF file, which is
        reused when its configuration hash matches).
        """
        import xarray as xr
        cpt = _cpt()
        if cache is not None and Path(cache).exists():
            ds = _merge_complex(xr.load_dataset(cache))
            if ds.attrs.get("config_hash") == self.config_hash():
                LOG.info("ArrayBEM: loaded cache %s", cache)
                self.data = ds
                return ds
            LOG.warning("ArrayBEM: cache %s does not match the configuration; re-solving", cache)
        body = self.body
        dofs = list(body.dofs)
        kw = dict(water_depth=self.water_depth, rho=self.rho, g=self.g)
        problems = []
        for w in self.omega:
            problems += [cpt.DiffractionProblem(body=body, wave_direction=float(b), omega=float(w), **kw)
                         for b in self.wave_directions]
            problems += [cpt.RadiationProblem(body=body, radiating_dof=d, omega=float(w), **kw) for d in dofs]
        if n_jobs is None or n_jobs == -1:
            n_jobs = default_n_jobs()
        n_jobs = int(max(1, min(n_jobs, len(self.omega))))
        t0 = time.perf_counter()
        LOG.info("ArrayBEM: %d devices, %d panels (incl. lid), %d problems, n_jobs=%d", self.n_devices,
                 body.mesh_including_lid.nb_faces, len(problems), n_jobs)
        results = self.solver.solve_all(problems, n_jobs=n_jobs, keep_details=True, progress_bar=progress_bar,
                                        _check_wavelength=check_wavelength)
        t_solve = time.perf_counter() - t0
        ds = cpt.assemble_dataset(results)
        ds = ds.squeeze([d for d in ("water_depth", "rho", "g", "forward_speed") if d in ds.dims], drop=False)
        nf = body.mesh_including_lid.nb_faces
        iw = {w: i for i, w in enumerate(self.omega)}
        ib = {b: i for i, b in enumerate(self.wave_directions)}
        idf = {d: i for i, d in enumerate(dofs)}
        # layer densities: phi = S single + D double (indirect: sources, 0; direct: bc, -phi)
        sd = np.zeros((len(self.omega), len(self.wave_directions), nf), complex)
        sr = np.zeros((len(self.omega), len(dofs), nf), complex)
        dd = np.zeros_like(sd) if self.method == "direct" else None
        dr = np.zeros_like(sr) if self.method == "direct" else None
        for r in results:
            i = iw[float(r.omega)]
            if self.method == "direct":
                single, double = np.asarray(r.problem.boundary_condition), -np.asarray(r.potential)
            else:
                single, double = r.sources, None
            if isinstance(r.problem, cpt.DiffractionProblem):
                sd[i, ib[float(r.wave_direction)]] = single
                if dd is not None:
                    dd[i, ib[float(r.wave_direction)]] = double
            else:
                sr[i, idf[r.radiating_dof]] = single
                if dr is not None:
                    dr[i, idf[r.radiating_dof]] = double
        mesh = body.mesh_including_lid
        out = xr.Dataset(coords={"omega": self.omega, "wave_direction": self.wave_directions,
                                 "radiating_dof": dofs, "influenced_dof": dofs,
                                 "face": np.arange(nf), "xyz": ["x", "y", "z"],
                                 "device": np.arange(self.n_devices)})
        for v in ("added_mass", "radiation_damping", "excitation_force", "diffraction_force", "Froude_Krylov_force"):
            da = ds[v]
            da = da.drop_vars([c for c in da.coords if c not in da.dims])
            order = [d for d in ("omega", "wave_direction", "radiating_dof", "influenced_dof") if d in da.dims]
            out[v] = da.transpose(*order).sel(omega=self.omega).reindex(**{d: out[d] for d in order if d != "omega"},
                                                                         method=None)
        out = out.assign_coords(radiating_dof=np.array(dofs, dtype=str), influenced_dof=np.array(dofs, dtype=str))
        out["wavenumber"] = ("omega", _wavenumber(self.omega, self.water_depth, self.g))
        out["single_layer_diffraction"] = (("omega", "wave_direction", "face"), sd)
        out["single_layer_radiation"] = (("omega", "radiating_dof", "face"), sr)
        if dd is not None:
            out["double_layer_diffraction"] = (("omega", "wave_direction", "face"), dd)
            out["double_layer_radiation"] = (("omega", "radiating_dof", "face"), dr)
        out["face_normal"] = (("face", "xyz"), np.asarray(mesh.faces_normals))
        out["face_center"] = (("face", "xyz"), np.asarray(mesh.faces_centers))
        out["face_area"] = ("face", np.asarray(mesh.faces_areas))
        out["positions"] = (("device", "xy"), self.positions)
        out["orientations"] = ("device", self.orientations)
        M, K = self.local_mass_stiffness()
        out["local_inertia"] = (("local_dof", "local_dof_2"), M)
        out["local_hydrostatic_stiffness"] = (("local_dof", "local_dof_2"), K)
        out = out.assign_coords(local_dof=self.local_dofs, local_dof_2=self.local_dofs)
        out.attrs.update({"config_hash": self.config_hash(), "water_depth": self.water_depth, "rho": self.rho,
                          "g": self.g, "time_solve_s": round(t_solve, 2), "nb_faces_including_lid": int(nf),
                          "wave_direction_units": "rad", "conventions": "exp(-i omega t); unit-displacement radiation",
                          "producer": "wecsim.array.linear.ArrayBEM",
                          "method": self.method})
        LOG.info("ArrayBEM: solved in %.1f s", t_solve)
        self.data = out
        if cache is not None:
            Path(cache).parent.mkdir(parents=True, exist_ok=True)
            _split_complex(out).to_netcdf(cache)
        return out

    def _require(self):
        if self.data is None:
            raise RuntimeError("call ArrayBEM.solve() first")
        return self.data

    # ---- post-processing ---------------------------------------------------
    def kochin(self, theta, ref_point=(0.0, 0.0)):
        """Kochin functions: ``H_diffraction (omega, wave_direction, theta)``, ``H_radiation (omega, radiating_dof, theta)``."""
        import xarray as xr
        ds = self._require()
        theta = np.atleast_1d(np.asarray(theta, float))
        c, a, n = ds.face_center.values, ds.face_area.values, ds.face_normal.values
        direct = "double_layer_diffraction" in ds

        def K(kind):
            sl = ds[f"single_layer_{kind}"].values
            dl = ds[f"double_layer_{kind}"].values if direct else None
            return np.stack([kochin_from_densities(c, a, sl[i], k, self.water_depth, theta,
                                                   double=None if dl is None else dl[i], face_normals=n,
                                                   ref_point=ref_point)
                             for i, k in enumerate(ds.wavenumber.values)])
        Hd, Hr = K("diffraction"), K("radiation")
        return xr.Dataset({"H_diffraction": (("omega", "wave_direction", "theta"), Hd),
                           "H_radiation": (("omega", "radiating_dof", "theta"), Hr)},
                          coords={"omega": ds.omega, "wave_direction": ds.wave_direction,
                                  "radiating_dof": ds.radiating_dof, "theta": theta})

    def free_surface_transfer(self, points, *, chunk: int = 2000, mask_inside: bool = True,
                              field_method: str = "auto", near_distance: float | None = None):
        """Complex free-surface elevation transfer functions at ``points`` ``(n, 2)`` (z = 0).

        ``field_method``: ``"bem"`` evaluates the potential with the solver's Green function;
        ``"eigen"`` (finite depth) uses John's eigenfunction expansion of the finite-depth Green
        function (exact wave part at any distance): per device, a cylindrical-harmonic (Graf addition
        theorem) expansion for points beyond ``max(2 rho, rho + near_distance)`` from the device centre
        (``rho``: device radius), panel-wise expansion for points farther than ``near_distance``
        (default ``max(0.03 h, 2 x max panel size)``) from the device panels, the solver's Green
        function for the remaining near points. ``"auto"`` = ``"eigen"`` in finite depth, ``"bem"`` in deep water.

        Returns an ``xarray.Dataset`` with ``eta_incident``, ``eta_diffraction``
        ``(omega, wave_direction, point)`` per unit incident amplitude, and ``eta_radiation``
        ``(omega, radiating_dof, point)`` per unit displacement of each dof. Points inside a device
        waterplane footprint are NaN.
        """
        import xarray as xr
        ds = self._require()
        pts = np.atleast_2d(np.asarray(points, float))[:, :2]
        npt = len(pts)
        body = self.body
        mesh = body.mesh_including_lid
        if mesh.nb_faces != ds.sizes["face"] or not np.allclose(np.asarray(mesh.faces_centers), ds.face_center.values):
            raise RuntimeError("the cached sources do not match the rebuilt array mesh")
        nw, nb, nr = ds.sizes["omega"], ds.sizes["wave_direction"], ds.sizes["radiating_dof"]
        ed = np.empty((nw, nb, npt), complex)
        er = np.empty((nw, nr, npt), complex)
        p3 = np.column_stack([pts, np.zeros(npt)])
        solver = self.solver
        h = self.water_depth
        if field_method == "auto":
            field_method = "eigen" if np.isfinite(h) else "bem"
        if field_method == "eigen" and not np.isfinite(h):
            raise ValueError("field_method='eigen' requires a finite water depth")
        centers = ds.face_center.values
        areas = ds.face_area.values
        normals = ds.face_normal.values
        direct = "double_layer_diffraction" in ds
        gf = solver.engine.green_function
        if near_distance is None:
            near_distance = max(0.03 * h, 2.0 * float(np.sqrt(areas.max()))) if np.isfinite(h) else 0.0
        # per-device bookkeeping (the field is the sum of the contributions of each device's panels)
        owner = np.argmin(np.hypot(centers[:, None, 0] - self.positions[None, :, 0],
                                   centers[:, None, 1] - self.positions[None, :, 1]), axis=1)
        groups = []
        for d, xy in enumerate(self.positions):
            fidx = np.nonzero(owner == d)[0]
            rel = centers[fidx] - np.array([xy[0], xy[1], 0.0])
            rho_max = float(np.hypot(rel[:, 0], rel[:, 1]).max())
            Rp = np.hypot(pts[:, 0] - xy[0], pts[:, 1] - xy[1])
            if field_method == "eigen":
                mp = Rp > max(2.0 * rho_max, rho_max + near_distance)  # cylindrical-harmonic expansion
                rmin = np.empty(npt)
                for s0 in range(0, npt, chunk):
                    rmin[s0:s0 + chunk] = np.hypot(pts[s0:s0 + chunk, None, 0] - centers[None, fidx, 0],
                                                   pts[s0:s0 + chunk, None, 1] - centers[None, fidx, 1]).min(1)
                pan = ~mp & (rmin > near_distance)                       # panel-wise eigen-expansion
                bem = ~mp & ~pan                                         # solver Green function
            else:
                mp = pan = np.zeros(npt, bool)
                rmin = None
                bem = np.ones(npt, bool)
            sub = mesh.extract_faces(fidx) if len(self.positions) > 1 else mesh
            groups.append((fidx, rel, rho_max, Rp, mp, pan, bem, rmin, sub))
        ed[:] = 0.0
        er[:] = 0.0
        for i, w in enumerate(ds.omega.values):
            k = float(ds.wavenumber.values[i])
            k0 = w ** 2 / self.g
            single_all = np.concatenate([ds.single_layer_diffraction.values[i], ds.single_layer_radiation.values[i]], 0)
            double_all = (np.concatenate([ds.double_layer_diffraction.values[i], ds.double_layer_radiation.values[i]], 0)
                          if direct else None)
            phi = np.zeros((nb + nr, npt), complex)
            mp_cache = {}
            for d, (fidx, rel, rho_max, Rp, mp, pan, bem, rmin, sub) in enumerate(groups):
                single = single_all[:, fidx]
                double = None if double_all is None else double_all[:, fidx]
                if mp.any():
                    xy = self.positions[d]
                    phi[:, mp] += _multipole_potential(pts[mp] - xy, rel, areas[fidx], normals[fidx], single, double,
                                                       k, k0, h, rho_max, cache=mp_cache,
                                                       geom_key=("device", float(self.orientations[d] % 360.0)))
                    # identical copies with the same heading share their panel functions
                if pan.any():
                    idx = np.nonzero(pan)[0]
                    idx = idx[np.argsort(rmin[idx])]
                    for s0 in range(0, len(idx), chunk):
                        j = idx[s0:s0 + chunk]
                        phi[:, j] += _finite_depth_potential(pts[j], rmin[j], centers[fidx], areas[fidx],
                                                             normals[fidx], single, double, k, k0, h)
                idx = np.nonzero(bem)[0]
                for s0 in range(0, len(idx), chunk):
                    j = idx[s0:s0 + chunk]
                    S, D = gf.evaluate(p3[j], sub, free_surface=0.0, water_depth=h, wavenumber=k,
                                       adjoint_double_layer=False)
                    phi[:, j] += (np.asarray(S) @ single.T).T
                    if direct:
                        phi[:, j] += (np.asarray(D) @ double.T).T
            eta = 1j * w / self.g * phi  # eta = -(1/g) d(phi)/dt = (i omega / g) phi
            ed[i] = eta[:nb]
            er[i] = eta[nb:]
        k = ds.wavenumber.values[:, None, None]
        b = ds.wave_direction.values[None, :, None]
        einc = np.exp(1j * k * (pts[None, None, :, 0] * np.cos(b) + pts[None, None, :, 1] * np.sin(b)))
        if mask_inside:
            r0 = self.footprint_radius()
            d = np.hypot(pts[:, None, 0] - self.positions[None, :, 0], pts[:, None, 1] - self.positions[None, :, 1])
            inside = (d < 1.02 * r0).any(axis=1)
            for arr in (ed, er, einc):
                arr[..., inside] = np.nan
        return xr.Dataset({"eta_incident": (("omega", "wave_direction", "point"), einc),
                           "eta_diffraction": (("omega", "wave_direction", "point"), ed),
                           "eta_radiation": (("omega", "radiating_dof", "point"), er),
                           "x": ("point", pts[:, 0]), "y": ("point", pts[:, 1])},
                          coords={"omega": ds.omega, "wave_direction": ds.wave_direction,
                                  "radiating_dof": ds.radiating_dof, "point": np.arange(npt)})


# ---------------------------------------------------------------------------
# Frequency-domain response
# ---------------------------------------------------------------------------

def _local_matrix(spec, omega, n):
    """Return ``(n_omega, n, n)`` from None / (n,n) / (n_omega,n,n) / callable."""
    nw = len(omega)
    if spec is None:
        return np.zeros((nw, n, n))
    if callable(spec):
        return np.stack([np.asarray(spec(w), float).reshape(n, n) for w in omega])
    a = np.asarray(spec, float)
    if a.ndim == 0:
        return np.broadcast_to(a * np.eye(n), (nw, n, n)).copy()
    if a.shape == (n, n):
        return np.broadcast_to(a, (nw, n, n)).copy()
    if a.shape == (nw, n, n):
        return a.copy()
    raise ValueError(f"matrix of shape {a.shape} incompatible with {n} device dofs and {nw} frequencies")


def _blockdiag(local, n_dev):
    nw, n, _ = local.shape
    out = np.zeros((nw, n * n_dev, n * n_dev))
    for d in range(n_dev):
        out[:, d * n:(d + 1) * n, d * n:(d + 1) * n] = local
    return out


def device_incident_phase(arr: ArrayBEM, reference=None, k=None):
    """Complex incident elevation ``(omega, wave_direction, device)`` at each device reference
    point per unit amplitude at the global origin (Capytaine convention, ``exp(+i k.r)``).
    ``reference`` defaults to the device positions."""
    ds = arr._require() if k is None else None
    k = ds.wavenumber.values if k is None else np.asarray(k, float)
    ref = arr.positions if reference is None else np.atleast_2d(np.asarray(reference, float))[:, :2]
    if ref.shape != (arr.n_devices, 2):
        raise ValueError(f"incident_reference must be ({arr.n_devices}, 2)")
    b = arr.wave_directions
    proj = ref[None, :, 0] * np.cos(b)[:, None] + ref[None, :, 1] * np.sin(b)[:, None]   # (dir, dev)
    return np.exp(1j * k[:, None, None] * proj[None])


def solve_response(arr: ArrayBEM, *, pto_damping=None, pto_stiffness=None, mooring_stiffness=None,
                   viscous_damping=None, wave_amplitude: float = 1.0, incident=None, incident_reference=None):
    """Complex motions and absorbed power of the full array (all hydrodynamic interactions).

    Device matrices default to those of ``arr.device`` (overrides take the same forms; they are
    applied identically to every device). Returns an ``xarray.Dataset`` with ``xi``
    ``(omega, wave_direction, dof)``, ``power`` ``(omega, wave_direction, device)`` (W, mean, for
    amplitude ``wave_amplitude``), ``power_viscous``, ``capture_width`` (m) = power / incident flux,
    ``incident_flux`` (W/m), and the assembled matrices.

    Per-device incident wave (``incident``): complex incident amplitude at each device's
    reference point (``incident_reference``, ``(N, 2)``, default the device positions), shape
    ``(N,)``, ``(omega, N)`` or ``(omega, wave_direction, N)``; multiplied by
    ``wave_amplitude``. The excitation of device ``d`` becomes ``F_d * a_d / exp(i k.r_d)``: the
    BEM excitation re-referenced to the device point and driven by that device's own amplitude
    (a local-plane-wave approximation; ``a_d = exp(i k.r_d)`` reproduces the uniform wave
    exactly). ``incident_flux`` / ``capture_width`` stay per unit ``wave_amplitude`` of the
    reference wave, and :func:`wave_field` is not defined for such a response.
    """
    import xarray as xr
    ds = arr._require()
    dev = arr.device
    w = ds.omega.values
    nl = len(arr.local_dofs)
    N = arr.n_devices
    M0, K0 = ds.local_inertia.values, ds.local_hydrostatic_stiffness.values
    Bp = _local_matrix(dev.pto_damping if pto_damping is None else pto_damping, w, nl)
    Kp = _local_matrix(dev.pto_stiffness if pto_stiffness is None else pto_stiffness, w, nl)
    Km = _local_matrix(dev.mooring_stiffness if mooring_stiffness is None else mooring_stiffness, w, nl)
    Bv = _local_matrix(dev.viscous_damping if viscous_damping is None else viscous_damping, w, nl)
    M = _blockdiag(np.broadcast_to(M0, (len(w), nl, nl)), N)
    K = _blockdiag(np.broadcast_to(K0, (len(w), nl, nl)) + Kp + Km, N)
    Bpto = _blockdiag(Bp, N)
    Bvis = _blockdiag(Bv, N)
    dofs = list(ds.radiating_dof.values)
    A = ds.added_mass.transpose("omega", "radiating_dof", "influenced_dof").values
    B = ds.radiation_damping.transpose("omega", "radiating_dof", "influenced_dof").values
    # capytaine stores (radiating, influenced); the equation row is the influenced dof
    A = np.swapaxes(A, 1, 2)
    B = np.swapaxes(B, 1, 2)
    F = ds.excitation_force.transpose("omega", "wave_direction", "influenced_dof").values * wave_amplitude
    if incident is not None:
        a = np.asarray(incident, complex)
        if a.ndim == 1:
            a = a[None, None, :]
        elif a.ndim == 2:
            a = a[:, None, :]
        a = np.broadcast_to(a, (len(w), F.shape[1], N))
        fac = a / device_incident_phase(arr, incident_reference, ds.wavenumber.values)
        F = F * fac[..., arr.device_of_dof()]
    W = w[:, None, None]
    Z = -W ** 2 * (M + A) - 1j * W * (B + Bpto + Bvis) + K
    xi = np.linalg.solve(Z[:, None], F[..., None])[..., 0]  # (omega, dir, dof)
    dev_idx = arr.device_of_dof()

    def _power(Bmat):
        P = np.zeros((len(w), F.shape[1], N))
        for d in range(N):
            sl = dev_idx == d
            x = xi[..., sl]
            Bd = Bmat[:, None][..., sl, :][..., :, sl]
            P[..., d] = 0.5 * w[:, None] ** 2 * np.real(np.einsum("wbi,wbij,wbj->wb", x.conj(), np.broadcast_to(Bd, (len(w), F.shape[1], sl.sum(), sl.sum())), x))
        return P

    P = _power(Bpto)
    Pv = _power(Bvis)
    k = ds.wavenumber.values
    J = incident_energy_flux(w, k, arr.water_depth, arr.rho, arr.g, wave_amplitude)
    coords = {"omega": ds.omega, "wave_direction": ds.wave_direction, "dof": dofs, "device": np.arange(N)}
    out = xr.Dataset({"xi": (("omega", "wave_direction", "dof"), xi),
                      "power": (("omega", "wave_direction", "device"), P),
                      "power_viscous": (("omega", "wave_direction", "device"), Pv),
                      "incident_flux": ("omega", J),
                      "capture_width": (("omega", "wave_direction", "device"), P / J[:, None, None]),
                      "wavenumber": ("omega", k),
                      "B_pto": (("omega", "dof", "dof_2"), Bpto),
                      "B_viscous": (("omega", "dof", "dof_2"), Bvis)},
                     coords={**coords, "dof_2": dofs})
    out.attrs.update(wave_amplitude=wave_amplitude, water_depth=arr.water_depth, rho=arr.rho, g=arr.g,
                     per_device_incident=int(incident is not None))
    return out


def wave_field(resp, fs):
    """Total complex free-surface elevation ``(omega, wave_direction, point)`` per unit amplitude.

    ``eta = eta_I + eta_D + sum_j xi_j eta_R,j`` (``resp`` from :func:`solve_response`, ``fs`` from
    :meth:`ArrayBEM.free_surface_transfer`). Also returns the perturbation (``eta_scattered`` =
    diffracted + radiated) components.
    """
    import xarray as xr
    if resp.attrs.get("per_device_incident", 0):
        raise ValueError("wave_field needs a response to the uniform incident wave (no per-device incident)")
    a = resp.attrs.get("wave_amplitude", 1.0)
    xi = resp.xi.values / a
    er = fs.eta_radiation.values  # (w, dof, p)
    rad = np.einsum("wbj,wjp->wbp", xi, er)
    tot = fs.eta_incident.values + fs.eta_diffraction.values + rad
    dims = ("omega", "wave_direction", "point")
    return xr.Dataset({"eta": (dims, tot), "eta_radiated": (dims, rad),
                       "eta_diffracted": (dims, fs.eta_diffraction.values),
                       "eta_incident": (dims, fs.eta_incident.values), "x": fs.x, "y": fs.y},
                      coords={"omega": fs.omega, "wave_direction": fs.wave_direction, "point": fs.point})


def eta_power_transfer(field):
    """``|eta/A|^2 (omega, wave_direction, point)``: per-component energy transfer, comparable to the
    ratio of SWAN's disturbed/undisturbed 2-D spectra (phase-averaged, no interference between
    different (f, theta) components)."""
    return np.abs(field.eta) ** 2


# ---------------------------------------------------------------------------
# Irregular, short-crested seas
# ---------------------------------------------------------------------------

def _trapz_weights(x):
    x = np.asarray(x, float)
    if len(x) == 1:
        return np.ones(1)
    w = np.zeros_like(x)
    w[1:] += np.diff(x) / 2
    w[:-1] += np.diff(x) / 2
    return w


def directional_spectrum(omega, wave_directions_rad, Hs: float, Tp: float, *, spectrum: str = "PM",
                         gamma: float = 3.3, mean_direction_deg: float = 0.0, spreading: float | None = 2.0,
                         normalize_directions: bool = True):
    """Discrete directional spectrum on the BEM grid: component variances ``S(omega,theta) d omega d theta`` (m^2).

    ``spectrum`` : ``"PM"`` (Pierson-Moskowitz in Hs/Tp form, ``S(f) = 5/16 Hs^2 fp^4 f^-5 exp(-5/4 (fp/f)^4)``)
    or ``"JONSWAP"`` (``gamma``, Goda normalisation). ``spreading`` : exponent ``s`` of
    ``D(theta) ∝ cos^s(theta - theta_m)`` for ``|theta - theta_m| < pi/2``; ``s = 2`` gives Zou et
    al.'s ``D = (2/pi) cos^2``. ``None`` or a single direction = long-crested. The direction weights
    are renormalised to sum to one on the discrete grid (``normalize_directions``). The amplitude of
    component (i, j) is ``sqrt(2 w_ij)``. Returns an ``xarray.DataArray`` ``(omega, wave_direction)``
    with attribute ``m0`` (captured variance) and ``m0_target = Hs^2/16``.
    """
    import xarray as xr
    w = np.asarray(omega, float)
    th = np.atleast_1d(np.asarray(wave_directions_rad, float))
    f = w / (2 * np.pi)
    fp = 1 / Tp
    Sf = 5 / 16 * Hs ** 2 * fp ** 4 * f ** -5 * np.exp(-1.25 * (fp / f) ** 4)
    if spectrum.upper() == "JONSWAP":
        sig = np.where(f <= fp, 0.07, 0.09)
        Sf = Sf * gamma ** np.exp(-((f - fp) ** 2) / (2 * sig ** 2 * fp ** 2))
        Sf *= (1 - 0.287 * np.log(gamma))
    elif spectrum.upper() != "PM":
        raise ValueError("spectrum must be 'PM' or 'JONSWAP'")
    Sw = Sf / (2 * np.pi)
    ww = Sw * _trapz_weights(w)
    if len(th) == 1 or spreading is None:
        D = np.zeros(len(th))
        D[np.argmin(np.abs(np.angle(np.exp(1j * (th - np.radians(mean_direction_deg))))))] = 1.0
    else:
        d = np.angle(np.exp(1j * (th - np.radians(mean_direction_deg))))
        Dc = np.where(np.abs(d) < np.pi / 2, np.cos(d) ** spreading, 0.0)
        from math import gamma as G
        Dc = Dc * G(spreading / 2 + 1) / (np.sqrt(np.pi) * G(spreading / 2 + 0.5))  # int D = 1 (continuous)
        D = Dc * _trapz_weights(th)
        if normalize_directions:
            D = D / D.sum()
    out = xr.DataArray(ww[:, None] * D[None, :], dims=("omega", "wave_direction"),
                       coords={"omega": w, "wave_direction": th}, name="component_variance")
    out.attrs.update(m0=float(out.sum()), m0_target=Hs ** 2 / 16, Hs=Hs, Tp=Tp, spectrum=spectrum,
                     spreading=-1 if spreading is None else spreading, mean_direction_deg=mean_direction_deg)
    return out


def spectral_power(resp, spec):
    """Mean absorbed power per device (W) in the irregular sea ``spec`` (from :func:`directional_spectrum`).

    ``P_d = sum_ij P_d(omega_i, theta_j; A=1) * 2 w_ij`` (linear superposition, random phases).
    """
    a2 = resp.attrs.get("wave_amplitude", 1.0) ** 2
    W = np.asarray(spec.transpose("omega", "wave_direction").values)
    return (resp.power * (2 * W[..., None] / a2)).sum(("omega", "wave_direction"))


def q_factor(resp_array, resp_isolated, spec):
    """``(q, P_devices, P_isolated)``: ``q = sum_d P_d / (N P_isolated)`` (Zou et al. Eq. 29)."""
    Pd = spectral_power(resp_array, spec)
    Pi = float(spectral_power(resp_isolated, spec).sum())
    return float(Pd.sum() / (len(Pd) * Pi)), Pd, Pi


def disturbance_coefficient(field, spec):
    """``Kd = Hs(x,y)/Hs_incident = sqrt(sum w |eta/A|^2 / sum w)`` per point (phase averaged)."""
    W = np.asarray(spec.transpose("omega", "wave_direction").values)
    T = np.abs(field.eta.values) ** 2
    kd = np.sqrt(np.einsum("wb,wbp->p", W, T) / W.sum())
    return field.x.copy(data=kd).rename("Kd")


# ---------------------------------------------------------------------------
# Energy balance (far-field identity)
# ---------------------------------------------------------------------------

def energy_balance(arr: ArrayBEM, resp, *, n_theta: int = 360):
    """Dissipated power vs far-field energy-flux deficit, per ``(omega, wave_direction)``.

    Far field (Kochin function ``H`` of the total perturbation potential about the origin)::

        P_far = -[2 pi rho omega F(k,h) int_0^2pi |H|^2 dtheta + 2 pi rho g Re H(beta)]

    (optical theorem; ``F`` from :func:`far_field_factor`). It must equal the power dissipated
    by the devices, ``P_abs = P_pto + P_viscous`` (from the motions). Also checks the radiated
    power of the forced motion alone: ``P_rad = omega^2/2 xi^H B xi`` vs ``2 pi rho omega F int |H_R|^2``.

    Returns an ``xarray.Dataset`` with ``P_absorbed``, ``P_far_field``, ``rel_error``,
    ``P_radiated_bem``, ``P_radiated_far_field`` and ``P_scattered`` (the ``|H|^2`` term), all for
    wave amplitude ``resp.attrs['wave_amplitude']``.
    """
    import xarray as xr
    ds = arr._require()
    a = resp.attrs.get("wave_amplitude", 1.0)
    theta = np.arange(n_theta) * 2 * np.pi / n_theta
    kc = arr.kochin(theta)
    kb = arr.kochin(ds.wave_direction.values)
    xi = resp.xi.values / a                       # per unit amplitude
    Hr = kc.H_radiation.values                    # (w, dof, th)
    Hp = kc.H_diffraction.values + np.einsum("wbj,wjt->wbt", xi, Hr)
    Hrb = kb.H_radiation.values                   # (w, dof, nb) evaluated at theta = beta_j
    nb = ds.sizes["wave_direction"]
    Hp_beta = np.stack([kb.H_diffraction.values[:, j, j] + np.einsum("wj,wj->w", xi[:, j], Hrb[:, :, j])
                        for j in range(nb)], axis=1)
    w = ds.omega.values
    k = ds.wavenumber.values
    F = far_field_factor(k, arr.water_depth)
    dth = 2 * np.pi / n_theta
    flux_sq = 2 * np.pi * arr.rho * w[:, None] * F[:, None] * (np.abs(Hp) ** 2).sum(-1) * dth
    cross = 2 * np.pi * arr.rho * arr.g * np.real(Hp_beta)
    P_far = -(flux_sq + cross) * a ** 2
    P_abs = (resp.power + resp.power_viscous).sum("device").values
    Hrad = np.einsum("wbj,wjt->wbt", xi, Hr)
    P_rad_ff = 2 * np.pi * arr.rho * w[:, None] * F[:, None] * (np.abs(Hrad) ** 2).sum(-1) * dth * a ** 2
    B = np.swapaxes(ds.radiation_damping.transpose("omega", "radiating_dof", "influenced_dof").values, 1, 2)
    P_rad = 0.5 * w[:, None] ** 2 * np.real(np.einsum("wbi,wij,wbj->wb", xi.conj(), B, xi)) * a ** 2
    dims = ("omega", "wave_direction")
    scale = np.maximum(np.abs(P_abs), 1e-12 * np.abs(flux_sq * a ** 2) + 1e-300)
    return xr.Dataset({"P_absorbed": (dims, P_abs), "P_far_field": (dims, P_far),
                       "rel_error": (dims, (P_far - P_abs) / scale),
                       "P_scattered": (dims, flux_sq * a ** 2),
                       "P_radiated_bem": (dims, P_rad), "P_radiated_far_field": (dims, P_rad_ff)},
                      coords={"omega": ds.omega, "wave_direction": ds.wave_direction})
