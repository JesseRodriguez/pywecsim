"""Rigid-body seabed contact (``body.seabedContact``) and seabed geometry (flat / plane / grid).

Not a WEC-Sim feature: this mirrors the ProteusDS seabed contact model (ProteusDS 2015 manual,
section 3.6) for rigid bodies. Every contact point i (a mesh panel centroid with its area, or a
user point set) of a body is tested against the seabed surface z = z_b(x, y) with local upward
unit normal n. With penetration d_i (measured along n) and normal velocity v_n,i = v_i . n::

    sigma_i = K d_i - (C1 + C2 d_i) v_n,i            (normal pressure, clipped at >= 0)
    F_n,i   = A_i sigma_i n                          (no adhesion)
    F_t,i   = -mu |F_n,i| g(|v_t,i|) v_t,i / |v_t,i| (regularised Coulomb friction)

with ``g = min(|v_t|/v_dz, 1)`` (``friction='deadzone'``, the Karnopp-style dead-zone model of
ProteusDS Eq. 3.26) or ``g = tanh(|v_t|/v_dz)`` (``friction='tanh'``). The point velocity is
v_i = v_cg + w x (p_i - r_cg). The wrench sum_i F_i, sum_i (p_i - r_cg) x F_i (World axes, about
the CG) is applied to the body as an ``'ext'`` force (not part of ``forceTotal``) and logged as
``output.bodies[i].forceSeabedContact``.

Units: ``stiffness`` K [Pa/m], ``damping`` C1 [Pa s/m], ``damping_depth`` C2 [Pa s/m^2], applied
on the contact areas A_i [m^2]. With a user point set and no ``areas`` (A_i = 1 m^2), K and C1 are
simply per-point spring [N/m] and dashpot [N s/m] constants.

Seabed geometry: :class:`FlatSeabed`, :class:`PlaneSeabed` (constant slope) and
:class:`GridSeabed` (bilinear interpolation on a rectangular grid, the same model and file format
as the MoorDyn-C ``SeafloorFile``; outside the grid the nearest edge value is used).
"""
from __future__ import annotations

import math

import numpy as np

from .solver import ForcePlugin

SEABED_CONTACT_DEFAULTS = {
    "stiffness": None,        # K [Pa/m] (per unit contact area); required
    "damping": 0.0,           # C1 [Pa s/m]
    "damping_depth": 0.0,     # C2 [Pa s/m^2] (Hunt-Crossley-like depth-proportional damping)
    "mu": 0.0,                # Coulomb friction coefficient
    "vdz": 1e-2,              # friction regularisation (dead-zone) velocity [m/s]
    "friction": "deadzone",   # 'deadzone' (ProteusDS) | 'tanh'
    "points": None,           # None: mesh panels; (N,3) body-frame points relative to the CG
    "areas": None,            # (N,) contact areas of the user points (default 1 m^2 each)
    "mesh": None,             # STL path (default body.geometry / body.geometryFile)
    "max_panels": None,       # merge mesh panels down to about this many (voxel clustering)
    "seabed": None,           # None (flat at -waterDepth) | float z | Seabed | MoorDyn seafloor file
}


# ==========================================================================================
# seabed geometry
# ==========================================================================================
class Seabed:
    """Seabed surface z = z_b(x, y). Subclasses implement :meth:`query`."""

    def query(self, x, y):
        """Return ``(z_b (N,), n (N,3))``: seabed elevation and upward unit normal at (x, y)."""
        raise NotImplementedError

    def depth(self, x, y):
        return self.query(np.atleast_1d(x), np.atleast_1d(y))[0]

    @staticmethod
    def _normal(zx, zy):
        n = np.stack([-zx, -zy, np.ones_like(zx)], axis=-1)
        return n / np.linalg.norm(n, axis=-1, keepdims=True)


class FlatSeabed(Seabed):
    """Horizontal seabed at elevation ``z`` (e.g. ``-waterDepth``)."""

    def __init__(self, z):
        self.z = float(z)

    def query(self, x, y):
        x = np.asarray(x, float)
        n = np.zeros(x.shape + (3,))
        n[..., 2] = 1.0
        return np.full(x.shape, self.z), n

    def __repr__(self):
        return f"FlatSeabed(z={self.z})"


class PlaneSeabed(Seabed):
    """Plane z_b = z0 + sx (x - x0) + sy (y - y0) (slopes sx = dz/dx, sy = dz/dy).

    ``PlaneSeabed.from_angle(z0, angle_deg, direction_deg)`` builds a plane rising by ``angle``
    towards the horizontal direction ``direction`` (deg from +x).
    """

    def __init__(self, z0, sx=0.0, sy=0.0, x0=0.0, y0=0.0):
        self.z0, self.sx, self.sy, self.x0, self.y0 = float(z0), float(sx), float(sy), float(x0), float(y0)

    @classmethod
    def from_angle(cls, z0, angle_deg, direction_deg=0.0, x0=0.0, y0=0.0):
        s = math.tan(math.radians(angle_deg))
        d = math.radians(direction_deg)
        return cls(z0, s * math.cos(d), s * math.sin(d), x0, y0)

    def query(self, x, y):
        x = np.asarray(x, float)
        y = np.asarray(y, float)
        z = self.z0 + self.sx * (x - self.x0) + self.sy * (y - self.y0)
        return z, self._normal(np.full(x.shape, self.sx), np.full(x.shape, self.sy))


class GridSeabed(Seabed):
    """Bilinear seabed on a rectangular grid: ``z[i, j]`` at ``(x[i], y[j])`` (z negative down).

    Matches MoorDyn-C's ``Seafloor`` (bilinear ``interp2``, nearest edge outside the grid). The
    normal is that of the local bilinear patch, n ~ (-dz/dx, -dz/dy, 1).
    """

    def __init__(self, x, y, z):
        self.x = np.asarray(x, float).ravel()
        self.y = np.asarray(y, float).ravel()
        self.z = np.asarray(z, float).reshape(self.x.size, self.y.size)
        if self.x.size < 2 or self.y.size < 2:
            raise ValueError("GridSeabed needs at least 2 grid points along x and y")
        if np.any(np.diff(self.x) <= 0) or np.any(np.diff(self.y) <= 0):
            raise ValueError("GridSeabed: x and y must be strictly increasing")

    @staticmethod
    def _locate(ax, v):
        vc = np.clip(v, ax[0], ax[-1])
        i = np.clip(np.searchsorted(ax, vc, side="right") - 1, 0, ax.size - 2)
        h = ax[i + 1] - ax[i]
        f = (vc - ax[i]) / h
        inside = (v >= ax[0]) & (v <= ax[-1])
        return i, f, h, inside

    def query(self, x, y):
        x = np.asarray(x, float)
        y = np.asarray(y, float)
        i, fx, hx, inx = self._locate(self.x, x)
        j, fy, hy, iny = self._locate(self.y, y)
        z00, z10 = self.z[i, j], self.z[i + 1, j]
        z01, z11 = self.z[i, j + 1], self.z[i + 1, j + 1]
        z = (z00 * (1 - fx) * (1 - fy) + z10 * fx * (1 - fy) + z01 * (1 - fx) * fy + z11 * fx * fy)
        zx = ((z10 - z00) * (1 - fy) + (z11 - z01) * fy) / hx * inx
        zy = ((z01 - z00) * (1 - fx) + (z11 - z10) * fx) / hy * iny
        return z, self._normal(zx, zy)

    # ---- MoorDyn-C seafloor file -------------------------------------------------------
    @classmethod
    def from_moordyn(cls, path):
        """Read a MoorDyn-C ``SeafloorFile`` (nx ny / x ticks / y ticks / ``x y z`` rows)."""
        with open(path) as f:
            rows = [ln.split() for ln in f if ln.strip()]
        nx, ny = int(rows[0][0]), int(rows[0][1])
        x = np.array(rows[1][:nx], float)
        y = np.array(rows[2][:ny], float)
        z = np.zeros((nx, ny))
        for r in rows[3:]:
            xi, yi, zi = float(r[0]), float(r[1]), float(r[2])
            z[int(np.argmin(np.abs(x - xi))), int(np.argmin(np.abs(y - yi)))] = zi
        return cls(x, y, z)

    def to_moordyn(self, path):
        """Write the grid as a MoorDyn-C ``SeafloorFile`` (``SeafloorFile`` solver option)."""
        with open(path, "w") as f:
            f.write(f"{self.x.size} {self.y.size}\n")
            f.write(" ".join(f"{v:.10g}" for v in self.x) + "\n")
            f.write(" ".join(f"{v:.10g}" for v in self.y) + "\n")
            for i, xv in enumerate(self.x):
                for j, yv in enumerate(self.y):
                    f.write(f"{xv:.10g} {yv:.10g} {self.z[i, j]:.10g}\n")
        return path


def make_seabed(spec, waves=None):
    """Seabed from a spec: ``None`` (flat at ``-waves.waterDepth``), a number (flat elevation z),
    a :class:`Seabed`, a ``(x, y, z)`` tuple (grid) or a MoorDyn seafloor file path."""
    if isinstance(spec, Seabed):
        return spec
    if spec is None:
        h = getattr(waves, "waterDepth", None) if waves is not None else None
        try:
            h = float(h)
        except (TypeError, ValueError):
            h = None
        if h is None or not np.isfinite(h) or h <= 0:
            raise ValueError("seabedContact: no finite water depth available; set "
                             "seabedContact['seabed'] (elevation, Seabed object or seafloor file)")
        return FlatSeabed(-h)
    if isinstance(spec, (int, float, np.floating, np.integer)):
        return FlatSeabed(float(spec))
    if isinstance(spec, (tuple, list)) and len(spec) == 3:
        return GridSeabed(*spec)
    if isinstance(spec, (str, bytes)) or hasattr(spec, "__fspath__"):
        return GridSeabed.from_moordyn(spec)
    raise TypeError(f"seabedContact: cannot interpret seabed spec {spec!r}")


# ==========================================================================================
# contact law
# ==========================================================================================
def friction_factor(vt_mag, vdz, kind="deadzone"):
    """Regularisation g(|v_t|) in [0, 1] of the Coulomb friction magnitude mu |F_n|."""
    vt_mag = np.asarray(vt_mag, float)
    if vdz <= 0:
        return (vt_mag > 0).astype(float)
    if kind == "deadzone":
        return np.minimum(vt_mag / vdz, 1.0)
    if kind == "tanh":
        return np.tanh(vt_mag / vdz)
    raise ValueError(f"seabedContact['friction'] must be 'deadzone' or 'tanh', got {kind!r}")


def seabed_contact_forces(p, v, area, seabed, K, C1=0.0, C2=0.0, mu=0.0, vdz=1e-3, friction="deadzone"):
    """Contact forces on points ``p`` (N,3) moving with ``v`` (N,3), World axes.

    Returns ``(F (N,3), d (N,) penetration (<= 0 means no contact), contact mask (N,))``.
    """
    p = np.asarray(p, float)
    v = np.asarray(v, float)
    zb, n = seabed.query(p[:, 0], p[:, 1])
    d = (zb - p[:, 2]) * n[:, 2]                         # penetration along the normal
    F = np.zeros_like(p)
    c = d > 0
    if not np.any(c):
        return F, d, c
    nc = n[c]
    vc = v[c]
    vn = np.einsum("ij,ij->i", vc, nc)
    sig = K * d[c] - (C1 + C2 * d[c]) * vn
    fn = np.maximum(sig, 0.0) * np.broadcast_to(np.asarray(area, float), d.shape)[c]
    Fc = fn[:, None] * nc
    if mu > 0:
        vt = vc - vn[:, None] * nc
        vtm = np.linalg.norm(vt, axis=1)
        g = friction_factor(vtm, vdz, friction)
        with np.errstate(invalid="ignore", divide="ignore"):
            dirn = np.where(vtm[:, None] > 0, vt / vtm[:, None], 0.0)
        Fc = Fc - (mu * fn * g)[:, None] * dirn
    F[c] = Fc
    contact = np.zeros(p.shape[0], bool)
    contact[c] = fn > 0
    return F, d, contact


def damping_for_restitution(e, k, m):
    """Linear spring-dashpot damping c giving restitution ``e`` for a point mass ``m`` on a spring
    ``k`` *without* the no-adhesion clip (separation at zero penetration):
    e = exp(-zeta pi / sqrt(1 - zeta^2)) -> c = 2 zeta sqrt(k m)."""
    if not 0 < e <= 1:
        raise ValueError("restitution must be in (0, 1]")
    le = math.log(e)
    zeta = -le / math.sqrt(math.pi ** 2 + le ** 2)
    return 2 * zeta * math.sqrt(k * m)


def spring_dashpot_impact(v0, k, c, m, g=0.0, clipped=True):
    """Exact impact of a point mass on a linear spring-dashpot (Kelvin-Voigt) contact.

    The mass hits the surface with normal speed ``v0`` > 0 while a constant body force ``m g``
    pushes it into the surface (g = 0: no gravity). With penetration delta(t)
    (delta(0) = 0, delta'(0) = v0) and m delta'' + c delta' + k delta = m g, contact ends at the
    first t > 0 where the contact force k delta + c delta' vanishes (``clipped=True``, no
    adhesion) or where delta returns to 0 (``clipped=False``). Requires an underdamped contact.

    Returns ``dict(e=-delta'(t_s)/v0, t_contact=t_s, v_out=-delta'(t_s), max_pen)``.
    """
    from scipy.optimize import brentq
    wn = math.sqrt(k / m)
    beta = c / (2 * m)
    if beta >= wn:
        raise ValueError("spring_dashpot_impact: contact must be underdamped (c < 2 sqrt(k m))")
    wd = math.sqrt(wn ** 2 - beta ** 2)
    A = -g / wn ** 2
    B = (v0 + beta * A) / wd

    def delta(t):
        return g / wn ** 2 + math.exp(-beta * t) * (A * math.cos(wd * t) + B * math.sin(wd * t))

    def ddelta(t):
        e = math.exp(-beta * t)
        return e * ((-beta * A + wd * B) * math.cos(wd * t) + (-beta * B - wd * A) * math.sin(wd * t))

    fun = (lambda t: k * delta(t) + c * ddelta(t)) if clipped else delta
    # the force/penetration is positive just after impact; bracket the first sign change
    T = math.pi / wd
    ts = np.linspace(1e-9 * T, 2.0 * T, 4001)
    vals = np.array([fun(t) for t in ts])
    idx = np.nonzero(vals <= 0)[0]
    if idx.size == 0:
        raise RuntimeError("spring_dashpot_impact: no separation found (resting contact)")
    i = idx[0]
    t_s = brentq(fun, ts[i - 1], ts[i], xtol=1e-14 * T, rtol=1e-14) if i > 0 else ts[0]
    vout = -ddelta(t_s)
    tt = np.linspace(0, t_s, 2001)
    return {"e": vout / v0, "t_contact": t_s, "v_out": vout, "max_pen": max(delta(t) for t in tt)}


def cluster_points(center, area, max_points):
    """Merge contact points on a voxel grid until <= ``max_points`` remain: area-weighted
    centroids, summed areas (total contact area preserved)."""
    center = np.asarray(center, float)
    area = np.asarray(area, float)
    if center.shape[0] <= max_points:
        return center, area
    lo = center.min(0)
    ext = np.sort(center.max(0) - lo)[::-1]
    h = np.sqrt(max(ext[0] * ext[1], 1e-12) * 2.0 / max_points)
    for _ in range(400):
        _, inv = np.unique(np.floor((center - lo) / h).astype(np.int64), axis=0, return_inverse=True)
        inv = inv.ravel()
        m = inv.max() + 1
        if m <= max_points:
            break
        h *= 1.1
    A = np.bincount(inv, area, m)
    c = np.stack([np.bincount(inv, area * center[:, k], m) for k in range(3)], 1) / np.where(A > 0, A, 1)[:, None]
    return c, A


# ==========================================================================================
# plugin
# ==========================================================================================
class SeabedContactPlugin(ForcePlugin):
    """Penalty seabed contact + regularised Coulomb friction on a rigid body (``body.seabedContact``).

    ``body.seabedContact`` is ``None`` (off) or a dict, see :data:`SEABED_CONTACT_DEFAULTS` and the
    module docstring. Extra outputs (``output.bodies[i].<name>``):

    * ``forceSeabedContact`` (nt,6): contact wrench applied to the body (World axes, about the CG).
    * ``contactPointsSeabed`` (nt,): number of points in contact.
    * ``penetrationSeabed`` (nt,): maximum penetration depth [m] (0 if no contact).
    """

    def __init__(self, bi):
        self.bi = bi

    def setup(self, model):
        b = model.bodies[self.bi]
        cfg = dict(SEABED_CONTACT_DEFAULTS)
        cfg.update(b.seabedContact or {})
        unknown = set(cfg) - set(SEABED_CONTACT_DEFAULTS)
        if unknown:
            raise ValueError(f"body {b.name}: unknown seabedContact keys {sorted(unknown)}")
        if cfg["stiffness"] is None:
            raise ValueError(f"body {b.name}: seabedContact['stiffness'] is required")
        self.K = float(cfg["stiffness"])
        self.C1 = float(cfg["damping"])
        self.C2 = float(cfg["damping_depth"])
        self.mu = float(cfg["mu"])
        self.vdz = float(cfg["vdz"])
        self.friction = str(cfg["friction"]).lower()
        friction_factor(0.0, 1.0, self.friction)          # validate
        if cfg["points"] is not None:
            r = np.asarray(cfg["points"], float).reshape(-1, 3)
            A = np.ones(r.shape[0]) if cfg["areas"] is None else \
                np.broadcast_to(np.asarray(cfg["areas"], float).ravel(), (r.shape[0],)).astype(float)
        else:
            r, A = self._mesh_panels(b, cfg)
        self.r, self.A = r, A
        self.seabed = make_seabed(cfg["seabed"], model.waves_list[0] if model.waves_list else None)
        self._check_step(model, b)
        self._last = None

    def _check_step(self, model, b):
        """Explicit-integration limits of the penalty contact (fixed-step solvers).

        * normal: omega_n dt with omega_n = sqrt(K A_tot / m) (all points in contact);
        * friction: in the dead-zone (sticking) regime the friction acts as a damper
          mu N / v_dz on a body whose weight is carried by N, giving a time constant
          tau = m v_dz / (mu N) ~ v_dz / (mu g); RK4 is unstable for dt > 2.8 tau.
        """
        import warnings
        simu = getattr(model, "simu", None)
        dt = float(getattr(simu, "dt", 0.0) or 0.0)
        g = float(getattr(simu, "gravity", 9.81) or 9.81)
        mass = b.mass if isinstance(b.mass, (int, float, np.floating)) else None
        from .integrators import FIXED_STEP
        if dt <= 0 or getattr(simu, "solver", "ode4") not in FIXED_STEP:
            return
        if mass:
            wn = math.sqrt(self.K * float(self.A.sum()) / float(mass))
            if wn * dt > 1.0:
                warnings.warn(f"body {b.name}: seabedContact normal frequency {wn / 2 / math.pi:.3g} Hz is "
                              f"under-resolved by simu.dt = {dt:g} s (omega_n dt = {wn * dt:.2g} > 1); "
                              "reduce dt or the stiffness", stacklevel=3)
        if self.mu > 0 and self.friction in ("deadzone", "tanh") and self.vdz > 0:
            tau = self.vdz / (self.mu * g)
            if dt > 2.5 * tau:
                warnings.warn(f"body {b.name}: seabedContact friction regularisation is stiff: "
                              f"dt = {dt:g} s > 2.5 v_dz/(mu g) = {2.5 * tau:.3g} s; sticking will be "
                              "inaccurate/unstable. Increase seabedContact['vdz'] or reduce dt", stacklevel=3)

    @staticmethod
    def _mesh_panels(b, cfg):
        mesh = cfg["mesh"]
        if mesh is None and getattr(b.geometry, "center", None) is not None:
            center = np.asarray(b.geometry.center, float)
            norm = np.asarray(b.geometry.norm, float)
            area = np.asarray(b.geometry.area, float).ravel()
        else:
            from ..io.stl import read_stl
            path = mesh if mesh is not None else getattr(b, "geometryFile", None)
            if path in (None, "", "NONE"):
                raise ValueError(f"body {b.name}: seabedContact needs 'points', 'mesh' or body.geometryFile")
            V, F = read_stl(path)
            cr = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
            nn = np.linalg.norm(cr, axis=1)
            area = 0.5 * nn
            with np.errstate(invalid="ignore", divide="ignore"):
                norm = np.where(nn[:, None] > 0, cr / nn[:, None], 0.0)
            center = V[F].mean(axis=1)
        keep = area > 0
        center, norm, area = center[keep], norm[keep], area[keep]
        if cfg["max_panels"] is not None:
            return cluster_points(center, area, int(cfg["max_panels"]))
        return center, area

    # ----------------------------------------------------------------------------------
    def _compute(self, ctx):
        kin = ctx.kin
        R = np.asarray(kin.R[self.bi], float)
        rc = np.asarray(kin.r[self.bi], float)
        v = np.asarray(kin.v[self.bi], float)
        w = np.asarray(kin.w[self.bi], float)
        rw = self.r @ R.T
        p = rw + rc[None, :]
        vp = v[None, :] + np.cross(w[None, :], rw)
        F, d, c = seabed_contact_forces(p, vp, self.A, self.seabed, self.K, self.C1, self.C2,
                                        self.mu, self.vdz, self.friction)
        F6 = np.concatenate([F.sum(0), np.cross(rw, F).sum(0)])
        return F6, d, c

    def forces(self, model, ctx):
        F6, _, _ = self._compute(ctx)
        return [(self.bi, "ext", F6)]

    def outputs(self, model, ctx):
        F6, d, c = self._compute(ctx)
        p = f"body{self.bi + 1}_"
        return {p + "forceSeabedContact": F6.copy(),
                p + "contactPointsSeabed": int(np.count_nonzero(c)),
                p + "penetrationSeabed": float(max(d.max(initial=0.0), 0.0))}
