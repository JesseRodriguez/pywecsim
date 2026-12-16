"""Wind loads on the dry (above-water) part of a body mesh (``body.windLoad``; pywecsim extension).

ProteusDS equivalent: the mesh-feature "discretized Morison load approach ... when portions of the
surface mesh are in the air" (``$WindLoading``, ProteusDS 2015 manual Sec. 6.3), with the air
density ``$AirDensity`` and the environment wind model (Sec. 3.5).

For every *dry* panel (centroid above the instantaneous incident-wave surface, or above z = 0 with
``dry='mean'``), centroid ``r_i`` relative to the CG, area ``A_i``, unit normal ``n_i`` (body frame)::

    F_i,k = 1/2 rho_air Cd_k |n_i,k| A_i  (u_w - v_p)_k |u_w - v_p|,     v_p = v_cg + w x r_i

with ``u_w`` the wind velocity at the panel centroid (:class:`wecsim.windfield.windFieldClass`), i.e.
the panel-drag formula of :class:`~wecsim.core.advanced.PanelDragPlugin` (same machinery:
:func:`~wecsim.core.advanced.panel_drag_force`, :func:`~wecsim.core.advanced.merge_panels`) with air
instead of water.  ``side='upstream'`` (default) keeps only panels facing the relative wind so that
a closed body gives ``1/2 rho Cd A_frontal U|U|`` with a classical drag coefficient; ``'both'``
counts every dry panel (projected area on both faces).

Configuration (``body.windLoad`` dict)::

    wind        windFieldClass (required)
    cd          [cdx, cdy, cdz] body-frame drag coefficients (required)
    rho         air density (default: wind.rho = 1.225 kg/m^3)
    mesh        STL path (default: body.geometryFile / body.geometry)
    dry         'instantaneous' (default) | 'mean'
    side        'upstream' (default) | 'both'
    relative    True (default): use the wind velocity relative to the panel velocity
    max_panels  panel clustering limit (merge_panels)

The wrench is applied as an external force (category ``'ext'``, not part of the hydrodynamic
totals).  Outputs ``output.bodies[i].forceWind`` (nt,6) and ``dryPanelsWind`` (nt,).
"""
from __future__ import annotations

import numpy as np

from .hydro import ramp
from .solver import ForcePlugin

WIND_LOAD_DEFAULTS = {"wind": None, "cd": None, "rho": None, "mesh": None, "dry": "instantaneous",
                      "side": "upstream", "relative": True, "max_panels": None}


def body_panels(b, mesh=None):
    """(centers, normals, areas) of a body's surface mesh (body frame, relative to the CG)."""
    from ..io.stl import read_stl
    if mesh is None and b.geometry.center is not None:
        return (np.asarray(b.geometry.center, float), np.asarray(b.geometry.norm, float),
                np.asarray(b.geometry.area, float).ravel())
    path = mesh if mesh is not None else b.geometryFile
    if path in (None, "", "NONE"):
        raise ValueError(f"body {b.name}: windLoad needs windLoad['mesh'] or body.geometryFile (STL)")
    V, F = read_stl(path)
    c = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    nn = np.linalg.norm(c, axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        norm = np.where(nn[:, None] > 0, c / nn[:, None], 0.0)
    return V[F].mean(axis=1), norm, 0.5 * nn


class WindLoadPlugin(ForcePlugin):
    """Quadratic wind drag on the dry panels of body ``bi`` (see module docstring)."""

    def __init__(self, bi):
        self.bi = bi

    def setup(self, model):
        from .advanced import merge_panels, morison_wave_constants
        b = model.bodies[self.bi]
        cfg = dict(WIND_LOAD_DEFAULTS)
        unknown = set(b.windLoad) - set(cfg)
        if unknown:
            raise ValueError(f"body {b.name}: unknown windLoad option(s) {sorted(unknown)}")
        cfg.update(b.windLoad)
        self.wind = cfg["wind"]
        if self.wind is None or not hasattr(self.wind, "velocity"):
            raise ValueError(f"body {b.name}: windLoad['wind'] must be a windFieldClass")
        if cfg["cd"] is None:
            raise ValueError(f"body {b.name}: windLoad['cd'] is required")
        self.wind.setup()
        cd = np.broadcast_to(np.asarray(cfg["cd"], float).ravel(), (3,)).astype(float)
        self.rho_air = float(self.wind.rho if cfg["rho"] is None else cfg["rho"])
        self.dry = str(cfg["dry"]).lower()
        if self.dry not in ("instantaneous", "mean"):
            raise ValueError("windLoad['dry'] must be 'instantaneous' or 'mean'")
        self.side = str(cfg["side"]).lower()
        if self.side not in ("upstream", "both"):
            raise ValueError("windLoad['side'] must be 'upstream' or 'both'")
        self.relative = bool(cfg["relative"])
        center, norm, area = body_panels(b, cfg["mesh"])
        keep = area > 0
        self.r, self.n, Aproj = merge_panels(center[keep], norm[keep], area[keep], cfg["max_panels"])
        self.CdA = 0.5 * self.rho_air * cd[None, :] * Aproj
        simu = model.simu
        self.g, self.rampTime = simu.gravity, simu.rampTime
        wv = model.waves_list[0]
        self.kind, self.wave, self.current = morison_wave_constants(wv)
        if self.dry == "instantaneous" and self.kind not in ("noWave", "regular", "irregular", "fullDir"):
            raise NotImplementedError(f"windLoad dry='instantaneous': wave type {wv.type!r} not supported; "
                                      "use dry='mean'")

    def _kin(self, ctx):
        kin = ctx.kin
        return kin.R[self.bi], np.asarray(kin.r[self.bi], float), np.asarray(kin.v[self.bi], float), \
            np.asarray(kin.w[self.bi], float)

    def surface(self, t, p):
        """Incident-wave elevation at the panel positions (0 for dry='mean' or no waves)."""
        if self.dry == "mean" or self.kind == "noWave":
            return np.zeros(p.shape[0])
        from .advanced import fluid_kinematics
        q = p.copy(); q[:, 2] = 0.0
        _, _, eta = fluid_kinematics(q, t, self.kind, self.wave, (0.0, 0.0, 0.0, 3), self.g, self.rampTime,
                                     ref=p.mean(0))
        return eta

    def compute(self, ctx):
        from .advanced import panel_drag_force
        R, rc, v, w = self._kin(ctx)
        p = self.r @ R.T + rc[None, :]
        dry = p[:, 2] > self.surface(ctx.t, p)
        rf = ramp(ctx.t, self.rampTime) if self.wind.ramp else 1.0
        u = self.wind.velocity(p, ctx.t, rf)
        if self.relative:
            F6, _ = panel_drag_force(R, rc, v, w, self.r, self.CdA, u, dry, "relative",
                                     self.n if self.side == "upstream" else None)
        else:
            z3 = np.zeros(3)
            F6, _ = panel_drag_force(R, rc, z3, z3, self.r, self.CdA, u, dry, "relative",
                                     self.n if self.side == "upstream" else None)
        return F6, dry

    def forces(self, model, ctx):
        F6, _ = self.compute(ctx)
        return [(self.bi, "ext", F6)]

    def outputs(self, model, ctx):
        F6, dry = self.compute(ctx)
        p = f"body{self.bi + 1}_"
        return {p + "forceWind": F6.copy(), p + "dryPanelsWind": int(np.count_nonzero(dry))}
