"""Building blocks shared by the Triton tank-test validations (``triton/`` 1:30, ``triton_wep/`` 1:20
and 1:50): linear wave propagation, tension-only tendon PTOs with a massless sheave, quasi-static
mooring legs with a line float, the static-balance correction, panel utilities and comparison
metrics.  Everything is geometry-agnostic; the device scripts supply the numbers.

Conventions: body indices are pywecsim's (0 = first body); attachment points are given in the
world frame of the initial pose and converted to body-fixed offsets from the CoG in ``setup``.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

_SRC = Path(__file__).resolve().parents[2] / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:       # this checkout's pywecsim (also under python -I)
    sys.path.insert(0, str(_SRC))

from wecsim.core.solver import ForcePlugin  # noqa: E402

G = 9.81


# ------------------------------------------------------------------------------ linear waves
def wavenumber(w, h, g=G):
    """Finite-depth wavenumber from w^2 = g k tanh(k h) (Newton, vectorised)."""
    w = np.atleast_1d(np.asarray(w, float))
    k = np.where(w > 0, w * w / g, 0.0)
    with np.errstate(over="ignore"):
        for _ in range(60):
            k = np.where(w > 0, k - (g * k * np.tanh(k * h) - w * w) /
                         (g * np.tanh(k * h) + g * k * h / np.cosh(k * h) ** 2 + 1e-30), 0.0)
    return k


def propagate(eta, dt, dx, h, fmax=2.5):
    """Propagate a record by ``dx`` (m, positive down-wave) with linear dispersion; components
    above ``fmax`` are dropped.  The record is treated as periodic.  Returns (eta(t) at the new
    position, frequencies, complex FFT amplitudes)."""
    n = eta.size
    E = np.fft.rfft(eta - eta.mean())
    f = np.fft.rfftfreq(n, dt)
    k = wavenumber(2 * np.pi * f, h)
    E2 = E * np.exp(-1j * k * dx)
    E2[f > fmax] = 0
    E2[0] = 0
    return np.fft.irfft(E2, n) + eta.mean(), f, E2


def welch_spectrum(x, dt, nseg=16, nperseg=None):
    from scipy.signal import welch
    n = len(x)
    return welch(x - np.mean(x), fs=1 / dt, nperseg=nperseg or max(256, n // nseg))


def spectral_stats(x, dt, fmin=0.15, fmax=2.0, nseg=16):
    f, S = welch_spectrum(x, dt, nseg=nseg)
    m = (f >= fmin) & (f <= fmax)
    m0 = np.trapezoid(S[m], f[m])
    m1 = np.trapezoid(S[m] * f[m], f[m])
    mm1 = np.trapezoid(S[m] / f[m], f[m])
    return dict(Hm0=float(4 * np.sqrt(m0)), Tp=float(1 / f[m][np.argmax(S[m])]),
                Te=float(mm1 / m0), Tm01=float(m0 / m1))


def write_spectrum_file(f, E, n, path, t_pre, fmin, fmax):
    """``spectrumImport`` file (f [Hz], S [m^2/Hz], phase [rad]) whose sum of cosines
    reproduces the record with rfft amplitudes ``E`` (``n`` samples), shifted so that the
    record's first sample falls at simulation time ``t_pre``."""
    df = f[1] - f[0]
    A = 2 * np.abs(E) / n
    ph = np.angle(E) - 2 * np.pi * f * t_pre
    m = (f >= fmin) & (f <= fmax)
    S = A[m] ** 2 / (2 * df)
    np.savetxt(path, np.column_stack([f[m], S, np.mod(ph[m], 2 * np.pi)]), fmt="%.10e")
    return Path(path)


# ------------------------------------------------------------------------------ PTO laws (core)
# The damper laws, their inverse and the tendon-PTO plugin live in ``wecsim.pto.tendon``; the
# names are re-exported here for the device scripts.
from wecsim.pto.tendon import (TableInverse, carreau, damper_pair, endstop_force,  # noqa: E402,F401
                               friction_force, identify_friction_inertia, power_law)


# ------------------------------------------------------------------------------ kinematics
def point_kin(kin, bi, r_body):
    """World position and velocity of a body-fixed point (r_body relative to the CG, body axes)."""
    R = kin.R[bi]
    rr = R @ r_body
    return kin.r[bi] + rr, kin.v[bi] + np.cross(kin.w[bi], rr), rr


def _cg(model, bi):
    return np.asarray(model.bodies[bi].centerGravity, float).ravel()


# ------------------------------------------------------------------------------ plugins
from wecsim.pto.tendon import TendonPTOPlugin  # noqa: E402,F401  (promoted to core)


class MooringLeg:
    """Quasi-static two-segment leg: fairlead -(upper line, k_u)- line float -(lower, k_l)- anchor.

    The line float is a vertical cylinder (volume ``buoy_V``, diameter ``buoy_D``, mass
    ``buoy_m``) whose buoyancy depends on its submergence; the lines are weightless and
    tension-only.  Solved in the vertical plane through the anchor and the fairlead.
    """

    def __init__(self, anchor, k_u, k_l, Lu, Ll, buoy_V, buoy_D, buoy_m, rho=1000.0, g=G, buoy_guess=None):
        self.N = np.asarray(anchor, float)
        self.k_u, self.k_l, self.Lu, self.Ll = k_u, k_l, Lu, Ll
        self.Ab = np.pi * buoy_D ** 2 / 4
        self.Hb = buoy_V / self.Ab
        self.W = buoy_m * g
        self.rg = rho * g
        self.buoy_guess = buoy_guess      # callable(hd) -> (horizontal distance from anchor, z rel. anchor)
        self.xb = None

    def _seg(self, a, b, L, k):
        dv = b - a
        dist = np.hypot(*dv)
        T = k * max(dist - L, 0.0)
        return T * dv / dist, T

    def _residual(self, xb, A):
        Fu, Tu = self._seg(xb, A, self.Lu, self.k_u)
        Fl, Tl = self._seg(xb, np.zeros(2), self.Ll, self.k_l)
        sub = np.clip(self.Hb / 2 - (xb[1] + self.N[2]), 0.0, self.Hb)
        B = self.rg * self.Ab * sub
        return Fu + Fl + np.array([0.0, B - self.W]), Tu

    def solve(self, P):
        """Force (3,) on the fairlead at world point P, the upper-line tension and the float."""
        h = P[:2] - self.N[:2]
        hd = np.linalg.norm(h)
        eh = h / hd
        A = np.array([hd, P[2] - self.N[2]])
        if self.xb is not None:
            x = self.xb
        elif self.buoy_guess is not None:
            x = np.asarray(self.buoy_guess(hd), float)
        else:
            x = np.array([0.6 * hd, -self.N[2]])
        for _ in range(60):
            r, _ = self._residual(x, A)
            J = np.zeros((2, 2))
            for i in range(2):
                dx = np.zeros(2); dx[i] = 1e-6
                J[:, i] = (self._residual(x + dx, A)[0] - r) / 1e-6
            try:
                step = np.linalg.solve(J, -r)
            except np.linalg.LinAlgError:
                break
            lam = min(1.0, 0.2 / max(np.abs(step).max(), 1e-12))
            x = x + lam * step
            if np.abs(r).max() < 1e-7:
                break
        self.xb = x
        Fu, Tu = self._seg(A, x, self.Lu, self.k_u)
        return np.array([Fu[0] * eh[0], Fu[0] * eh[1], Fu[1]]), Tu, x


def calibrate_leg(leg, fairlead, buoy, T0):
    """Set the unstretched lengths of ``leg`` so that, with the line float centred at world
    point ``buoy`` (on the waterline) and the fairlead at ``fairlead``, the upper line carries
    ``T0`` and the float is in horizontal balance."""
    N = leg.N
    eh = (fairlead[:2] - N[:2]) / np.linalg.norm(fairlead[:2] - N[:2])
    A = np.array([np.dot(fairlead[:2] - N[:2], eh), fairlead[2] - N[2]])
    Bp = np.array([np.dot(buoy[:2] - N[:2], eh), buoy[2] - N[2]])
    du = np.hypot(*(A - Bp))
    Fu = T0 * (A - Bp) / du
    dl = np.hypot(*Bp)
    el = -Bp / dl
    Tl = -Fu[0] / el[0]
    leg.Lu = du - T0 / leg.k_u
    leg.Ll = dl - Tl / leg.k_l
    return leg


def calibrate_leg_tension(leg, fairlead, T0, Lu_range=(0.5, 30.0)):
    """Keep the lower line length of ``leg`` and set the upper one so that the full quasi-static
    equilibrium (line float included) gives the upper-line tension ``T0`` with the fairlead at
    ``fairlead``.  Returns the leg (or raises ValueError if T0 is not attainable)."""
    from scipy.optimize import brentq

    def f(Lu):
        leg.Lu, leg.xb = Lu, None
        return leg.solve(np.asarray(fairlead, float))[1] - T0

    leg.Lu = brentq(f, *Lu_range, xtol=1e-6)
    leg.xb = None
    return leg


class QuasiStaticMooringPlugin(ForcePlugin):
    """Mooring legs on body ``bi``, solved quasi-statically at major steps and held (as MoorDyn).

    ``legs``: list of ``MooringLeg``; ``fairleads``: (n, 3) world points at the initial pose.
    """

    def __init__(self, legs, fairleads, bi=0, prefix="body1_"):
        self.legs = legs
        self.Pf0 = np.asarray(fairleads, float)
        self.bi, self.prefix = bi, prefix

    def setup(self, model):
        self.r = [p - _cg(model, self.bi) for p in self.Pf0]
        self.F = np.zeros(6)
        self.T = np.zeros(len(self.legs))
        self.update(model)
        self.static_wrench = self.F.copy()

    def update(self, model, ctx=None):
        F = np.zeros(6)
        T = np.zeros(len(self.legs))
        for i, leg in enumerate(self.legs):
            if ctx is None:
                P, rr = _cg(model, self.bi) + self.r[i], self.r[i]
            else:
                P, _, rr = point_kin(ctx.kin, self.bi, self.r[i])
            f, T[i], _ = leg.solve(P)
            F[:3] += f
            F[3:] += np.cross(rr, f)
        self.F, self.T = F, T

    def major_update(self, model, ctx):
        self.update(model, ctx=ctx)

    def forces(self, model, ctx):
        return [(self.bi, "ext", self.F)]

    def outputs(self, model, ctx):
        return {self.prefix + "mooringTension": self.T.copy()}


class StaticBalancePlugin(ForcePlugin):
    """Constant correction wrenches that make the initial (drawing) pose an equilibrium of the
    first two bodies under hydrostatics/gravity, the tendons' still-water tensions and the mooring."""

    def __init__(self, tendon, moor=None):
        self.tendon, self.moor = tendon, moor
        self.corr = np.zeros((2, 6))

    def setup(self, model):
        nb = np.array([self._rest0(model, i) for i in range(2)])   # applied as -rest by the solver
        W = -nb + self.tendon.static_tendon_wrench
        if self.moor is not None:
            W[self.moor.bi] += self.moor.static_wrench
        self.corr = -W

    @staticmethod
    def _rest0(model, i):
        """Static restoring wrench of body i at the initial pose: the linear model's netBuoy, or
        the mesh-integrated hydrostatics minus weight with ``nonlinearHydro``."""
        m = model.bm[i]
        if not getattr(m, "nonlinear", 0):
            return m.netBuoy
        from wecsim.core.advanced import nonlinear_buoyancy
        b = model.bodies[i]
        g = b.geometry
        return nonlinear_buoyancy(np.zeros(6), 0.0, np.asarray(g.center, float), np.asarray(g.norm, float),
                                  np.asarray(g.area, float).ravel(), model.simu.rho, model.simu.gravity,
                                  np.asarray(b.centerGravity, float).ravel(), float(getattr(m.hf, "mass", m.mass)))[0]

    def forces(self, model, ctx):
        return [(0, "ext", self.corr[0]), (1, "ext", self.corr[1])]


# ------------------------------------------------------------------------------ panels
def panel_normals_centers(panels):
    n = np.cross(panels[:, 2] - panels[:, 0], panels[:, 3] - panels[:, 1])
    area = 0.5 * np.linalg.norm(n, axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        n = n / np.linalg.norm(n, axis=1)[:, None]
    return n, panels.mean(axis=1), area


def panel_areas(panels):
    return panel_normals_centers(panels)[2]


def closed_volume(panels):
    """Volume of a closed panel surface (or of an open hull closed by the z = 0 plane)."""
    n, c, a = panel_normals_centers(panels)
    ok = np.isfinite(n).all(1)
    return float(np.sum(c[ok, 2] * n[ok, 2] * a[ok]))


def centroid(panels):
    """Centroid of the volume enclosed by a closed panel surface (or open hull + z = 0 lid)."""
    n, c, a = panel_normals_centers(panels)
    ok = np.isfinite(n).all(1)
    n, c, a = n[ok], c[ok], a[ok]
    V = np.sum(c[:, 2] * n[:, 2] * a)
    return np.array([np.sum(0.5 * c[:, i] ** 2 * n[:, i] * a) / V for i in range(3)])


def write_stl(panels, path, shift=(0.0, 0.0, 0.0), name="body"):
    """ASCII STL of the panels (quads split in two triangles), translated by ``shift``.  Written to
    a per-process temporary file and moved into place atomically, so parallel jobs that write the
    same (identical) STL never read a partly written file."""
    import os
    P = np.asarray(panels, float) + np.asarray(shift, float)
    tris = np.concatenate([P[:, [0, 1, 2]], P[:, [0, 2, 3]]])
    n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    ln = np.linalg.norm(n, axis=1)
    keep = ln > 1e-14
    tris, n = tris[keep], n[keep] / ln[keep, None]
    tmp = Path(f"{path}.{os.getpid()}.tmp")
    with open(tmp, "w") as f:
        f.write(f"solid {name}\n")
        for t, nn in zip(tris, n):
            f.write(f"facet normal {nn[0]:.6e} {nn[1]:.6e} {nn[2]:.6e}\n outer loop\n")
            for v in t:
                f.write(f"  vertex {v[0]:.6e} {v[1]:.6e} {v[2]:.6e}\n")
            f.write(" endloop\nendfacet\n")
        f.write(f"endsolid {name}\n")
    os.replace(tmp, path)
    return Path(path)


def to_mesh(panels, name):
    from wecsim.bem.mesh import mesh_from_panels
    return mesh_from_panels(panels, name=name)


# ------------------------------------------------------------------------------ metrics
def channel_metrics(meas, sim, dt=0.01, hp=None):
    """Std/mean/extremes/correlation of a simulated vs a measured series (means removed for the
    std and the correlation); ``hp`` [Hz] adds a wave-frequency / low-frequency split."""
    m, s = meas - meas.mean(), sim - sim.mean()
    out = dict(std_meas=float(m.std()), std_sim=float(s.std()), std_ratio=float(s.std() / m.std()),
               mean_meas=float(meas.mean()), mean_sim=float(sim.mean()),
               max_meas=float(meas.max()), max_sim=float(sim.max()), min_meas=float(meas.min()),
               min_sim=float(sim.min()), corr=float(np.corrcoef(m, s)[0, 1]))
    if hp:
        from scipy.signal import butter, sosfiltfilt
        sos = butter(4, hp, btype="highpass", fs=1 / dt, output="sos")
        mh, sh = sosfiltfilt(sos, m), sosfiltfilt(sos, s)
        out.update(std_meas_wf=float(mh.std()), std_sim_wf=float(sh.std()), corr_wf=float(np.corrcoef(mh, sh)[0, 1]),
                   std_meas_lf=float((m - mh).std()), std_sim_lf=float((s - sh).std()))
    return out


def events(mask, t, min_gap=0.2):
    """Number of contiguous events in a boolean series (gaps < min_gap merged)."""
    idx = np.nonzero(mask)[0]
    if idx.size == 0:
        return 0
    return int(1 + np.sum(np.diff(t[idx]) > min_gap))
