"""Tension-only tendon PTOs between two bodies (pywecsim extension).

A *tendon PTO* is a line (stiffness ``k_t``, tension only) between a fairlead on one body and a
padeye on another, in series with a power take-off on the fairlead body: a sheave whose payout
``s`` (= r_sheave * theta) is resisted by a spring, a damper, end stops, friction and the
sheave/chain inertia.  This is the drivetrain of the Oscilla Power Triton (three tendons between
a surface float and a reaction ring) and of many tethered point absorbers.

Equations (per tendon ``j``)::

    T      = k_t * max(d - L0 - s, 0)                       (tendon, d = fairlead-padeye distance)
    T      = F0 + k s + F_d(s') + F_f(s') + F_e(s) + m s''  (sheave force balance)
    F_f(v) = c_v v + F_c tanh(v / v_eps)                    (viscous + regularised Coulomb friction)
    F_e(s) = k_e (max(s - x0, 0) - max(-s - x0, 0))        (symmetric linear end stops)

``F0`` is the still-water tension (spring preload); ``L0`` follows from it.  The payout ``s`` is
a continuous plugin state.  The dissipative laws are combined and inverted by table,
``s' = (F_d + F_f)^-1 (T - F0 - k s - F_e(s) - m a)``, where ``a`` is the payout acceleration
estimated by a backward difference of ``s'`` over the previous major time step
(``inertia_scheme='explicit'``, the default).  That explicit treatment of the (small) sheave
inertia is stable and accurate when the inertial time constant ``m / c`` (``c`` = slope of the
dissipative law) is much shorter than the time step; :class:`TendonPTOPlugin` warns when
``m / (c0 dt) > 0.2`` at v = 0, but a shear-thinning damper can violate the condition at high
payout rates and the step then diverges.  ``inertia_scheme='implicit'`` uses
``m (s' - s'_prev) / dt`` (backward Euler in the payout rate, ``s'_prev`` from the previous major
step, one update per step) and inverts ``F_d + F_f + (m/dt) v`` instead.  That removes the
inertia/damping time-step limit ``m/c``, but it is *not* unconditionally stable: the payout ``s``
and with it the tendon and spring stiffness ``K = k_t + k`` are still integrated explicitly by the
solver, so the tendon/sheave relaxation needs ``dt K / (c + m/dt) < 2.78`` for RK4 (``c`` = slope
of the dissipative law at the operating rate; with ``m = 0`` this is the limit of the massless
model, and a mass relaxes it).  A slack tendon (T = 0) lets the
spring reel the sheave in through the damper.  The tendon forces are applied at the actual
attachment points as external wrenches on both bodies, so every rigid-body mode drives the PTOs.

Outputs (``output.bodies[b_top].<prefix>...``; with the default prefix ``body1_`` they appear as
``tendonTension`` etc. on the top body): ``tendonTension``, ``ptoPayout``, ``ptoVelocity``,
``damperForce``, ``frictionForce``, ``inertiaForce``, ``endstopForce``, ``tendonLength`` (one
column per tendon).  Absorbed power is ``damperForce * ptoVelocity``; friction dissipates
``frictionForce * ptoVelocity`` in addition.

:func:`identify_friction_inertia` identifies ``(offset, m, c_v, F_c, v_eps)`` from a measured
force balance (tendon load cell minus spring, damper and end-stop load cells against payout rate
and acceleration).  That identification uses no hydrodynamics, so it can be used without tuning
the model to its validation channels.
"""
from __future__ import annotations

import warnings

import numpy as np

from wecsim.core.solver import ForcePlugin

__all__ = ["carreau", "power_law", "TableInverse", "damper_pair", "endstop_force", "coulomb",
           "friction_force", "TendonPTOPlugin", "identify_friction_inertia"]


# ------------------------------------------------------------------------------ laws
def carreau(v, c0, vc, n):
    """Shear-thinning damper: slope ``c0`` at small |v|, ~|v|^n above v ~ ``vc``."""
    return c0 * v * (1 + (np.abs(v) / vc) ** 2) ** ((n - 1) / 2)


def power_law(v, C, n):
    """F = C sign(v) |v|^n."""
    return C * np.sign(v) * np.abs(v) ** n


def coulomb(v, Fc, v_eps):
    """Regularised Coulomb friction F_c tanh(v / v_eps)."""
    if Fc == 0.0:
        return np.zeros_like(np.asarray(v, float))
    return Fc * np.tanh(np.asarray(v, float) / v_eps)


def friction_force(v, Fc=0.0, c_v=0.0, v_eps=0.005):
    """Viscous + regularised Coulomb friction c_v v + F_c tanh(v / v_eps)."""
    return c_v * np.asarray(v, float) + coulomb(v, Fc, v_eps)


class TableInverse:
    """v = F^-1(force) for an odd, strictly increasing law F(v) (table interpolation, linear
    extrapolation beyond ``vmax``)."""

    def __init__(self, law, vmax=5.0, vsmall=0.05):
        v = np.concatenate([np.linspace(0, vsmall, 400), np.geomspace(vsmall * 1.002, vmax, 1200)])
        F = np.asarray(law(v), float)
        if np.any(np.diff(F) <= 0):
            raise ValueError("TableInverse: the law must be strictly increasing for v >= 0")
        self.F, self.v = F, v
        self.slope_end = (v[-1] - v[-2]) / (F[-1] - F[-2])

    def __call__(self, F):
        a = np.abs(F)
        v = np.interp(a, self.F, self.v)
        over = a > self.F[-1]
        if np.any(over):
            v = np.where(over, self.v[-1] + (a - self.F[-1]) * self.slope_end, v)
        return np.sign(F) * v


def damper_pair(kind, **par):
    """(F(v), v(F)) for a damper law: ``linear`` (c), ``carreau`` (c0, vc, n), ``power`` (C, n)."""
    if kind == "linear":
        c = float(par["c"])
        return (lambda v: c * v), (lambda F: F / c)
    if kind == "carreau":
        c0, vc, n = float(par["c0"]), float(par["vc"]), float(par["n"])
        law = lambda v: carreau(v, c0, vc, n)  # noqa: E731
        return law, TableInverse(law)
    if kind == "power":
        C, n = float(par["C"]), float(par["n"])
        return (lambda v: power_law(v, C, n)), (lambda F: np.sign(F) * (np.abs(F) / C) ** (1.0 / n))
    raise ValueError(f"unknown damper law {kind!r} (linear, carreau, power)")


def endstop_force(s, k, x0):
    """Symmetric linear end stops at |s| = x0."""
    return k * (np.clip(s - x0, 0, None) - np.clip(-s - x0, 0, None))


def _slope0(law, h=1e-6):
    return float(law(h) - law(-h)) / (2 * h)


# ------------------------------------------------------------------------------ plugin
def _cross(a, b):
    """Row-wise cross product of (n, 3) arrays (faster than np.cross for small n)."""
    return np.column_stack([a[:, 1] * b[:, 2] - a[:, 2] * b[:, 1], a[:, 2] * b[:, 0] - a[:, 0] * b[:, 2],
                            a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]])


def _per_tendon(x, n, name):
    a = np.asarray(x, float).ravel()
    if a.size == 1:
        return np.full(n, float(a[0]))
    if a.size != n:
        raise ValueError(f"{name}: expected a scalar or {n} values, got {a.size}")
    return a.copy()


class TendonPTOPlugin(ForcePlugin):
    """N tension-only tendons from body ``b_top`` (fairleads) to body ``b_bot`` (padeyes), each in
    series with a PTO on the top body (see the module docstring for the equations).

    Parameters
    ----------
    fairlead, padeye : (N, 3) world points at the initial pose (converted to body-fixed offsets
        from each body's CoG in ``setup``; the initial pose must be the BEM/body reference pose).
    F0 : (N,) still-water tendon tensions = spring preloads [N].
    k : (N,) spring stiffness at the tendon [N/m].
    k_t : tendon axial stiffness [N/m] (scalar or (N,)).
    dampers : list of N ``(F(v), v(F))`` pairs (:func:`damper_pair`).
    endstop_k, endstop_x0 : end-stop stiffness [N/m] and free payout [m] (scalar or (N,)).
    friction : None or dict with ``Fc`` [N], ``c_v`` [N s/m], ``v_eps`` [m/s] (scalars or (N,)).
    inertia : effective sheave/chain mass at the tendon [kg] (scalar or (N,)); 0 = massless PTO.
    inertia_scheme : ``"explicit"`` (lagged acceleration, default) or ``"implicit"`` (backward Euler
        in the payout rate; no m/c limit, but the stiffness limit dt K/(c + m/dt) < 2.78 remains).
    b_top, b_bot : 0-based body indices; ``prefix`` : output-name prefix.
    """

    def __init__(self, fairlead, padeye, F0, k, k_t, dampers, endstop_k=0.0, endstop_x0=1e9,
                 friction=None, inertia=0.0, b_top=0, b_bot=1, prefix="body1_", inertia_scheme="explicit"):
        self.Pf0 = np.atleast_2d(np.asarray(fairlead, float))
        self.Pr0 = np.atleast_2d(np.asarray(padeye, float))
        self.n = n = self.Pf0.shape[0]
        if self.Pr0.shape != self.Pf0.shape:
            raise ValueError("fairlead and padeye must have the same shape (N, 3)")
        if len(dampers) != n:
            raise ValueError(f"need {n} damper laws, got {len(dampers)}")
        self.n_states = n
        self.F0 = _per_tendon(F0, n, "F0")
        self.k = _per_tendon(k, n, "k")
        self.kt = _per_tendon(k_t, n, "k_t")
        self.Fd = [d[0] for d in dampers]
        self.k_es = _per_tendon(endstop_k, n, "endstop_k")
        self.x0_es = _per_tendon(endstop_x0, n, "endstop_x0")
        fr = dict(Fc=0.0, c_v=0.0, v_eps=0.005)
        fr.update(friction or {})
        self.Fc = _per_tendon(fr["Fc"], n, "friction Fc")
        self.cv = _per_tendon(fr["c_v"], n, "friction c_v")
        self.veps = _per_tendon(fr["v_eps"], n, "friction v_eps")
        if np.any(self.Fc < 0) or np.any(self.cv < 0) or np.any(self.veps <= 0):
            raise ValueError("friction needs Fc >= 0, c_v >= 0 and v_eps > 0")
        self.m = _per_tendon(inertia, n, "inertia")
        if np.any(self.m < 0):
            raise ValueError("inertia must be >= 0")
        if inertia_scheme not in ("explicit", "implicit"):
            raise ValueError("inertia_scheme must be 'explicit' or 'implicit'")
        self.inertia_scheme = inertia_scheme
        self._laws = []
        # combined dissipative law (damper + friction) and its inverse
        self.inv = []
        for j, (Fd, inv) in enumerate(dampers):
            if self.Fc[j] == 0.0 and self.cv[j] == 0.0:
                self.inv.append(inv)
                self._laws.append(Fd)
            else:
                law = (lambda v, _F=Fd, _j=j: _F(v) + friction_force(v, self.Fc[_j], self.cv[_j], self.veps[_j]))
                self.inv.append(TableInverse(law, vsmall=max(0.05, 20 * self.veps[j])))
                self._laws.append(law)
        self._vprev = np.zeros(n)
        self._vcur = np.zeros(n)
        self._mdt = np.zeros(n)
        self.b_top, self.b_bot, self.prefix = b_top, b_bot, prefix
        self._acc = np.zeros(n)
        self._last = None          # (t, sdot) at the previous major step

    @property
    def has_friction(self):
        return bool(np.any(self.Fc > 0) or np.any(self.cv > 0))

    def setup(self, model):
        def cg(bi):
            return np.asarray(model.bodies[bi].centerGravity, float).ravel()
        self.rf = self.Pf0 - cg(self.b_top)
        self.rr = self.Pr0 - cg(self.b_bot)
        d0 = np.linalg.norm(self.Pf0 - self.Pr0, axis=1)
        self.L0 = d0 - self.F0 / self.kt
        W = np.zeros((2, 6))
        for j in range(self.n):
            u = (self.Pf0[j] - self.Pr0[j]) / d0[j]
            Ff = -self.F0[j] * u
            W[0, :3] += Ff
            W[0, 3:] += np.cross(self.rf[j], Ff)
            W[1, :3] -= Ff
            W[1, 3:] += np.cross(self.rr[j], -Ff)
        self.static_tendon_wrench = W            # rows: (top, bottom) body, still-water tensions
        self._acc = np.zeros(self.n)
        self._last = None
        self._cache_key = None
        self._vprev = np.zeros(self.n)
        self._vcur = np.zeros(self.n)
        dt = float(getattr(model.simu, "dt", 0.0) or 0.0)
        if self.inertia_scheme == "implicit" and np.any(self.m > 0):
            if dt <= 0:
                raise ValueError("inertia_scheme='implicit' needs simu.dt > 0")
            self._mdt = self.m / dt
            for j in range(self.n):
                if self.m[j] > 0:
                    law = (lambda v, _L=self._laws[j], _c=self._mdt[j]: _L(v) + _c * v)
                    vs = max(0.05, 20 * self.veps[j]) if self.Fc[j] > 0 else 0.05
                    self.inv[j] = TableInverse(law, vsmall=vs)
        elif dt > 0 and np.any(self.m > 0):
            for j in range(self.n):
                c0 = _slope0(self.Fd[j]) + self.cv[j] + (self.Fc[j] / self.veps[j])
                if self.m[j] / (c0 * dt) > 0.2:
                    warnings.warn(f"TendonPTOPlugin: tendon {j} inertia m/(c0 dt) = {self.m[j] / (c0 * dt):.2f} > 0.2; "
                                  "the explicit inertia treatment may be inaccurate (reduce dt)")

    def initial_states(self, model):
        return np.zeros(self.n)

    def _eval(self, model, ctx):
        # cached per context: the solver asks for forces and state derivatives of the same state
        x = getattr(ctx, "x", None)
        key = None if x is None else (ctx.t, np.asarray(x).tobytes())
        if key is not None and getattr(self, "_cache_key", None) == key:
            return self._cache_val
        kin = ctx.kin
        s = np.asarray(ctx.plugin_states(self), float)
        Rt, Rb = kin.R[self.b_top], kin.R[self.b_bot]
        rf = self.rf @ Rt.T                       # (n, 3) world offsets
        rr = self.rr @ Rb.T
        dv = (kin.r[self.b_top] + rf) - (kin.r[self.b_bot] + rr)
        d = np.sqrt(np.einsum("ij,ij->i", dv, dv))
        u = dv / d[:, None]
        e = d - self.L0 - s
        T = np.where(e > 0, self.kt * e, 0.0)
        if self.inertia_scheme == "implicit":
            Fnet = T - self.F0 - self.k * s - endstop_force(s, self.k_es, self.x0_es) + self._mdt * self._vprev
        else:
            Fnet = T - self.F0 - self.k * s - endstop_force(s, self.k_es, self.x0_es) - self.m * self._acc
        sdot = np.array([self.inv[j](Fnet[j]) for j in range(self.n)], float)
        Ff = -T[:, None] * u                      # force on the top body at each fairlead
        W = np.zeros((2, 6))
        W[0, :3] = Ff.sum(0)
        W[0, 3:] = _cross(rf, Ff).sum(0)
        W[1, :3] = -W[0, :3]
        W[1, 3:] = _cross(rr, -Ff).sum(0)
        val = (W, T, s, sdot, d)
        self._cache_key, self._cache_val = key, val
        return val

    def major_update(self, model, ctx):
        if not np.any(self.m > 0):
            return
        if self.inertia_scheme == "implicit":
            # one backward-Euler update per step: during step n the stages use v_prev = v_(n-1),
            # so the stage at the start of the step reproduces v_n exactly
            self._vprev = self._vcur.copy()
            self._cache_key = None
            v = self._eval(model, ctx)[3]
            self._acc = (v - self._vprev) * self._mdt / np.where(self.m > 0, self.m, 1.0)
            self._vcur = v.copy()
            self._last = (ctx.t, v.copy())
            return
        sdot = self._eval(model, ctx)[3]
        if self._last is not None and ctx.t > self._last[0]:
            self._acc = (sdot - self._last[1]) / (ctx.t - self._last[0])
            self._cache_key = None
        self._last = (ctx.t, sdot.copy())

    def forces(self, model, ctx):
        W, *_ = self._eval(model, ctx)
        return [(self.b_top, "ext", W[0]), (self.b_bot, "ext", W[1])]

    def state_derivative(self, model, ctx, xs):
        return self._eval(model, ctx)[3]

    def outputs(self, model, ctx):
        W, T, s, sdot, d = self._eval(model, ctx)
        Fd = np.array([self.Fd[j](sdot[j]) for j in range(self.n)])
        Ff = np.array([friction_force(sdot[j], self.Fc[j], self.cv[j], self.veps[j]) for j in range(self.n)])
        Fe = np.array([endstop_force(s[j], self.k_es[j], self.x0_es[j]) for j in range(self.n)])
        p = self.prefix
        return {p + "tendonTension": T.copy(), p + "ptoPayout": s.copy(), p + "ptoVelocity": sdot.copy(),
                p + "damperForce": Fd, p + "frictionForce": Ff, p + "inertiaForce": self.m * self._acc,
                p + "endstopForce": Fe, p + "tendonLength": d.copy()}


# ------------------------------------------------------------------------------ identification
def identify_friction_inertia(residual, v, a, v_eps_grid=(0.001, 0.002, 0.005, 0.01, 0.02), fit_offset=True,
                              fit_inertia=True, nonnegative=True):
    """Identify ``residual ~ offset + m a + c_v v + F_c tanh(v / v_eps)`` by (bounded) linear least
    squares for each ``v_eps`` of the grid and keep the best.

    ``residual`` is the measured sheave force balance F_tether - F_spring - F_damper - F_endstop
    [N], ``v`` the payout rate [m/s] and ``a`` the payout acceleration [m/s^2] (all 1-D, same
    length).  With ``nonnegative`` the physical parameters m, c_v, F_c are constrained >= 0.
    Returns a dict with the parameters, the residual RMS before (about the mean) and after, and
    the per-term RMS contributions.
    """
    from scipy.optimize import lsq_linear
    r = np.asarray(residual, float).ravel()
    v = np.asarray(v, float).ravel()
    a = np.asarray(a, float).ravel()
    ok = np.isfinite(r) & np.isfinite(v) & np.isfinite(a)
    r, v, a = r[ok], v[ok], a[ok]
    rms0 = float(np.std(r))
    best = None
    for ve in v_eps_grid:
        cols, names = [], []
        if fit_offset:
            cols.append(np.ones_like(v)); names.append("offset")
        if fit_inertia:
            cols.append(a); names.append("m")
        cols += [v, np.tanh(v / ve)]
        names += ["c_v", "Fc"]
        X = np.column_stack(cols)
        lo = np.array([-np.inf if (nm == "offset" or not nonnegative) else 0.0 for nm in names])
        sol = lsq_linear(X, r, bounds=(lo, np.full(len(names), np.inf)))
        e = r - X @ sol.x
        rms = float(np.sqrt(np.mean(e ** 2)))
        if best is None or rms < best["rms"]:
            p = dict(zip(names, map(float, sol.x)))
            best = dict(offset=p.get("offset", 0.0), m=p.get("m", 0.0), c_v=p["c_v"], Fc=p["Fc"], v_eps=float(ve),
                        rms=rms, rms_before=rms0,
                        rms_about_offset=float(np.std(r - p.get("offset", 0.0))),
                        contrib=dict(inertia=float(np.std(p.get("m", 0.0) * a)), viscous=float(np.std(p["c_v"] * v)),
                                     coulomb=float(np.std(p["Fc"] * np.tanh(v / ve)))),
                        n=int(r.size))
    best["explained"] = float(1.0 - best["rms"] ** 2 / max(rms0 ** 2, 1e-300))
    return best
