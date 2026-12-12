"""MOST turbine controllers (``MOST_Lib / Wind turbine / Aerodynamics + Control / Control``).

Simulink timing reproduced (fixed-step ode4, see ``docs/simulink_spec.md`` §0):

* State-space / transfer-function / integrator blocks -> continuous plugin states.
  Limited integrators: derivative zeroed while saturated and pushing outward, state clamped at
  major steps (Simulink fixed-step semantics).
* ``Memory`` and inherited-sample-time ``Unit Delay`` blocks: the output at the major step t_n is
  the input latched at t_{n-1} and is held through the RK stages of the step t_n -> t_{n+1}.
* continuous ``Rate Limiter``: ``y = y_p + clip((u - y_p)/(t - t_p), -R, R)(t - t_p)`` with
  ``(y_p, t_p)`` the output/time of the last major step; the very first output is the input
  (the block's InitialCondition is not used in continuous mode).
* ``IC`` block: outputs its value at the first major step only.
"""
from __future__ import annotations

import math

import numpy as np

__all__ = ["BaselineController", "ROSCOController", "RateLimiter"]


def _lin1(xg, yg, x):
    """Simulink 1-D lookup: linear interpolation, linear extrapolation."""
    xg = np.asarray(xg, float).ravel(); yg = np.asarray(yg, float).ravel()
    n = xg.size
    if n == 1:
        return float(yg[0])
    i = int(np.searchsorted(xg, x, side="right") - 1)
    i = min(max(i, 0), n - 2)
    return float(yg[i] + (x - xg[i]) * (yg[i + 1] - yg[i]) / (xg[i + 1] - xg[i]))


def _sat(u, lo, hi):
    return min(max(u, lo), hi)


class RateLimiter:
    """Continuous-time Simulink Rate Limiter."""

    def __init__(self, rising, falling):
        self.R, self.F = float(rising), float(falling)
        self.yp = None
        self.tp = None

    def __call__(self, t, u):
        if self.yp is None:
            return u
        dt = t - self.tp
        if dt <= 0:
            return self.yp
        rate = (u - self.yp) / dt
        if rate > self.R:
            return self.yp + self.R * dt
        if rate < self.F:
            return self.yp + self.F * dt
        return u

    def update(self, t, y):
        self.yp, self.tp = y, t


def _ss(S):
    A = np.asarray(S["A"], float).reshape(2, 2)
    B = np.asarray(S["B"], float).reshape(2)
    C = np.asarray(S["C"], float).reshape(2)
    D = float(np.asarray(S["D"], float).ravel()[0])
    return A, B, C, D


class _Base:
    n_states = 0

    def setup(self, model, plugin):
        self.plugin = plugin
        self.t0 = float(getattr(model.simu, "startTime", 0.0))
        self.dt = float(model.simu.dt)


# ------------------------------------------------------------------------------------------------
class BaselineController(_Base):
    """``Control / Baseline``: generator-speed filter, torque look-up with rate limit, gain-scheduled
    PI pitch controller (``KP·e/(dP/dθ) + KI·∫e/(dP/dθ)``, ``dP/dθ = c1 θ² + c2 θ + c3`` evaluated
    at the previous pitch through a Memory block), pitch saturation [0, π/2] and rate limit."""

    n_states = 3                    # omega filter (2) + limited integrator (1)

    def __init__(self, wt, simu):
        B = wt.Baseline
        self.B = B
        self.A, self.Bv, self.C, self.D = _ss(B["omegaFilter"])
        self.omega0 = float(wt.omega0)
        self.theta0 = float(wt.bladepitch0)
        self.rlT = RateLimiter(B["torqueMaxRate"], -float(B["torqueMaxRate"]))
        self.rlP = RateLimiter(B["thetaMaxRate"], -float(B["thetaMaxRate"]))
        self.mem = self.theta0              # Memory2 (IC bladepitch0)
        self._pending = None
        self.og = np.asarray(B["omega_gen"], float).ravel()
        self.cg = np.asarray(B["Cgen"], float).ravel()

    def initial_states(self):
        return np.array([0.0, self.omega0 / self.C[1], 0.0])

    def outputs(self, t, major, xs, omega, hubw, nac_xdot):
        B = self.B
        wf = float(self.C @ xs[:2] + self.D * omega)
        T = self.rlT(t, _lin1(self.og, self.cg, wf))
        e = wf - float(B["omegaMax"])
        integ = xs[2]
        m = self.mem
        den = float(B["c3"]) + (float(B["c2"]) * m + float(B["c1"]) * m * m)
        th_cmd = _sat(float(B["KP"]) * e / den + float(B["KI"]) * integ / den, 0.0, math.pi / 2)
        th = self.rlP(t, th_cmd)
        return dict(genTorque=T, pitch=th, omega_f=wf, err=e)

    def latch(self, ctx, e):
        u = e["ctrl"]
        self.rlT.update(ctx.t, u["genTorque"])
        self.rlP.update(ctx.t, u["pitch"])
        self._pending = u["pitch"]

    def commit(self, ctx):
        if self._pending is not None:
            self.mem = self._pending
            self._pending = None
        sl = self.plugin.state_slice
        if sl is not None and ctx.x[sl][2] < 0:            # Integrator Limited1 (lower limit 0)
            ctx.x[sl.start + 2] = 0.0

    def derivative(self, t, xs, e):
        d = np.zeros(3)
        d[:2] = self.A @ xs[:2] + self.Bv * e["omega"]
        u = e["ctrl"]["err"]
        d[2] = 0.0 if (xs[2] <= 0.0 and u < 0) else u
        return d


# ------------------------------------------------------------------------------------------------
class ROSCOController(_Base):
    """``Control / ROSCO``: filtered speed/wind, set-point smoothing, TSR-tracking PI torque control,
    gain-scheduled PI pitch control with minimum-pitch (peak shaving) saturation and floating
    feedback ``KV·NacXdot`` (filtered by ``1/(A s² + B s + 1)``)."""

    n_states = 8   # omega filter 2, wind filter 2, SPS 1, pitch(NacXdot) filter 2, torque integrator 1

    def __init__(self, wt, simu):
        R = wt.ROSCO
        self.R = R
        self.Ao, self.Bo, self.Co, self.Do = _ss(R["omegaFilter"])
        self.Aw, self.Bw, self.Cw, self.Dw = _ss(R["windFilter"])
        self.sps_A = float(np.asarray(R["SPSFilter"]["A"]).ravel()[0])
        self.pf_A = float(np.asarray(R["pitchFilter"]["A"]).ravel()[0])
        self.pf_B = float(np.asarray(R["pitchFilter"]["B"]).ravel()[0])
        self.theta0 = float(wt.bladepitch0)
        self.T0 = float(wt.GenTorque0)
        self.rlT = RateLimiter(R["torqueMaxRate"], -float(R["torqueMaxRate"]))
        self.rlP = RateLimiter(R["thetaMaxRate"], -float(R["thetaMaxRate"]))
        self.ud_th = self.theta0       # Unit Delay (pitch), IC bladepitch0
        self.ud_I = 0.0                # Unit Delay of the discrete pitch integrator
        self._pending = None
        self._first = True
        f = lambda k: np.asarray(R[k], float).ravel()  # noqa: E731
        self.theta, self.KPt, self.KIt = f("theta"), f("KP_theta"), f("KI_theta")
        self.WS, self.MINP = f("WS"), f("MINBLADEPITCH")

    def initial_states(self):
        x = np.zeros(8)
        x[7] = self.T0                 # torque integrator IC = GenTorque0 (omega/wind filters start at 0)
        return x

    def outputs(self, t, major, xs, omega, hubw, nac_xdot):
        R = self.R
        omax, omin = float(R["omegaMax"]), float(R["omegaMin"])
        Tmax = float(R["torqueMax"])
        wf = float(self.Co @ xs[0:2] + self.Do * omega)
        wind_in = float(hubw[0])
        vf = float(self.Cw @ xs[2:4] + self.Dw * wind_in)
        Del = omax * xs[4]
        nac_f = xs[5]
        # torque control
        wref = _sat(float(R["TSR_opt"]) / float(R["Rtip"]) * vf, omin, omax) - (Del if Del > 0 else 0.0)
        errT = wref - wf
        if self._first and major:
            P = 0.0
        else:
            P = float(R["KP_tau"]) * errT
        Tcmd = _sat(P + _sat(xs[7], 0.0, Tmax), 0.0, Tmax)
        T = self.rlT(t, Tcmd)
        # pitch control
        wrefP = omax - (Del if Del < 0 else 0.0)
        eP = wrefP - wf
        th_m = self.ud_th
        KP = _sat(_lin1(self.theta, self.KPt, th_m), self.KPt[0], self.KPt[-1]) if self.KPt[0] <= self.KPt[-1] \
            else min(max(_lin1(self.theta, self.KPt, th_m), self.KPt[0]), self.KPt[-1])
        KI = min(max(_lin1(self.theta, self.KIt, th_m), self.KIt[0]), self.KIt[-1])
        thmin = _sat(_lin1(self.WS, self.MINP, vf), 0.0, math.radians(90))
        I = min(max(self.ud_I + self.dt * eP * KI, thmin), math.radians(90))
        thset = I + eP * KP + float(R["KV"]) * nac_f
        th = self.rlP(t, min(max(thset, thmin), math.radians(90)))
        sps_in = float(R["SPS_kb"]) / math.radians(30) * th - float(R["SPS_kt"]) / Tmax * (T - Tmax)
        return dict(genTorque=T, pitch=th, omega_f=wf, errT=errT, I=I, sps_in=sps_in, wind_in=wind_in,
                    nac_in=nac_xdot)

    def latch(self, ctx, e):
        u = e["ctrl"]
        self.rlT.update(ctx.t, u["genTorque"])
        self.rlP.update(ctx.t, u["pitch"])
        self._pending = (u["pitch"], u["I"])
        self._first = False

    def commit(self, ctx):
        if self._pending is not None:
            self.ud_th, self.ud_I = self._pending
            self._pending = None
        sl = self.plugin.state_slice
        if sl is not None:
            Tmax = float(self.R["torqueMax"])
            v = ctx.x[sl.start + 7]
            ctx.x[sl.start + 7] = min(max(v, 0.0), Tmax)

    def derivative(self, t, xs, e):
        R = self.R
        u = e["ctrl"]
        d = np.zeros(8)
        d[0:2] = self.Ao @ xs[0:2] + self.Bo * e["omega"]
        d[2:4] = self.Aw @ xs[2:4] + self.Bw * u["wind_in"]
        d[4] = (u["sps_in"] - xs[4]) / self.sps_A
        d[5] = xs[6]
        d[6] = (u["nac_in"] - self.pf_B * xs[6] - xs[5]) / self.pf_A
        uT = float(R["KI_tau"]) * u["errT"]
        Tmax = float(R["torqueMax"])
        if (xs[7] <= 0.0 and uT < 0) or (xs[7] >= Tmax and uT > 0):
            uT = 0.0
        d[7] = uT
        return d
