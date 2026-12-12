"""Shared pieces of the WEC-Sim_Applications/Load_Mitigating_Controls ports.

Both Simulink models (``CalcImpedance/WaveBot3Dof_ID.slx`` and
``ControlTests/WaveBot3Dof_Control.slx``) use a *modified* ``Floating (3DOF)`` constraint block
with an extra ``Actuation`` inport: a 3-vector demuxed into the force inputs of the Simscape
Planar Joint (``Px`` = surge force, ``Py`` = heave force, ``Rz`` = torque). The planar joint is
rotated 90 deg about X, so its ``Rz`` axis is the global ``-y`` axis: the physical pitch moment on
the body is ``-u3`` (this is why userDefinedFunctions.m logs ``-F_actuation(:,3)``). The block's
``Response`` outport is ``[position(6); velocity(6)]`` with pitch sign-corrected (``Gain -1``), i.e.
the WEC-Sim surge/heave/pitch motion of the joint (= CG here, constraint location = CG = 0).

In pywecsim the Floating (3DOF) constraint is the joint ``[P_x, P_z, R_y]``, so the actuation is
a plugin joint force ``f_gen = [u1, u2, -u3]`` on the constraint (``(constraint, 'joint', f)``).
"""
from __future__ import annotations

import numpy as np

from wecsim.core.solver import ForcePlugin


def _get(model, name):
    """Workspace variable of a loaded case (MCR ``LoadFile`` variables take precedence)."""
    for key in ("workspace", "namespace"):
        d = model.get(key) or {}
        if name in d:
            return d[name]
    raise KeyError(name)


class ConstraintActuation(ForcePlugin):
    """Base class: Simulink ``Actuation`` input ``u = [Fx, Fz, T_Rz]`` of the modified
    Floating (3DOF) constraint, applied as joint force ``[u1, u2, -u3]``.

    Subclasses implement :meth:`actuation` (continuous signal, evaluated at every solver stage)
    and optionally :meth:`major` (discrete updates at major steps, Simulink Memory timing).
    Every major step is logged in ``self.log`` (``time``, ``u`` = F_actuation, ``resp`` =
    constraint Response velocity [surge, heave, pitch]).
    """

    def __init__(self, constraint):
        self.constraint = constraint
        self.log = {"time": [], "u": [], "vel": []}

    def setup(self, model):
        self.j = next(j for j, (_, o) in enumerate(model.joint_owner) if o is self.constraint)
        self.joint = model.mbs.joints[self.j]
        if self.joint.nu != 3:
            raise ValueError("expected a Floating (3DOF) constraint")
        self.dt = float(model.simu.dt)

    def response(self, model, ctx):
        """Constraint 'Response' bus: position [x, z, theta_y], velocity [vx, vz, w_y]."""
        q, u = model._split(ctx.x)
        return q[self.joint.q_slice].copy(), u[self.joint.u_slice].copy()

    def actuation(self, model, ctx, pos, vel):
        raise NotImplementedError

    def major(self, model, ctx, pos, vel):
        pass

    def major_update(self, model, ctx):
        pos, vel = self.response(model, ctx)
        self.major(model, ctx, pos, vel)
        u = np.asarray(self.actuation(model, ctx, pos, vel), float)
        self.log["time"].append(ctx.t)
        self.log["u"].append(u)
        self.log["vel"].append(vel)

    def forces(self, model, ctx):
        pos, vel = self.response(model, ctx)
        u = np.asarray(self.actuation(model, ctx, pos, vel), float)
        yield (self.constraint, "joint", np.array([u[0], u[1], -u[2]]))

    def logged(self):
        return {k: np.asarray(v) for k, v in self.log.items()}


class MultisineActuation(ConstraintActuation):
    """WaveBot3Dof_ID.slx 'Subsystem': From Workspace(multisine) -> Gain(OpenLoopGains)
    -> Gain(FFEnable) -> PTO Force (also To Workspace 'F_actuation').

    From Workspace interpolates linearly (continuous signal)."""

    def __init__(self, constraint, multisine, gains, ff_enable=1.0):
        super().__init__(constraint)
        self.t_ms = np.asarray(multisine.time, float).ravel()
        v = np.asarray(multisine.signals["values"], float)
        self.v_ms = v if v.shape[0] == self.t_ms.size else v.T
        self.gain = np.asarray(gains, float).ravel() * float(ff_enable)

    def feedforward(self, t):
        tt = self.t_ms
        if t >= tt[-1]:   # 'Extrapolation' after the final data value
            i = tt.size - 2
        else:
            i = max(int(np.searchsorted(tt, t, side="right")) - 1, 0)
        a = (t - tt[i]) / (tt[i + 1] - tt[i])
        return self.gain * ((1 - a) * self.v_ms[i] + a * self.v_ms[i + 1])

    def actuation(self, model, ctx, pos, vel):
        return self.feedforward(ctx.t)


# ------------------------------------------------------------------------------------------
# CalcImpedance: MCR model factory, userDefinedFunctions.m, Identify_Impedance.m
# ------------------------------------------------------------------------------------------
def _field(o, name):
    if isinstance(o, dict):
        return o[name]
    return getattr(o, name)


def multisine_arrays(ms):
    """(time, values (N,3)) of a From Workspace 'structure with time' (scipy or MStruct)."""
    t = np.asarray(_field(ms, "time"), float).ravel()
    v = np.asarray(_field(_field(ms, "signals"), "values"), float)
    return t, (v if v.shape[0] == t.size else v.T)


def make_multisine_plugin(model):
    ms = _get(model, "multisine")

    class _MS:  # adapter so both scipy mat_struct and MStruct work
        pass
    t, v = multisine_arrays(ms)
    a = _MS(); a.time = t; a.signals = {"values": v}
    return [MultisineActuation(model["constraint"][0], a, _get(model, "OpenLoopGains"),
                               _get(model, "FFEnable"))]


def calc_impedance_model():
    """wecSimMCR model factory for CalcImpedance (top level -> picklable for wecSimPCT)."""
    import warnings

    from wecsim.io.matlab_input import load_wecsim_case
    from _common import app_dir
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = load_wecsim_case(app_dir("Load_Mitigating_Controls/CalcImpedance"))
    m["simu"].verbose = 0
    m["plugins"] = make_multisine_plugin
    return m


def calc_impedance_udf(imcr, mcr, output, model):
    """userDefinedFunctions.m of CalcImpedance: log [surge, heave, pitch] body velocity and the
    actuation force [F1, F2, -F3] (physical pitch moment) for case ``imcr``."""
    b = output["bodies"][0]
    t = np.asarray(b["time"], float).ravel()
    vel = np.asarray(b["velocity"], float)[:, [0, 2, 4]]
    p = make_multisine_plugin(model)[0]
    F = np.array([p.feedforward(tt) for tt in t])
    F[:, 2] *= -1.0
    return {"time": t, "vel": vel, "forces": F}


def amp_spectra_for_zcalc(data, time, rep_len):
    """ampSpectraForZcalc.m: detrend, fft/L along the last axis, one-sided bins 0..L/2."""
    data = data - data.mean(axis=-1, keepdims=True)
    L = data.shape[-1]
    spec = np.fft.fft(data, axis=-1) / L
    spec = spec[..., : L // 2 + 1]
    dt = np.mean(np.diff(time))
    freq = np.arange(0.0, 1.0 / dt / 2 + 1e-9, 1.0 / rep_len)
    return freq, spec


def identify_impedance(logs, t_start=200.0, t_out=500.0, f_min=0.015, f_max=1.5, T_rep=300.0):
    """Identify_Impedance.m: Z(w) = FORCE(w) / VEL(w) (least squares over the tests)."""
    t = logs[0]["time"]
    dt = np.mean(np.diff(t))
    i0, i1 = int(round(t_start / dt)) - 1, int(round(t_out / dt)) - 1   # MATLAB t_start/dt : t_out/dt-1
    force = np.stack([np.asarray(l["forces"])[i0:i1].T for l in logs], axis=1)   # (3, ntest, nt)
    vel = np.stack([np.asarray(l["vel"])[i0:i1].T for l in logs], axis=1)
    tvec = t[i0:i1]
    freq, FORCE = amp_spectra_for_zcalc(force, tvec, T_rep)
    _, VEL = amp_spectra_for_zcalc(vel, tvec, T_rep)
    k0 = int(np.argmin(np.abs(f_min - freq)))
    k1 = int(np.argmin(np.abs(f_max - freq)))
    f_vec = freq[k0:k1 + 1]
    Z = np.zeros((3, 3, f_vec.size), complex)
    for k in range(f_vec.size):
        Fk, Vk = FORCE[:, :, k0 + k], VEL[:, :, k0 + k]
        # MATLAB mrdivide FORCE/VEL: least-squares X with X*VEL = FORCE
        Z[:, :, k] = np.linalg.lstsq(Vk.T, Fk.T, rcond=None)[0].T
    return f_vec, Z


def bem_impedance(case, full=False):
    """Z_bem of Identify_Impedance.m on the BEM frequencies (surge, heave, pitch).

    ``full=True`` adds what the time-domain model also contains but the script omits: heave and
    pitch mooring stiffness, mooring and body linear damping."""
    from wecsim.bemio.h5io import read_bemio_h5
    simu, body = case["simu"], case["body"][0]
    h5 = body.h5File[0] if isinstance(body.h5File, (list, tuple)) else body.h5File
    hd = read_bemio_h5(str(case["dir"] / h5) if not str(h5).startswith("/") else h5, 1)
    w = np.asarray(hd.simulation_parameters.w, float).ravel()
    idx = [0, 2, 4]
    A = simu.rho * np.asarray(hd.hydro_coeffs.added_mass.all, float)[np.ix_(idx, idx)]
    B = simu.rho * w * np.asarray(hd.hydro_coeffs.radiation_damping.all, float)[np.ix_(idx, idx)]
    Khs = np.asarray(hd.hydro_coeffs.linear_restoring_stiffness, float)
    M = np.diag([body.mass, body.mass, np.ravel(body.inertia)[0]])
    K = np.diag([24000.0, simu.rho * simu.gravity * Khs[2, 2], simu.rho * simu.gravity * Khs[4, 4]])
    Badd = np.zeros((3, 3))
    if full:
        moor = case["mooring"][0]
        Km = np.asarray(moor.matrix["stiffness"], float)[np.ix_(idx, idx)]
        Bm = np.asarray(moor.matrix["damping"], float)[np.ix_(idx, idx)]
        K = K + Km - np.diag([24000.0, 0, 0])
        Badd = Bm + np.asarray(body.linearDamping, float)[np.ix_(idx, idx)]
    iw = 1j * w
    Z = iw * (M[:, :, None] + A) + B + Badd[:, :, None] + K[:, :, None] / iw
    return w, Z


# ------------------------------------------------------------------------------------------
# ControlTests: WaveBot3Dof_Control.slx 'Subsystem' (self-tuning load-mitigating PI controller)
# ------------------------------------------------------------------------------------------
def fminsearch(fun, x0, max_iter=10_000, max_fev=10_000, tol_x=1e-4, tol_f=1e-4):
    """MATLAB ``fminsearch`` (Lagarias Nelder-Mead, same initial simplex, steps and stopping
    rules as fminsearch.m). Returns (x, fval, n_fev)."""
    x0 = np.asarray(x0, float).ravel()
    n = x0.size
    eps = np.finfo(float).eps
    v = np.empty((n + 1, n))
    fv = np.empty(n + 1)
    v[0] = x0
    fv[0] = fun(x0)
    for j in range(n):
        y = x0.copy()
        y[j] = 1.05 * y[j] if y[j] != 0 else 0.00025
        v[j + 1] = y
        fv[j + 1] = fun(y)
    if np.all(np.isnan(fv)):
        # NaN cost everywhere (zero excitation estimate): fminsearch.m only shrinks towards x0
        # until MaxFunEvals and returns x0
        return x0.copy(), fv[0], max_fev

    def srt():
        o = np.argsort(np.where(np.isnan(fv), np.inf, fv), kind="stable")   # MATLAB sort: NaN last
        return v[o], fv[o]
    v, fv = srt()
    fev, it = n + 1, 1
    while fev < max_fev and it < max_iter:
        if (np.max(np.abs(fv[0] - fv[1:])) <= max(tol_f, 10 * np.spacing(fv[0]))
                and np.max(np.abs(v[1:] - v[0])) <= max(tol_x, 10 * np.spacing(np.max(v[0])))):
            break
        xbar = v[:n].mean(axis=0)
        xr = 2 * xbar - v[n]
        fxr = fun(xr); fev += 1
        shrink = False
        if fxr < fv[0]:
            xe = 3 * xbar - 2 * v[n]
            fxe = fun(xe); fev += 1
            if fxe < fxr:
                v[n], fv[n] = xe, fxe
            else:
                v[n], fv[n] = xr, fxr
        elif fxr < fv[n - 1]:
            v[n], fv[n] = xr, fxr
        elif fxr < fv[n]:
            xc = 1.5 * xbar - 0.5 * v[n]
            fxc = fun(xc); fev += 1
            if fxc <= fxr:
                v[n], fv[n] = xc, fxc
            else:
                shrink = True
        else:
            xcc = 0.5 * xbar + 0.5 * v[n]
            fxcc = fun(xcc); fev += 1
            if fxcc < fv[n]:
                v[n], fv[n] = xcc, fxcc
            else:
                shrink = True
        if shrink:
            for j in range(1, n + 1):
                v[j] = v[0] + 0.5 * (v[j] - v[0])
                fv[j] = fun(v[j])
            fev += n
        v, fv = srt()
        it += 1
    return v[0].copy(), fv[0], fev


def _gamma(x):
    from math import gamma
    return gamma(x)


class GainOptimizer:
    """chart_55 ``gainOptimizer`` (MATLAB Function1 in Subsystem/Autotuner), vectorized over
    frequency. Heave is a SISO PI controller, surge/pitch a diagonal 2x2 PI controller; the cost
    is ``W1*P_elec + W2.sum|F_PTO| + W3.Df`` (WaveBot_power)."""

    def __init__(self, ns):
        self.w = np.asarray(ns["w"], float).ravel()
        Zi = np.asarray(ns["Zi_frf_AT"], complex)
        self.Z_h = Zi[1, 1]                                    # (N,)
        self.Z_sp = np.moveaxis(Zi[np.ix_([0, 2], [0, 2])], 2, 0)  # (N,2,2)
        self.Kt_h, self.R_h, self.N_h = float(ns["Kt_h"]), float(ns["R_h"]), float(ns["gear_ratio_h"])
        self.Kt_sp = np.asarray(ns["Kt_sp"], float)
        self.R_sp = np.asarray(ns["R_sp"], float)
        self.N_sp = np.asarray(ns["gear_ratio_sp"], float)
        self.m, self.K, self.T = float(ns["m"]), float(ns["K"]), float(ns["T"])

    # -- WaveBot_power / WaveBot_powerH / WaveBot_powerSP ------------------------------------
    def _fatigue(self, TF):
        w = self.w
        m0 = np.trapezoid(np.abs(TF) ** 2, w, axis=-1)
        m2 = np.trapezoid(w ** 2 * np.abs(TF ** 2), w, axis=-1)
        with np.errstate(invalid="ignore", divide="ignore"):
            v_up = np.sqrt(m2 / m0) / (2 * np.pi)
        sigma = np.sqrt(m0 / w.size)
        return (v_up * self.T / self.K) * (2 * np.sqrt(2) * sigma) ** self.m * _gamma(self.m / 2 + 1)

    def power_h(self, x, Fe, W, guard=False):
        Kp, Ki = x
        C = Kp - 1j * Ki / self.w
        Om = Fe / (self.Z_h - C)
        Kt, R, N = self.Kt_h, self.R_h, self.N_h
        Ke = Kt * 2 / 3
        P_f = np.conj((Ke * N + (R / (N * Kt)) * C) * Om) * (C * Om / (N * Kt))
        CF = np.abs(C * Om)
        TF = Fe + C * Om
        Df = self._fatigue(TF)
        if guard and np.isnan(Df):
            Df = 0.0
        P = np.sum(P_f.real) * 3
        Loads = np.sum(CF)
        W2 = W[1]
        cost = (W2[0] * P + W2[1] * Loads + W2[2] * Df).real
        return cost, P, Loads, Df

    def power_sp(self, x, Fe, W, guard=False):
        Kps, Kis, Kpp, Kip = x
        w = self.w
        c1 = Kps - 1j * Kis / w
        c2 = Kpp - 1j * Kip / w
        Z = self.Z_sp
        a, b, c, d = Z[:, 0, 0] - c1, Z[:, 0, 1], Z[:, 1, 0], Z[:, 1, 1] - c2
        det = a * d - b * c
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):   # pole hits -> inf/NaN cost
            Om = np.stack([(d * Fe[0] - b * Fe[1]) / det, (-c * Fe[0] + a * Fe[1]) / det])   # (2,N)
            COm = np.stack([c1 * Om[0], c2 * Om[1]])
        Kt, R, N = self.Kt_sp, self.R_sp, self.N_sp
        Ke = Kt * 2 / 3
        NKt_inv = np.linalg.inv(N @ Kt)
        KeN = Ke @ N
        RNK = R @ NKt_inv
        A = KeN @ Om + RNK @ COm
        B = NKt_inv @ COm
        P_f = np.sum(np.conj(A) * B, axis=0)
        CF = np.abs(COm)
        TF = Fe + COm
        Df = self._fatigue(TF)
        if guard and np.any(np.isnan(Df)):
            Df = np.zeros(2)
        P = np.sum(P_f.real) * 3
        Loads = np.sum(CF, axis=1)
        W2 = np.asarray(W, float)[[0, 2]].copy()
        W2[1, 2] = -W2[1, 2]          # "to align with WS sign convention on pitch force"
        cost = (W2[0, 0] * P + W2[:, 1] @ Loads + W2[:, 2] @ Df).real
        return cost, P, Loads, Df

    def __call__(self, Fe, init_guess, W):
        """Fe: (N,3) complex excitation estimate. Returns optGains(6), nextInit(6), PTO_h,
        PTO_sp(2), Df_h, Df_sp(2) (cost evaluations as chart_55)."""
        W = np.asarray(W, float)
        Fe_h = Fe[:, 1]
        Fe_sp = Fe[:, [0, 2]].T
        opt = np.zeros(6)
        opt[[2, 3]] = fminsearch(lambda x: self.power_h(x, Fe_h, W)[0], [-1000.0, 500.0])[0]
        opt[[0, 1, 4, 5]] = fminsearch(lambda x: self.power_sp(x, Fe_sp, W)[0],
                                       np.asarray(init_guess, float)[[0, 1, 4, 5]])[0]
        _, Ph, PTO_h, Df_h = self.power_h(opt[[2, 3]], Fe_h, W, guard=True)
        _, Psp, PTO_sp, Df_sp = self.power_sp(opt[[0, 1, 4, 5]], Fe_sp, W, guard=True)
        self.last_power = (Ph, Psp)
        return opt, opt.copy(), PTO_h, PTO_sp, Df_h, Df_sp


def weight_transition(F_tot, F_des, objCase, threshPTO, threshDF, adaptSlope):
    """chart_80 ``weightTransition`` -> Weights, err, activePTO, activeDf."""
    W = np.array([[25.0, 0, 0]] * 3)
    err = np.zeros((3, 3))
    aP = np.zeros(3, bool)
    aD = np.zeros(3, bool)
    F_tot = np.real(np.asarray(F_tot, float)); F_des = np.real(np.asarray(F_des, float))
    if objCase in (2, 4):
        aP = F_des > threshPTO
        err[:, 1] = F_des - threshPTO
        W[:, 1] = adaptSlope[0] * aP * (F_des - threshPTO)
    if objCase in (3, 4):
        aD = F_tot > threshDF
        err[:, 2] = F_tot - threshDF
        W[:, 2] = adaptSlope[1] * aD * (F_tot - threshDF)
    return W, err, aP, aD


class LoadMitigatingController(ConstraintActuation):
    """WaveBot3Dof_Control.slx 'Subsystem' (actuation of the modified Floating (3DOF) block).

    * Selector [7 9 11] of the constraint Response -> V = [v_surge, v_heave, w_pitch]
    * 'Fpto': Discrete-Time Integrator (forward Euler, Ts = simu.dt) -> pos;
      MATLAB Function PI_D_Controller: ``Fdes = Kp.*V + Ki.*pos`` (gains = [Kp_s Ki_s Kp_h Ki_h
      Kp_p Ki_p]); Gain FBEnable; + FFEnable*OpenLoopGains.*multisine -> PTO Force (= u)
    * Memory(u) -> 'Autotuner' F_des input
    * Autotuner/Spectral Estimation: Rate Transitions to Ts*DownSample (0.25 s), 6 Tapped Delays
      (winLen = 1024, oldest first, current excluded), Rate Transition to Ts*DownSample*32 (8 s),
      Hamming window (symmetric), FFT (normalized by N), Submatrix rows N_min+1:N_max+1,
      MATLAB Function ``Fexc = 2*(Zi_frf_AT*V - F)``; 'Complex to Magnitude-Angle' is commented
      through (complex Fexc passed on)
    * Autotuner: gainOptimizer (8 s), Memory(nextInit) with IC [-1000;0;-1000;0;-200;0],
      weightTransition, PTO/DF weight integrator logic (rising-edge latches), Integrator,
      Memory1 + Switch(WeightAdapt) between adapted weights and ``WeightCase``, Saturation
      (commented through), Rate Transition (8 s -> Ts) to the gains.
    The model is single-tasking (variable-step solver): rate transitions act as zero-order holds.
    """

    def __init__(self, constraint, ns, multisine=None):
        super().__init__(constraint)
        g = lambda k: ns[k]  # noqa: E731
        self.FB = float(g("FBEnable")); self.FF = float(g("FFEnable"))
        self.ff = None
        if self.FF and multisine is not None:
            self.ff = MultisineActuation(constraint, multisine, g("OpenLoopGains"), 1.0)
        sp = g("spect")
        self.down = int(sp["DownSample"]); self.winLen = int(sp["winLen"])
        self.Ts = float(g("Ts"))
        self.N_min, self.N_max = int(g("N_min")), int(g("N_max"))
        self.Zi = np.asarray(g("Zi_frf_AT"), complex)
        self.opt = GainOptimizer(ns)
        self.objCase = int(g("objCase")); self.WeightAdapt = float(g("WeightAdapt"))
        self.threshPTO = np.asarray(g("threshPTO"), float).ravel()
        self.threshDF = np.asarray(g("threshDF"), float).ravel()
        self.WeightCase = np.asarray(g("WeightCase"), float)
        self.adaptSlope = np.asarray(g("adaptSlope"), float)
        self.intGain = np.asarray(g("intGain"), float)
        self.win = np.hamming(self.winLen)
        self.reset()

    def reset(self):
        self.k = 0
        self.pos_state = np.zeros(3); self.pos = np.zeros(3)
        self.gains = np.zeros(6)
        self.u_mem = np.zeros(3)
        self.bufV = np.zeros((self.winLen, 3)); self.bufF = np.zeros((self.winLen, 3))
        self.init_guess = np.array([-1000.0, 0, -1000.0, 0, -200.0, 0])
        self.mem1 = np.array([[25.0, 0, 0]] * 3)
        self.Wwt = np.zeros((3, 3)); self.err = np.zeros((3, 3))
        self.latch = np.zeros((3, 3)); self.prev_active = np.zeros((2, 3), bool)
        self.Iw = np.zeros((3, 3))
        self.log.update(gains=[], u_mem=[])
        self.slow = {"time": [], "F_PTO": [], "F_TOT": [], "Weights": [], "Fexc": [], "power": []}

    def setup(self, model):
        super().setup(model)
        if abs(self.dt - self.Ts) > 1e-12:
            raise ValueError("ControlTests assumes simu.dt == Ts")
        self.reset()

    def _fdes(self, t, vel):
        Kp, Ki = self.gains[0::2], self.gains[1::2]
        u = self.FB * (Kp * vel + Ki * self.pos)
        if self.ff is not None:
            u = u + self.FF * self.ff.feedforward(t)
        return u

    def actuation(self, model, ctx, pos, vel):
        return self._fdes(ctx.t, vel)

    def major(self, model, ctx, pos, vel):
        k = self.k
        t = ctx.t
        switch = self.mem1 if self.WeightAdapt > 0 else self.WeightCase
        if k % self.down == 0:                         # 0.25 s tapped delays (exclude current)
            if k % (self.down * 32) == 0:              # 8 s: estimator + optimizer
                X = np.hstack([self.bufV, self.bufF]) * self.win[:, None]
                S = np.fft.fft(X, axis=0) / self.winLen
                S = S[self.N_min:self.N_max + 1]
                V, F = S[:, :3], S[:, 3:]
                Fexc = 2 * (np.einsum("ijn,nj->ni", self.Zi, V) - F)
                opt, nxt, PTO_h, PTO_sp, Df_h, Df_sp = self.opt(Fexc, self.init_guess, switch)
                self.init_guess = nxt
                self.gains = opt
                F_PTO = np.array([PTO_sp[0], PTO_h, PTO_sp[1]], float)
                F_TOT = np.array([Df_sp[0], Df_h, Df_sp[1]], float)
                self.Wwt, self.err, aP, aD = weight_transition(F_TOT, F_PTO, self.objCase, self.threshPTO,
                                                               self.threshDF, self.adaptSlope)
                for r, a in ((1, aP), (2, aD)):        # triggered subsystems: latch on rising edge
                    rise = a & ~self.prev_active[r - 1]
                    self.latch[rise, r] = 1.0
                    self.prev_active[r - 1] = a
                self.slow["time"].append(t); self.slow["F_PTO"].append(F_PTO); self.slow["F_TOT"].append(F_TOT)
                self.slow["Weights"].append(np.array(switch)); self.slow["Fexc"].append(Fexc)
                self.slow["power"].append(self.opt.last_power)
            self.bufV = np.vstack([self.bufV[1:], vel])
            self.bufF = np.vstack([self.bufF[1:], self.u_mem])
        # Fpto discrete integrator (forward Euler): output x(k), then x(k+1) = x(k) + Ts*V(k)
        self.pos = self.pos_state.copy()
        self.pos_state = self.pos_state + self.Ts * vel
        u = self._fdes(t, vel)
        self.log["gains"].append(self.gains.copy())
        self.log["u_mem"].append(self.u_mem.copy())
        # Memory blocks store this step's values; Integrator (continuous, ZOH input) advances
        self.u_mem = u
        self.mem1 = self.Wwt + self.Iw
        self.Iw = self.Iw + self.Ts * self.intGain * (self.err * self.latch)
        self.k += 1

    def results(self):
        out = self.logged()
        out.update({k: np.asarray(v) for k, v in self.log.items() if k in ("gains", "u_mem")})
        out.update({"slow_" + k: np.asarray(v) for k, v in self.slow.items()})
        return out


def make_controller_plugin(model):
    ns = dict(model.get("namespace") or {})
    ns.update(model.get("workspace") or {})
    ms = ns.get("multisine")
    if ms is not None:
        t, v = multisine_arrays(ms)

        class _MS:
            pass
        ms = _MS(); ms.time = t; ms.signals = {"values": v}
    p = LoadMitigatingController(model["constraint"][0], ns, ms)
    model["_plugins"] = [p]
    return [p]


def control_tests_model():
    """wecSimMCR model factory for ControlTests (top level -> picklable for wecSimPCT)."""
    import warnings

    from wecsim.io.matlab_input import load_wecsim_case
    from _common import app_dir
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = load_wecsim_case(app_dir("Load_Mitigating_Controls/ControlTests"))
    m["simu"].verbose = 0
    # (runs in the MCR worker processes: silence the phaseSeed->MATLAB RNG notice there)
    warnings.filterwarnings("ignore", message=".*MATLAB Threefry stream.*")
    m["plugins"] = make_controller_plugin
    return m


def control_tests_udf(imcr, mcr, output, model):
    """userDefinedFunctions.m of ControlTests (F_PTO, F_TOT, gains, time) + time-domain metrics."""
    p = model["_plugins"][0]
    r = p.results()
    return summarize_control(r, output)


def summarize_control(r, output):
    t = r["time"]
    u, vel = r["u"], r["vel"]
    Fphys = u * np.array([1.0, 1.0, -1.0])            # physical surge/heave force, pitch moment
    Pmech = Fphys * vel                               # power into the body (< 0: absorbed)
    half = t >= t[-1] / 2
    return {"time": t, "F_PTO": r["slow_F_PTO"], "F_TOT": r["slow_F_TOT"], "Gains": r["gains"],
            "slow_time": r["slow_time"], "u": u, "vel": vel,
            "Pabs_mean_2nd_half": -Pmech[half].mean(axis=0),
            "u_rms_2nd_half": np.sqrt((u[half] ** 2).mean(axis=0)),
            "vel_rms_2nd_half": np.sqrt((vel[half] ** 2).mean(axis=0)),
            "pred_power": r["slow_power"]}
