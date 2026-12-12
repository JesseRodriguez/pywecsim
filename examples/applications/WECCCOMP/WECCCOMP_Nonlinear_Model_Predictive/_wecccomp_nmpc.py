"""Port of the WECCCOMP RTI-NMPC controller (Guerrero-Fernandez, Tom & Rossiter, OMAE2022-80972).

Line-by-line ports of the MATLAB files of WECCCOMP_Nonlinear_Model_Predictive:

* :class:`ObserverKF`      observer_kf.m        (Kalman filter, augmented with the excitation moment)
* :class:`ARPredictor`     predictor.m          (System Identification Toolbox ``ar`` (default
                                                 'fb' least squares) + ``forecast``)
* :class:`RTINMPC`         NMPC.m + simulate_and_linearise.m (real-time-iteration NMPC; MATLAB's
                                                 ``quadprog`` replaced by an exact bounded
                                                 least-squares solve, the constraints being a box)
* :class:`ExtractedPower`  extractedPower.m
* :class:`NMPCController`  the 'Controller' subsystem of WaveStar.slx (lin2rot conversion,
                           controller_rot: velocity filters, 'Estimation Excitation Moment',
                           'Prediction Excitation Moment', 'Control strategy' variant
                           (``controllerType`` 1 = Resistive, 2 = RTI-NMPC), 'Previous cmd_tor'
                           Delay, 'Compute extracted Energy-Power', rot2lin conversion with
                           Gain = +1 and McSat saturation).

``persistent`` MATLAB variables become instance attributes (``controller_init.m`` clears them).
"""
from __future__ import annotations

import numpy as np

from _wavestar import DiscreteTF, H_MEAS_ROTARY, WaveStarController, linear_to_angular, velocity_filters


# ------------------------------------------------------------------------------- observer_kf.m
class ObserverKF:
    def __init__(self, Ad, Bd, Qkf, Rkf):
        Ad = np.atleast_2d(Ad); Bd = np.asarray(Bd, float).reshape(-1, 1)
        n = Ad.shape[0]
        self.A = np.block([[Ad, Bd], [np.zeros((1, n)), np.ones((1, 1))]])
        self.B = np.vstack([Bd, [[0.0]]]).ravel()
        nx = self.A.shape[1]
        self.H = np.zeros((2, nx)); self.H[0, 0] = 1.0; self.H[1, 1] = 1.0
        self.Qkf, self.Rkf = np.asarray(Qkf, float), np.asarray(Rkf, float)
        self.x_est = None
        self.p_est = None

    def __call__(self, ctrlInput, u):
        # measurement noise: miuM = 0*r*randn(2,1) -> exactly zero
        A, H = self.A, self.H
        if self.x_est is None:
            self.x_est = np.zeros(A.shape[1])
            self.p_est = self.Qkf.copy()
        x_prd = A @ self.x_est + self.B * ctrlInput
        p_prd = A @ self.p_est @ A.T + self.Qkf
        S = H @ p_prd.T @ H.T + self.Rkf
        Bm = H @ p_prd.T
        K = np.linalg.solve(S, Bm).T
        self.x_est = x_prd + K @ (np.asarray(u, float) - H @ x_prd)
        self.p_est = p_prd - K @ H @ p_prd
        self.x_est[-1] = self.x_est[-1] - 0.6979
        return self.x_est.copy()


# ------------------------------------------------------------------------------- predictor.m
def ar_fb(y, n):
    """``ar(y, n)`` with the default forward-backward least-squares approach.

    Returns ``a`` (length n) of ``y(t) + a1 y(t-1) + ... + an y(t-n) = e(t)``.
    """
    y = np.asarray(y, float).ravel()
    N = len(y)
    rows, rhs = [], []
    for t in range(n, N):                       # forward predictor
        rows.append(-y[t - n:t][::-1]); rhs.append(y[t])
    for t in range(0, N - n):                   # backward predictor (same coefficients)
        rows.append(-y[t + 1:t + n + 1]); rhs.append(y[t])
    a, *_ = np.linalg.lstsq(np.array(rows), np.array(rhs), rcond=None)
    return a


def ar_forecast(a, past, K):
    """``forecast(sys, past, K)`` for a pure AR model: K-step recursive prediction."""
    n = len(a)
    buf = list(np.asarray(past, float).ravel()[-n:])
    out = np.zeros(K)
    for k in range(K):
        yk = -float(np.dot(a, buf[::-1][:n]))
        out[k] = yk
        buf.append(yk)
    return out


class ARPredictor:
    """'Prediction from Autoregressive Model' MATLAB Function (vectorExcMpred) + predictor.m."""

    def __init__(self, Np, ARorder, ARtrainingSet, startPredictor, dt, predictionType=2,
                 excM_precalculated=None):
        self.Np, self.ARorder = int(Np), int(ARorder)
        self.past_excM = np.zeros(int(ARtrainingSet) * int(ARorder))
        self.startPredictor, self.dt = float(startPredictor), float(dt)
        self.predictionType = int(predictionType)
        self.excM_precalculated = excM_precalculated
        self.EstMdl = None

    def predictor(self, t):
        if self.EstMdl is None:
            self.EstMdl = ar_fb(self.past_excM, self.ARorder)
        t_floor = np.ceil(t)
        if (t_floor == 0 and t == 0) or (t_floor != 0 and np.fmod(t, t_floor) == 0):
            self.EstMdl = ar_fb(self.past_excM, self.ARorder)
        return ar_forecast(self.EstMdl, self.past_excM, self.Np)

    def __call__(self, waveExc, time):
        self.past_excM = np.append(self.past_excM[1:], waveExc)
        excM_pred = np.zeros(self.Np)
        if time >= self.startPredictor:
            if self.predictionType == 1:
                i = int(np.uint64(time / self.dt))
                excM_pred = np.asarray(self.excM_precalculated[i:i + self.Np], float)
            elif self.predictionType == 2:
                excM_pred = self.predictor(time)
        return excM_pred


# ------------------------------------------------------------------------------- NMPC.m
def simulate_and_linearise(Xk, Uk, Wk, A, Bu, Bw, alpha_eff, beta_eff, phi_eff):
    Xk1 = A @ Xk + Bw * Wk + Bu * Uk
    v = Xk1[1]
    u = Xk1[-1]
    th = np.tanh(phi_eff * u * v)
    Sk1 = alpha_eff + beta_eff * th
    dgdv = -phi_eff * beta_eff * (u ** 2) * (th ** 2 - 1)
    dgdu = alpha_eff + beta_eff * th - phi_eff * beta_eff * u * v * (th ** 2 - 1)
    Ck = np.array([[0.0, 1.0, 0.0, 0.0, 0.0], [0.0, dgdv, 0.0, 0.0, dgdu]])
    Yk1 = np.array([v, u * Sk1])
    return Xk1, Yk1, Ck, Sk1


def box_qp(E, f, lb, ub):
    """min 0.5 x'Ex + f'x  s.t. lb <= x <= ub  (quadprog with M = [I; -I])."""
    from scipy.optimize import lsq_linear, minimize
    try:
        L = np.linalg.cholesky(E)
        b = -np.linalg.solve(L, f)
        r = lsq_linear(L.T, b, bounds=(lb, ub), method="bvls", tol=1e-12)
        return r.x
    except np.linalg.LinAlgError:                    # not convex: local solution
        r = minimize(lambda x: 0.5 * x @ E @ x + f @ x, np.clip(np.zeros_like(f), lb, ub),
                     jac=lambda x: E @ x + f, bounds=list(zip(lb, ub)), method="L-BFGS-B")
        return r.x


class RTINMPC:
    def __init__(self, Np, nx=5, nu=1):
        self.Np, self.nx, self.nu = int(Np), nx, nu
        self.Ubar = np.zeros(self.Np * nu)
        self.Xbar = np.zeros((self.Np + 1) * nx)

    def __call__(self, xk0, excM_pred, A, Bu, Bw, R, alpha_eff, beta_eff, phi_eff, qnl, Umax, Umin):
        Np, nx, nu, ny = self.Np, self.nx, self.nu, 2
        Xbar, Ubar = self.Xbar, self.Ubar
        Atotal = np.zeros((nx * Np, nx)); Butotal = np.zeros((nx * Np, nu))
        Ctotal = np.zeros((Np * ny, nx)); Ybar = np.zeros(Np * ny); D = np.zeros(Np * nx)
        Dy = np.zeros(Np * ny)
        prm = (A, Bu, Bw, alpha_eff, beta_eff, phi_eff)
        # shifting
        Xbar[:Np * nx] = Xbar[nx:(Np + 1) * nx].copy()
        Ubar[:(Np - 1) * nu] = Ubar[nu:Np * nu].copy()
        Xbar[Np * nx:] = simulate_and_linearise(Xbar[(Np - 1) * nx:Np * nx], Ubar[Np * nu - 1],
                                                excM_pred[Np - 1], *prm)[0]
        Xbar[:nx] = xk0
        d0 = xk0 - Xbar[:nx]
        for i in range(Np):
            rx = slice(nx * i, nx * (i + 1)); ry = slice(ny * i, ny * (i + 1))
            rx1 = slice(nx * (i + 1), nx * (i + 2))
            Xk1, Yk1, Ck, Sk1 = simulate_and_linearise(Xbar[rx], Ubar[i], excM_pred[i], *prm)
            Atotal[rx] = A; Butotal[rx] = Bu.reshape(nx, nu)
            Ctotal[ry] = Ck; Ybar[ry] = Yk1
            Xbar[rx1] = Xk1
            D[rx] = Xk1 - Xbar[rx1]
        Qy = np.zeros((Np * ny, Np * ny))
        Hu = np.zeros((Np * nx, Np * nu)); Huy = np.zeros((Np * ny, Np * nu)); QHy = np.zeros_like(Huy)
        for i in range(Np):
            rx = slice(nx * i, nx * (i + 1)); ry = slice(ny * i, ny * (i + 1))
            rx_1 = slice(nx * (i - 1), nx * i)
            if i > 0:
                Hu[rx, :i * nu] = Atotal[rx] @ Hu[rx_1, :i * nu]
            Hu[rx, i * nu:(i + 1) * nu] = Butotal[rx]
            Huy[ry, :(i + 1) * nu] = Ctotal[ry] @ Hu[rx, :(i + 1) * nu]
            QHy[ry, :(i + 1) * nu] = qnl @ Huy[ry, :(i + 1) * nu]
            Qy[ry, ry] = qnl
        HtQy = Huy.T @ Qy
        # Hessian E (O(N^2) recursion)
        E = np.zeros((Np * nu, Np * nu)); Wx = np.zeros((nx, Np * nu))
        for i in range(Np - 1, 0, -1):
            rx = slice(nx * i, nx * (i + 1)); ry = slice(ny * i, ny * (i + 1)); ru = slice(nu * i, nu * (i + 1))
            Ak, Buk, Ck = Atotal[rx], Butotal[rx], Ctotal[ry]
            Wx[:, ru] = Ck.T @ QHy[ry, ru] + Wx[:, ru]
            E[ru, ru] = Buk.T @ Wx[:, ru]
            for j in range(i):
                rj = slice(nu * j, nu * (j + 1))
                Wx[:, rj] = Ck.T @ QHy[ry, rj] + Wx[:, rj]
                E[ru, rj] = Buk.T @ Wx[:, rj]
                Wx[:, rj] = Ak.T @ Wx[:, rj]
                E[rj, ru] = E[ru, rj].T
        ru, ry, rx = slice(0, nu), slice(0, ny), slice(0, nx)
        Buk, Ck = Butotal[rx], Ctotal[ry]
        Wx[:, ru] = Ck.T @ QHy[ry, ru] + Wx[:, ru]
        E[ru, ru] = Buk.T @ Wx[:, ru]
        E = R + (E + E.T) / 2
        # feedback phase
        for i in range(Np):
            rx = slice(nx * i, nx * (i + 1)); ry = slice(ny * i, ny * (i + 1)); rx_1 = slice(nx * (i - 1), nx * i)
            Ak, Ck = Atotal[rx], Ctotal[ry]
            D[rx] = D[rx] + (Ak @ d0 if i == 0 else Ak @ D[rx_1])
            Dy[ry] = Ck @ D[rx]
        Ye = Ybar + Dy
        f = HtQy @ Ye
        dU = box_qp(E, f, np.full(Np * nu, Umin) - Ubar, np.full(Np * nu, Umax) - Ubar)
        Ubar += dU
        Xbar[nx:(Np + 1) * nx] += D + Hu @ dU
        return Ubar.copy()


# ------------------------------------------------------------------------------- extractedPower.m
class ExtractedPower:
    def __init__(self):
        self.extractedEnergy = 0.0

    def __call__(self, vel, tor, eta_generator, eta_motoring, dt):
        effi = eta_generator if vel * tor < 0 else eta_motoring
        P = -effi * vel * tor
        self.extractedEnergy += dt * P
        return P, self.extractedEnergy


# ------------------------------------------------------------------------------- Simulink 'Controller'
class NMPCController(WaveStarController):
    def __init__(self, pto, waves, ns, controllerType=None, Np=None):
        super().__init__(pto, waves)
        self.ns = ns
        self.controllerType = int(controllerType if controllerType is not None else ns["controllerType"])
        self.Np = int(Np if Np is not None else ns["Np"])
        self.geom = {k: float(ns[k]) for k in ("a_CAB_neutral", "L_AB", "L_AC", "L_BC_neutral")}

    def setup(self, model):
        super().setup(model)
        ns = self.ns
        self.diff, self.lpf = velocity_filters(ns)
        self.tf = DiscreteTF(*H_MEAS_ROTARY)
        Ad, Bd = np.atleast_2d(ns["Ad"]), np.asarray(ns["Bd"], float).ravel()
        n = Ad.shape[0]
        self.A = np.zeros((n + 1, n + 1)); self.A[:n, :n] = Ad           # blkdiag(Ad, 0)
        self.Bw = np.append(Bd, 0.0); self.Bu = np.append(Bd, 1.0)
        self.R = 0.90 * np.eye(self.Np) if self.Np != int(ns["Np"]) else np.asarray(ns["R_ctrl"], float)
        self.kf = ObserverKF(Ad, Bd, ns["Qkf"], ns["Rkf"])
        self.pred = ARPredictor(self.Np, ns["ARorder"], ns["ARtrainingSet"], ns["startPredictor"],
                                ns["dt"], ns["predictionType"], ns.get("excM_precalculated"))
        self.nmpc = RTINMPC(self.Np, nx=n + 1)
        self.power = ExtractedPower()
        self.prev_cmd = 0.0                                            # Delay 'Previous cmd_tor'

    def control(self, xk0, excM_pred, t):
        ns = self.ns
        Umax, Umin = float(ns["Umax"]), float(ns["Umin"])
        sc, kp = float(ns["startController"]), float(ns["prop_gain"])
        if self.controllerType == 1:                                   # chart 'resistive'
            ptoM = 0.0
            if t >= sc:
                ptoM = float(np.clip(-kp * xk0[1], Umin, Umax))
            return ptoM
        # chart 'RTI_NMPC'
        if 10 <= t < sc:
            ptoM = -kp * xk0[1]
        elif t >= sc:
            Ubar = self.nmpc(xk0, excM_pred, self.A, self.Bu, self.Bw, self.R, float(ns["alpha_eff"]),
                             float(ns["beta_eff"]), float(ns["phi_eff"]), np.asarray(ns["qnl"], float),
                             Umax, Umin)
            ptoM = float(Ubar[0])
        else:
            ptoM = 0.0
        return float(min(max(ptoM, Umin), Umax))

    def step(self, model, t, x_motor, v_motor, float_accel, gauges):
        ns = self.ns
        theta, K = linear_to_angular(x_motor, **self.geom)            # lin2rot conversion
        vel = self.lpf.step(self.diff.step(theta))                     # velocity filters
        prev = self.prev_cmd
        P, E = self.power(vel, prev, float(ns["eta_generator"]), float(ns["eta_motoring"]), float(ns["dt"]))
        xk = self.kf(prev, np.array([theta, vel]))                     # Estimation Excitation Moment
        excM_pred = self.pred(xk[4], t)                                # Prediction Excitation Moment
        ptoM = self.control(xk, excM_pred, t)                          # Control strategy
        self.prev_cmd = ptoM
        McSat = float(ns["McSat"])
        Mc_sat = float(np.clip(self.tf.step(ptoM), -McSat, McSat))     # rot2lin (Gain = 1)
        self._rec(theta=theta, moment_arm=K, vel_filt=vel, estimated_states=xk.copy(),
                  AR_excM_pred=excM_pred.copy(), cmd_ptoM=ptoM, Mc_sat=Mc_sat, Output_power=P,
                  Output_energy=E, motor_displacement=x_motor, float_accel=float_accel)
        return Mc_sat / K
