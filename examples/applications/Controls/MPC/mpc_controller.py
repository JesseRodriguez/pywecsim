"""Model predictive controller of WEC-Sim_Applications/Controls/MPC (sphereMPC.slx), in Python.

MATLAB source -> Python:

* ``setupMPC.m``            -> :func:`setup_mpc`
* ``makePlantModel.m``      -> :func:`make_plant_model`
* ``makePredictiveModel.m`` -> :func:`make_predictive_model`  (``c2d(...,'zoh')`` = :func:`c2d_zoh`)
* ``fexcPrediction.m``      -> :func:`fexc_prediction`        (``regress`` = least squares)
* ``mpcFcn.m``              -> :func:`mpc_fcn`                (``quadprog`` = :func:`quadprog`)
* ``coeff.mat``             -> :func:`load_coeff`
* ``plotFreqDep.m``         -> :func:`freq_dep` / :func:`tf_fit` (``tfest`` replaced by an SK fit)
* ``Subsystem/Model Predictive Controller`` -> :class:`MPCController` (solver plugin)

Simulink timing of 'Model Predictive Controller' (sphereMPC.slx, EnableMultiTasking = on):

* ``From b1_f_excitation`` -> ``Selector(3)``: heave excitation force F_e(t) (incl. ramp).
* ``Plant Model``: continuous 9-state model ``x' = A x + Bu dF + Bv F_e`` (own Integrator,
  IC 0), driven by the *actual* excitation force and the commanded force rate dF. It is NOT the
  WEC-Sim body: the MPC state ``x_k`` is this open-loop model's state.
* ``C2D1`` / ``C2D2`` Rate Transitions (continuous -> ``dt_mpc``): sample x(t_k), F_e(t_k).
* ``Optimizer``: ``Tapped Delay`` (NumDelays = Ho+order, oldest first, current included, IC 0)
  -> ``fexcPrediction`` -> ``mpcFcn`` (SystemSampleTime = dt_mpc); two ``Memory`` blocks hold
  ``currentIteration`` / ``infeasibleCount`` (IC 0). Rate Transition1/2 are commented through.
* Optimizer output dF goes (a) directly to the force ``Integrator`` (PTO force F = int dF, IC 0)
  and (b) through ``D2C`` (Rate Transition, slow -> fast, ``simu.dt``) to the plant model.
  The model has EnableMultiTasking = on and AutoInsertRateTranBlk = on. A deterministic
  slow-to-fast Rate Transition in multitasking mode is a unit delay at the slow rate (IC 0).
  ``timing`` selects the interpretation:

  - ``'multitasking'`` (default): D2C *and* the (auto-inserted) transition on the direct
    Optimizer -> force-Integrator link are unit delays, i.e. dF_k acts on [t_{k+1}, t_{k+2}).
  - ``'multitasking_literal'``: only the explicit D2C block delays; the force integrator gets dF_k
    on [t_k, t_{k+1}) (plant-model force state lags the applied force by dt*dF_{k-1}).
  - ``'singletasking'``: no delays (zero-order hold everywhere); plant force == applied force.

  The dF sequence itself is identical in the two multitasking variants (the plant model is
  open loop w.r.t. the WEC-Sim body); they differ only by a 0.5 s shift of the applied force.
* ``Product(velocity(3), force)`` -> ``power`` (controller1_out, positive = power into the body).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import scipy.io as sio
from scipy.linalg import expm
from scipy.optimize import linprog

from wecsim.bemio.h5io import read_bemio_h5
from wecsim.core.solver import ForcePlugin


# =========================================================================================
# coeff.mat / plotFreqDep.m
# =========================================================================================
def load_coeff(path):
    """``load(coeffFile)`` -> dict(KradNum (4,), KradDen (5,))."""
    c = sio.loadmat(str(path), squeeze_me=True, struct_as_record=False)["coeff"]
    return {"KradNum": np.atleast_1d(np.asarray(c.KradNum, float)),
            "KradDen": np.atleast_1d(np.asarray(c.KradDen, float))}


def freq_dep(h5file, rho=1000.0):
    """plotFreqDep.m: frequency-dependent radiation impedance C(w) = B(w) + i w (A(w) - A_inf)."""
    hydro = read_bemio_h5(str(h5file), 1, 0)
    hc = hydro.hydro_coeffs
    w = np.asarray(hydro.simulation_parameters.w, float).ravel()
    A = np.asarray(hc.added_mass.all)[2, 2, :] * rho
    Ainf = float(np.asarray(hc.added_mass.inf_freq)[2, 2]) * rho
    B = np.asarray(hc.radiation_damping.all)[2, 2, :] * w * rho
    return w, B + 1j * w * (A - Ainf)


def tf_eval(num, den, w):
    s = 1j * np.asarray(w)
    return np.polyval(num, s) / np.polyval(den, s)


def tf_fit(w, C, nz=3, np_=4, iters=30, pole_guesses=(1.0, 3.0, 5.0, 10.0, 14.0, 20.0)):
    """Replacement of ``tfest(frd(C,w), np, nz, EnforceStability, SearchMethod fmincon)``.

    Sanathanan-Koerner iterated linear LS fit of ``C(s) = (b3 s^3+..+b0)/(s^4+a3 s^3+..+a0)``,
    then Levenberg-Marquardt refinement of the (unweighted) complex fit error started from the SK
    solution and from a few trial pole sets; the best stable result is returned.
    Returns (num (nz+1,), den (np+1,) monic), i.e. coeff.KradNum / coeff.KradDen.
    """
    from scipy.optimize import least_squares

    s = 1j * np.asarray(w)
    C = np.asarray(C)
    den = np.r_[1.0, np.zeros(np_)]
    for _ in range(iters):
        wt = 1.0 / np.abs(np.polyval(den, s))
        Mb = np.stack([s ** k for k in range(nz, -1, -1)], 1)
        Ma = -C[:, None] * np.stack([s ** k for k in range(np_ - 1, -1, -1)], 1)
        M = np.hstack([Mb, Ma]) * wt[:, None]
        rhs = C * s ** np_ * wt
        Mr = np.vstack([M.real, M.imag])
        rr = np.r_[rhs.real, rhs.imag]
        sc = np.linalg.norm(Mr, axis=0)
        sol = np.linalg.lstsq(Mr / sc, rr, rcond=None)[0] / sc
        num, den = sol[:nz + 1], np.r_[1.0, sol[nz + 1:]]
    r = np.roots(den)
    den = np.real(np.poly(np.where(r.real > 0, -r.conj(), r)))
    N = np.linalg.norm(C)

    def res(p):
        e = np.polyval(p[:nz + 1], s) / np.polyval(np.r_[1.0, p[nz + 1:]], s) - C
        return np.r_[e.real, e.imag] / N

    starts = [np.r_[num, den[1:]]]
    for b in pole_guesses:     # trial poles: a lightly damped pair at b rad/s + a pair at 1 rad/s
        starts.append(np.r_[num, np.poly([-0.5 + 1j * b, -0.5 - 1j * b, -1 + 1j, -1 - 1j]).real[1:]])
    best = None
    for p0 in starts:
        sol = least_squares(res, p0, x_scale=np.abs(p0) + 1e-3, max_nfev=20000, method="lm")
        stable = np.all(np.roots(np.r_[1.0, sol.x[nz + 1:]]).real < 0)
        cost = float(np.linalg.norm(res(sol.x)))
        if stable and (best is None or cost < best[0]):
            best = (cost, sol.x)
    p = best[1]
    return p[:nz + 1], np.r_[1.0, p[nz + 1:]]


# =========================================================================================
# setupMPC.m, makePlantModel.m, makePredictiveModel.m
# =========================================================================================
def make_plant_model(bem, coeff):
    """makePlantModel.m (incl. the delta-formulation augmentation). Returns dict A, Bu, Bv, C, Du, Dv."""
    M = bem["m"] + bem["aInf"]
    A = np.zeros((8, 8))
    A[0, 1] = -bem["k"] / M
    A[0, 4] = 1.0 / M
    A[1:4, 0:3] = np.eye(3)
    A[4, :] = np.r_[-coeff["KradNum"], -coeff["KradDen"][1:]]
    A[5:, 4:7] = np.eye(3)
    Bv = np.zeros((8, 1)); Bv[0, 0] = 1.0 / M
    Bu = np.zeros((8, 1)); Bu[0, 0] = 1.0 / M
    C = np.r_[[np.eye(8)[0]], [np.eye(8)[1]]]
    A = np.block([[A, Bu], [np.zeros((1, 9))]])
    Bu = np.r_[np.zeros((8, 1)), [[1.0]]]
    Bv = np.r_[Bv, [[0.0]]]
    C = np.block([[C, np.zeros((2, 1))], [np.zeros((1, 8)), np.ones((1, 1))]])
    return {"A": A, "Bu": Bu, "Bv": Bv, "C": C, "Du": np.zeros((3, 1)), "Dv": np.zeros((3, 1))}


def c2d_zoh(A, B, dt):
    """``c2d(ss(A,B,..), dt, 'zoh')`` via the augmented matrix exponential."""
    n, m = B.shape
    E = expm(np.block([[A, B], [np.zeros((m, n + m))]]) * dt)
    return E[:n, :n], E[:n, n:]


def make_predictive_model(plant, mpc, setup):
    """makePredictiveModel.m: Sx, Su, Sv (first row group clipped), R, Q."""
    Hp = setup["HpInk"]
    Ad, Bd = c2d_zoh(plant["A"], np.hstack([plant["Bu"], plant["Bv"]]), mpc["dt"])
    Cd = plant["C"]
    Bu, Bv = Bd[:, :1], Bd[:, 1:]
    Du, Dv = plant["Du"], plant["Dv"]
    ny, nu, nv = Cd.shape[0], 1, 1
    Apow = [np.eye(Ad.shape[0])]
    for _ in range(Hp + 1):
        Apow.append(Apow[-1] @ Ad)
    Sx = np.vstack([Cd @ Apow[k] for k in range(Hp + 1)])

    def toeplitz(B, D, n):
        S = np.zeros((ny * (Hp + 1), n * (Hp + 1)))
        for r in range(Hp + 1):
            S[ny * r:ny * (r + 1), n * r:n * (r + 1)] = D
            for c in range(r):
                S[ny * r:ny * (r + 1), n * c:n * (c + 1)] = Cd @ Apow[r - c - 1] @ B
        return S

    Su = toeplitz(Bu, Du, nu)
    Sv = toeplitz(Bv, Dv, nv)
    out = {"Ad": Ad, "Bud": Bu, "Bvd": Bv,
           "Sx": Sx[ny:], "Su": Su[ny:], "Sv": Sv[ny:]}
    out["R"] = mpc["rScale"] * np.eye(Su.shape[1])
    minorQ = np.array([[0, 0, 1.0], [0, 0, 0], [1.0, 0, 0]])
    out["Q"] = setup["qScale"] * np.kron(np.eye(Hp), minorQ)
    return out


def setup_mpc(mpc, h5file, coeff_file, rho=1000.0, g=9.81, sim_dt=0.01):
    """setupMPC.m. ``mpc`` = controller(1).modelPredictiveControl as a dict."""
    hydro = read_bemio_h5(str(h5file), 1, 0)
    hc = hydro.hydro_coeffs
    bem = {"aInf": float(np.asarray(hc.added_mass.inf_freq)[2, 2]) * rho,
           "m": float(hydro.properties.volume) * 1000.0,          # (sic: volume*1000, not rho)
           "k": float(np.asarray(hc.linear_restoring_stiffness)[2, 2]) * rho * g}
    HpInk = mpc["predictionHorizon"] / mpc["dt"]
    assert abs(HpInk - round(HpInk)) < 1e-9
    setup = {"HpInk": int(round(HpInk)), "qScale": 0.5 * mpc["dt"], "currentIteration": 0,
             "infeasibleCount": 0,
             "SimTimeToFullBuffer": (mpc["order"] + mpc["Ho"]) * mpc["dt"] / sim_dt}
    coeff = load_coeff(coeff_file)
    plant = make_plant_model(bem, coeff)
    setup.update(make_predictive_model(plant, mpc, setup))
    setup["H"] = setup["Su"].T @ setup["Q"] @ setup["Su"] + setup["R"]
    ev = np.linalg.eigvalsh(0.5 * (setup["H"] + setup["H"].T))
    if not np.all(ev >= 0):
        raise ValueError("PSD Violated")
    setup["outputSize"] = setup["HpInk"] + 1
    return {"bemData": bem, "coeff": coeff, "plant": plant, "MPCSetup": setup,
            "modelPredictiveControl": dict(mpc)}


# =========================================================================================
# fexcPrediction.m
# =========================================================================================
def fexc_prediction(pastAndCurrentFe, HpInk, Ho, order):
    """fexcPrediction.m: AR(order) least-squares fit on the last Ho+1 samples, then recursion."""
    fe = np.asarray(pastAndCurrentFe, float).ravel()
    n = fe.size
    Y = np.array([fe[n - 1 - h] for h in range(Ho + 1)])
    X = np.array([fe[n - 1 - h - order:n - 1 - h][::-1] for h in range(Ho + 1)])
    alphas = np.linalg.lstsq(X, Y, rcond=None)[0]                # regress(Y, X)
    ext = np.r_[fe, np.zeros(HpInk)]
    for h in range(1, HpInk + 1):
        i = n - 1 + h
        ext[i] = sum(alphas[j] * ext[i - 1 - j] for j in range(order))
    return ext[n - 1:]                                           # current .. k+HpInk


# =========================================================================================
# quadprog replacement: dense primal active-set QP (exact on the active set)
# =========================================================================================
@dataclass
class QPResult:
    x: np.ndarray
    fval: float
    exitflag: int            # 1 ok, -2 infeasible, 0 max iterations
    iterations: int
    active: list = field(default_factory=list)
    lam: np.ndarray | None = None
    message: str = ""


def quadprog(H, f, A, b, x0=None, tol=1e-9, maxit=1000):
    """``quadprog(H, f, A, b)`` for strictly convex H: min 0.5 x'Hx + f'x  s.t.  A x <= b.

    Primal active-set method (Nocedal & Wright, Alg. 16.3) on a row/column-scaled problem.
    A feasible start is ``x0`` if feasible, else 0 if feasible, else a vertex from a HiGHS LP
    (phase 1). Equality-constrained subproblems are solved in the null space of the working
    set, so constraints in the final working set hold to round-off and the rest strictly.
    """
    H = 0.5 * (np.asarray(H, float) + np.asarray(H, float).T)
    f = np.asarray(f, float).ravel()
    A = np.asarray(A, float)
    b = np.asarray(b, float).ravel()
    n = H.shape[0]
    # --- scaling: x = D z, rows of A D normalised, objective normalised --------------------
    d = 1.0 / np.sqrt(np.maximum(np.abs(np.diag(H)), 1e-300))
    Hs = H * np.outer(d, d)
    fs = f * d
    cs = max(np.max(np.abs(Hs)), 1e-300)
    Hs /= cs
    fs /= cs
    As = A * d[None, :]
    rn = np.linalg.norm(As, axis=1)
    keep = rn > 0
    if np.any(~keep & (b < -tol)):
        return QPResult(np.zeros(n), np.nan, -2, 0, message="infeasible (zero row)")
    As, bs, rows = As[keep] / rn[keep, None], b[keep] / rn[keep], np.flatnonzero(keep)
    bsc = max(1.0, np.max(np.abs(bs)))
    ftol = tol * bsc

    def feasible(z):
        return np.all(As @ z - bs <= ftol)

    z = None
    for cand in ([x0 / d] if x0 is not None else []) + [np.zeros(n)]:
        if feasible(cand):
            z = np.array(cand, float)
            break
    if z is None:
        # phase 1: Chebyshev-centre LP  max r  s.t.  A z + r <= b (unit rows), r <= 1, so the
        # start is interior (empty working set) and the degenerate LP vertices are avoided
        c = np.r_[np.zeros(n), -1.0]
        lp = linprog(c, A_ub=np.hstack([As, np.ones((As.shape[0], 1))]), b_ub=bs,
                     bounds=[(None, None)] * n + [(None, 1.0)], method="highs")
        if lp.status != 0 or -lp.fun < -ftol:
            return QPResult(np.zeros(n), np.nan, -2, 0, message="infeasible (phase 1)")
        z = lp.x[:n]
    # initial working set: active rows, linearly independent
    W = []
    for i in np.flatnonzero(np.abs(As @ z - bs) <= ftol):
        cand = W + [int(i)]
        if np.linalg.matrix_rank(As[cand], tol=1e-10) == len(cand):
            W = cand
        if len(W) == n:
            break
    it = 0
    lam = np.zeros(0)
    while it < maxit:
        it += 1
        g = Hs @ z + fs
        if W:
            Aw = As[W]
            Qf, _ = np.linalg.qr(Aw.T, mode="complete")
            Z = Qf[:, len(W):]
        else:
            Aw = np.zeros((0, n))
            Z = np.eye(n)
        if Z.shape[1]:
            p = -Z @ np.linalg.solve(Z.T @ Hs @ Z, Z.T @ g)
        else:
            p = np.zeros(n)
        if np.linalg.norm(p) <= 1e-12 * max(1.0, np.linalg.norm(z)):
            # multipliers: g + Aw' lam = 0
            lam = np.linalg.lstsq(Aw.T, -(Hs @ z + fs), rcond=None)[0] if W else np.zeros(0)
            if not W or lam.min() >= -1e-10:
                break
            W.pop(int(np.argmin(lam)))
            continue
        Ap = As @ p
        slack = bs - As @ z
        alpha, block = 1.0, None
        notW = np.setdiff1d(np.arange(As.shape[0]), W)
        cand = notW[Ap[notW] > 1e-14]
        if cand.size:
            ratios = np.maximum(slack[cand], 0.0) / Ap[cand]
            j = int(np.argmin(ratios))
            if ratios[j] < 1.0:
                alpha, block = float(ratios[j]), int(cand[j])
        z = z + alpha * p
        if block is not None:
            W.append(block)
    x = d * z
    lam_full = np.zeros(A.shape[0])
    if W:
        lam_full[rows[W]] = lam * cs / rn[rows[W]] if lam.size == len(W) else 0.0
    flag = 1 if it < maxit else 0
    return QPResult(x, float(0.5 * x @ H @ x + f @ x), flag, it, sorted(rows[W].tolist()), lam_full,
                    "optimal" if flag == 1 else "max iterations")


# =========================================================================================
# mpcFcn.m
# =========================================================================================
def mpc_constraints(x_k, v_arrow_k, Sx, Su, Sv, HpInk, yLen, maxVel, maxPos, maxPTOForce, maxPTOForceChange):
    """Constraint matrices of mpcFcn.m: A u <= B."""
    yLen = int(yLen)
    if yLen != 3:
        raise ValueError("mpcFcn.m only supports yLen = 3 ([dZ; Z; Fpto] per step)")
    ub = np.tile([maxVel, maxPos, maxPTOForce], HpInk)
    uub = maxPTOForceChange * np.ones(HpInk + 1)
    I = np.eye(HpInk + 1)
    free = Sx @ x_k + Sv @ v_arrow_k
    A = np.vstack([I, -I, Su, -Su])
    B = np.r_[uub, uub, ub - free, ub + free]
    return A, B


def mpc_fcn(x_k, v_arrow_k, S, mpc, currentIteration, time, infeasibleCount, x0=None, verbose=False):
    """mpcFcn.m. Returns (y = dFpto_cmd(1), currentIteration+1, infeasibleCount, info)."""
    Sx, Su, Sv, Q, H, HpInk = S["Sx"], S["Su"], S["Sv"], S["Q"], S["H"], S["HpInk"]
    f = Su.T @ Q @ (Sx @ x_k + Sv @ v_arrow_k)
    Hs = 0.5 * (H + H.T)
    A, B = mpc_constraints(x_k, v_arrow_k, Sx, Su, Sv, HpInk, mpc["yLen"], mpc["maxVel"], mpc["maxPos"],
                           mpc["maxPTOForce"], mpc["maxPTOForceChange"])
    info = None
    HpInk = int(HpInk)
    if currentIteration > (mpc["Ho"] + mpc["order"]):
        res = quadprog(Hs, f, A, B, x0=x0)
        info = {"res": res, "H": Hs, "f": f, "A": A, "B": B}
        if res.exitflag not in (1, 2):
            if verbose:
                print(f"MPC infeasible: {res.message} Time: {time:.2f}, Infeasible Count: {infeasibleCount}")
            dF = np.zeros(S["outputSize"])
            infeasibleCount += 1
        else:
            dF = res.x
    else:
        dF = np.zeros(S["outputSize"])
    info = info or {}
    info["dF"] = dF
    return float(dF[0]), currentIteration + 1, infeasibleCount, info


# =========================================================================================
# Simulink 'Model Predictive Controller' subsystem as a solver plugin
# =========================================================================================
class MPCController(ForcePlugin):
    """sphereMPC.slx 'Subsystem/Model Predictive Controller' driving pto(1).

    Continuous states: the 9 plant-model states (Plant Model/Integrator) and the PTO force
    (force Integrator). Discrete part executes at sample hits of ``dt_mpc`` in ``major_update``.
    """

    n_states = 10

    TIMINGS = ("multitasking", "multitasking_literal", "singletasking")

    def __init__(self, pto, ctrl, body_index=0, timing="multitasking", keep_qp=False, verbose=False):
        if timing not in self.TIMINGS:
            raise ValueError(f"timing must be one of {self.TIMINGS}")
        self.timing = timing
        self.pto = pto
        self.c = ctrl
        self.S = ctrl["MPCSetup"]
        self.mpc = ctrl["modelPredictiveControl"]
        self.plant = ctrl["plant"]
        self.bi = body_index
        self.keep_qp = keep_qp
        self.verbose = verbose

    def setup(self, model):
        self.j = next(j for j, (_, o) in enumerate(model.joint_owner) if o is self.pto)
        self.joint = model.mbs.joints[self.j]
        self.dtm = float(self.mpc["dt"])
        nd = int(self.mpc["Ho"] + self.mpc["order"])
        self.tapped = np.zeros(nd + 1)                  # Tapped Delay (vinit 0) incl. current
        self.mem_iter = 0.0                             # Memory (currentIteration)
        self.mem_inf = 0                                # Memory1 (infeasibleCount)
        self.u_int = 0.0                                # dF seen by the force Integrator
        self.u_plant = 0.0                              # dF seen by the plant (after D2C)
        self.u_prev = 0.0                               # unit-delay (Rate Transition) state
        self.u_cmd = 0.0                                # Optimizer output dF_k
        self.k = 0
        self.last_dF = None
        self.log = {k: [] for k in ("time", "force", "velocity", "position", "power", "fexc",
                                    "plant_vel", "plant_pos", "plant_force", "dF", "dF_cmd")}
        self.qp_log = []

    def _qv(self, model, x):
        q, u = model._split(x)
        return float(q[self.joint.q_slice][0]), float(u[self.joint.u_slice][0])

    def _fexc(self, model, t, disp):
        return float(model.bm[self.bi].exc(t, disp[self.bi])[2])

    def major_update(self, model, ctx):
        t = ctx.t
        xs = ctx.plugin_states(self)
        fe = self._fexc(model, t, ctx.disp)
        r = t / self.dtm
        if abs(r - round(r)) < 1e-9:                    # sample hit of the MPC rate
            self.tapped = np.r_[self.tapped[1:], fe]
            v_arrow = fexc_prediction(self.tapped, self.S["HpInk"], int(self.mpc["Ho"]), int(self.mpc["order"]))
            x0 = None
            if self.last_dF is not None:                # warm start: shifted previous plan
                x0 = np.r_[self.last_dF[1:], 0.0]
            y, it_new, inf_new, info = mpc_fcn(xs[:9], v_arrow, self.S, self.mpc, self.mem_iter, t,
                                               self.mem_inf, x0=x0, verbose=self.verbose)
            if "res" in info:
                self.last_dF = info["dF"]
                if self.keep_qp:
                    self.qp_log.append({"t": t, "x_k": xs[:9].copy(), "v_arrow": v_arrow, **info})
            self.mem_iter, self.mem_inf = it_new, inf_new   # Memory blocks (seen at next hit)
            self.u_cmd = y
            if self.timing == "singletasking":
                self.u_int = self.u_plant = y
            elif self.timing == "multitasking_literal":
                self.u_int = y
                self.u_plant, self.u_prev = self.u_prev, y
            else:
                self.u_int = self.u_plant = self.u_prev
                self.u_prev = y
            self.k += 1
        q, v = self._qv(model, ctx.x)
        F = float(xs[9])
        L = self.log
        L["time"].append(t); L["force"].append(F); L["velocity"].append(v); L["position"].append(q)
        L["power"].append(F * v); L["fexc"].append(fe); L["plant_vel"].append(xs[0])
        L["plant_pos"].append(xs[1]); L["plant_force"].append(xs[8]); L["dF"].append(self.u_int)
        L["dF_cmd"].append(self.u_cmd)

    def forces(self, model, ctx):
        F = float(ctx.plugin_states(self)[9])
        yield (self.pto, "joint", np.array([F]))

    def state_derivative(self, model, ctx, xs):
        fe = self._fexc(model, ctx.t, ctx.disp)
        A, Bu, Bv = self.plant["A"], self.plant["Bu"][:, 0], self.plant["Bv"][:, 0]
        dx = np.empty(10)
        dx[:9] = A @ xs[:9] + Bu * self.u_plant + Bv * fe
        dx[9] = self.u_int
        return dx

    @property
    def infeasibleCount(self):
        return self.mem_inf

    def arrays(self):
        return {k: np.asarray(v, float) for k, v in self.log.items()}


# =========================================================================================
# independent cross-check of the QP (scipy SLSQP) + KKT residuals
# =========================================================================================
def kkt_check(H, f, A, b, x):
    """Max constraint violation, complementarity and stationarity residual (lam >= 0 from NNLS on
    the active rows), relative to the problem scales."""
    from scipy.optimize import nnls
    r = A @ x - b
    viol = float(max(r.max(), 0.0))
    g = H @ x + f
    act = np.flatnonzero(r >= -1e-8 * np.maximum(1.0, np.abs(b)))
    if act.size:
        lam, res = nnls(A[act].T, -g)
    else:
        res = np.linalg.norm(g)
    return {"violation": viol, "n_active": int(act.size), "stationarity": float(res / max(np.linalg.norm(f), 1e-300))}


def slsqp_solve(H, f, A, b, x0=None):
    """Independent solve with scipy SLSQP (variables scaled by the dF bound)."""
    from scipy.optimize import minimize
    s = np.max(np.abs(b[:H.shape[0]])) if b.size else 1.0
    Hs, fs, As = H * s * s, f * s, A * s
    c = max(np.abs(Hs).max(), 1e-300)
    rn = np.linalg.norm(As, axis=1)
    rn[rn == 0] = 1.0
    res = minimize(lambda z: (0.5 * z @ Hs @ z + fs @ z) / c, np.zeros(H.shape[0]) if x0 is None else x0 / s,
                   jac=lambda z: (Hs @ z + fs) / c, method="SLSQP",
                   constraints=[{"type": "ineq", "fun": lambda z: (b - As @ z) / rn, "jac": lambda z: -As / rn[:, None]}],
                   options={"maxiter": 2000, "ftol": 1e-14})
    x = res.x * s
    return x, float(0.5 * x @ H @ x + f @ x), res
