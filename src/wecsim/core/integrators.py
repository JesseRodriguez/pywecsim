"""Simulink-equivalent solvers.

Simulink's fixed-step solvers (ode1..ode8) take one *major* step per ``dt``. Blocks with discrete
sample times (e.g. the convolution integral, sampled at ``cicDt``) update their states only at
major steps; continuous blocks are evaluated at every minor (stage) time. We mirror that with a
``model`` object exposing:

* ``model.deriv(t, x) -> xdot``             continuous dynamics (may read discrete state)
* ``model.major_update(t, x)``              called once at each major step *before* stepping
                                            (discrete-state update, output logging)

Variable-step solvers (ode45, ode23, ode113, ode15s...) use scipy's ``solve_ivp`` with output
interpolated at ``dtOut`` and discrete states updated at the requested sample hits.
"""
from __future__ import annotations

import numpy as np

# Butcher tableaux of Simulink fixed-step solvers
_TABLEAUX = {
    "ode1": (np.array([[0.0]]), np.array([1.0]), np.array([0.0])),
    "ode2": (np.array([[0, 0], [1, 0.0]]), np.array([0.5, 0.5]), np.array([0, 1.0])),  # Heun
    "ode3": (np.array([[0, 0, 0], [0.5, 0, 0], [0, 0.75, 0]]),  # Bogacki-Shampine
             np.array([2 / 9, 1 / 3, 4 / 9]), np.array([0, 0.5, 0.75])),
    "ode4": (np.array([[0, 0, 0, 0], [0.5, 0, 0, 0], [0, 0.5, 0, 0], [0, 0, 1.0, 0]]),
             np.array([1 / 6, 1 / 3, 1 / 3, 1 / 6]), np.array([0, 0.5, 0.5, 1.0])),
    "ode5": (np.array([  # Dormand-Prince 5th order solution (fixed step)
        [0, 0, 0, 0, 0, 0],
        [1 / 5, 0, 0, 0, 0, 0],
        [3 / 40, 9 / 40, 0, 0, 0, 0],
        [44 / 45, -56 / 15, 32 / 9, 0, 0, 0],
        [19372 / 6561, -25360 / 2187, 64448 / 6561, -212 / 729, 0, 0],
        [9017 / 3168, -355 / 33, 46732 / 5247, 49 / 176, -5103 / 18656, 0]]),
        np.array([35 / 384, 0, 500 / 1113, 125 / 192, -2187 / 6784, 11 / 84]),
        np.array([0, 1 / 5, 3 / 10, 4 / 5, 8 / 9, 1.0])),
}


def _dormand_prince_8():
    """Simulink ``ode8``: Dormand-Prince RK8(7)13M (Prince & Dormand 1981), 8th-order weights."""
    c = np.array([0, 1 / 18, 1 / 12, 1 / 8, 5 / 16, 3 / 8, 59 / 400, 93 / 200, 5490023248 / 9719169821,
                  13 / 20, 1201146811 / 1299019798, 1, 1])
    rows = {
        1: {0: 1 / 18},
        2: {0: 1 / 48, 1: 1 / 16},
        3: {0: 1 / 32, 2: 3 / 32},
        4: {0: 5 / 16, 2: -75 / 64, 3: 75 / 64},
        5: {0: 3 / 80, 3: 3 / 16, 4: 3 / 20},
        6: {0: 29443841 / 614563906, 3: 77736538 / 692538347, 4: -28693883 / 1125000000,
            5: 23124283 / 1800000000},
        7: {0: 16016141 / 946692911, 3: 61564180 / 158732637, 4: 22789713 / 633445777,
            5: 545815736 / 2771057229, 6: -180193667 / 1043307555},
        8: {0: 39632708 / 573591083, 3: -433636366 / 683701615, 4: -421739975 / 2616292301,
            5: 100302831 / 723423059, 6: 790204164 / 839813087, 7: 800635310 / 3783071287},
        9: {0: 246121993 / 1340847787, 3: -37695042795 / 15268766246, 4: -309121744 / 1061227803,
            5: -12992083 / 490766935, 6: 6005943493 / 2108947869, 7: 393006217 / 1396673457,
            8: 123872331 / 1001029789},
        10: {0: -1028468189 / 846180014, 3: 8478235783 / 508512852, 4: 1311729495 / 1432422823,
             5: -10304129995 / 1701304382, 6: -48777925059 / 3047939560, 7: 15336726248 / 1032824649,
             8: -45442868181 / 3398467696, 9: 3065993473 / 597172653},
        11: {0: 185892177 / 718116043, 3: -3185094517 / 667107341, 4: -477755414 / 1098053517,
             5: -703635378 / 230739211, 6: 5731566787 / 1027545527, 7: 5232866602 / 850066563,
             8: -4093664535 / 808688257, 9: 3962137247 / 1805957418, 10: 65686358 / 487910083},
        12: {0: 403863854 / 491063109, 3: -5068492393 / 434740067, 4: -411421997 / 543043805,
             5: 652783627 / 914296604, 6: 11173962825 / 925320556, 7: -13158990841 / 6184727034,
             8: 3936647629 / 1978049680, 9: -160528059 / 685178525, 10: 248638103 / 1413531060},
    }
    A = np.zeros((13, 13))
    for i, r in rows.items():
        for j, v in r.items():
            A[i, j] = v
    b = np.array([14005451 / 335480064, 0, 0, 0, 0, -59238493 / 1068277825, 181606767 / 758867731,
                  561292985 / 797845732, -1041891430 / 1371343529, 760417239 / 1151165299,
                  118820643 / 751138087, -528747749 / 2220607170, 1 / 4])
    return A, b, c


_TABLEAUX["ode8"] = _dormand_prince_8()
FIXED_STEP = set(_TABLEAUX) | {"ode14x", "ode1be"}


def integrate_fixed(model, x0, t0, dt, nsteps, solver="ode4", callback=None):
    """Explicit fixed-step RK integration with Simulink major/minor step semantics.

    Returns the state history (nsteps+1, nx). ``callback(i, t, x)`` is called at each major
    step after ``major_update`` (used for logging).
    """
    if solver in ("ode1be", "ode14x"):
        return _integrate_implicit(model, x0, t0, dt, nsteps, solver, callback)
    A, b, c = _TABLEAUX[solver]
    s = len(b)
    x = np.array(x0, float)
    X = np.empty((nsteps + 1, x.size))
    K = np.empty((s, x.size))
    for i in range(nsteps + 1):
        t = t0 + i * dt
        model.major_update(t, x)
        X[i] = x
        if callback is not None:
            callback(i, t, x)
        if i == nsteps:
            break
        for k in range(s):
            xs = x if k == 0 else x + dt * (A[k, :k] @ K[:k])
            K[k] = model.deriv(t + c[k] * dt, xs)
        x = x + dt * (b @ K)
        x = model.post_step(x) if hasattr(model, "post_step") else x
    return X


def integrate_variable(model, x0, t0, t_end, dt_out, solver="ode45", rtol=1e-3, atol=1e-6,
                       max_step=None, callback=None):
    """Variable-step integration; discrete states are updated at the output sample hits."""
    from scipy.integrate import solve_ivp
    method = {"ode45": "RK45", "ode23": "RK23", "ode113": "DOP853", "ode15s": "BDF",
              "ode23s": "Radau", "ode23t": "Radau", "ode23tb": "Radau", "daessc": "BDF"}.get(solver, "RK45")
    n = int(round((t_end - t0) / dt_out))
    times = t0 + dt_out * np.arange(n + 1)
    X = np.empty((n + 1, len(x0)))
    x = np.array(x0, float)
    for i, t in enumerate(times):
        model.major_update(t, x)
        X[i] = x
        if callback is not None:
            callback(i, t, x)
        if i == n:
            break
        sol = solve_ivp(model.deriv, (t, times[i + 1]), x, method=method, rtol=rtol, atol=atol,
                        max_step=max_step or np.inf)
        if not sol.success:
            raise RuntimeError(f"{solver} failed at t={t}: {sol.message}")
        x = sol.y[:, -1]
        x = model.post_step(x) if hasattr(model, "post_step") else x
    return X


def _be_step(model, t, x, h, J=None, tol=1e-10, maxit=8):
    """One backward-Euler step x1 = x + h f(t+h, x1), Newton with a (frozen) FD Jacobian."""
    f0 = model.deriv(t + h, x)
    x1 = x + h * f0                      # explicit predictor
    n = x.size
    if J is None:
        J = np.empty((n, n))
        fx = model.deriv(t + h, x1)
        for k in range(n):
            e = 1e-7 * max(1.0, abs(x1[k]))
            xp = x1.copy(); xp[k] += e
            J[:, k] = (model.deriv(t + h, xp) - fx) / e
    Mn = np.eye(n) - h * J
    for _ in range(maxit):
        r = x1 - x - h * model.deriv(t + h, x1)
        dx = np.linalg.solve(Mn, -r)
        x1 = x1 + dx
        if np.linalg.norm(dx) <= tol * (1 + np.linalg.norm(x1)):
            break
    return x1, J


def _integrate_implicit(model, x0, t0, dt, nsteps, solver, callback):
    """Simulink ode1be (backward Euler, Newton) and ode14x (implicit extrapolation: backward-Euler
    solutions with 1..4 substeps combined by Aitken-Neville polynomial extrapolation in h)."""
    x = np.array(x0, float)
    X = np.empty((nsteps + 1, x.size))
    nmax = 1 if solver == "ode1be" else 4
    for i in range(nsteps + 1):
        t = t0 + i * dt
        model.major_update(t, x)
        X[i] = x
        if callback is not None:
            callback(i, t, x)
        if i == nsteps:
            break
        J = None
        T = []
        for n in range(1, nmax + 1):
            h = dt / n
            xn = x.copy()
            for k in range(n):
                xn, J = _be_step(model, t + k * h, xn, h, J)
            T.append(xn)
        # Aitken-Neville extrapolation to h -> 0 (BE error expands in powers of h)
        hs = [dt / n for n in range(1, nmax + 1)]
        P = list(T)
        for m in range(1, nmax):
            for j in range(nmax - 1, m - 1, -1):
                P[j] = P[j] + (P[j] - P[j - 1]) * hs[j] / (hs[j - m] - hs[j])
        x = P[-1]
        x = model.post_step(x) if hasattr(model, "post_step") else x
    return X
