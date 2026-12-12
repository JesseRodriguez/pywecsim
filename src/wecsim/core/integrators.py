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
FIXED_STEP = set(_TABLEAUX) | {"ode8", "ode14x", "ode1be"}


def integrate_fixed(model, x0, t0, dt, nsteps, solver="ode4", callback=None):
    """Explicit fixed-step RK integration with Simulink major/minor step semantics.

    Returns the state history (nsteps+1, nx). ``callback(i, t, x)`` is called at each major
    step after ``major_update`` (used for logging).
    """
    if solver not in _TABLEAUX:
        # ode8 / ode14x / ode1be: fall back to the closest high-accuracy explicit scheme
        solver = "ode5" if solver == "ode8" else "ode4"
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
