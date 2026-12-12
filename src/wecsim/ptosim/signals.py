"""Generic Simulink blocks used to wire PTO-Sim diagrams (the glue of the application models).

``Constant``, ``Gain``, ``Sum`` ('+-' sign string), ``Fcn`` (any Python function of the inputs),
``BusSelector`` (bus field, optional 1-based index), ``DiscretePID`` (Simulink 'PID Controller',
parallel form, discrete time, Forward Euler integrator, inherited sample time), ``Relay``,
``UnitDelay`` (``Delay`` with DelayLength 1) and ``TransferFcn1`` (``1/(tau s + 1)``).
"""
from __future__ import annotations

import numpy as np

from .diagram import Block


class Constant(Block):
    outputs = ("y",)

    def __init__(self, value):
        self.value = value

    def output(self, t, xc, xd, u):
        return {"y": self.value}


class Gain(Block):
    inputs = ("u",)
    outputs = ("y",)

    def __init__(self, k):
        self.k = k

    def output(self, t, xc, xd, u):
        return {"y": self.k * u["u"]}


class Sum(Block):
    """Simulink Sum with a sign string, e.g. ``Sum('+-')`` -> inputs u1, u2: y = u1 - u2."""
    outputs = ("y",)

    def __init__(self, signs: str = "++"):
        self.signs = signs.replace("|", "")
        self.inputs = tuple(f"u{i + 1}" for i in range(len(self.signs)))

    def output(self, t, xc, xd, u):
        y = 0.0
        for s, p in zip(self.signs, self.inputs):
            y = y + u[p] if s == "+" else y - u[p]
        return {"y": y}


class Fcn(Block):
    """``y = fn(*inputs)`` (direct feedthrough)."""
    outputs = ("y",)

    def __init__(self, fn, n_inputs: int = 1):
        self.fn = fn
        self.inputs = tuple(f"u{i + 1}" for i in range(n_inputs))

    def output(self, t, xc, xd, u):
        return {"y": self.fn(*(u[p] for p in self.inputs))}


class BusSelector(Block):
    """Select ``bus[field]`` (and element ``index``, 1-based, of a vector signal)."""
    inputs = ("bus",)
    outputs = ("y",)

    def __init__(self, field: str, index: int | None = None):
        self.field, self.index = field, index

    def output(self, t, xc, xd, u):
        v = u["bus"][self.field]
        return {"y": float(np.asarray(v).ravel()[self.index - 1]) if self.index else v}


class DiscretePID(Block):
    """Discrete 'PID Controller' (Form 'Parallel', D = 0, Forward Euler, Ts = simu.dt).

    ``y(k) = P e(k) + x_I(k)``; ``x_I(k+1) = x_I(k) + I Ts e(k)`` (IC ``x0``)."""
    inputs = ("e",)
    outputs = ("y",)
    n_disc = 1

    def __init__(self, P, I, x0: float = 0.0):  # noqa: E741
        self.P, self.I, self.x0 = float(P), float(I), float(x0)

    def init_disc(self):
        return np.array([self.x0])

    def output(self, t, xc, xd, u):
        return {"y": self.P * float(u["e"]) + xd[0]}

    def update(self, t, xc, xd, u, y, dt):
        return xd + self.I * dt * float(u["e"])


class Relay(Block):
    """Simulink Relay (switch on when u >= on, off when u <= off; held in between)."""
    inputs = ("u",)
    outputs = ("y",)
    n_disc = 1

    def __init__(self, on=0.0, off=0.0, on_value=1.0, off_value=0.0, initial_on=False):
        self.on, self.off, self.on_value, self.off_value = on, off, on_value, off_value
        self.initial_on = initial_on

    def init_disc(self):
        return np.array([1.0 if self.initial_on else 0.0])

    def _state(self, u, xd):
        if u >= self.on:
            return 1.0
        if u <= self.off:
            return 0.0
        return xd[0]

    def output(self, t, xc, xd, u):
        st = self._state(float(u["u"]), xd)
        return {"y": self.on_value if st else self.off_value, "state": st}

    def update(self, t, xc, xd, u, y, dt):
        return np.array([y["state"]])


class UnitDelay(Block):
    """``Delay`` (DelayLength 1, inherited sample time = dt): y(k) = u(k-1), y(0) = x0."""
    inputs = ("u",)
    outputs = ("y",)
    feedthrough = ()
    n_disc = 1

    def __init__(self, x0: float = 0.0):
        self.x0 = float(x0)

    def init_disc(self):
        return np.array([self.x0])

    def output(self, t, xc, xd, u):
        return {"y": xd[0]}

    def update(self, t, xc, xd, u, y, dt):
        return np.array([float(u["u"])])


class TransferFcn1(Block):
    """First-order low-pass ``1/(tau s + 1)`` (continuous state, IC ``x0``)."""
    inputs = ("u",)
    outputs = ("y",)
    feedthrough = ()
    n_cont = 1

    def __init__(self, tau: float, x0: float = 0.0):
        self.tau, self.x0 = float(tau), float(x0)

    def init_cont(self):
        return np.array([self.x0])

    def output(self, t, xc, xd, u):
        return {"y": float(xc[0])}

    def deriv(self, t, xc, xd, u, y):
        return np.array([(float(u["u"]) - xc[0]) / self.tau])
