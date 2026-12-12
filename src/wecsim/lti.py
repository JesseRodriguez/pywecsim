"""Minimal LTI helpers (Control System Toolbox ``tf`` subset) for translated WEC-Sim inputs and
user blocks (e.g. the 50 Hz low-pass filter ``tf(2*pi*50,[1 2*pi*50])`` of OWC/OrificeModel).

* :class:`TransferFunction` -- SISO ``num(s)/den(s)`` (continuous, or discrete with ``Ts``).
  ``freqresp(w)``, ``to_ss()`` (controllable canonical form, == ``ss(tf)`` up to a similarity
  transform), ``lsim(u, t)``, ``step(t)``; ``*``/``+`` with scalars and other transfer functions.
* :class:`TransferMatrix` -- MIMO matrix of SISO transfer functions (``[lpf 0; 0 lpf]``);
  ``to_ss()`` builds a (non-minimal) block realization, ``freqresp``, ``lsim``.
* :class:`LTIStates` -- continuous states of a state-space system for a pywecsim ``ForcePlugin``
  (``n_states``, ``deriv``, ``output``), i.e. a Simulink "Transfer Fcn"/"State-Space" block.
"""
from __future__ import annotations

import numpy as np
from scipy import signal

__all__ = ["TransferFunction", "TransferMatrix", "tf", "tf_matrix", "LTIStates"]


class TransferFunction:
    _is_lti = True

    def __init__(self, num, den=1.0, Ts=0.0):
        self.num = np.atleast_1d(np.asarray(num, float)).ravel()
        self.den = np.atleast_1d(np.asarray(den, float)).ravel()
        if not np.any(self.den):
            raise ValueError("denominator must be non-zero")
        self.Ts = float(Ts)

    # -- evaluation ------------------------------------------------------------------------
    def __call__(self, s):
        return np.polyval(self.num, s) / np.polyval(self.den, s)

    def freqresp(self, w):
        w = np.asarray(w, float)
        z = np.exp(1j * w * self.Ts) if self.Ts else 1j * w
        return self(z)

    def dcgain(self):
        return float(np.real(self(1.0 if self.Ts else 0.0)))

    def to_ss(self):
        if self.num.size > self.den.size:
            raise ValueError("improper transfer function")
        A, B, C, D = signal.tf2ss(self.num, self.den)
        return A, B, C, D

    def lsim(self, u, t, x0=None):
        if self.Ts:
            _, y, _ = signal.dlsim((self.num, self.den, self.Ts), np.asarray(u, float), t, x0)
            return np.ravel(y)
        _, y, _ = signal.lsim((self.num, self.den), np.asarray(u, float), np.asarray(t, float), X0=x0)
        return np.ravel(y)

    def step(self, t):
        return self.lsim(np.ones_like(np.asarray(t, float)), t)

    # -- algebra ---------------------------------------------------------------------------
    def _coerce(self, o):
        return o if isinstance(o, TransferFunction) else TransferFunction([float(o)], [1.0], self.Ts)

    def __mul__(self, o):
        o = self._coerce(o)
        return TransferFunction(np.polymul(self.num, o.num), np.polymul(self.den, o.den), self.Ts)

    __rmul__ = __mul__

    def __add__(self, o):
        o = self._coerce(o)
        return TransferFunction(np.polyadd(np.polymul(self.num, o.den), np.polymul(o.num, self.den)),
                                np.polymul(self.den, o.den), self.Ts)

    __radd__ = __add__

    def __neg__(self):
        return TransferFunction(-self.num, self.den, self.Ts)

    def __repr__(self):
        return f"TransferFunction(num={self.num.tolist()}, den={self.den.tolist()}, Ts={self.Ts:g})"


def tf(num, den=None, Ts=0.0):
    """MATLAB ``tf(num, den[, Ts])`` / ``tf(gain)``."""
    if isinstance(num, TransferFunction) and den is None:
        return num
    return TransferFunction(num, 1.0 if den is None else den, Ts)


class TransferMatrix:
    _is_lti = True

    def __init__(self, G):
        self.G = np.asarray(G, dtype=object)
        if self.G.ndim == 1:
            self.G = self.G[None, :]
        Ts = {g.Ts for g in self.G.ravel()}
        if len(Ts) != 1:
            raise ValueError("mixed sample times")
        self.Ts = Ts.pop()

    @property
    def shape(self):
        return self.G.shape

    def freqresp(self, w):
        w = np.atleast_1d(np.asarray(w, float))
        return np.array([[g.freqresp(w) for g in row] for row in self.G])    # (ny, nu, nw)

    def to_ss(self):
        """Block realization: each nonzero-dynamics element gets its own states."""
        ny, nu = self.G.shape
        As, Bs, Cs = [], [], []
        D = np.zeros((ny, nu))
        for i in range(ny):
            for j in range(nu):
                A, B, C, Dij = self.G[i, j].to_ss()
                D[i, j] = float(np.ravel(Dij)[0]) if np.size(Dij) else 0.0
                if A.size:
                    Bf = np.zeros((A.shape[0], nu)); Bf[:, j] = B.ravel()
                    Cf = np.zeros((ny, A.shape[0])); Cf[i, :] = C.ravel()
                    As.append(A); Bs.append(Bf); Cs.append(Cf)
        if not As:
            return np.zeros((0, 0)), np.zeros((0, nu)), np.zeros((ny, 0)), D
        from scipy.linalg import block_diag
        return block_diag(*As), np.vstack(Bs), np.hstack(Cs), D

    def lsim(self, u, t):
        A, B, C, D = self.to_ss()
        u = np.asarray(u, float).reshape(len(t), -1)
        if A.size == 0:
            return u @ D.T
        _, y, _ = signal.lsim((A, B, C, D), u, np.asarray(t, float))
        return np.asarray(y).reshape(len(t), -1)

    def __repr__(self):
        return f"TransferMatrix(shape={self.G.shape})"


def tf_matrix(rows):
    """Bracket concatenation of transfer functions and scalars (``[lpf 0; 0 lpf]``)."""
    if not rows or not isinstance(rows[0], list):
        rows = [rows]
    Ts = next((e.Ts for r in rows for e in r if isinstance(e, TransferFunction)), 0.0)
    G = [[e if isinstance(e, TransferFunction) else TransferFunction([float(e)], [1.0], Ts) for e in r]
         for r in rows]
    if len({len(r) for r in G}) != 1:
        raise ValueError("dimensions of arrays being concatenated are not consistent")
    return TransferMatrix(G)


class LTIStates:
    """Continuous state-space block (``xdot = A x + B u``, ``y = C x + D u``) for plugins."""

    def __init__(self, sys):
        A, B, C, D = sys.to_ss() if hasattr(sys, "to_ss") else sys
        self.A, self.B, self.C, self.D = (np.atleast_2d(np.asarray(m, float)) for m in (A, B, C, D))
        self.n = self.A.shape[0] if self.A.size else 0

    def deriv(self, x, u):
        return self.A @ x + self.B @ np.atleast_1d(u) if self.n else np.zeros(0)

    def output(self, x, u):
        y = self.D @ np.atleast_1d(u)
        return y + self.C @ x if self.n else y
