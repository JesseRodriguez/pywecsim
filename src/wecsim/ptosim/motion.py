"""PTO-Sim library, ``Motion Conversion`` section (``WECSim_Lib_PTOSim.slx``).

Both blocks take the ``AngularResponse`` bus of a rotational PTO (``theta = position(5)``,
``omega = velocity(5)``, the Simscape joint coordinate) and a linear ``Force`` (e.g. the piston's
``ForcePTO``), and output a ``LinearResponse`` bus (index 3 = linear position/velocity; the
acceleration is a ``Discrete Derivative`` of the linear velocity, IC 0) and the ``Torque`` for the
'Rotational PTO Actuation Torque' input. Equations (evaluated symbolically from the XML):

Rotary to Linear Crank (``ptoSim.linearCrank``: crank c, offset o, rodLength L)::

    s = (c cos th - o)/L ; cos_g = -sqrt(1 - s^2) ; sin_g = s
    x = c sin th + sqrt(L^2 - (c cos th - o)^2) - sqrt(L^2 - (c - o)^2)
    v = c cos th w + w (c cos th - o) c sin th / sqrt(L^2 - (c cos th - o)^2)        (= dx/dt)
    T = F/|cos_g| * (cos_g c cos th - sin_g c sin th)                                (= -F dx/dth)

Rotary to Linear Adjustable Rod (``ptoSim.adjustableRod``: crank c, offset o, rodInit R0)::

    h = sqrt(R0^2 - (c - o)^2) ; l = sqrt((c cos th - o)^2 + (h - c sin th)^2)
    x = l - R0 ; v = c w [(c sin th - h) cos th - (c cos th - o) sin th]/l           (= dl/dt)
    cos_g = (c sin th - h)/l ; sin_g = (c cos th - o)/l
    T = F c (cos_g cos th - sin_g sin th)                                            (= +F dl/dth)

Logged (typeNum 6/7): ptoTorque, angPosition, angVelocity.
"""
from __future__ import annotations

import numpy as np

from .diagram import Block


class _RotaryToLinear(Block):
    inputs = ("AngularResponse", "Force")
    outputs = ("LinearResponse", "Torque")
    n_disc = 1        # Discrete Derivative memory (previous linear velocity)
    _prop = ""

    def __init__(self, ptosim, index: int = 5):
        self.ptosim = ptosim
        self.index = index - 1
        self.dt = 1.0

    def kinematics(self, th, w):
        raise NotImplementedError

    def output(self, t, xc, xd, u):
        th = float(u["AngularResponse"]["position"][self.index])
        w = float(u["AngularResponse"]["velocity"][self.index])
        x, v, T_per_F = self.kinematics(th, w)
        F = float(u["Force"])
        pos, vel, acc = np.zeros(6), np.zeros(6), np.zeros(6)
        pos[2], vel[2] = x, v
        acc[2] = (v - xd[0]) / self.dt
        return {"LinearResponse": {"position": pos, "velocity": vel, "acceleration": acc},
                "Torque": T_per_F * F, "angPosition": th, "angVelocity": w}

    def update(self, t, xc, xd, u, y, dt):
        return np.array([y["LinearResponse"]["velocity"][2]])

    def log(self, t, xc, xd, u, y):
        return [y["Torque"], y["angPosition"], y["angVelocity"]]


class RotaryToLinearCrank(_RotaryToLinear):
    """'Rotary to Linear Crank' (typeNum 6).

    The library torque is ``T = -F dx/dq`` (``cos_g = -sqrt(1 - s^2)``), the opposite sign of the
    power-conserving ``+F dx/dq`` of the adjustable rod, so the block does work on the flap
    instead of extracting it. Kept by default (faithful port); ``power_conserving=True`` flips
    the torque sign."""

    def __init__(self, ptosim, index: int = 5, power_conserving: bool = False):
        super().__init__(ptosim, index)
        self.torque_sign = -1.0 if power_conserving else 1.0
        g = lambda k: ptosim.param("linearCrank", k)  # noqa: E731
        self.c, self.o, self.L = g("crank"), g("offset"), g("rodLength")

    def kinematics(self, th, w):
        c, o, L = self.c, self.o, self.L
        e = c * np.cos(th) - o
        r = np.sqrt(L ** 2 - e ** 2)
        x = c * np.sin(th) + r - np.sqrt(L ** 2 - (c - o) ** 2)
        v = c * np.cos(th) * w + w * e * c * np.sin(th) / r
        s = e / L
        abs_cos = np.sqrt(1 - s ** 2)
        cos_g = -abs_cos
        T_per_F = self.torque_sign * (cos_g * c * np.cos(th) - s * c * np.sin(th)) / abs_cos
        return x, v, T_per_F


class RotaryToLinearAdjustableRod(_RotaryToLinear):
    """'Rotary to Linear Adjustable Rod' (typeNum 7)."""

    def __init__(self, ptosim, index: int = 5):
        super().__init__(ptosim, index)
        g = lambda k: ptosim.param("adjustableRod", k)  # noqa: E731
        self.c, self.o, self.R0 = g("crank"), g("offset"), g("rodInit")
        self.h = np.sqrt(self.R0 ** 2 - (self.c - self.o) ** 2)

    def kinematics(self, th, w):
        c, o, h = self.c, self.o, self.h
        e = c * np.cos(th) - o
        f = h - c * np.sin(th)
        l = np.sqrt(e ** 2 + f ** 2)  # noqa: E741
        x = l - self.R0
        v = (-e * c * np.sin(th) * w + w * (c * np.sin(th) - h) * c * np.cos(th)) / l
        cos_g, sin_g = (c * np.sin(th) - h) / l, e / l
        T_per_F = cos_g * c * np.cos(th) - sin_g * c * np.sin(th)
        return x, v, T_per_F
