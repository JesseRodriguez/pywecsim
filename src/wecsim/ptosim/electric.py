"""PTO-Sim library, ``Electric`` section (``WECSim_Lib_PTOSim.slx``).

Equations transcribed block-by-block from the library XML:

Direct Drive Linear / Rotary Generator (``ptoSim.directLinearGenerator`` / ``directRotaryGenerator``)
    ``v = Response.velocity(3)`` (Selector index 3 in both library blocks), ``k = pi/tau_p``
    (linear) or ``pi*radius/tau_p`` (rotary), ``w_syn = k v``. Continuous states
    ``theta_d`` (IC ``theta_d_0``), ``lambda_sd`` (IC ``lambda_sd_0``), ``lambda_sq``::

        i_sd = (lambda_sd - lambda_fd)/Ls          i_sq = lambda_sq/Ls
        I_abc = invPark(theta_d, [i_sd, i_sq])     V_abc = Rload * I_abc
        v_sdq = Park(theta_d, V_abc)
        dtheta_d/dt  = w_syn
        dlambda_sd/dt =  w_syn*lambda_sq - Rs*i_sd + v_sd
        dlambda_sq/dt = -w_syn*lambda_sd - Rs*i_sq + v_sq
        F_em = k*lambda_fd*i_sq ; fric = Bfric*v ; force = fric + F_em   (block output)
        absPower = -v*force ; elecPower = -sum(Rload*I_abc.^2)

    Park (``ABCtoDQ``) ``d = sqrt(2/3)[a cos th + b cos(th-2pi/3) + c cos(th+2pi/3)]``,
    ``q = -sqrt(2/3)[a sin th + b sin(th-2pi/3) + c sin(th+2pi/3)]``; ``ABCtoDQ2`` is its
    transpose. Logged: absPower, force/Torque, fricForce/fricTorque, Ia..Ic, Va..Vc, vel, elecPower.

Electric Generator Equivalent Circuit (``ptoSim.electricGeneratorEC``)
    Inputs ``Tload`` [N m], ``Rload`` [ohm]. Two ``Discrete-Time Integrator`` (Forward Euler):
    current ``I`` (IC ``currentIni``) and shaft speed ``w`` [rad/s] (IC ``2*pi/60*wShaftIni``)::

        voltage = Rload*I ; torqueEM = Ke*I
        dI/dt = (-Ke*w - Ra*I - voltage)/La ; dw/dt = (torqueEM - bShaft*w - Tload)/Jem
        shaftSpeed = 60/(2 pi) w [rpm]

    Output bus ``EMOutput = {torqueEM, shaftSpeed}``; logged torqueEM, shaftSpeed, current, voltage.

Simple Direct Drive PTO (``ptoSim.simpleDirectDrivePTO``)
    Inputs ``Control Force`` and ``Velocity``; ``N`` = gearRatio::

        velocity = N*v
        genForce = 1/(L/R s + 1)[F_ctrl/N]          (Transfer Fcn, continuous state)
        inertiaForce = -J d/dt(velocity)             (Simulink Derivative block)
        fricForce = -b*velocity ; force = inertia + fric + gen ; Force (output) = N*force
        current = genForce/Kt ; voltage = Kt*velocity ; I2RLosses = R*current^2
        absPower = velocity*force ; elecPower = voltage*current + I2RLosses

    The ``Derivative`` block uses Simulink's numerical rule ``du/dt = (u(t)-u_k)/(t-t_k)`` with
    ``(t_k, u_k)`` the last major step (its ``1000*2*pi`` coefficient only affects linearisation).
"""
from __future__ import annotations

import numpy as np

from .diagram import Block

_C = 2 * np.pi / 3
_S23 = np.sqrt(2 / 3)


def park(theta, abc):
    """``ABCtoDQ`` subsystem: abc -> [d, q]."""
    a, b, c = abc
    d = _S23 * (a * np.cos(theta) + b * np.cos(theta - _C) + c * np.cos(theta + _C))
    q = -_S23 * (a * np.sin(theta) + b * np.sin(theta - _C) + c * np.sin(theta + _C))
    return np.array([d, q])


def inv_park(theta, dq):
    """``ABCtoDQ2`` subsystem: [d, q] -> abc."""
    d, q = dq
    return _S23 * np.array([d * np.cos(theta) - q * np.sin(theta),
                            d * np.cos(theta - _C) - q * np.sin(theta - _C),
                            d * np.cos(theta + _C) - q * np.sin(theta + _C)])


class _DirectDriveGenerator(Block):
    inputs = ("Response",)
    n_cont = 3
    _prop = ""
    _rotary = False

    def __init__(self, ptosim, index: int = 3):
        self.ptosim = ptosim
        g = lambda k: ptosim.param(self._prop, k)  # noqa: E731
        self.tau_p, self.Rs, self.Ls = g("tau_p"), g("Rs"), g("Ls")
        self.Rload, self.Bfric, self.lambda_fd = g("Rload"), g("Bfric"), g("lambda_fd")
        self.x0 = np.array([g("theta_d_0"), g("lambda_sd_0"), g("lambda_sq_0")])
        self.k = np.pi * (g("radius") if self._rotary else 1.0) / self.tau_p
        self.index = index - 1           # Selector 'Indices' (1-based) of the velocity 6-vector

    def init_cont(self):
        return self.x0.copy()

    def _electric(self, xc):
        th, lsd, lsq = xc
        isdq = np.array([(lsd - self.lambda_fd) / self.Ls, lsq / self.Ls])
        Iabc = inv_park(th, isdq)
        Vabc = self.Rload * Iabc
        return isdq, Iabc, Vabc, park(th, Vabc)

    def output(self, t, xc, xd, u):
        v = float(u["Response"]["velocity"][self.index])
        isdq, Iabc, Vabc, vsdq = self._electric(xc)
        Fem = self.k * self.lambda_fd * isdq[1]
        fric = self.Bfric * v
        force = fric + Fem
        return {self.outputs[0]: force, "fric": fric, "Fem": Fem, "vel": v, "isdq": isdq,
                "Iabc": Iabc, "Vabc": Vabc, "vsdq": vsdq,
                "elecPower": -float(np.sum(Vabc * Iabc)), "absPower": -v * force}

    def deriv(self, t, xc, xd, u, y):
        _, lsd, lsq = xc
        w = self.k * y["vel"]
        isd, isq = y["isdq"]
        vsd, vsq = y["vsdq"]
        return np.array([w, w * lsq - self.Rs * isd + vsd, -w * lsd - self.Rs * isq + vsq])

    def log(self, t, xc, xd, u, y):
        return [y["absPower"], y[self.outputs[0]], y["fric"], *y["Iabc"], *y["Vabc"], y["vel"],
                y["elecPower"]]

    def magnetic_energy(self, xc):
        """Stored magnetic energy ``((lambda_sd-lambda_fd)^2 + lambda_sq^2)/(2 Ls)`` (validation)."""
        return ((xc[1] - self.lambda_fd) ** 2 + xc[2] ** 2) / (2 * self.Ls)


class DirectDriveLinearGenerator(_DirectDriveGenerator):
    """'Direct Drive Linear Generator' (typeNum 9); output port ``Force``."""
    outputs = ("Force",)
    _prop = "directLinearGenerator"


class DirectDriveRotaryGenerator(_DirectDriveGenerator):
    """'Direct Drive Rotary Generator' (typeNum 10); output port ``Torque``.

    Note: the library block selects ``velocity(3)`` (copied from the linear block); pass
    ``index=5`` to drive it from a rotational PTO's response."""
    outputs = ("Torque",)
    _prop = "directRotaryGenerator"
    _rotary = True


class ElectricGeneratorEC(Block):
    """'Electric Generator Equivalent Circuit' (typeNum 1). Inputs ``Tload``, ``Rload``;
    output ``EMOutput`` = {'torqueEM', 'shaftSpeed' [rpm]}. Discrete (Forward Euler) states."""
    inputs = ("Tload", "Rload")
    outputs = ("EMOutput",)
    feedthrough = ()
    n_disc = 2

    def __init__(self, ptosim):
        self.ptosim = ptosim
        g = lambda k: ptosim.param("electricGeneratorEC", k)  # noqa: E731
        self.Ra, self.La, self.Ke, self.Jem, self.bShaft = g("Ra"), g("La"), g("Ke"), g("Jem"), g("bShaft")
        self.xd0 = np.array([g("currentIni"), 2 * np.pi / 60 * g("wShaftIni")])

    def init_disc(self):
        return self.xd0.copy()

    def output(self, t, xc, xd, u):
        I, w = xd
        return {"EMOutput": {"torqueEM": self.Ke * I, "shaftSpeed": w * 60 / (2 * np.pi)}}

    def rates(self, xd, u):
        I, w = xd
        voltage = float(u["Rload"]) * I
        dI = (-self.Ke * w - self.Ra * I - voltage) / self.La
        dw = (self.Ke * I - self.bShaft * w - float(u["Tload"])) / self.Jem
        return np.array([dI, dw]), voltage

    def update(self, t, xc, xd, u, y, dt):
        d, _ = self.rates(xd, u)
        return xd + dt * d

    def log(self, t, xc, xd, u, y):
        _, voltage = self.rates(xd, u)
        return [y["EMOutput"]["torqueEM"], y["EMOutput"]["shaftSpeed"], xd[0], voltage]


class SimpleDirectDrivePTO(Block):
    """'Simple Direct Drive PTO' (typeNum 11). Inputs ``Control Force`` and ``Velocity``
    (scalars), output ``Force`` (= gearRatio * force)."""
    inputs = ("Control Force", "Velocity")
    outputs = ("Force",)
    feedthrough = ("Velocity",)
    n_cont = 1

    def __init__(self, ptosim):
        self.ptosim = ptosim
        g = lambda k: ptosim.param("simpleDirectDrivePTO", k)  # noqa: E731
        self.Kt, self.N = g("torqueConstant"), g("gearRatio")
        self.J, self.b = g("drivetrainInertia"), g("drivetrainFriction")
        self.R, self.L = g("windingResistance"), g("windingInductance")
        self.tau = self.L / self.R
        self._mem = None        # Derivative block memory: [(t_prev, u_prev), (t_last, u_last)]

    def reset(self, dt):
        super().reset(dt)
        self._mem = None

    def _dudt(self, t, vg):
        m = self._mem
        if m is None:
            return 0.0
        (t0, u0), (t1, u1) = m
        if t - t1 > 1e-12:
            return (vg - u1) / (t - t1)
        return (u1 - u0) / (t1 - t0) if t1 - t0 > 1e-12 else 0.0

    def output(self, t, xc, xd, u):
        vg = self.N * float(u["Velocity"])
        gen = float(xc[0])
        inertia = -self.J * self._dudt(t, vg)
        fric = -self.b * vg
        force = inertia + fric + gen
        current = gen / self.Kt
        voltage = self.Kt * vg
        i2r = self.R * current ** 2
        return {"Force": self.N * force, "velocity": vg, "absPower": vg * force, "force": force,
                "inertiaForce": inertia, "fricForce": fric, "genForce": gen, "current": current,
                "voltage": voltage, "I2RLosses": i2r, "elecPower": voltage * current + i2r}

    def deriv(self, t, xc, xd, u, y):
        return np.array([(float(u["Control Force"]) / self.N - xc[0]) / self.tau])

    def major_hook(self, t, xc, xd, u, y):
        vg = y["velocity"]
        self._mem = ((t, vg), (t, vg)) if self._mem is None else (self._mem[1], (t, vg))

    def log(self, t, xc, xd, u, y):
        return [y[k] for k in ("velocity", "absPower", "force", "inertiaForce", "fricForce",
                               "genForce", "current", "voltage", "I2RLosses", "elecPower")]
