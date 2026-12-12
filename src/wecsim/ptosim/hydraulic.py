"""PTO-Sim library, ``Hydraulic`` section (``WECSim_Lib_PTOSim.slx``).

Equations transcribed from the library XML (all integrators are ``Discrete-Time Integrator``
blocks, Forward Euler, inherited sample time = ``simu.dt``):

Check Valve (``ptoSim.checkValve``), input ``DeltaP``::

    A_v = Amin + (Amax-Amin)/2 * (1 + tanh(k2*(DeltaP - (pMax+pMin)/2)))
    Q   = Cd * A_v * sqrt(2*DeltaP*tanh(k1*DeltaP)/rho)

  (``DeltaP*tanh(k1*DeltaP) >= 0``: the flow is never negative -- reverse pressure only closes
  the valve down to the leakage area ``Amin``.) Logged: flowCheckValve, deltaPCheckValve.

Rectifying Check Valve (``ptoSim.rectifyingCheckValve``): four such valves (same law)::

    Q1 = V(PA-PC), Q2 = V(PB-PC), Q3 = V(PD-PB), Q4 = V(PD-PA)
    QA = Q4 - Q1, QB = Q3 - Q2, QC = Q1 + Q2, QD = -Q3 - Q4

Compressible Fluid Piston (``ptoSim.hydPistonCompressible``), inputs ``QA``, ``QB``, ``Response``
(``x = position(3)``, ``v = velocity(3)``)::

    dpA/dt = bulkModulus/Ap_A * (v*Ap_A + QA) / max(xi_piston - x, 1e-10)
    dpB/dt = bulkModulus * (QB - v*Ap_B) / max((x - xi_piston + pistonStroke)*Ap_B, 1e-10)
    ForcePTO = pB*Ap_B - pA*Ap_A                     (outputs ForcePTO, PA, PB)

Gas-Charged Hydraulic Accumulator (``ptoSim.gasHydAccumulator``), input ``FlowRate`` (inflow)::

    V = integral(FlowRate) (IC 0) ; pressure = pIprecharge * (vI0/(vI0 - V))^1.4

Hydraulic Motor (``ptoSim.hydraulicMotor``), inputs ``Displ`` (fraction), ``DeltaP`` [Pa],
``ShaftSpeed`` [rpm]; outputs ``Torque`` [N m], ``FlowRate`` [m^3/s]. Variant by ``effModel``:

* 1 analytical: ``T = D*Displ*dP/(1e6*2pi) - (T0 + kT*|Displ|*|dP|)*tanh(4*n/(0.01*wNominal))``,
  ``Q = D*Displ*n/(1e6*60) + dP*visNominal*densityNominal*(2pi/60*wNominal)*D/(1e6*2pi)
  *(1/effVolNom - 1)/(rho*viscosity*deltaPNominal)``
* 2 tabulated: ``T = D*Displ/(1e6*2pi)*dP*eta_mech``, ``Q = D*Displ*(2pi/60*n)/(1e6*2pi)/eta_vol``
  with 2-D linear lookups. **Library quirk (kept):** the lookup's first input (breakpoints
  ``effTableShaftSpeed``) is wired to ``DeltaP`` and the second (``effTableDeltaP``) to the shaft
  speed. This is irrelevant for constant efficiency tables (all WEC-Sim applications).
"""
from __future__ import annotations

import numpy as np

from .diagram import Block


def valve_flow(dp, Cd, Amax, Amin, pMax, pMin, rho, k1, k2):
    """Flow of the PTO-Sim check valve ('Check Valve' / each valve of 'Rectifying Check Valve')."""
    Av = Amin + (Amax - Amin) / 2 * (1 + np.tanh(k2 * (dp - (pMax + pMin) / 2)))
    return Cd * Av * np.sqrt(2 * dp * np.tanh(k1 * dp) / rho)


def _valve_params(ptosim, prop):
    return {k: ptosim.param(prop, k) for k in ("Cd", "Amax", "Amin", "pMax", "pMin", "rho", "k1", "k2")}


class CheckValve(Block):
    """'Check Valve' (typeNum 8): input ``DeltaP``, output ``Qcv``."""
    inputs = ("DeltaP",)
    outputs = ("Qcv",)

    def __init__(self, ptosim):
        self.ptosim = ptosim
        self.p = _valve_params(ptosim, "checkValve")

    def output(self, t, xc, xd, u):
        return {"Qcv": float(valve_flow(float(u["DeltaP"]), **self.p))}

    def log(self, t, xc, xd, u, y):
        return [y["Qcv"], float(u["DeltaP"])]


class RectifyingCheckValve(Block):
    """'Rectifying Check Valve' (typeNum 4): inputs PA, PB, PC, PD; outputs QA, QB, QC, QD."""
    inputs = ("PA", "PB", "PC", "PD")
    outputs = ("QA", "QB", "QC", "QD")

    def __init__(self, ptosim):
        self.ptosim = ptosim
        self.p = _valve_params(ptosim, "rectifyingCheckValve")

    def output(self, t, xc, xd, u):
        PA, PB, PC, PD = (float(u[k]) for k in self.inputs)
        Q1, Q2, Q3, Q4 = valve_flow(np.array([PA - PC, PB - PC, PD - PB, PD - PA]), **self.p)
        return {"QA": Q4 - Q1, "QB": Q3 - Q2, "QC": Q1 + Q2, "QD": -Q3 - Q4,
                "valves": np.array([Q1, Q2, Q3, Q4])}

    def log(self, t, xc, xd, u, y):
        return [y["QA"], y["QB"], y["QC"], y["QD"]]


class CompressibleFluidPiston(Block):
    """'Compressible Fluid Piston' (typeNum 2): inputs QA, QB, Response; outputs ForcePTO, PA, PB."""
    inputs = ("QA", "QB", "Response")
    outputs = ("ForcePTO", "PA", "PB")
    feedthrough = ()
    n_disc = 2

    def __init__(self, ptosim, index: int = 3):
        self.ptosim = ptosim
        g = lambda k: ptosim.param("hydPistonCompressible", k)  # noqa: E731
        self.xi, self.ApA, self.ApB = g("xi_piston"), g("Ap_A"), g("Ap_B")
        self.beta, self.stroke = g("bulkModulus"), g("pistonStroke")
        self.p0 = np.array([g("pAi"), g("pBi")])
        self.index = index - 1

    def init_disc(self):
        return self.p0.copy()

    def output(self, t, xc, xd, u):
        pA, pB = xd
        return {"ForcePTO": pB * self.ApB - pA * self.ApA, "PA": pA, "PB": pB}

    def rates(self, u):
        x = float(u["Response"]["position"][self.index])
        v = float(u["Response"]["velocity"][self.index])
        dpA = self.beta / self.ApA * (v * self.ApA + float(u["QA"])) / max(self.xi - x, 1e-10)
        dpB = self.beta * (float(u["QB"]) - v * self.ApB) / max((x - self.xi + self.stroke) * self.ApB, 1e-10)
        return np.array([dpA, dpB])

    def update(self, t, xc, xd, u, y, dt):
        return xd + dt * self.rates(u)

    def log(self, t, xc, xd, u, y):
        return [y["PA"], y["ForcePTO"], y["PB"]]


class GasChargedAccumulator(Block):
    """'Gas-Charged Hydraulic Accumulator' (typeNum 3): input FlowRate (in), output Pressure."""
    inputs = ("FlowRate",)
    outputs = ("Pressure",)
    feedthrough = ()
    n_disc = 1

    def __init__(self, ptosim):
        self.ptosim = ptosim
        self.vI0 = ptosim.param("gasHydAccumulator", "vI0")
        self.pI = ptosim.param("gasHydAccumulator", "pIprecharge")

    def pressure(self, V):
        return self.pI * (self.vI0 / (self.vI0 - V)) ** 1.4

    def output(self, t, xc, xd, u):
        return {"Pressure": self.pressure(xd[0])}

    def update(self, t, xc, xd, u, y, dt):
        return xd + dt * float(u["FlowRate"])

    def log(self, t, xc, xd, u, y):
        return [y["Pressure"], float(u["FlowRate"])]

    def gas_energy(self, V):
        """Work done on the gas (isentropic, n=1.4) from V=0: ``int p dV`` (validation helper)."""
        n = 1.4
        return self.pI * self.vI0 / (n - 1) * ((self.vI0 / (self.vI0 - V)) ** (n - 1) - 1)


class HydraulicMotor(Block):
    """'Hydraulic Motor' (typeNum 5): inputs Displ, DeltaP, ShaftSpeed [rpm]; outputs Torque,
    FlowRate. ``effModel`` 1 = analytical, 2 = tabulated (``ptoSim.hydraulicMotor.effModel``)."""
    inputs = ("Displ", "DeltaP", "ShaftSpeed")
    outputs = ("Torque", "FlowRate")

    def __init__(self, ptosim):
        self.ptosim = ptosim
        hm = ptosim.hydraulicMotor
        g = lambda k: ptosim.param("hydraulicMotor", k)  # noqa: E731
        self.D = g("displacement")
        self.effModel = int(g("effModel"))
        if self.effModel == 1:
            self.T0, self.kT, self.wNom = g("torqueNoLoad"), g("torqueVsPressure"), g("wNominal")
            leak = (g("visNominal") * g("densityNominal") * (2 * np.pi / 60 * g("wNominal"))
                    * self.D / (1e6 * 2 * np.pi) * (1 / g("effVolNom") - 1))
            self.leak_coef = leak / (g("rho") * g("viscosity") * g("deltaPNominal"))
        elif self.effModel == 2:
            from scipy.interpolate import RegularGridInterpolator
            # dim1 breakpoints = effTableShaftSpeed, dim2 = effTableDeltaP (Lookup_n-D, linear,
            # linear extrapolation)
            bp1 = np.asarray(hm.effTableShaftSpeed, float).ravel()
            bp2 = np.asarray(hm.effTableDeltaP, float).ravel()
            kw = dict(method="linear", bounds_error=False, fill_value=None)
            self.eta_mech = RegularGridInterpolator((bp1, bp2), np.asarray(hm.effTableMechEff, float), **kw)
            self.eta_vol = RegularGridInterpolator((bp1, bp2), np.asarray(hm.effTableVolEff, float), **kw)
        else:
            raise ValueError(f"hydraulicMotor.effModel must be 1 or 2, got {self.effModel}")

    def output(self, t, xc, xd, u):
        displ, dp, n = float(u["Displ"]), float(u["DeltaP"]), float(u["ShaftSpeed"])
        if self.effModel == 1:
            T_ideal = self.D * displ * dp / (1e6 * 2 * np.pi)
            T_fric = (self.T0 + self.kT * abs(displ) * abs(dp)) * np.tanh(4 * n / (0.01 * self.wNom))
            Q = self.D * displ * n / (1e6 * 60) + dp * self.leak_coef
            return {"Torque": T_ideal - T_fric, "FlowRate": Q}
        pt = np.array([[dp, n]])          # library wiring: (DeltaP -> dim 1, ShaftSpeed -> dim 2)
        em, ev = float(self.eta_mech(pt)[0]), float(self.eta_vol(pt)[0])
        T = self.D * displ / (1e6 * 2 * np.pi) * dp * em
        Q = (2 * np.pi / 60 * n) * (displ * self.D / (1e6 * 2 * np.pi)) / ev
        return {"Torque": T, "FlowRate": Q}

    def log(self, t, xc, xd, u, y):
        return [float(u["ShaftSpeed"]), y["Torque"], float(u["DeltaP"]), y["FlowRate"]]
