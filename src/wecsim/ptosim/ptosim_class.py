"""``ptoSimClass`` -- mirrors ``source/objects/ptoSimClass.m`` (WEC-Sim v6/v7).

One instance per PTO-Sim library block. The block parameters are MATLAB structs, here
:class:`~wecsim.io.mlab.MStruct` (dicts with attribute access) with the same field names and
defaults as ``ptoSimClass.m`` ('NOT DEFINED' where WEC-Sim has no default), so a translated
``wecSimInputFile.m`` (``ptoSim(1).directLinearGenerator.Rs = 4.58``) works unchanged.

``type`` -> ``typeNum`` (used to name the logged signals, see ``io.response.PTOSIM_SIGNALS``)::

    'electricGen' 1, 'hydraulicCyl' 2, 'hydraulicAcc' 3, 'rectCheckValve' 4, 'hydraulicMotor' 5,
    'linCrank' 6, 'adjustableRod' 7, 'checkValve' 8, 'ddLinearGen' 9, 'ddRotaryGen' 10,
    'simpleDDPTO' 11
"""
from __future__ import annotations

import numpy as np

from ..io.mlab import MStruct

ND = "NOT DEFINED"

TYPE_NUMBERS = {
    "electricGen": 1, "hydraulicCyl": 2, "hydraulicAcc": 3, "rectCheckValve": 4,
    "hydraulicMotor": 5, "linCrank": 6, "adjustableRod": 7, "checkValve": 8,
    "ddLinearGen": 9, "ddRotaryGen": 10, "simpleDDPTO": 11,
}

# struct property -> {field: default}  (ptoSimClass.m property block, same order)
_DEFAULTS: dict[str, dict] = {
    "adjustableRod": dict(crank=ND, offset=ND, rodInit=ND),
    "checkValve": dict(k1=ND, rho=ND, pMax=ND, pMin=ND, k2=ND, Amin=ND, Amax=ND, Cd=ND),
    "directLinearGenerator": dict(tau_p=ND, theta_d_0=ND, Bfric=ND, lambda_sd_0=ND, Rs=ND,
                                  lambda_fd=ND, Ls=ND, lambda_sq_0=ND, Rload=ND),
    "directRotaryGenerator": dict(radius=ND, tau_p=ND, theta_d_0=ND, Bfric=ND, lambda_sd_0=ND,
                                  Rs=ND, lambda_fd=ND, Ls=ND, lambda_sq_0=ND, Rload=ND),
    "electricGeneratorEC": dict(Ra=0.1, La=0.1, Ke=0.1, Jem=0.1, bShaft=0.1, currentIni=0.0,
                                wShaftIni=0.0),
    "gasHydAccumulator": dict(vI0=0.1, pIprecharge=0.1),
    "hydPistonCompressible": dict(xi_piston=ND, Ap_A=ND, Ap_B=ND, bulkModulus=ND,
                                  pistonStroke=ND, pAi=ND, pBi=ND),
    "hydraulicMotor": dict(displacement=ND, effModel=ND, effTableShaftSpeed=ND,
                           effTableDeltaP=ND, effTableVolEff=ND, effTableMechEff=ND,
                           wNominal=ND, deltaPNominal=ND, visNominal=ND, densityNominal=ND,
                           effVolNom=ND, torqueNoLoad=ND, torqueVsPressure=ND, rho=ND,
                           viscosity=ND),
    "linearCrank": dict(crank=ND, offset=ND, rodLength=ND),
    "rectifyingCheckValve": dict(Cd=ND, Amax=ND, Amin=ND, pMax=ND, pMin=ND, rho=ND, k1=ND, k2=ND),
    "simpleDirectDrivePTO": dict(torqueConstant=ND, gearRatio=ND, drivetrainInertia=ND,
                                 drivetrainFriction=ND, windingResistance=ND,
                                 windingInductance=ND),
}


class ptoSimClass:
    """PTO-Sim block parameters (``ptoSimClass.m``)."""

    def __init__(self, type: str = ND):  # noqa: A002 - WEC-Sim name
        for prop, fields in _DEFAULTS.items():
            object.__setattr__(self, prop, MStruct(fields))
        self.type = type
        self.number = None
        self.typeNum = TYPE_NUMBERS.get(type)

    def checkInputs(self):
        """``ptoSimClass.checkInputs``: electricGeneratorEC / gasHydAccumulator fields are scalars."""
        for prop in ("electricGeneratorEC", "gasHydAccumulator"):
            for k, v in getattr(self, prop).items():
                if np.size(v) > 1:
                    raise ValueError(f"ptoSim.{prop}.{k} must be a scalar or empty")

    def setNumber(self, number):
        self.number = int(number)

    def param(self, prop: str, field: str):
        """Numeric value of ``self.<prop>.<field>`` (error if still 'NOT DEFINED')."""
        v = getattr(self, prop)[field]
        if isinstance(v, str):
            raise ValueError(f"ptoSim({self.number}).{prop}.{field} is not defined")
        a = np.asarray(v, float)
        return float(a) if a.ndim == 0 or a.size == 1 else a

    def __repr__(self):
        return f"ptoSimClass(type={self.type!r}, number={self.number})"
