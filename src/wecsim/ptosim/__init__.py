"""PTO-Sim: power take-off component library (port of WEC-Sim's ``WECSim_Lib_PTOSim.slx``).

* :class:`ptoSimClass` -- block parameters (``ptoSimClass.m``)
* blocks -- electric: :class:`DirectDriveLinearGenerator`, :class:`DirectDriveRotaryGenerator`,
  :class:`ElectricGeneratorEC`, :class:`SimpleDirectDrivePTO`; hydraulic: :class:`CheckValve`,
  :class:`CompressibleFluidPiston`, :class:`GasChargedAccumulator`, :class:`HydraulicMotor`,
  :class:`RectifyingCheckValve`; motion conversion: :class:`RotaryToLinearCrank`,
  :class:`RotaryToLinearAdjustableRod`
* :class:`PTOSimDiagram` -- wires blocks like the Simulink diagram and acts as a solver plugin
  driving a 'Translational PTO Actuation Force' / 'Rotational PTO Actuation Torque' PTO.
* generic glue blocks in :mod:`wecsim.ptosim.signals`; ready-made chains in
  :mod:`wecsim.ptosim.chains`.
"""
from .diagram import Block, PTOSimDiagram, response_bus, run_prescribed
from .electric import (DirectDriveLinearGenerator, DirectDriveRotaryGenerator, ElectricGeneratorEC,
                       SimpleDirectDrivePTO, inv_park, park)
from .hydraulic import (CheckValve, CompressibleFluidPiston, GasChargedAccumulator, HydraulicMotor,
                        RectifyingCheckValve, valve_flow)
from .motion import RotaryToLinearAdjustableRod, RotaryToLinearCrank
from .ptosim_class import TYPE_NUMBERS, ptoSimClass
from . import signals

BLOCKS = {
    "electricGen": ElectricGeneratorEC, "hydraulicCyl": CompressibleFluidPiston,
    "hydraulicAcc": GasChargedAccumulator, "rectCheckValve": RectifyingCheckValve,
    "hydraulicMotor": HydraulicMotor, "linCrank": RotaryToLinearCrank,
    "adjustableRod": RotaryToLinearAdjustableRod, "checkValve": CheckValve,
    "ddLinearGen": DirectDriveLinearGenerator, "ddRotaryGen": DirectDriveRotaryGenerator,
    "simpleDDPTO": SimpleDirectDrivePTO,
}


def setup_ptosim(ptoSim):
    """``initializeWecSim`` part for PTO-Sim: ``checkInputs`` and ``number = ii`` (1-based)."""
    for ii, p in enumerate(ptoSim, start=1):
        if p is None:
            continue
        p.checkInputs()
        p.setNumber(ii)
    return ptoSim


def make_block(ptosim, **kw):
    """Library block for a ``ptoSimClass`` according to its ``type``."""
    return BLOCKS[ptosim.type](ptosim, **kw)


__all__ = ["ptoSimClass", "TYPE_NUMBERS", "PTOSimDiagram", "Block", "response_bus", "run_prescribed", "signals",
           "DirectDriveLinearGenerator", "DirectDriveRotaryGenerator", "ElectricGeneratorEC",
           "SimpleDirectDrivePTO", "CheckValve", "CompressibleFluidPiston", "GasChargedAccumulator",
           "HydraulicMotor", "RectifyingCheckValve", "RotaryToLinearCrank",
           "RotaryToLinearAdjustableRod", "setup_ptosim", "make_block", "BLOCKS", "park",
           "inv_park", "valve_flow"]
