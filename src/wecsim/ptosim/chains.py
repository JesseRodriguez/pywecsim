"""Ready-made PTO-Sim diagrams wired exactly like the WEC-Sim PTO-Sim applications.

* :func:`direct_drive_diagram`  -- RM3_DD_PTO: ``Response -> Direct Drive Linear Generator ->
  Force`` (the generator output is the actuation force).
* :func:`hydraulic_diagram`     -- RM3_cHydraulic_PTO / OSWEC_Hydraulic(_Crank)_PTO 'PTO-Sim'
  subsystem::

      [motion conversion] -> Compressible Fluid Piston <-> Rectifying Check Valve
      QC - Q_motor -> HP accumulator ; Q_motor + QD -> LP accumulator
      DeltaP = p_HP - p_LP -> Hydraulic Motor (Displ = 1) -> -Torque -> Generator EC (Tload)
      Rload = PID(ShaftSpeedRef - shaftSpeed) ; shaftSpeed -> motor
      actuation = ForcePTO (translational) or crank/rod Torque (rotational)

* :func:`reactive_dd_diagram`   -- Controls/ReactiveWithPTO 'PI Controller + DD PTO':
  ``F_ctrl = -Kp v - Ki x`` -> Simple Direct Drive PTO -> Force. The controller signals
  (``controller1_out``: force, power = F_ctrl*v) are probed as ``'controlForce'`` /
  ``'controlPower'``.
"""
from __future__ import annotations

from .diagram import PTOSimDiagram
from .electric import DirectDriveLinearGenerator, ElectricGeneratorEC, SimpleDirectDrivePTO
from .hydraulic import CompressibleFluidPiston, GasChargedAccumulator, HydraulicMotor, RectifyingCheckValve
from .motion import RotaryToLinearAdjustableRod, RotaryToLinearCrank
from .signals import BusSelector, DiscretePID, Fcn, Gain, Sum


def direct_drive_diagram(pto, ptosim, rotary_index=None) -> PTOSimDiagram:
    net = PTOSimDiagram(pto)
    if ptosim.type == "ddRotaryGen":
        from .electric import DirectDriveRotaryGenerator
        gen = DirectDriveRotaryGenerator(ptosim, index=rotary_index or 3)
        port = "gen.Torque"
    else:
        gen = DirectDriveLinearGenerator(ptosim)
        port = "gen.Force"
    net.add("gen", gen)
    net.connect("pto.response", "gen.Response")
    net.connect(port, "pto.force")
    return net


def hydraulic_diagram(pto, piston, rcv, acc_hp, acc_lp, motor, generator, shaft_speed_ref,
                      P, I, conversion=None, displacement=1.0) -> PTOSimDiagram:  # noqa: E741
    """Hydraulic PTO-Sim chain; ``conversion`` = ptoSimClass of a crank / adjustable rod (OSWEC)."""
    net = PTOSimDiagram(pto)
    net.add("piston", CompressibleFluidPiston(piston))
    net.add("rcv", RectifyingCheckValve(rcv))
    net.add("accHP", GasChargedAccumulator(acc_hp))
    net.add("accLP", GasChargedAccumulator(acc_lp))
    net.add("motor", HydraulicMotor(motor))
    net.add("gen", ElectricGeneratorEC(generator))
    net.add("qHP", Sum("+-"))
    net.add("qLP", Sum("++"))
    net.add("dP", Sum("+-"))
    net.add("tload", Gain(-1.0))
    net.add("speed", BusSelector("shaftSpeed"))
    net.add("err", Sum("+-"))
    net.add("pid", DiscretePID(P, I))
    if conversion is not None:
        cls = RotaryToLinearCrank if conversion.type == "linCrank" else RotaryToLinearAdjustableRod
        net.add("conv", cls(conversion))
        net.connect("pto.response", "conv.AngularResponse")
        net.connect("piston.ForcePTO", "conv.Force")
        net.connect("conv.LinearResponse", "piston.Response")
        net.connect("conv.Torque", "pto.force")
    else:
        net.connect("pto.response", "piston.Response")
        net.connect("piston.ForcePTO", "pto.force")
    net.connect("rcv.QA", "piston.QA")
    net.connect("rcv.QB", "piston.QB")
    net.connect("piston.PA", "rcv.PA")
    net.connect("piston.PB", "rcv.PB")
    net.connect("accHP.Pressure", "rcv.PC")
    net.connect("accLP.Pressure", "rcv.PD")
    net.connect("rcv.QC", "qHP.u1")
    net.connect("motor.FlowRate", "qHP.u2")
    net.connect("qHP.y", "accHP.FlowRate")
    net.connect("motor.FlowRate", "qLP.u1")
    net.connect("rcv.QD", "qLP.u2")
    net.connect("qLP.y", "accLP.FlowRate")
    net.connect("accHP.Pressure", "dP.u1")
    net.connect("accLP.Pressure", "dP.u2")
    net.connect("dP.y", "motor.DeltaP")
    net.connect(displacement, "motor.Displ")
    net.connect("speed.y", "motor.ShaftSpeed")
    net.connect("motor.Torque", "tload.u")
    net.connect("tload.y", "gen.Tload")
    net.connect("gen.EMOutput", "speed.bus")
    net.connect(shaft_speed_ref, "err.u1")
    net.connect("speed.y", "err.u2")
    net.connect("err.y", "pid.e")
    net.connect("pid.y", "gen.Rload")
    net.probe("Rload", "pid.y")
    return net


def reactive_dd_diagram(pto, ptosim, Kp, Ki) -> PTOSimDiagram:
    net = PTOSimDiagram(pto)
    net.add("vel", BusSelector("velocity", 3))
    net.add("pos", BusSelector("position", 3))
    net.add("ctrl", Fcn(lambda v, x: -Kp * v - Ki * x, 2))
    net.add("power", Fcn(lambda f, v: f * v, 2))
    net.add("dd", SimpleDirectDrivePTO(ptosim))
    net.connect("pto.response", "vel.bus")
    net.connect("pto.response", "pos.bus")
    net.connect("vel.y", "ctrl.u1")
    net.connect("pos.y", "ctrl.u2")
    net.connect("ctrl.y", "power.u1")
    net.connect("vel.y", "power.u2")
    net.connect("ctrl.y", "dd.Control Force")
    net.connect("vel.y", "dd.Velocity")
    net.connect("dd.Force", "pto.force")
    net.probe("controlForce", "ctrl.y")
    net.probe("controlPower", "power.y")
    return net

