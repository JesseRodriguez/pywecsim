"""WEC-Sim_Applications/Controls/ReactiveWithPTO -- sphere, reactive (PI) controller driving a
PTO-Sim 'Simple Direct Drive PTO'.

reactiveWithPTO.slx, subsystem 'PI Controller + DD PTO':

* 'controller': ``F_ctrl = -Kp*velocity(3) - Ki*position(3)`` of the PTO Response bus, logged
  (``controller1_out``) as force and power ``F_ctrl*v`` (index 3);
* library 'Simple Direct Drive PTO' (ptoSim(1)) with inputs ``Control Force`` = F_ctrl and
  ``Velocity`` = velocity(3); its ``Force`` output (= gearRatio * (inertia + friction + generator
  force), the generator force lagging F_ctrl through the winding time constant L/R) is the
  actuation force of the 'Translational PTO Actuation Force' block.

Ported as :func:`wecsim.ptosim.chains.reactive_dd_diagram`. ``userDefinedFunctions.m`` averages
the last 10 wave periods: ideal controller power, mechanical (drivetrain) power ``absPower`` and
electrical power ``elecPower``; the example shows that the electrical power is much smaller than
the ideal mechanical power because of the reactive power circulating through the winding
resistance. Checks: ``absPower = inertia + friction + generator power`` and ``elecPower =
genForce*velocity + I^2 R`` at every step, and ``mean(controller power) ~ mean(absPower)``.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "applications") / "PTO-Sim"))
from _ptosim_common import cli, line_figure, load_ptosim_case, mean_last, run_case, savefig, shorten  # noqa: E402

from wecsim.ptosim.chains import reactive_dd_diagram  # noqa: E402

APP = "Controls/ReactiveWithPTO"
SLOW = False


def bar_figure(labels, values, ylabel, bad_positive=True):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 4.5))
    cols = [(0.8, 0.2, 0.2) if ((v > 0) == bad_positive) else (0.4, 0.8, 0.2) for v in values]
    ax.bar(labels, values, color=cols)
    ax.set_ylabel(ylabel)
    ax.tick_params(axis="x", labelrotation=45)
    ax.grid(True, axis="y")
    return fig


def main(short=False, outdir=None, show=False):
    case = load_ptosim_case(APP)
    if short:
        shorten(case, end_time=40, ramp_time=10)
    c = case["namespace"]["controller"][1].proportionalIntegral
    net = reactive_dd_diagram(case["pto"][0], case["ptoSim"][0], Kp=float(c.Kp), Ki=float(c.Ki))
    out = run_case(case, plugins=[net])
    o = out.ptoSim[0]
    t = o.time
    for name, y, yl, tt in (("pto_velocity", o.velocity, "Velocity (rad/s)", "PTO Velocity"),
                            ("shaft_torque", o.force, "Torque (Nm)", "PTO Shaft Torque"),
                            ("current", o.current, "Current (A)", "Generator Current"),
                            ("voltage", o.voltage, "Voltage (V)", "Generator Voltage"),
                            ("i2r_losses", o.I2RLosses, "Losses (W)", "I^2R Losses"),
                            ("electrical_power", o.elecPower, "Power (W)", "Electrical Power")):
        savefig(line_figure([(t, y)], "Time (s)", yl, tt), __file__, name, outdir, show)
    # controller1_out (logged at every major step == dt; decimate to dtOut like To Workspace)
    dec = net._decimation()
    tc = np.asarray(net.log_time)[::dec]
    ctrl_power = net.signal("controlPower")[::dec]
    T = float(case["waves"].period)
    meanControllerPower = mean_last(tc, ctrl_power, T)
    meanMechPower = mean_last(t, o.absPower, T)
    meanInertiaPower = mean_last(t, o.inertiaForce * o.velocity, T)
    meanDampingPower = mean_last(t, o.fricForce * o.velocity, T)
    meanGenPower = mean_last(t, o.genForce * o.velocity, T)
    meanElecPower = mean_last(t, o.elecPower, T)
    meanVIPower = mean_last(t, o.current * o.voltage, T)
    meanI2RLosses = mean_last(t, o.I2RLosses, T)
    for k, v in dict(meanControllerPower=meanControllerPower, meanMechPower=meanMechPower,
                     meanInertiaPower=meanInertiaPower, meanDampingPower=meanDampingPower,
                     meanGenPower=meanGenPower, meanElecPower=meanElecPower, meanVIPower=meanVIPower,
                     meanI2RLosses=meanI2RLosses).items():
        print(f"{k} = {v:.6g}")
    labels = ["Controller (Ideal)", "Mechanical (Drivetrain)", "Electrical (Generator)"]
    vals = np.array([meanControllerPower, meanMechPower, meanElecPower])
    savefig(bar_figure(labels, vals / 1000, "Power (kW)"), __file__, "mean_power", outdir, show)
    wp = float(case["waves"].power)
    savefig(bar_figure(labels, -vals / wp, "Capture Width (m)", bad_positive=False), __file__,
            "capture_width", outdir, show)
    # --- checks
    assert np.allclose(o.absPower, (o.inertiaForce + o.fricForce + o.genForce) * o.velocity, rtol=1e-9, atol=1e-6)
    assert np.allclose(o.elecPower, o.genForce * o.velocity + o.I2RLosses, rtol=1e-9, atol=1e-6)
    fa = out.ptos[0].forceActuation[:, 2]
    N = case["ptoSim"][0].simpleDirectDrivePTO.gearRatio
    assert np.allclose(fa, N * o.force, rtol=1e-9, atol=1e-6 * max(1.0, np.abs(fa).max()))
    assert meanControllerPower < 0 and meanMechPower < 0
    # the generator force follows F_ctrl/N through 1/(tau s + 1), tau = L/R ~ 11 ms << T, and the
    # drivetrain inertia/friction are small: mechanical power ~ ideal controller power
    assert abs(meanMechPower / meanControllerPower - 1) < 0.1, (meanMechPower, meanControllerPower)
    assert meanElecPower > meanMechPower        # electrical output is less than mechanical input
    return dict(meanControllerPower=meanControllerPower, meanMechPower=meanMechPower,
                meanElecPower=meanElecPower, meanI2RLosses=meanI2RLosses,
                captureWidthElec=-meanElecPower / wp)


if __name__ == "__main__":
    cli(main)
