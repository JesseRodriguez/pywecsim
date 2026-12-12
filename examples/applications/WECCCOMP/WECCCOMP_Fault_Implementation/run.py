"""WEC-Sim_Applications/WECCCOMP/WECCCOMP_Fault_Implementation -- WaveStar with faults.

Same mechanism as WECCCOMP/WECCCOMP but (Lindbeck & Tom, 2019):

* the revolute joints A, B, C are WEC-Sim 'Rotational PTO Actuation Torque' blocks wrapped in the
  user subsystems A_Revolute / B_Revolute / C_Revolute whose MATLAB Function 'friction' feeds back
  a Stribeck friction torque (viscous + breakaway + Coulomb) computed from the joint velocity
  (``w = -vel(5)``); the friction on A is only active for 55 s < time < 115 s (time = Ramp ->
  Rate Transition(simu.dt)) -- a temporary bearing fault;
* the Rotary controller is a damping controller (cc = 10, controller_init.m) and the MATLAB Function
  'addfault' corrupts every controller input (wave gauges, accelerometer, motor position) with
  white noise and random signal drop-outs (``rand < pDrop -> 0``);
* the root Rate Transition blocks sample float_accel and motor_pos at simu.dt.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "applications")))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import cli, load_case, run_case, savefig  # noqa: E402
from _wavestar import (RotaryController, evaluation_criteria, joint_state,  # noqa: E402
                       plot_user_functions, setup_linear_motor, validate)
from wecsim.core.solver import ForcePlugin  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402

APP = "WECCCOMP/WECCCOMP_Fault_Implementation"

#: mask parameters of A_Revolute / B_Revolute / C_Revolute
FRICTION = dict(brkwy_trq=0.25, brkwy_vel=0.1, Col_trq=0.2, visc_coef=0.001)


def friction_torque(w, brkwy_trq, brkwy_vel, Col_trq, visc_coef):
    """MATLAB Function 'friction' (Simscape rotational-friction equations)."""
    static_scale = np.sqrt(2 * np.e) * (brkwy_trq - Col_trq)
    static_thr = np.sqrt(2) * brkwy_vel
    Col_thr = brkwy_vel / 10
    return (visc_coef * w + static_scale * (w / static_thr * np.exp(-(w / static_thr) ** 2))
            + Col_trq * np.tanh(w / Col_thr))


class JointFriction(ForcePlugin):
    """A/B/C_Revolute: torque = friction(-vel(5)) into the joint's actuation-torque input.

    ``window``: (t_on, t_off) gate of A_Revolute (``if (55 < time) && (time < 115)``), where
    ``time`` is the Ramp sampled by 'Rate Transition1' (simu.dt) -- the last major-step time.
    The MATLAB Function itself has an inherited (continuous) rate: evaluated at every stage.
    """

    def __init__(self, ptos, windows=None, params=FRICTION):
        self.ptos = list(ptos)
        self.windows = windows or {}
        self.params = params
        self.t_major = 0.0
        self.log = {"time": []}

    def major_update(self, model, ctx):
        self.t_major = ctx.t

    def _torque(self, model, ctx, o):
        win = self.windows.get(o.name)
        if win is not None and not (win[0] < self.t_major < win[1]):
            return 0.0
        _, vel = joint_state(model, ctx.kin, ctx.x, o)
        return float(friction_torque(-vel, **self.params))

    def forces(self, model, ctx):
        for o in self.ptos:
            yield (o, "joint", np.array([self._torque(model, ctx, o)]))

    def outputs(self, model, ctx):
        return {}


class AddFault:
    """MATLAB Function 'addfault' (Rotary controller): drop-outs + white noise on every input.

    MATLAB's global rand/randn stream cannot be reproduced bit-for-bit; a seeded numpy Generator
    draws the same sequence of (rand, randn) pairs per signal and step.
    """

    SPEC = [  # (pDrop, noise std) for WS1, WS2, WS3, ACC, POS
        (0.2, 0.002), (0.18, 0.002), (0.15, 0.002), (0.08, 0.25), (0.03, 0.003)]

    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)

    def __call__(self, ws1, ws2, ws3, float_accel, time, pos):
        outs = []
        bias = drift = 0.0
        for (pDrop, sd), sig in zip(self.SPEC, (ws1, ws2, ws3, float_accel, pos)):
            x = self.rng.random()
            rn = sd * self.rng.standard_normal()
            outs.append(0.0 if x < pDrop else sig + bias + drift * time + rn)
        return tuple(outs)


def build(case, seed=0):
    pto = setup_linear_motor(case)
    ctrl = RotaryController(pto, case["waves"], case["namespace"], fault=AddFault(seed))
    rev = [o for o in case["pto"][1:]]                       # pto(2)=C, pto(3)=B, pto(4)=A
    fric = JointFriction(rev, windows={"A": (55.0, 115.0)})
    return pto, ctrl, fric


def main(short=False, outdir=None, show=False):
    case = load_case(APP)
    pto, ctrl, fric = build(case)
    out = run_case(case, plugins=[ctrl, fric], end_time=6.0 if short else None)
    p = out.ptos[0]
    t = np.asarray(p.time)
    # userDefinedFunctions.m (Fault): power = -forceActuation(:,3) .* velocity(:,3)
    power = -p.forceActuation[:, 2] * p.velocity[:, 2]
    ec = evaluation_criteria(t, power, -p.forceActuation[:, 2], p.position[:, 2])
    res, (tt, th, th_red, m) = validate(case, out, ctrl)
    sig = ctrl.signals()
    # held controller output == logged actuation force
    assert np.allclose(np.interp(t, sig["time"], sig["cmd_force"]), p.forceActuation[:, 2], atol=1e-9)
    # damping controller (cc = 10): the actuation opposes the motor velocity on average -> absorbs
    assert ec["power_average"] > 0, ec["power_average"]
    # addfault drop-out rates (statistical)
    drop = np.mean(np.asarray(sig["theta_meas"]) == 0.0)
    assert 0.0 < drop < 0.1, drop
    # friction: dissipative in every joint, A only inside its fault window
    fr = {}
    for o in case["pto"][1:]:
        po = [q for q in out.ptos if q.name == o.name][0]
        tq, w = po.forceActuation[:, 4], po.velocity[:, 4]
        assert np.all(tq * w <= 1e-12), o.name
        fr[o.name] = float(np.mean(-tq * w))
        if o.name == "A":
            assert np.all(tq[(t < 55) | (t > 115)] == 0.0)
    res.update({f"friction_loss_{k}": v for k, v in fr.items()})
    plot_user_functions(case, out, ec, __file__, outdir, show)
    fig, ax = plt.subplots(3, 1, sharex=True, figsize=(7, 7))
    ax[0].plot(sig["time"], sig["theta_meas"], lw=0.4, label="POS (faulted)")
    ax[0].plot(sig["time"], sig["theta"], label="Theta (true)")
    ax[0].set_ylabel("rad"); ax[0].legend(fontsize=7)
    ax[1].plot(sig["time"], sig["cmd_force"], lw=0.5); ax[1].set_ylabel("cmd_force (N)")
    for o in case["pto"][1:]:
        po = [q for q in out.ptos if q.name == o.name][0]
        ax[2].plot(t, po.forceActuation[:, 4], lw=0.5, label=f"{o.name} friction torque")
    ax[2].set_ylabel("N m"); ax[2].set_xlabel("Time (s)"); ax[2].legend(fontsize=7)
    savefig(fig, __file__, "faults_and_friction", outdir, show)
    return dict(mean_power=ec["power_average"], EC=ec["EC"], f_98=ec["f_98"], z_98=ec["z_98"],
                pos_dropout_rate=float(drop), **res)


if __name__ == "__main__":
    cli(main)
