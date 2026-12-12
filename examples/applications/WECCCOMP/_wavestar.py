"""Shared pieces of the three WECCCOMP (WaveStar) application ports.

All three ``WaveStar.slx`` models share the same mechanism and the same user blocks:

* **Linear Motor** (``pto(1)``): a user copy of WEC-Sim's *Translational PTO Actuation Force*
  block -- ``Rigid Transform (Position)`` (``pto.location``) + ``Rigid Transform (Orientation)``
  (``pto.orientation.rotationMatrix``) on both the base (B port -> body(5) Motor) and the
  follower (F port -> body(4) BC rod) side of a Simscape *Prismatic Joint* with an
  ``InputForce`` actuation. The rigid transforms are exactly the joint frame that pywecsim's
  ``ptoClass`` builds from ``location``/``orientation``, so the block is ported as
  ``ptoClass(type='Translational PTO Actuation Force', base=5, follower=4)``. It closes the
  kinematic loop Frame-A-Arm-C-BC-Motor-B-Frame and becomes the solver's loop-closing (cut)
  joint (or a tree joint, depending on the other connections). Its ``InternalMechanics``
  subsystem logs ``Power = pto.damping * v^2`` (absorbed power positive, older WEC-Sim library
  convention) -- reproduced by :func:`fix_linear_motor_power`.
* **Wave Gauge 1..3** (FromWorkspace ``waves.waveAmpTimeViz(:,[1,j+1])``, sample time
  ``simu.dt``): :class:`WaveGauges`.
* **float_accel**: ``From acc1`` (body(1) acceleration) -> ``Selector [5]`` -> ``Delay 1``
  (one ``simu.dt`` step, IC 0): :meth:`WaveStarController.float_accel`.
* **lin2rot / Linear2Angular Conversion** (MATLAB Function blocks):
  ``L_BC = x + L_BC_neutral``, ``a_CAB = acos((L_BC^2-L_AB^2-L_AC^2)/(-2 L_AB L_AC))``,
  ``Theta = a_CAB - a_CAB_neutral``, ``K = L_AB L_AC sin(a_CAB) / L_BC`` (moment arm):
  :func:`linear_to_angular`.
* **WECCCOMP Controller (Rotary variant)** + **rot2lin conversion**:
  ``Mc = mc*float_accel + cc*LP(HP_diff(Theta)) + kc*Theta``,
  ``cmd_force = -sat(H_meas(z) Mc, +-McSat) / K``: :class:`RotaryController`.

All discrete blocks have an inherited sample time that resolves to the fixed solver step
``simu.dt`` (== ``xPcTs``): they are evaluated once per major step and their output is held
(zero-order hold) over the step, which is how ``major_update`` / ``forces`` are used below.
"""
from __future__ import annotations

import numpy as np

from wecsim.core.solver import ForcePlugin


def _plt():
    import matplotlib.pyplot as plt
    return plt

# ---------------------------------------------------------------------------------- geometry
GEOM = dict(a_CAB_neutral=1.170165, L_AB=0.412, L_AC=0.2, L_BC_neutral=0.381408)


def linear_to_angular(x, a_CAB_neutral=1.170165, L_AB=0.412, L_AC=0.2, L_BC_neutral=0.381408):
    """'Linear2Angular Conversion' subsystem: motor stroke x [m] -> (Theta [rad], moment arm K [m])."""
    L_BC = x + L_BC_neutral
    a_CAB = np.arccos((L_BC ** 2 - L_AB ** 2 - L_AC ** 2) / (-2.0 * L_AB * L_AC))
    return a_CAB - a_CAB_neutral, L_AB * L_AC * np.sin(a_CAB) / L_BC


# ---------------------------------------------------------------------------------- blocks
class DiscreteTF:
    """Simulink ``Discrete Transfer Fcn`` (num/den in z^-1, normalised by den[0], IC 0).

    ``step(u)`` returns y[k] (direct feed-through) and advances the state (transposed DF-II).
    """

    def __init__(self, num, den):
        num = np.atleast_1d(np.asarray(num, float)); den = np.atleast_1d(np.asarray(den, float))
        n = max(len(num), len(den))
        self.b = np.zeros(n); self.a = np.zeros(n)
        self.b[n - len(num):] = num          # Simulink pads the numerator on the left
        self.a[:len(den)] = den
        self.b /= self.a[0]; self.a /= self.a[0]
        self.z = np.zeros(n - 1)

    def output(self, u):
        return self.b[0] * u + (self.z[0] if len(self.z) else 0.0)

    def step(self, u):
        y = self.output(u)
        n = len(self.z)
        for i in range(n):
            nxt = self.z[i + 1] if i + 1 < n else 0.0
            self.z[i] = nxt + self.b[i + 1] * u - self.a[i + 1] * y
        return y


def velocity_filters(ns):
    """'Differentiator with break frequency' and 'First order LP filter' (controller_init.m)."""
    Ts, hp, lp = ns["xPcTs"], ns["HPfreq"]["vel"], ns["LPfreq"]["vel"]
    w_hp, w_lp = 2 * np.pi * hp, 2 * np.pi * lp
    diff = DiscreteTF(np.array([1.0, -1.0]) * 2 * w_hp, [2 + w_hp * Ts, w_hp * Ts - 2])
    lpf = DiscreteTF(np.array([1.0, 1.0]) * Ts * w_lp, [2 + Ts * w_lp, Ts * w_lp - 2])
    return diff, lpf


#: 'comand torque to measured torque dynamics' of the *Rotary* rot2lin conversion
H_MEAS_ROTARY = ([0.96294775, -1.92342278, 0.96053421], [1.00000000, -1.99777700, 0.99783206])
#: same block of the (inactive) *Linear* variant
H_MEAS_LINEAR = ([0.9821, -1.9618, 0.9797], [1.0000, -1.9978, 0.9978])


class WaveGauges:
    """FromWorkspace 'Wave Gauge 1..3' (``waves.waveAmpTimeViz``, linear interpolation)."""

    def __init__(self, waves):
        v = waves.waveAmpTimeViz
        self.data = None if v is None else np.asarray(v, float)

    def __call__(self, t):
        if self.data is None:
            return np.zeros(3)
        return np.array([np.interp(t, self.data[:, 0], self.data[:, j])
                         for j in range(1, self.data.shape[1])])


# ---------------------------------------------------------------------------------- PTO setup
def setup_linear_motor(case):
    """Turn ``pto(1)`` into the 'Linear Motor' block: Motor (body 5) -> BC rod (body 4)."""
    pto = case["pto"][0]
    pto.type = "Translational PTO Actuation Force"
    pto.base, pto.follower = 5, 4
    return pto


def joint_state(model, kin, x, obj):
    """(position, velocity) of a 1-DOF PTO/constraint, tree or loop-closing joint."""
    for j, (_, o) in enumerate(model.joint_owner):
        if o is obj:
            jt = model.mbs.joints[j]
            q, u = model._split(x)
            return float(q[jt.q_slice][0]), float(u[jt.u_slice][0])
    for k, (_, o) in enumerate(model.cut_owner):
        if o is obj:
            jt = model.mbs.cut_joints[k]
            rel = model.mbs.cut_relative(kin, k)
            if o.jointType() in ("translational", "prismatic"):
                ax = rel["RA"] @ jt.lin_axes[0]
                return float(rel["d"] @ ax), float(rel["v_rel"] @ ax)
            ax = rel["RA"] @ jt.rot_axes[0]
            Rrel = rel["RA"].T @ rel["RB"]
            a = jt.rot_axes[0]
            qv = float(np.arctan2(a @ np.array([Rrel[2, 1] - Rrel[1, 2], Rrel[0, 2] - Rrel[2, 0],
                                                Rrel[1, 0] - Rrel[0, 1]]) / 2, (np.trace(Rrel) - 1) / 2))
            return qv, float(rel["w_rel"] @ ax)
    raise ValueError(f"joint {getattr(obj, 'name', obj)!r} not found")


# ---------------------------------------------------------------------------------- controllers
class WaveStarController(ForcePlugin):
    """Base plugin: samples the sensors at every major step (sample time simu.dt), calls
    :meth:`step` and holds the commanded motor force ``cmd_force`` over the step."""

    def __init__(self, pto, waves):
        self.pto = pto
        self.gauges = WaveGauges(waves)
        self.cmd_force = 0.0
        self.log = {}

    def setup(self, model):
        self.dt = float(model.simu.dt)
        self.cmd_force = 0.0

    def float_accel(self, model):
        """'float_accel': body(1) pitch acceleration through a 1-step Delay (IC 0)."""
        buf = model._acc_buf
        return float(buf[-1][1][0, 4]) if buf else 0.0

    def _rec(self, **kw):
        for k, v in kw.items():
            self.log.setdefault(k, []).append(v)

    def major_update(self, model, ctx):
        x_m, v_m = joint_state(model, ctx.kin, ctx.x, self.pto)
        self.cmd_force = float(self.step(model, ctx.t, x_m, v_m, self.float_accel(model),
                                         self.gauges(ctx.t)))
        self._rec(time=ctx.t, motor_pos=x_m, motor_vel=v_m, cmd_force=self.cmd_force)

    def step(self, model, t, x_motor, v_motor, float_accel, gauges):
        raise NotImplementedError

    def forces(self, model, ctx):
        yield (self.pto, "joint", np.array([self.cmd_force]))

    def signals(self):
        return {k: np.asarray(v) for k, v in self.log.items()}


class RotaryController(WaveStarController):
    """Controller variant 'Rotary' (active, ``LabelModeActiveChoice = VSS_Rotary``).

    ``fault`` (optional): callable ``(ws1, ws2, ws3, float_accel, time, pos) -> (WS1, WS2, WS3,
    ACC, POS)`` inserted between lin2rot and the controller (Fault_Implementation 'addfault').
    """

    def __init__(self, pto, waves, ns, fault=None, h_meas=H_MEAS_ROTARY):
        super().__init__(pto, waves)
        self.ns = ns
        self.mc, self.cc, self.kc = float(ns["mc"]), float(ns["cc"]), float(ns["kc"])
        self.McSat = float(ns["McSat"])
        self.fault = fault
        self.h_meas = h_meas
        self.geom = {k: float(ns.get(k, v)) for k, v in GEOM.items()}

    def setup(self, model):
        super().setup(model)
        self.diff, self.lpf = velocity_filters(self.ns)
        self.tf = DiscreteTF(*self.h_meas)

    def step(self, model, t, x_motor, v_motor, float_accel, gauges):
        theta, K = linear_to_angular(x_motor, **self.geom)          # lin2rot conversion
        ws, acc, pos = gauges, float_accel, theta
        if self.fault is not None:                                  # addfault (Rotary only)
            w1, w2, w3, acc, pos = self.fault(gauges[0], gauges[1], gauges[2], float_accel, t, theta)
            ws = np.array([w1, w2, w3])
        vel = self.lpf.step(self.diff.step(pos))                    # LP(HP-differentiator)
        Mc = self.mc * acc + self.cc * vel + self.kc * pos          # WECCCOMP Controller
        Mc_sat = float(np.clip(self.tf.step(Mc), -self.McSat, self.McSat))   # rot2lin
        cmd = -Mc_sat / K
        self._rec(theta=theta, moment_arm=K, theta_meas=pos, vel_filt=vel, Mc=Mc, Mc_sat=Mc_sat,
                  float_accel=float_accel, acc_meas=acc, gauges=gauges.copy(), gauges_meas=ws)
        return cmd


# ---------------------------------------------------------------------------------- post-processing
def fix_linear_motor_power(output, pto):
    """Linear Motor 'InternalMechanics' (user copy of the old library block):
    Force = -k x - c v ; Power = c * v^2  (absorbed power positive)."""
    p = output.ptos[0]
    v = np.asarray(p.velocity)[:, 2]
    pw = np.zeros_like(np.asarray(p.powerInternalMechanics))
    pw[:, 2] = float(pto.damping) * v ** 2
    p.powerInternalMechanics = pw
    return p


def evaluation_criteria(time, power, pto_force, pto_disp, t0=25.0, eff=0.7, f_max=60.0, z_max=0.08):
    """userDefinedFunctions.m: electrical power with 70 % efficiency and the WECCCOMP EC."""
    time = np.asarray(time, float)
    if time[-1] <= t0:                       # short runs: use the second half instead of t > 25 s
        t0 = time[0] + 0.5 * (time[-1] - time[0])
    ii = int(np.searchsorted(time, t0 - 1e-9))
    p = np.asarray(power)[ii:]
    p_eff = np.where(p >= 0, p * eff, p / eff)
    f98 = np.percentile(np.abs(np.asarray(pto_force)[ii:]), 98)
    z98 = np.percentile(np.abs(np.asarray(pto_disp)[ii:]), 98)
    pavg = float(np.mean(p_eff)) if p_eff.size else 0.0
    pabs = float(np.mean(np.abs(p_eff))) if p_eff.size else 0.0
    P98 = np.percentile(np.abs(p_eff), 98) if p_eff.size else 0.0
    with np.errstate(divide="ignore", invalid="ignore"):
        EC = pavg / (2 + f98 / f_max + z98 / z_max - pabs / P98)
    return dict(ii=ii, power=p, power_eff=p_eff, f_98=float(f98), z_98=float(z98),
                power_average=pavg, power_abs_average=pabs, P98=float(P98), EC=float(EC))


def linkage_check(output):
    """Kinematic consistency of the 4-bar linkage: motor stroke vs. float pitch.

    Rotating C rigidly with the arm about A by the float pitch, the stroke must equal
    ``|BC|_0 - |BC|(pitch)`` (PTO z points from C to B). Returns the max abs error [m].
    """
    A = np.array([-0.438, 0.302]); B = np.array([-0.438, 0.714]); C0 = np.array([-0.6214398, 0.3816858])
    th = np.asarray(output.bodies[0].position)[:, 4]
    d = C0 - A
    Cx = A[0] + d[0] * np.cos(th) + d[1] * np.sin(th)
    Cz = A[1] - d[0] * np.sin(th) + d[1] * np.cos(th)
    stroke = np.hypot(*(C0 - B)) - np.hypot(Cx - B[0], Cz - B[1])
    return float(np.max(np.abs(np.asarray(output.ptos[0].position)[:, 2] - stroke)))


def exc_moment_about_A(F_exc, theta, LAfloat=0.54875, Theta0=np.deg2rad(26.9527)):
    """NMPC 'Transform excitation forces in excitation Moment around A' (transfExcMoment)."""
    F = np.atleast_2d(F_exc)
    return -LAfloat * F[:, 0] * np.sin(Theta0 + theta) - F[:, 2] * LAfloat * np.cos(Theta0 + theta) + F[:, 4]


def reduced_model(dt, LAfloat=0.54875):
    """The authors' 1-DOF linear model of the arm (NMPC controller_init.m), ZOH-discretised.

    States [theta, theta_dot, radiation states (2)], input = total moment about A.
    """
    from scipy.linalg import expm
    from scipy.io import loadmat
    from _common import app_dir

    m = loadmat(app_dir("WECCCOMP/WECCCOMP_Nonlinear_Model_Predictive") / "waveData" / "radM_matrices.mat",
                squeeze_me=True)
    Ar, Br, Cr, Dr = np.atleast_2d(m["Ar"]), np.atleast_1d(m["Br"]), np.atleast_1d(m["Cr"]), float(m["Dr"])
    J, Jinf, Khs, bv = 1.04, 0.4805, 92.33, 1.8
    Jt = J + Jinf
    n = Ar.shape[1]
    Ac = np.zeros((2 + n, 2 + n))
    Ac[0, 1] = 1.0
    Ac[1, 0] = -Khs / Jt; Ac[1, 1] = -(Dr + bv) / Jt; Ac[1, 2:] = -Cr / Jt
    Ac[2:, 1] = Br; Ac[2:, 2:] = Ar
    Bc = np.zeros(2 + n); Bc[1] = 1.0 / Jt
    M = np.zeros((3 + n, 3 + n)); M[:2 + n, :2 + n] = Ac * dt; M[:2 + n, 2 + n] = Bc * dt
    E = expm(M)
    return dict(Ad=E[:2 + n, :2 + n], Bd=E[:2 + n, 2 + n], Ar=Ar, Br=Br, Cr=Cr, Dr=Dr, Jt=Jt, Khs=Khs, bv=bv)


def simulate_reduced(t, M_in, dt=None):
    """Simulate the reduced linear model (ZOH on a uniform time grid) driven by M_in(t)."""
    t = np.asarray(t, float)
    dt = float(t[1] - t[0]) if dt is None else dt
    rm = reduced_model(dt)
    x = np.zeros(rm["Ad"].shape[0]); th = np.zeros(len(t))
    for k in range(len(t)):
        th[k] = x[0]
        x = rm["Ad"] @ x + rm["Bd"] * M_in[k]
    return th


# ---------------------------------------------------------------------------------- app helpers
def plot_user_functions(case, out, ec, run_file, outdir, show, tag=""):
    """userDefinedFunctions.m figures."""
    from _common import savefig
    waves, simu = case["waves"], case["simu"]
    fig, ax = _plt().subplots()
    waves.plotElevation(simu.rampTime, ax=ax)
    wa = np.asarray(waves.waveAmpTime)
    ax.plot([25, 25], [1.5 * wa[:, 1].min(), 1.5 * wa[:, 1].max()])
    leg = ["eta", "rampTime", "powerCalcTime"]
    if waves.waveAmpTimeViz is not None:                 # Wave Gauge 1..3 (marker locations)
        viz = np.asarray(waves.waveAmpTimeViz)
        for j in range(1, viz.shape[1]):
            ax.plot(viz[:, 0], viz[:, j], lw=0.6)
            leg.append(f"wave gauge {j} (x={np.atleast_2d(waves.marker.location)[j - 1, 0]:.2f})")
    ax.legend(leg, fontsize=7)
    ax.set_xlim(0, simu.endTime)
    savefig(fig, run_file, f"waves_elevation{tag}", outdir, show)
    try:
        fig = waves.plotSpectrum()
        fig = fig if hasattr(fig, "savefig") else _plt().gcf()
        savefig(fig, run_file, f"waves_spectrum{tag}", outdir, show)
    except Exception:  # noqa: BLE001  (MATLAB: try ... catch)
        _plt().close("all")
    savefig(out.plotResponse(1, 5), run_file, f"float_pitch_response{tag}", outdir, show)
    savefig(out.plotForces(1, 5), run_file, f"float_pitch_forces{tag}", outdir, show)
    t = ec["t"] if "t" in ec else np.asarray(out.ptos[0].time)[ec["ii"]:]
    fig, ax = _plt().subplots()
    ax.plot(t, ec["power"], t, ec["power_eff"])
    ax.set_xlim(min(25, t[0]), None); ax.set_xlabel("Time (s)"); ax.set_ylabel("Power (W)")
    ax.set_title(f"body1 ({out.bodies[0].name}) Power")
    ax.legend(["power", "power w/eff"])
    savefig(fig, run_file, f"power{tag}", outdir, show)


def validate(case, out, ctrl):
    """Physics checks shared with the other WECCCOMP apps."""
    res = {}
    t = np.asarray(out.bodies[0].time)
    for b in out.bodies:
        assert np.all(np.isfinite(b.position)) and np.all(np.isfinite(b.forceTotal))
    # linkage kinematics: motor stroke == |BC|0 - |BC|(float pitch)
    res["linkage_err"] = linkage_check(out)
    assert res["linkage_err"] < 1e-6, res["linkage_err"]
    # Frame stays fixed, A/B/C are pure revolutes about y
    assert np.max(np.abs(out.bodies[2].position[:, :3] - out.bodies[2].position[0, :3])) < 1e-6
    sig = ctrl.signals()
    # lin2rot: Theta is (to first order) stroke / moment arm
    x, th, K = sig["motor_pos"], sig["theta"], sig["moment_arm"]
    res["theta_lin_err"] = float(np.max(np.abs(th - x / K)))
    # cross-check with the authors' reduced 1-DOF linear model (NMPC controller_init.m):
    # drive it with the excitation moment about A computed from this run's float excitation
    # force and compare the arm angle after the ramp (means removed: static settling offset).
    Fe = np.asarray(out.bodies[0].forceExcitation)
    Mexc = exc_moment_about_A(Fe, np.interp(t, sig["time"], th))
    # + PTO moment about A (ptoM = cmd_force * K, sign convention of the NMPC rot2lin block)
    k = np.clip(np.searchsorted(sig["time"], t + 1e-12) - 1, 0, len(sig["time"]) - 1)   # ZOH
    Mpto = np.asarray(sig["cmd_force"])[k] * np.asarray(sig["moment_arm"])[k]
    th_red = simulate_reduced(t, Mexc + Mpto)
    m = t > min(max(case["simu"].rampTime, 0.25 * t[-1]), 0.5 * t[-1])
    a, b = th[: len(t)][m] - th[: len(t)][m].mean(), th_red[m] - th_red[m].mean()
    res["reduced_model_corr"] = float(np.corrcoef(a, b)[0, 1])
    res["reduced_model_std_ratio"] = float(np.std(a) / np.std(b))
    res["theta_std"] = float(np.std(a))
    return res, (t, th[: len(t)], th_red, m)
