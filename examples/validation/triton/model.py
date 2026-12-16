"""pywecsim model of the Triton 1:30 tank model (floating configuration, WT16-18).

Bodies (one Capytaine BEM, interactions included, see ``bem_triton.py``):

1. surface float: linear radiation/diffraction + linear hydrostatics, Morison drag elements
   (relative velocity) for viscous damping;
2. reaction ring: BEM added mass/damping/excitation (2.08 m deep in 2.7 m of water the ring
   still sees ~50 % of the surface pressure at Tp = 3.5 s), Morison drag (relative velocity,
   coefficients from D5 Figs. 6 and 8).

Both are free (Floating 6DOF).  Two plugins couple them:

* :class:`TendonPTOPlugin`: three tension-only tendons between the hull fairleads and the ring
  padeyes, each in series with its PTO.  The PTO payout ``s`` (= r_sheave * theta) is a state:
  the tendon (stiffness ``k_t``) carries ``T = k_t max(d - L0 - s, 0)`` and the massless
  sheave balances it with the identified spring, shear-thinning damper and end stop,
  ``T = F0 + k s + F_d(s_dot) + F_e(s)``, i.e. ``s_dot = F_d^-1(T - F0 - k s - F_e(s))``.
  A slack tendon (T = 0) lets the spring reel the sheave in.
* :class:`QuasiStaticMooringPlugin`: bow and stern legs (upper line + steel spring, surface
  line float, lower line + rubber spring to an anchor on the floor), solved quasi-statically
  every step for the line-float position; tension-only.

Static balance: the model starts in the drawing geometry with the *measured* still-water tendon
tensions.  The residual static wrench on each body (from the reconstructed hull's centre of
buoyancy, the undocumented exact CoG and attachment points) is cancelled by a constant
correction wrench, reported in ``model_params.json`` (``static_correction``).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import triton_params as tp
from wave_reconstruction import reconstruct

HERE = Path(__file__).resolve().parent


# ------------------------------------------------------------------------------ PTO laws
def carreau(v, c0, vc, n):
    return c0 * v * (1 + (np.abs(v) / vc) ** 2) ** ((n - 1) / 2)


class CarreauInverse:
    """v = F_d^-1(F) by table interpolation (F_d is odd and strictly increasing)."""

    def __init__(self, c0, vc, n, vmax=5.0):
        v = np.concatenate([np.linspace(0, 0.05, 400), np.geomspace(0.0501, vmax, 1200)])
        F = carreau(v, c0, vc, n)
        self.F, self.v = F, v
        self.slope_end = (v[-1] - v[-2]) / (F[-1] - F[-2])

    def __call__(self, F):
        a = np.abs(F)
        v = np.interp(a, self.F, self.v)
        over = a > self.F[-1]
        if np.any(over):
            v = np.where(over, self.v[-1] + (a - self.F[-1]) * self.slope_end, v)
        return np.sign(F) * v


def endstop_force(s, k, x0):
    """Symmetric end stops (identified on the bow upper stop; the lower stop has no load cell)."""
    return k * (np.clip(s - x0, 0, None) - np.clip(-s - x0, 0, None))


# ------------------------------------------------------------------------------ plugins
from wecsim.core.solver import ForcePlugin  # noqa: E402


def _point_kin(kin, bi, r_body):
    """World position and velocity of a body-fixed point (r_body relative to the CG, body axes)."""
    R = kin.R[bi]
    rr = R @ r_body
    return kin.r[bi] + rr, kin.v[bi] + np.cross(kin.w[bi], rr), rr


class TendonPTOPlugin(ForcePlugin):
    n_states = 3

    def __init__(self, p, endstops=True, damper="carreau", c_linear=None):
        self.p = p
        t = p["tendons"]
        self.Pf0 = np.asarray(t["fairlead"], float)
        self.Pr0 = np.asarray(t["ring_attach"], float)
        self.F0 = np.asarray(p["pto"]["F0"], float)
        self.k = np.asarray(p["pto"]["k"], float)
        self.kt = float(t["k_t"])
        es = p["pto"]["endstop"]
        self.k_es, self.x0_es = (float(es["k"]), float(es["x0"])) if endstops else (0.0, 1e9)
        if damper == "linear":
            c = np.asarray(c_linear, float)
            self.inv = [lambda F, cc=cc: F / cc for cc in c]
            self.Fd = [lambda v, cc=cc: cc * v for cc in c]
        else:
            self.inv = [CarreauInverse(**cp) for cp in p["pto"]["carreau"]]
            self.Fd = [lambda v, cp=cp: carreau(v, **cp) for cp in p["pto"]["carreau"]]
        self.corr = np.zeros((2, 6))

    def setup(self, model):
        cg_f = np.asarray(model.bodies[0].centerGravity, float).ravel()
        cg_r = np.asarray(model.bodies[1].centerGravity, float).ravel()
        self.rf = self.Pf0 - cg_f          # body-frame attachment offsets (initial pose = level)
        self.rr = self.Pr0 - cg_r
        d0 = np.linalg.norm(self.Pf0 - self.Pr0, axis=1)
        self.L0 = d0 - self.F0 / self.kt   # unstretched tendon length at zero payout
        # static wrench of the tendons at the initial pose
        W = np.zeros((2, 6))
        for j in range(3):
            u = (self.Pf0[j] - self.Pr0[j]) / d0[j]
            Ff = -self.F0[j] * u
            W[0, :3] += Ff
            W[0, 3:] += np.cross(self.rf[j], Ff)
            W[1, :3] -= Ff
            W[1, 3:] += np.cross(self.rr[j], -Ff)
        self.static_tendon_wrench = W

    def initial_states(self, model):
        return np.zeros(3)

    def _eval(self, model, ctx):
        kin = ctx.kin
        s = ctx.plugin_states(self)
        W = np.zeros((2, 6))
        T = np.zeros(3); sdot = np.zeros(3); ddot = np.zeros(3); d = np.zeros(3)
        for j in range(3):
            pf, vf, rf = _point_kin(kin, 0, self.rf[j])
            pr, vr, rr = _point_kin(kin, 1, self.rr[j])
            dv = pf - pr
            d[j] = np.linalg.norm(dv)
            u = dv / d[j]
            ddot[j] = u @ (vf - vr)
            e = d[j] - self.L0[j] - s[j]
            T[j] = self.kt * e if e > 0 else 0.0
            Fnet = T[j] - self.F0[j] - self.k[j] * s[j] - endstop_force(s[j], self.k_es, self.x0_es)
            sdot[j] = self.inv[j](Fnet)
            Ff = -T[j] * u
            W[0, :3] += Ff
            W[0, 3:] += np.cross(rf, Ff)
            W[1, :3] -= Ff
            W[1, 3:] += np.cross(rr, -Ff)
        return W, T, s, sdot, d, ddot

    def forces(self, model, ctx):
        W, *_ = self._eval(model, ctx)
        return [(0, "ext", W[0] + self.corr[0]), (1, "ext", W[1] + self.corr[1])]

    def state_derivative(self, model, ctx, xs):
        _, _, _, sdot, _, _ = self._eval(model, ctx)
        return sdot

    def outputs(self, model, ctx):
        W, T, s, sdot, d, ddot = self._eval(model, ctx)
        Fd = np.array([self.Fd[j](sdot[j]) for j in range(3)])
        Fe = np.array([endstop_force(s[j], self.k_es, self.x0_es) for j in range(3)])
        return {"body1_tendonTension": T.copy(), "body1_ptoPayout": s.copy(), "body1_ptoVelocity": sdot.copy(),
                "body1_damperForce": Fd, "body1_endstopForce": Fe, "body1_tendonLength": d.copy()}


class MooringLeg:
    """Quasi-static two-segment leg: fairlead -(upper line, k_u)- line float -(lower, k_l)- anchor."""

    def __init__(self, anchor, k_u, k_l, Lu, Ll, buoy_V, buoy_D, buoy_m, rho=1000.0, g=9.81):
        self.N = np.asarray(anchor, float)
        self.k_u, self.k_l, self.Lu, self.Ll = k_u, k_l, Lu, Ll
        self.Ab = np.pi * buoy_D ** 2 / 4
        self.Hb = buoy_V / self.Ab
        self.W = buoy_m * g
        self.rg = rho * g
        self.xb = None                     # (horizontal distance from the anchor, z) of the buoy

    def _seg(self, a, b, L, k):
        dv = b - a
        dist = np.hypot(*dv)
        T = k * max(dist - L, 0.0)
        return T * dv / dist, T            # force on point a, pulling towards b

    def _residual(self, xb, A):
        Fu, Tu = self._seg(xb, A, self.Lu, self.k_u)
        Fl, Tl = self._seg(xb, np.zeros(2), self.Ll, self.k_l)
        # buoy: top at z_b + Hb/2 ... submergence of the vertical cylinder centred at z_b
        sub = np.clip(self.Hb / 2 - (xb[1] + self.N[2]), 0.0, self.Hb)
        B = self.rg * self.Ab * sub
        return Fu + Fl + np.array([0.0, B - self.W]), Tu

    def solve(self, P):
        """Force (3,) on the fairlead at world point P and the upper-line tension."""
        h = P[:2] - self.N[:2]
        hd = np.linalg.norm(h)
        eh = h / hd
        A = np.array([hd, P[2] - self.N[2]])      # fairlead in the leg plane (anchor at origin)
        x = self.xb if self.xb is not None else np.array([hd - (tp.MOOR_BUOY_X - tp.MOOR_FAIRLEAD_X), -self.N[2]])
        for _ in range(60):
            r, _ = self._residual(x, A)
            J = np.zeros((2, 2))
            for i in range(2):
                dx = np.zeros(2); dx[i] = 1e-6
                J[:, i] = (self._residual(x + dx, A)[0] - r) / 1e-6
            try:
                step = np.linalg.solve(J, -r)
            except np.linalg.LinAlgError:
                break
            lam = min(1.0, 0.2 / max(np.abs(step).max(), 1e-12))
            x = x + lam * step
            if np.abs(r).max() < 1e-7:
                break
        self.xb = x
        Fu, Tu = self._seg(A, x, self.Lu, self.k_u)  # force on the fairlead, towards the buoy
        F3 = np.array([Fu[0] * eh[0], Fu[0] * eh[1], Fu[1]])
        return F3, Tu, x


class QuasiStaticMooringPlugin(ForcePlugin):
    """Bow/stern mooring legs on the float; evaluated at major steps and held (as MoorDyn)."""

    def __init__(self, p, pretension=None):
        self.p = p
        m = p["mooring"]
        self.pre = np.asarray(pretension if pretension is not None else m["static_tension"], float)
        self.corr = np.zeros(6)

    def setup(self, model):
        m = self.p["mooring"]
        cg_f = np.asarray(model.bodies[0].centerGravity, float).ravel()
        xF, xb, xa, H = m["fairlead_x"], m["buoy_x"], m["anchor_x"], self.p["depth"]
        self.r = [np.array([xF, 0, 0]) - cg_f, np.array([-xF, 0, 0]) - cg_f]
        self.legs = []
        for sgn, T0 in zip((1.0, -1.0), self.pre):
            # unstretched lengths giving the measured still-water tension with the line float at
            # its drawing position (2.25 m from the WEC) floating at the surface
            A = np.array([xa - xF, H])                 # fairlead relative to the anchor, leg plane
            Bp = np.array([xa - xb, H])                # buoy centre (approx.) at the waterline
            leg = MooringLeg([sgn * xa, 0.0, -H], m["k_upper"], m["k_lower"], 1.0, 1.0,
                             m["buoy_volume"], m["buoy_diameter"], m["buoy_mass"], self.p["rho"], self.p["g"])
            du = np.hypot(*(A - Bp))
            ul = (A - Bp) / du
            Fu = T0 * ul                               # upper-line pull on the buoy
            # lower-line tension that balances it horizontally
            dl_vec = -Bp
            dl = np.hypot(*dl_vec)
            el = dl_vec / dl
            Tl = -Fu[0] / el[0]
            leg.Lu = du - T0 / m["k_upper"]
            leg.Ll = dl - Tl / m["k_lower"]
            self.legs.append(leg)
        self.F = np.zeros(6)
        self.T = np.zeros(2)
        self.update(model, model_kin=None)
        self.static_wrench = self.F.copy()

    def update(self, model, model_kin=None, ctx=None):
        F = np.zeros(6)
        T = np.zeros(2)
        for i, leg in enumerate(self.legs):
            if ctx is None:
                cg = np.asarray(model.bodies[0].centerGravity, float).ravel()
                P = cg + self.r[i]
                rr = self.r[i]
            else:
                P, _, rr = _point_kin(ctx.kin, 0, self.r[i])
            f, T[i], _ = leg.solve(P)
            F[:3] += f
            F[3:] += np.cross(rr, f)
        self.F, self.T = F, T

    def major_update(self, model, ctx):
        self.update(model, ctx=ctx)

    def forces(self, model, ctx):
        return [(0, "ext", self.F + self.corr)]

    def outputs(self, model, ctx):
        return {"body1_mooringTension": self.T.copy()}


# ------------------------------------------------------------------------------ build / run
def morison_ring(p, cd_heave=3.0, cd_horiz=5.0, n=12):
    """Drag-only Morison elements (VME = 0, Ca = 0: inertia is in the BEM) around the ring."""
    th = np.arange(n) * 2 * np.pi / n
    r = tp.RING_R_ATTACH
    cg = np.asarray(p["ring"]["cg"])
    zc = tp.mb.RING_BOTTOM + tp.mb.RING_H / 2
    rg = np.column_stack([p["ring"]["dx"] + r * np.cos(th) - cg[0], r * np.sin(th), np.full(n, zc - cg[2])])
    A_plan = np.pi * (tp.mb.RING_RO ** 2 - tp.mb.RING_RI ** 2)
    A_side = 2 * tp.mb.RING_RO * tp.mb.RING_H
    area = np.tile([A_side / n, A_side / n, A_plan / n], (n, 1))
    cd = np.tile([cd_horiz, cd_horiz, cd_heave], (n, 1))
    return {"option": 1, "cd": cd, "ca": np.zeros((n, 3)), "area": area, "VME": np.zeros(n),
            "rgME": rg, "z": np.tile([0.0, 0.0, 1.0], (n, 1))}


def morison_float(p, cd=(1.0, 1.0, 1.0)):
    """Drag-only Morison elements on the hull: 4 quadrant elements at mid-draft (surge/sway/heave
    drag; the heave drag of the quadrants also damps roll and pitch)."""
    cg = np.asarray(p["float"]["cg"])
    xy = np.array([[0.25, 0.19], [0.25, -0.19], [-0.25, 0.19], [-0.25, -0.19]])
    z = -0.08
    rg = np.column_stack([xy[:, 0] - cg[0], xy[:, 1] - cg[1], np.full(4, z - cg[2])])
    A_x = 0.767 * 0.192 * 0.6        # projected underwater areas (V-sections) [m^2]
    A_y = 1.0 * 0.192 * 0.6
    A_z = p["float"]["Awp"]
    area = np.tile([A_x / 4, A_y / 4, A_z / 4], (4, 1))
    return {"option": 1, "cd": np.tile(cd, (4, 1)), "ca": np.zeros((4, 3)), "area": area, "VME": np.zeros(4),
            "rgME": rg, "z": np.tile([0.0, 0.0, 1.0], (4, 1))}


def spectrum_file(run, t0, t1, path, src=1, fmin=0.07, fmax=2.0, t_pre=100.0):
    """spectrumImport file (f [Hz], S [m^2/Hz], phase [rad]) whose sum of cosines reproduces the
    reconstructed incident wave at the WEC over [t0, t1), shifted to simulation time t_pre."""
    t, e, f, E = reconstruct(run, t0, t1, src=src)
    n = t.size
    df = f[1] - f[0]
    A = 2 * np.abs(E) / n
    ph = np.angle(E) - 2 * np.pi * f * t_pre
    m = (f >= fmin) & (f <= fmax)
    S = A[m] ** 2 / (2 * df)
    np.savetxt(path, np.column_stack([f[m], S, np.mod(ph[m], 2 * np.pi)]), fmt="%.10e")
    return t, e


def build_case(name, p, h5, wave_file, t_end, dt=0.01, ramp=20.0, cd_ring=(3.0, 5.0), cd_float=(1.0, 1.0, 1.0),
               endstops=True, damper="carreau", c_linear=None, k_t=None, pretension=None):
    from wecsim import bodyClass, constraintClass, simulationClass, waveClass
    if k_t is not None:
        p = json.loads(json.dumps(p))
        p["tendons"]["k_t"] = k_t
    simu = simulationClass()
    simu.startTime, simu.endTime, simu.dt, simu.rampTime = 0.0, float(t_end), dt, ramp
    simu.cicEndTime = 10.0
    simu.stateSpace = 1
    simu.addedMassMethod = "implicit"
    simu.rho, simu.gravity = p["rho"], p["g"]
    simu.verbose = 0
    waves = waveClass("spectrumImport")
    waves.spectrumFile = str(wave_file)
    waves.waterDepth = p["depth"]
    waves.direction = 180.0
    bf = bodyClass(str(h5))
    bf.geometryFile = str(Path(h5).parent / "float.stl")
    bf.mass = p["float"]["mass"]
    bf.inertia = list(p["float"]["inertia"])
    bf.morisonElement = morison_float(p, cd_float)
    br = bodyClass(str(h5))
    br.geometryFile = str(Path(h5).parent / "ring.stl")
    br.mass = p["ring"]["mass"]
    br.inertia = list(p["ring"]["inertia"])
    br.morisonElement = morison_ring(p, *cd_ring)
    c1 = constraintClass("c1", "Floating (6DOF)", base="world", follower=1)
    c1.location = list(p["float"]["cg"])
    c2 = constraintClass("c2", "Floating (6DOF)", base="world", follower=2)
    c2.location = list(p["ring"]["cg"])
    tendon = TendonPTOPlugin(p, endstops=endstops, damper=damper, c_linear=c_linear)
    moor = QuasiStaticMooringPlugin(p, pretension=pretension)
    return dict(simu=simu, waves=waves, body=[bf, br], constraint=[c1, c2], plugins=[tendon, moor])


class StaticBalancePlugin(ForcePlugin):
    """Constant correction wrenches that make the initial (drawing) pose an equilibrium."""

    def __init__(self, tendon, moor):
        self.tendon, self.moor = tendon, moor
        self.corr = np.zeros((2, 6))

    def setup(self, model):
        nb = np.array([m.netBuoy for m in model.bm[:2]])     # applied as -netBuoy by the solver
        W = -nb + self.tendon.static_tendon_wrench
        W[0] += self.moor.static_wrench
        self.corr = -W

    def forces(self, model, ctx):
        return [(0, "ext", self.corr[0]), (1, "ext", self.corr[1])]


def run_case(case):
    from wecsim import wecSim
    tendon, moor = case["plugins"]
    bal = StaticBalancePlugin(tendon, moor)
    out = wecSim(case["simu"], case["waves"], case["body"], case["constraint"], [], plugins=[tendon, moor, bal])
    return out, bal
