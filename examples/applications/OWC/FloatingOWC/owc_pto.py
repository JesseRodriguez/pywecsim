"""Port of the user 'PTO' subsystem of WEC-Sim_Applications/OWC/FloatingOWC/OWC_rigid.slx.

Block-by-block translation (block SIDs of OWC_rigid.slx in brackets):

PTO [831]
    xOWC  = disp2(3) - body(2).centerGravity(3)        From disp2 -> Selector [954], Add '-+' [834]
    vOWC  = vel2(3)                                      From vel2 -> Selector [955]
    vTurb = Integrator3 [847] (IC 150 rad/s), input dVTurb from Subsystem2
    u     = MATLAB Function 'uCalc' [848]: min(turb.control(1)*vTurb^(control(2)-1), turb.TurbMax)
    F     = -airChamber.Ae * deltaP  (Product [845]) -> Rate Transition4 [850] -> Outport 'Force'
            -> 'Translational PTO Actuation Force' pto(1) (base body 1, follower body 2)
    Rate Transition1 [956] (u -> 'u' To Workspace) and Rate Transition4 [850] both have
    OutPortSampleTimeOpt = 'Inherit': their 'controlTimestep' entry is inactive, input and output
    are continuous, so both are pass-through copies (no 5 s hold).
    disp1(3) - xOWC [835] and vel1(3) - vOWC [836] go to Terminators (the chamber model uses the
    *absolute* heave of the water column, not the heave relative to the floater).

Subsystem [861] 'air chamber' (Integrator1 [881], IC 0, state deltaP)
    Vch      = Vo - Ae*xOWC                              [878],[886]
    Vch_dot  = -Ae*vOWC                                  [879]
    p_abs    = p0 + deltaP                               [887]
    rho_ch   = rho_air*(p_abs/p0)^(1/gamma)              [875],[882],[883]
    K_t      = Dr/(kappa*vTurb)       'turbineDamping'   [874],[873]
    deltaP_dot = (Vch_dot + deltaP*K_t/rho_ch) * (-p_abs) * gamma/Vch     [885],[877],[865],[880],[876],[884]

Subsystem2 [890] 'Wells turbine'
    rho_c   = rho_air*((p0+deltaP)/p0)^(1/gamma)         [894],[906],[914],[904]
    rhoM    = max(rho_air, rho_c)                        [913]
    psi     = deltaP/(rhoM*vTurb^2*Dr^2)                 [922],[923],[915],[905]
    [phi, Pi, eta] = MATLAB Function1 [912] (fitCurves with overspeed safe mode, phi*sign(psi))
    tTurb   = Dr^5*rhoM*Pi*vTurb^2                       [924],[916]
    wTurb   = phi*rhoM*vTurb*Dr^3   (mass flow)          [907]
    P_pneumatic = deltaP*wTurb/rho_c                     [908] -> To Workspace 'P_pneumatic'
    P_turb      = u*vTurb                                [909] -> To Workspace 'P_turb'
    dVTurb  = (tTurb - u)/turb.iTurb                     [925],[911]
"""
from __future__ import annotations

import numpy as np

from wecsim.core.solver import ForcePlugin


def fit_curves(psi, psiVec, etaTurbVec, piVarVec, phiVec):
    """fitCurves.m: clip psi to the table range, linear interp1 of phi, Pi, eta."""
    psi = min(max(psi, psiVec[0]), psiVec[-1])
    return (float(np.interp(psi, psiVec, phiVec)), float(np.interp(psi, psiVec, piVarVec)),
            float(np.interp(psi, psiVec, etaTurbVec)))


def gen_power(omega, T_ctrl, TgenMax, PgenRated=None):
    """genPower.m (PgenRated is accepted but unused, as in the MATLAB function)."""
    w, T = np.asarray(omega, float), np.asarray(T_ctrl, float)
    term1 = 6.280e-10 * w**5 - 1.003e-6 * w**4 + 4.416e-4 * w**3 - 0.07028 * w**2 + 2.106 * w
    term2 = -0.06941 * T**2 - 6.014 * T - 4.664e-8 * w**4 * T + 1.79e-8 * w**3 * T**2
    term3 = 2.089e-5 * w**3 * T - 9.816e-6 * w**2 * T**2 - 0.003354 * w**2 * T
    term4 = 0.001292 * w * T**2 + 1.189 * w * T - 139.3
    return np.minimum(term1 + term2 + term3 + term4, TgenMax * w)


class FloatingOWCPTO(ForcePlugin):
    """Air chamber + Wells turbine + generator torque law driving pto(1) (continuous states
    ``[deltaP, vTurb]``)."""

    n_states = 2
    SIGNALS = ("xOWC", "vOWC", "deltaP", "vTurb", "u", "tTurb", "psi", "phi", "Pi", "eta",
               "wTurb", "rho_c", "P_pneumatic", "P_turb", "force", "deltaP_dot")

    def __init__(self, pto, turb, airChamber, vturb0=150.0):
        self.pto = pto
        self.turb = turb
        self.ac = airChamber
        self.vturb0 = float(vturb0)
        self.log = {k: [] for k in ("time",) + self.SIGNALS}

    @classmethod
    def from_namespace(cls, ns, pto):
        return cls(pto, ns["turb"][1], ns["airChamber"][1])     # turb(1), airChamber(1)

    def setup(self, model):
        self.cg2 = float(np.asarray(model.bm[1].body.centerGravity, float).ravel()[2])
        tb = self.turb
        self.psiVec = np.asarray(tb["psiVec"], float).ravel()
        self.etaVec = np.asarray(tb["etaTurbVec"], float).ravel()
        self.piVec = np.asarray(tb["piVarVec"], float).ravel()
        self.phiVec = np.asarray(tb["phiVec"], float).ravel()
        assert np.all(np.diff(self.psiVec) > 0)
        self.log = {k: [] for k in ("time",) + self.SIGNALS}

    def initial_states(self, model):
        return np.array([0.0, self.vturb0])     # Integrator1 IC 0, Integrator3 IC 150

    # ---- block diagram -------------------------------------------------------------------
    def signals(self, ctx, xs):
        tb, ac = self.turb, self.ac
        dp, vT = float(xs[0]), float(xs[1])
        xOWC = float(ctx.disp[1, 2]) - self.cg2
        vOWC = float(ctx.vel[1, 2])
        Ae, Vo, p0, g, rho_air = ac["Ae"], ac["Vo"], ac["p0"], ac["gamma"], ac["rho_air"]
        Dr = tb["Dr"]
        ctrl = np.asarray(tb["control"], float).ravel()
        # MATLAB Function uCalc
        u = min(ctrl[0] * vT ** (ctrl[1] - 1), tb["TurbMax"])
        # air chamber (Subsystem)
        p_abs = p0 + dp
        Vch = Vo - Ae * xOWC
        rho_ch = rho_air * (p_abs / p0) ** (1.0 / g)
        K_t = Dr / (tb["kappa"] * vT)
        dp_dot = (-Ae * vOWC + dp * K_t / rho_ch) * (-p_abs) * (g / Vch)
        # Wells turbine (Subsystem2)
        rho_c = rho_ch
        rhoM = max(rho_air, rho_c)
        psi = dp / (rhoM * vT ** 2 * Dr ** 2)
        safe = 0.0 if vT > tb["omegaMax"] else 1.0           # MATLAB Function1 safe mode
        phi, Pi, eta = fit_curves(psi * safe, self.psiVec, self.etaVec, self.piVec, self.phiVec)
        phi *= np.sign(psi)
        tTurb = Dr ** 5 * rhoM * Pi * vT ** 2
        wTurb = phi * rhoM * vT * Dr ** 3
        dvT = (tTurb - u) / tb["iTurb"]
        return dict(xOWC=xOWC, vOWC=vOWC, deltaP=dp, vTurb=vT, u=u, tTurb=tTurb, psi=psi, phi=phi,
                    Pi=Pi, eta=eta, wTurb=wTurb, rho_c=rho_c, P_pneumatic=dp * wTurb / rho_c,
                    P_turb=u * vT, force=-Ae * dp, deltaP_dot=dp_dot, dVTurb=dvT)

    def state_derivative(self, model, ctx, xs):
        s = self.signals(ctx, xs)
        return np.array([s["deltaP_dot"], s["dVTurb"]])

    def forces(self, model, ctx):
        dp = float(ctx.plugin_states(self)[0])
        yield (self.pto, "joint", np.array([-self.ac["Ae"] * dp]))

    def outputs(self, model, ctx):
        s = self.signals(ctx, ctx.plugin_states(self))
        self.log["time"].append(ctx.t)
        for k in self.SIGNALS:
            self.log[k].append(s[k])
        return {}

    def results(self):
        return {k: np.asarray(v, float) for k, v in self.log.items()}
