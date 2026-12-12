"""Port of the user subsystem 'Piston & RO' of ``Desalination/OSWEC_RO.slx`` (Simscape Fluids).

Topology read from the model XML (sh_lib / fl_lib blocks, parameters in brackets)::

  PTO Response --velocity(3)--+--> Simulink-PS (1st-order filter, tau=0.01) --> Ideal Translational
                              |    Velocity Source --> rod of 'Double-Acting Hydraulic Cylinder
                              |    (Simple)' [A_A = A_B = 0.26 m^2, stroke 12 m, init 6 m]
                              +--> Relay (on/off at 0, +1/-1) --> Simulink-PS (2nd-order filter,
                                   tau=0.01) = S --> 2-way directional valves 2 and 4,
                                   -S --> valves 1 and 3          [A_max 5e-2 m^2 at S = 1 m,
                                                                   x_0 = 0, A_leak 1e-8, Cd 0.7]
  cylinder A --valve 4--> HP node, cylinder A --valve 3--> inlet (Saltwater Inlet, p = 0)
  cylinder B --valve 1--> HP node, cylinder B --valve 2--> inlet
  HP node: Gas-Charged Accumulator [4 m^3, preload 30 bar, k = 1.4, V_F(0) = 0]
           Pressure Relief Valve to the outlet [set 56 bar, range 1 bar, A_max 2.67e-2,
                                                first-order area dynamics tau = 0.1 s]
           RO membrane: 'Osmotic Pressure' relief valve [set 30 bar, range 0.5 bar, A_max 0.3]
                        + Linear Hydraulic Resistance [0.6023e8 Pa/(m^3/s)] to the permeate (p = 0)
           Pressure Exchanger (pump/motor pair) -- its motor inlet is the RO 'Brine' port, which
           is not connected inside the 'RO Membrane' subsystem, so no flow passes through it
           (logged Brine / Saltwater_in_PE flows are 0).
  Ideal Force Sensor on the cylinder case --> Delay (1 step) --> 'Force Out' -> PTO actuation.

Model equations (incompressible network, Simscape hydraulic orifice law with laminar transition
``q = Cd A sqrt(2/rho) dp / (dp^2 + p_cr^2)^(1/4)``, ``p_cr = rho/2 (Re_cr nu/(Cd D_H))^2``,
default Simscape fluid rho = 850 kg/m^3, nu = 1.8e-5 m^2/s):

* chamber A outflow ``A_A v_c`` (v_c = filtered velocity; v > 0 compresses chamber A -- the valve
  logic routes chamber A to the HP side when the relay is on) = q4(p_A - p_HP) + q3(p_A);
  chamber B outflow ``-A_B v_c`` = q1(p_B - p_HP) + q2(p_B); solved for p_A, p_B;
* accumulator ``p_HP = p_pr (V_C/(V_C - V_F))^1.4`` (V_F >= 0, below: contact stiffness 1e7 Pa/m^3),
  ``dV_F/dt = q1 + q4 - q_relief - q_RO``;
* RO: ``q_RO = q_osm(p_HP - p_m) = p_m / R``;
* force on the PTO: ``F = -(p_A A_A - p_B A_B)``, delayed one step.

Continuous states (integrated with the WEC-Sim states; Simscape uses its local backward-Euler
solver at dt): filtered velocity, 2nd-order valve-signal filter (``1/(tau^2 s^2/2 + tau s + 1)``),
V_F, relief-valve area. ``simout`` = [velocity, force, velocity*force] and ``simout1`` =
[Saltwater, Permeate, Brine, Saltwater_in_PE, Total_flow, Pressure, Accumulator] are recorded at
every major step (``self.simout``/``self.simout1``).
"""
from __future__ import annotations

import math

import numpy as np
from scipy.optimize import brentq

from wecsim.ptosim import Block

RHO, NU = 850.0, 1.8e-5


def orifice(A, dp, Cd=0.7, Re_cr=12.0):
    """Simscape hydraulic orifice with laminar transition (variable area)."""
    DH = math.sqrt(4 * A / math.pi)
    pcr = RHO / 2 * (Re_cr * NU / (Cd * DH)) ** 2
    return Cd * A * math.sqrt(2 / RHO) * dp / (dp * dp + pcr * pcr) ** 0.25


def relief_area(dp, p_set, reg, A_max, A_leak):
    return A_leak + (A_max - A_leak) * min(max((dp - p_set) / reg, 0.0), 1.0)


def _solve(f, lo, hi):
    """Root of a monotone increasing f by bracket expansion + brentq."""
    span = max(hi - lo, 1e3)
    for _ in range(60):
        if f(lo) <= 0 <= f(hi):
            return brentq(f, lo, hi, xtol=1e-6, rtol=1e-12, maxiter=200)
        lo -= span
        hi += span
        span *= 4
    raise RuntimeError("desalination network: pressure root not bracketed")


class PistonAndRO(Block):
    """'Piston & RO' subsystem: input ``Response`` (PTO bus), output ``Force Out``."""
    inputs = ("Response",)
    outputs = ("Force Out",)
    feedthrough = ()
    n_cont = 5          # v_c, S, dS/dt, V_F, A_relief
    n_disc = 1          # Delay

    # parameters from OSWEC_RO.slx
    A_A = A_B = 0.26
    tau_v = 0.01        # Simulink-PS Converter2 (velocity), order 1
    tau_s = 0.01        # Simulink-PS Converter (relay), order 2
    valve = dict(A_max=5e-2, h_max=1.0, x0=0.0, A_leak=1e-8, Cd=0.7, Re_cr=12.0)
    acc = dict(V_C=4.0, p_pr=30e5, k=1.4, K_s=1e7)
    relief = dict(p_set=56e5, reg=1e5, A_max=2.67e-2, A_leak=1e-12, tau=0.1)
    osmotic = dict(p_set=30e5, reg=5e4, A_max=3e-1, A_leak=1e-12)
    R_membrane = 0.6023e8

    def init_cont(self):
        return np.array([0.0, 1.0, 0.0, 0.0, self.relief["A_leak"]])

    def reset(self, dt):
        super().reset(dt)
        self.simout, self.simout1, self.time = [], [], []

    # ------------------------------------------------------------------ network
    def valve_area(self, s):
        v = self.valve
        h = v["x0"] + s
        return v["A_leak"] + v["A_max"] * min(max(h / v["h_max"], 0.0), 1.0)

    def accumulator_pressure(self, VF):
        a = self.acc
        if VF >= 0:
            return a["p_pr"] * (a["V_C"] / (a["V_C"] - VF)) ** a["k"]
        return a["p_pr"] + a["K_s"] * VF

    def network(self, xc):
        vc, s, _, VF, Arel = (float(z) for z in xc)
        cd, re = self.valve["Cd"], self.valve["Re_cr"]
        a24, a13 = self.valve_area(s), self.valve_area(-s)
        pHP = self.accumulator_pressure(VF)
        qA = self.A_A * vc
        qB = -self.A_B * vc
        fA = lambda p: orifice(a24, p - pHP, cd, re) + orifice(a13, p, cd, re) - qA  # noqa: E731
        fB = lambda p: orifice(a13, p - pHP, cd, re) + orifice(a24, p, cd, re) - qB  # noqa: E731
        lo, hi = min(pHP, 0.0) - 1e5, max(pHP, 0.0) + 1e5
        pA = _solve(fA, lo, hi)
        pB = _solve(fB, lo, hi)
        q4 = orifice(a24, pA - pHP, cd, re)
        q1 = orifice(a13, pB - pHP, cd, re)
        q_cyl = q1 + q4
        q_rel = orifice(Arel, pHP, 0.7, 12.0)
        o = self.osmotic
        if pHP > 0:
            g = lambda pm: orifice(relief_area(pHP - pm, o["p_set"], o["reg"], o["A_max"], o["A_leak"]),  # noqa: E731
                                   pHP - pm) - pm / self.R_membrane
            pm = brentq(g, 0.0, pHP, xtol=1e-6) if g(0.0) > 0 else 0.0
        else:
            pm = 0.0
        q_ro = pm / self.R_membrane
        F = -(pA * self.A_A - pB * self.A_B)
        return dict(pA=pA, pB=pB, pHP=pHP, q_cyl=q_cyl, q_rel=q_rel, q_ro=q_ro, q_acc=q_cyl - q_rel - q_ro,
                    F=F, pm=pm)

    # ------------------------------------------------------------------ block API
    def output(self, t, xc, xd, u):
        return {"Force Out": float(xd[0])}

    def deriv(self, t, xc, xd, u, y):
        v = float(u["Response"]["velocity"][2])
        relay = 1.0 if v >= 0 else -1.0
        vc, s, ds, VF, Arel = xc
        n = self.network(xc)
        r = self.relief
        A_t = relief_area(n["pHP"], r["p_set"], r["reg"], r["A_max"], r["A_leak"])
        return np.array([(v - vc) / self.tau_v,
                         ds,
                         (relay - s - self.tau_s * ds) * 2 / self.tau_s ** 2,
                         n["q_acc"],
                         (A_t - Arel) / r["tau"]])

    def update(self, t, xc, xd, u, y, dt):
        return np.array([self.network(xc)["F"]])

    def major_hook(self, t, xc, xd, u, y):
        v = float(u["Response"]["velocity"][2])
        n = self.network(xc)
        self.time.append(t)
        self.simout.append([v, n["F"], v * n["F"]])
        self.simout1.append([n["q_cyl"], n["q_ro"], 0.0, 0.0, n["q_ro"], n["pHP"], n["q_acc"]])
        self.last = n
