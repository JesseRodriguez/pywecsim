"""Orifice power take-off of OWC/OrificeModel (MATLAB Function ``dPOrifice`` inside the modified
"Flex Body" block of OWC_GBM.slx), as a pywecsim plugin.

Simulink wiring (Flex Body/FlexibleBody subsystem, de-linked from the library):

* ``resp`` = generalized-mode velocity (GBM state, i.e. the moon-pool free-surface "piston")
* ``[F_ext, Comp, dP, q, Pow] = dPOrifice(A1, A2, resp, C, rhoAir, thresh)`` -> To Workspace
  ``orificeData`` (columns 1..5)
* ``Piston Force = gStiffness*x_gbm + gDamping*v_gbm - F_ext`` -> "Structure" subsystem, added to
  the z component of the rigid-body total force (External Force and Torque, World frame) - it is
  not part of the logged ``forceTotal``  => plugin category ``'ext'``.
* The GBM state-space input is ``mass_ff_inv * F_gbm,hydro`` only: the orifice force and the
  gStiffness/gDamping terms enter the *signal* modal acceleration ``mass_ff_inv*(Exc - gK x -
  gC v + F_ext)`` (logged, and fed back through the 1e-7 s transport delay into the added-mass
  force) but NOT the GBM state equation. Reproduced with ``GBMPlugin.extra_acc_force``.
"""
from __future__ import annotations

import numpy as np

from wecsim.core.advanced import GBMPlugin
from wecsim.core.solver import ForcePlugin


def dPOrifice(A1, A2, resp, C, rhoAir, thresh):
    """Port of the MATLAB Function ``dPOrifice`` (incompressible orifice flow)."""
    Vz = resp
    q = A1 * Vz
    V2 = q / A2
    mu = V2 / 343.2
    Comp = 1.0 if abs(mu) > thresh else 0.0
    dP = 0.001 * 0.5 * rhoAir * (q / (C * A2)) * abs(q / (C * A2))     # kPa
    Pow = abs(q * dP)
    F_ext = -A1 * dP * 1000                                             # N
    return F_ext, Comp, dP, q, Pow


class OrificePlugin(ForcePlugin):
    def __init__(self, body_index, A1, A2, C, rhoAir, thresh, gStiffness=0.0, gDamping=0.0, gain=1.0):
        self.bi = body_index
        self.A1, self.A2, self.C, self.rhoAir, self.thresh = A1, A2, C, rhoAir, thresh
        self.gK, self.gC, self.gain = gStiffness, gDamping, gain

    @classmethod
    def from_namespace(cls, ns, body_index=0):
        """Parameters from the input-file workspace (A1, A2, C, rhoAir, thresh, gStiffness, gDamping)."""
        return cls(body_index, float(ns["A1"]), float(ns["A2"]), float(ns["C"]), float(ns["rhoAir"]),
                   float(ns["thresh"]), float(ns.get("gStiffness", 0.0)), float(ns.get("gDamping", 0.0)))

    def setup(self, model):
        self.gbm = next(p for p in model.plugins if isinstance(p, GBMPlugin) and p.bi == self.bi)

    def _eval(self, ctx):
        xs = ctx.plugin_states(self.gbm)
        n = self.gbm.n
        x, v = xs[:n], xs[n:]
        F_ext, Comp, dP, q, Pow = dPOrifice(self.A1, self.A2, float(v[0]), self.C, self.rhoAir, self.thresh)
        piston = float(self.gK * x[0] + self.gC * v[0] - self.gain * F_ext)
        return np.array([F_ext, Comp, dP, q, Pow]), piston

    def forces(self, model, ctx):
        data, piston = self._eval(ctx)
        # Add block of FlexibleBody: acc = mass_ff_inv*(Exc - gK x - gC v + Gain*F_ext)
        xs = ctx.plugin_states(self.gbm)
        n = self.gbm.n
        self.gbm.extra_acc_force = np.full(n, -self.gK * xs[0] - self.gC * xs[n] + self.gain * data[0])
        F = np.zeros(6)
        F[2] = piston
        yield (self.bi, "ext", F)

    def outputs(self, model, ctx):
        data, piston = self._eval(ctx)
        p = f"body{self.bi + 1}_"
        return {p + "orificeData": data, p + "pistonForce": piston}
