"""WEC-Sim_Applications/Variable_Hydro/Variable_Mass -- sphere whose mass/draft changes every 100 s.

sphereVarMass.slx user blocks:

* root: ``Clock`` -> MATLAB Function ``calcIndex(time)`` -> Goto ``body1_hydroForceIndex``
  => ``body(1).variableHydro['hydroForceIndexFunction'] = lambda t, disp, vel, prev: calcIndex(t)``
* de-linked "Float" Rigid Body, Hydrodynamic Body/Structure: the File Solid is commented out and
  replaced by a Simscape *General Variable Mass* whose mass / inertia are the selected
  ``body1_hydroForce`` bus ``adjustedMass`` / ``adjustedInertia(+Products)``
  => :class:`VariableMassPlugin` switches the multibody mass and inertia to the active
  hydroForce set (gravity/buoyancy already follow the set through ``hf<k>.mass``).
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "applications")))
from _common import cli, load_case, run_case, savefig  # noqa: E402

from wecsim.core.solver import ForcePlugin  # noqa: E402

APP = "Variable_Hydro/Variable_Mass"


def calcIndex(time):
    """calcIndex.m: increase the mass every 100 s (9 hydro datasets)."""
    return min(int(np.floor(time / 100)) + 1, 9)


class VariableMassPlugin(ForcePlugin):
    """Simscape General Variable Mass fed by the selected hydroForce set (adjusted mass/inertia)."""

    def __init__(self, body_index=0):
        self.bi = body_index
        self.k = None

    def setup(self, model):
        b = model.bodies[self.bi]
        self.props = []
        for k in range(1, len(b.hydroData) + 1):
            hf = b._hf(k)
            Ixx, Iyy, Izz = np.asarray(hf.adjustedInertia, float).ravel()
            Ixy, Ixz, Iyz = np.asarray(hf.adjustedInertiaProducts, float).ravel()
            I = np.array([[Ixx, Ixy, Ixz], [Ixy, Iyy, Iyz], [Ixz, Iyz, Izz]])
            self.props.append((float(hf.adjustedMass), I))
        self.rb = model.mbs.bodies[self.bi]
        self.bm = model.bm[self.bi]

    def forces(self, model, ctx):
        k = self.bm.iH                      # index selected for this evaluation by the solver
        if k != self.k:
            self.rb.mass, self.rb.inertia = self.props[k - 1][0], self.props[k - 1][1].copy()
            self.k = k
        return ()

    def outputs(self, model, ctx):
        return {f"body{self.bi + 1}_simscapeMass": self.rb.mass}


def main(short=False, outdir=None, show=False):
    import matplotlib.pyplot as plt

    case = load_case(APP)
    b = case["body"][0]
    b.variableHydro["hydroForceIndexFunction"] = lambda t, disp, vel, prev: calcIndex(t)
    plug = VariableMassPlugin(0)
    end = 250.0 if short else None
    out = run_case(case, plugins=[plug], end_time=end)
    body = out.bodies[0]
    t = body.time
    idx = np.asarray(body.hydroForceIndex).ravel().astype(int)
    savefig(out.plotResponse(1, 3), __file__, "body1_heave_response", outdir, show)
    savefig(out.plotForces(1, 3), __file__, "body1_heave_forces", outdir, show)
    fig, ax = plt.subplots()
    ax.plot(t, idx); ax.set_xlabel("Time (s)"); ax.set_ylabel("Index (-)"); ax.set_title("Sphere hydroForceIndex")
    savefig(fig, __file__, "hydroForceIndex", outdir, show)
    massVec = np.array([float(b._hf(k).mass) for k in range(1, len(b.hydroData) + 1)])
    fig, ax = plt.subplots()
    ax.plot(t, massVec[idx - 1]); ax.set_xlabel("Time (s)"); ax.set_ylabel("Mass (kg)"); ax.set_title("Sphere mass")
    savefig(fig, __file__, "sphere_mass", outdir, show)
    P = out.ptos[0].powerInternalMechanics[:, 2]
    fig, ax = plt.subplots()
    ax.plot(out.ptos[0].time, P); ax.set_xlabel("Time (s)"); ax.set_ylabel("Power (W)")
    savefig(fig, __file__, "pto_power", outdir, show)

    # checks: index schedule, mass values of the input file, equilibrium draft per stage
    assert np.all(idx == np.minimum(np.floor(t / 100 + 1e-9).astype(int) + 1, 9)), "index schedule"
    ns = case["namespace"]
    assert np.allclose(massVec, np.asarray(ns["massVals"], float).ravel())
    z = body.position[:, 2]
    res = {}
    for k in np.unique(idx):
        sel = (idx == k) & (t > (k - 1) * 100 + 60)
        if sel.sum() < 10:
            continue
        cg_k = float(np.asarray(b._hf(int(k)).centerGravity).ravel()[2])
        res[f"mean_z_stage{k}"] = float(z[sel].mean())
        res[f"cg_z_stage{k}"] = cg_k
        print(f"stage {k}: mass {massVec[k - 1]:.4g} kg, mean heave position {z[sel].mean():+.3f} m "
              f"(hydro data CG {cg_k:+.3f} m), mean PTO power {P[sel].mean():.4g} W")
        assert abs(z[sel].mean() - cg_k) < 0.15, (k, z[sel].mean(), cg_k)
    sm = np.asarray(body.simscapeMass).ravel()
    assert np.allclose(sm, [float(b._hf(int(k)).adjustedMass) for k in idx])
    assert np.all(np.isfinite(z))
    res["n_stages"] = int(np.unique(idx).size)
    return res


if __name__ == "__main__":
    cli(main)
