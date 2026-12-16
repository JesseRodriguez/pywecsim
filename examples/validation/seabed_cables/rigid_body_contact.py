"""Rigid-body seabed contact (``body.seabedContact``) vs analytic solutions.

Cases (all with a free 6-DOF non-hydro body integrated by the pywecsim solver, ode4):

A. Coulomb block on a 20 deg slope (``PlaneSeabed``), contact point at the CG:
   * mu = 0.2 < tan(20 deg): sliding acceleration a = g (sin a - mu cos a);
   * mu = 0.5 > tan(20 deg): sticking; with the dead-zone friction law the residual creep speed
     is exactly v = v_dz tan(a) / mu.
B. Box (2 x 2 x 1 m, mesh panels) on a flat seabed under a horizontal force F at the CG:
   stick-slip threshold F = mu m g and sliding acceleration a = (F - mu m g) / m.
C. Drop / bounce on a linear spring-dashpot contact (point at the CG, gravity on): coefficient of
   restitution vs the exact Kelvin-Voigt solution with the no-adhesion clip
   (:func:`wecsim.core.seabed.spring_dashpot_impact`).

    PYTHONPATH=src python examples/validation/seabed_cables/rigid_body_contact.py
"""
from __future__ import annotations

import math
import time

import numpy as np

from _common import REF, SIM, SIM2, dump, plt, save, style
from wecsim.core.advanced import auto_plugins
from wecsim.core.postprocess import build_output
from wecsim.core.seabed import FlatSeabed, PlaneSeabed, spring_dashpot_impact
from wecsim.core.solver import ForcePlugin, WecSimModel
from wecsim.objects.body import bodyClass
from wecsim.objects.connections import constraintClass
from wecsim.objects.simulation import simulationClass
from wecsim.waves import waveClass

G = 9.81
M = 1000.0


class ConstantForce(ForcePlugin):
    def __init__(self, F6):
        self.F6 = np.asarray(F6, float)

    def forces(self, model, ctx):
        return [(0, "ext", self.F6)]


def box_bottom_panels(Lx=2.0, Ly=2.0, Hz=1.0, n=4):
    """All six faces of a box centred on the CG, n x n panels per face (centre, normal, area)."""
    C, N, A = [], [], []
    L = (Lx, Ly, Hz)
    for ax in range(3):
        o1, o2 = [k for k in range(3) if k != ax]
        s1 = (np.arange(n) + 0.5) / n * L[o1] - L[o1] / 2
        s2 = (np.arange(n) + 0.5) / n * L[o2] - L[o2] / 2
        g1, g2 = np.meshgrid(s1, s2, indexing="ij")
        for sgn in (-1.0, 1.0):
            c = np.zeros((n * n, 3)); c[:, ax] = sgn * L[ax] / 2
            c[:, o1], c[:, o2] = g1.ravel(), g2.ravel()
            nv = np.zeros((n * n, 3)); nv[:, ax] = sgn
            C.append(c); N.append(nv); A.append(np.full(n * n, L[o1] * L[o2] / n ** 2))
    return np.vstack(C), np.vstack(N), np.concatenate(A)


def run(contact, endTime, dt, cg=(0, 0, 0), extra=None, panels=None, inertia=(500.0, 500.0, 500.0)):
    simu = simulationClass(); simu.endTime, simu.dt, simu.rampTime = endTime, dt, 0.0; simu.setup()
    b = bodyClass(None); b.nonHydro = 1; b.mass = M; b.inertia = list(inertia)
    b.centerGravity = np.asarray(cg, float); b.centerBuoyancy = b.centerGravity.copy(); b.volume = 0.0
    if panels is not None:
        b.geometry.center, b.geometry.norm, b.geometry.area = panels
    b.dragForcePre(1025.0)
    b.seabedContact = contact
    c = constraintClass("free", "Floating (6DOF)", base="world", follower=1); c.location = list(cg)
    wv = waveClass("noWave")
    plugins = auto_plugins(simu, [wv], [b]) + ([ConstantForce(extra)] if extra is not None else [])
    model = WecSimModel(simu, [wv], [b], [c], [], [], plugins=plugins)
    return build_output(model, model.run())["bodies"][0]


# ------------------------------------------------------------------------------------------
def case_slope():
    alpha = math.radians(20.0)
    K = M * (2 * math.pi * 20.0) ** 2          # point contact, 20 Hz normal frequency
    C = 2 * 0.7 * math.sqrt(K * M)
    vdz = 1e-2
    out = {}
    for mu in (0.2, 0.5):
        pen = M * G * math.cos(alpha) / K       # static penetration
        sb = PlaneSeabed.from_angle(pen / math.cos(alpha), math.degrees(alpha), 0.0)
        o = run(dict(stiffness=K, damping=C, mu=mu, vdz=vdz, points=[[0, 0, 0]], seabed=sb), 3.0, 1e-3)
        t, x, z = o["time"], o["position"][:, 0], o["position"][:, 2]
        s = x * math.cos(alpha) + z * math.sin(alpha)          # up-slope coordinate
        sel = t > 0.5
        if mu < math.tan(alpha):
            a_sim = 2 * np.polyfit(t[sel], s[sel], 2)[0]
            a_ref = -G * (math.sin(alpha) - mu * math.cos(alpha))
            out[f"mu={mu}"] = {"regime": "slide", "a_sim": a_sim, "a_ref": a_ref,
                               "rel_err": abs(a_sim / a_ref - 1)}
        else:
            v_sim = np.polyfit(t[sel], s[sel], 1)[0]
            v_ref = -vdz * math.tan(alpha) / mu
            out[f"mu={mu}"] = {"regime": "stick", "creep_v_sim": v_sim, "creep_v_ref": v_ref,
                               "rel_err": abs(v_sim / v_ref - 1)}
        vs = o["velocity"][:, 0] * math.cos(alpha) + o["velocity"][:, 2] * math.sin(alpha)
        out[f"mu={mu}"]["t"], out[f"mu={mu}"]["v"] = t[::20], vs[::20]
    return out


def case_horizontal_force():
    mu, vdz = 0.3, 1e-2
    panels = box_bottom_panels()
    Atot = 4.0                                  # bottom face area
    K = M * (2 * math.pi * 15.0) ** 2 / Atot    # pressure stiffness [Pa/m]
    C = 2 * 0.7 * math.sqrt(K * Atot * M) / Atot
    pen = M * G / (K * Atot)
    ratios = [0.5, 0.9, 1.1, 1.5, 2.0]
    res = []
    for r in ratios:
        F = r * mu * M * G
        o = run(dict(stiffness=K, damping=C, mu=mu, vdz=vdz, seabed=FlatSeabed(-0.5 + pen)), 2.0, 1e-3,
                extra=[F, 0, 0, 0, 0, 0], panels=panels)
        t, x = o["time"], o["position"][:, 0]
        sel = t > 0.5
        a_sim = 2 * np.polyfit(t[sel], x[sel], 2)[0]
        v_end = o["velocity"][-1, 0]
        a_ref = max(F - mu * M * G, 0.0) / M
        res.append({"F_over_muW": r, "a_sim": a_sim, "a_ref": a_ref, "v_end": v_end,
                    "v_creep_ref": vdz * r if r < 1 else None,
                    "pitch_max_deg": float(np.degrees(np.abs(o["position"][:, 4]).max()))})
    return res


def case_bounce():
    K = M * (2 * math.pi * 10.0) ** 2
    h0 = 0.5
    v0 = math.sqrt(2 * G * h0)
    res = []
    for zeta in (0.0, 0.05, 0.1, 0.2, 0.4):
        C = 2 * zeta * math.sqrt(K * M)
        o = run(dict(stiffness=K, damping=C, points=[[0, 0, 0]], seabed=0.0), 0.75, 1e-4, cg=(0, 0, h0))
        vz, t = o["velocity"][:, 2], o["time"]
        cp = o["contactPointsSeabed"]
        i_hit = np.argmax(cp > 0)
        j = i_hit + np.argmax(cp[i_hit:] == 0)          # first sample after separation
        # free flight after separation: v(t_sep) ~ v_j + g dt/2 (separation inside the last step)
        e_sim = (vz[j] + G * (t[1] - t[0]) / 2) / v0
        ref = spring_dashpot_impact(v0, K, C, M, g=G, clipped=True)
        ref0 = spring_dashpot_impact(v0, K, C, M, g=0.0, clipped=False)
        res.append({"zeta": zeta, "e_sim": e_sim, "e_ref": ref["e"], "abs_err": abs(e_sim - ref["e"]),
                    "e_unclipped_nogravity": ref0["e"], "t_contact_ref": ref["t_contact"],
                    "t": t[::10], "z": o["position"][::10, 2]})
    return res


def main():
    style()
    t0 = time.perf_counter()
    slope = case_slope()
    horiz = case_horizontal_force()
    bounce = case_bounce()
    print(f"runtime {time.perf_counter() - t0:.1f} s")

    # ---- figures ----
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
    for k, col in (("mu=0.2", SIM), ("mu=0.5", SIM2)):
        d = slope[k]
        ax[0].plot(d["t"], d["v"], color=col, label=f"pywecsim, {k} ({d['regime']})")
    t = slope["mu=0.2"]["t"]
    ax[0].plot(t, slope["mu=0.2"]["a_ref"] * t, "--", color=REF, lw=1.2, label="analytic v = -g(sin α - μ cos α) t")
    ax[0].axhline(slope["mu=0.5"]["creep_v_ref"], ls=":", color=REF, lw=1.2, label="analytic creep -v_dz tan α / μ")
    ax[0].set(xlabel="t [s]", ylabel="up-slope velocity [m/s]", title="A. Block on a 20° slope")
    ax[0].legend(fontsize=8)

    r = np.array([h["F_over_muW"] for h in horiz])
    ax[1].plot(r, [h["a_sim"] for h in horiz], "o", color=SIM, label="pywecsim (box, mesh panels)")
    rr = np.linspace(0, 2.1, 100)
    ax[1].plot(rr, np.maximum(rr - 1, 0) * 0.3 * G, "--", color=REF, lw=1.2, label="analytic (F - μmg)/m")
    ax[1].set(xlabel="F / (μ m g)", ylabel="sliding acceleration [m/s²]", title="B. Stick-slip threshold")
    ax[1].legend(fontsize=8)

    z = np.array([b["zeta"] for b in bounce])
    ax[2].plot(z, [b["e_sim"] for b in bounce], "o", color=SIM, label="pywecsim")
    zz = np.linspace(0, 0.45, 60)
    ax[2].plot(zz, [spring_dashpot_impact(math.sqrt(2 * G * 0.5), M * (2 * math.pi * 10) ** 2,
                                          2 * q * math.sqrt(M * (2 * math.pi * 10) ** 2 * M), M, g=G)["e"]
                    for q in zz], "--", color=REF, lw=1.2, label="exact spring-dashpot (no adhesion)")
    ax[2].plot(zz, np.exp(-zz * np.pi / np.sqrt(1 - zz ** 2)), ":", color=SIM2, lw=1.2,
               label="exp(-ζπ/√(1-ζ²)) (with adhesion)")
    ax[2].set(xlabel="contact damping ratio ζ", ylabel="restitution e", title="C. Drop / bounce")
    ax[2].legend(fontsize=8)
    save(fig, "rigid_body_contact.png")

    summary = {
        "slope": {k: {kk: vv for kk, vv in v.items() if kk not in ("t", "v")} for k, v in slope.items()},
        "horizontal_force": horiz,
        "bounce": [{k: v for k, v in b.items() if k not in ("t", "z")} for b in bounce],
    }
    dump("rigid_body_contact.json", summary)
    for k, v in summary["slope"].items():
        print("slope", k, v)
    for h in horiz:
        print("horiz", h)
    for b in summary["bounce"]:
        print("bounce", b)


if __name__ == "__main__":
    main()
