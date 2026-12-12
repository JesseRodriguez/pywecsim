"""WEC-Sim_Applications/RM3_PTO_Extension -- initial PTO extension of the RM3 (no waves).

One ``run.py`` for both sub-cases (``float`` and ``spar``), ``noWaveCIC``, PTO with k = c = 0
and ``pto.extension.PositionTargetSpecify = 1``, ``PositionTargetValue = 5`` m:

* ``float``: the Translational PTO joint starts at q = +5 m ("High"-priority Simscape state
  target), so the float starts 5 m above equilibrium and free-decays; the spar stays put.
* ``spar``: RM3.slx is modified inside the (unlocked) Floating (3DOF) constraint block: the
  follower-side ``Rigid Transform (Position)`` offset is ``[0 0 pto.extension.PositionTargetValue]``
  instead of ``constraint.initial.displacement + constraint.location`` (see spar/README.md; found
  by diffing spar/RM3.slx against float/RM3.slx, ``system_827.xml``). With the joint at q = 0 this
  puts the spar port frame 5 m *below* its nominal position; the PTO target q = +5 m then keeps
  the float at its nominal position. In pywecsim this frame offset is reproduced by shifting both
  bodies' reference poses by ``-PositionTargetValue`` (``body.initial.displacement``), keeping the
  solver's PTO extension target: spar starts 5 m low and free-decays, the float stays put.

No user Simulink blocks (Rigid Body x2, Floating (3DOF), Translational PTO).

Validation: initial positions and PTO coordinate as described above; the PTO transmits no heave force
(k = c = 0, b2b off) so the other body stays at rest in heave; the moving body free-decays with a
first extremum after half its linear natural period ``T_n = 2 pi sqrt((m + A33(w_n)) / K33)``.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "applications")))
from _common import cli, load_case, run_case, savefig  # noqa: E402

APP = "RM3_PTO_Extension"


def apply_spar_extension(case):
    """Spar variant of RM3.slx (follower Rigid Transform offset [0 0 PositionTargetValue])."""
    v = float(case["pto"][0].extension["PositionTargetValue"])
    for b in case["body"]:
        b.initial["displacement"] = np.asarray(b.initial["displacement"], float) + np.array([0.0, 0.0, -v])
    return case


def natural_period(out, k, simu):
    """Undamped heave natural period of body k from the BEM data (fixed point in A33(w))."""
    hd = out.model.bodies[k].hydroData[0]
    w = np.asarray(hd.simulation_parameters.w, float).ravel()
    A33 = np.asarray(hd.hydro_coeffs.added_mass.all, float)[2, 6 * k + 2, :] * simu.rho
    K33 = float(np.asarray(hd.hydro_coeffs.linear_restoring_stiffness, float).reshape(6, 6, -1)[2, 2, 0]) \
        * simu.rho * simu.gravity
    m = float(out.model.bodies[k].mass)
    T = 2 * np.pi * np.sqrt(m / K33)
    for _ in range(100):
        T = 2 * np.pi * np.sqrt((m + np.interp(2 * np.pi / T, w, A33)) / K33)
    return T


def main(short=False, outdir=None, show=False):
    import matplotlib.pyplot as plt

    res = {}
    fig, axs = plt.subplots(2, 2, figsize=(11, 7), sharex=True)
    for col, sub in enumerate(("float", "spar")):
        case = load_case(f"{APP}/{sub}")
        simu, pto = case["simu"], case["pto"][0]
        assert pto.extension["PositionTargetSpecify"] == 1
        ext = float(pto.extension["PositionTargetValue"])
        if sub == "spar":
            apply_spar_extension(case)
        out = run_case(case)              # 30 s: already quick
        fl, sp = out.bodies
        z0 = [float(np.asarray(b.centerGravity).ravel()[2]) for b in (fl, sp)]
        moving, still = (0, 1) if sub == "float" else (1, 0)
        start = [fl.position[0, 2] - z0[0], sp.position[0, 2] - z0[1]]
        print(f"{sub}: initial heave offsets float {start[0]:+.3f} m, spar {start[1]:+.3f} m, "
              f"PTO q0 = {out.ptos[0].position[0, 2]:.3f} m")
        assert abs(start[moving] - (ext if sub == "float" else -ext)) < 1e-9
        assert abs(start[still]) < 1e-9
        assert abs(out.ptos[0].position[0, 2] - ext) < 1e-9
        # q = z_float - z_spar relative to the nominal configuration, throughout
        q = (fl.position[:, 2] - z0[0]) - (sp.position[:, 2] - z0[1])
        assert np.max(np.abs(out.ptos[0].position[:, 2] - q)) < 1e-6
        b_still = out.bodies[still]
        # heave of the other body is untouched; surge/pitch are locked to the moving body by the
        # prismatic PTO and see only the tiny BEM heave-surge/pitch cross coupling
        assert np.max(np.abs(b_still.position[:, 2] - b_still.position[0, 2])) < 1e-6
        assert np.max(np.abs(b_still.position - b_still.position[0])) < 1e-3
        # free decay of the moving body
        b = out.bodies[moving]
        z = b.position[:, 2] - z0[moving]
        assert np.all(np.isfinite(z))
        Tn = natural_period(out, moving, simu)
        sgn = -np.sign(z[0])
        i1 = int(np.argmax(sgn * z[: np.searchsorted(b.time, min(0.75 * Tn, b.time[-1]))]))
        t1 = float(b.time[i1])
        print(f"   {('float', 'spar')[moving]} free decay: first extremum {z[i1]:+.3f} m at t = {t1:.2f} s, "
              f"T_n/2 = {Tn / 2:.2f} s")
        assert abs(z[i1]) < abs(z[0])                      # radiation damping removes energy
        assert abs(t1 / (Tn / 2) - 1) < 0.15
        res[f"{sub}_Tn"], res[f"{sub}_t_first_extremum"], res[f"{sub}_first_extremum"] = Tn, t1, float(z[i1])
        for row, k in enumerate((0, 1)):
            ax = axs[row, col]
            ax.plot(out.bodies[k].time, out.bodies[k].position[:, 2])
            ax.set_title(f"{sub} case: body {k + 1} ({('float', 'spar')[k]}) heave")
            ax.set_ylabel("z (m)"); ax.grid(True)
            axs[1, col].set_xlabel("Time (s)")
        # userDefinedFunctions.m (identical in float/ and spar/)
        savefig(out.plotResponse(1, 3), __file__, f"{sub}_body1_response_heave", outdir, show)
        savefig(out.plotResponse(2, 3), __file__, f"{sub}_body2_response_heave", outdir, show)
        savefig(out.plotForces(1, 3), __file__, f"{sub}_body1_forces_heave", outdir, show)
        savefig(out.plotForces(2, 3), __file__, f"{sub}_body2_forces_heave", outdir, show)
    savefig(fig, __file__, "pto_extension_heave", outdir, show)
    return res


if __name__ == "__main__":
    cli(main)
