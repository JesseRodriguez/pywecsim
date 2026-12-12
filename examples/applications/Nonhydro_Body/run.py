"""WEC-Sim_Applications/Nonhydro_Body -- OSWEC with the base modelled as a non-hydro body.

OSWEC.slx: Rigid Body x2, Fixed constraint (world -> base), Rotational PTO (base -> flap); no
user blocks. The flap is a BEM body (``oswec.h5``), the base is ``nonHydro = 1`` (mass, inertia,
CG given by the user, no hydrodynamic forces).

Validation:

1. With ``simu.b2b = 0`` and a fixed base, the base hydrodynamics cannot influence the flap:
   the same model with the base as a BEM body (``oswec.h5`` body 2, as in the standard OSWEC)
   must give an identical flap response (round-off).
2. The flap is a 1-DOF linear oscillator about the hinge (y-axis through ``pto.location``):
   ``theta = J^T F / (-w^2 J^T (M + A) J + i w J^T B J + J^T K J + L F_nb)`` with
   ``J = [L 0 0 0 1 0]``, ``L = z_cg - z_hinge`` and ``F_nb`` the net buoyancy (geometric stiffness
   of the vertical force at the CG). The pitch amplitude must agree within 1 % for a small wave
   (H = 0.25 m) and within 5 % for the app's H = 2.5 m (21 deg motion, geometric nonlinearity).
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "applications")))
from _common import cli, load_case, run_case, savefig  # noqa: E402

APP = "Nonhydro_Body"


def hinge_rao(out, case):
    """Frequency-domain pitch amplitude of the flap about the PTO hinge."""
    hf = out.model.bm[0].hf
    body, waves, simu, pto = case["body"][0], case["waves"], case["simu"], case["pto"][0]
    w, A = 2 * np.pi / float(waves.period), float(waves.height) / 2
    L = float(np.asarray(body.centerGravity, float).ravel()[2] - np.asarray(pto.location, float)[2])
    J = np.array([L, 0, 0, 0, 1, 0])
    M = np.zeros((6, 6))
    M[:3, :3] = np.eye(3) * float(body.mass)
    M[3:, 3:] = np.diag(np.asarray(body.inertia, float))
    Am, Bm, K = (np.asarray(x, float)[:6, :6] for x in (hf.fAddedMass, hf.fDamping, hf.linearHydroRestCoef))
    F = A * (np.asarray(hf.fExt.re, float).ravel()[:6] + 1j * np.asarray(hf.fExt.im, float).ravel()[:6])
    Fnb = simu.rho * simu.gravity * float(hf.volume) - float(body.mass) * simu.gravity
    X = (J @ F) / (-w ** 2 * J @ (M + Am) @ J + 1j * w * (J @ Bm @ J + float(pto.damping))
                   + J @ K @ J + L * Fnb + float(pto.stiffness))
    return w, abs(X)


def pitch_amp(out, w, t0):
    b = out.bodies[0]
    sel = b.time >= t0
    t = b.time[sel]
    c = np.linalg.lstsq(np.c_[np.cos(w * t), np.sin(w * t), np.ones(t.size)], b.position[sel, 4], rcond=None)[0]
    return float(np.hypot(c[0], c[1]))


def with_hydro_base(case):
    """Same case with the base as BEM body 2 of oswec.h5 (standard OSWEC base)."""
    from wecsim import bodyClass

    old = case["body"][1]
    b2 = bodyClass("../_Common_Input_Files/OSWEC/hydroData/oswec.h5")
    b2.geometryFile = "../_Common_Input_Files/OSWEC/geometry/base.stl"
    b2.mass, b2.inertia = 999, [999, 999, 999]
    case["body"][1] = b2
    for o in list(case["constraint"]) + list(case["pto"]):
        for att in ("base", "follower"):
            if getattr(o, att) is old:
                setattr(o, att, b2)
    return case


def main(short=False, outdir=None, show=False):
    end = 250.0 if short else None
    t_ss = 180.0 if short else 300.0
    case = load_case(APP)
    assert case["body"][1].nonHydro == 1
    out = run_case(case, end_time=end)
    flap, base = out.bodies
    assert np.all(np.isfinite(flap.position)) and np.all(np.isfinite(base.forceTotal))
    # the non-hydro base receives no hydrodynamic force and does not move
    for k in ("forceExcitation", "forceRadiationDamping", "forceAddedMass", "forceMorisonAndViscous"):
        assert np.max(np.abs(base[k])) == 0.0, k
    assert np.max(np.abs(base.position - base.position[0])) < 1e-9
    # flap: pitch only about the hinge (surge/heave follow the circle, no sway/roll/yaw)
    assert np.max(np.abs(flap.position[:, [1, 3, 5]])) < 1e-8

    # 1. identical flap response with a BEM base
    out_h = run_case(with_hydro_base(load_case(APP)), end_time=end)
    d = float(np.max(np.abs(out_h.bodies[0].position - flap.position)))
    print(f"flap position, nonhydro base vs BEM base: max diff {d:.2e}")
    assert d < 1e-9

    # 2. hinge RAO
    w, X = hinge_rao(out, case)
    amp = pitch_amp(out, w, t_ss)
    small = load_case(APP)
    small["waves"].height = 0.25
    out_s = run_case(small, end_time=end)
    w_s, X_s = hinge_rao(out_s, small)
    amp_s = pitch_amp(out_s, w_s, t_ss)
    print(f"flap pitch amplitude: H=2.5 m  time domain {amp:.5f} rad, linear RAO {X:.5f} rad ({amp / X - 1:+.2%})")
    print(f"                      H=0.25 m time domain {amp_s:.6f} rad, linear RAO {X_s:.6f} rad ({amp_s / X_s - 1:+.2%})")
    assert abs(amp_s / X_s - 1) < 0.01
    assert abs(amp / X - 1) < 0.05
    res = dict(pitch_amp=amp, pitch_amp_rao=float(X), pitch_amp_small=amp_s, pitch_amp_small_rao=float(X_s),
               flap_diff_vs_hydro_base=d,
               base_max_constraint_surge=float(np.max(np.abs(out.constraints[0].forceConstraint[:, 0]))))

    # ------------------------------------------------------------- userDefinedFunctions.m
    savefig(out.plotForces(1, 5), __file__, "body1_forces_pitch", outdir, show)
    savefig(out.plotResponse(1, 5), __file__, "body1_response_pitch", outdir, show)
    savefig(out.plotForces(2, 1), __file__, "body2_forces_surge", outdir, show)
    return res


if __name__ == "__main__":
    cli(main)
