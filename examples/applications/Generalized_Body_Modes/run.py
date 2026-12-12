"""WEC-Sim_Applications/Generalized_Body_Modes -- flexible barge (6 rigid + 4 generalized modes).

GBM.slx: "Flex Body" body(1) + Floating (3DOF) constraint; no user blocks. The 4 generalized
modes (WAMIT ``barge.mod``, beam bending modes) are integrated by
:class:`wecsim.core.advanced.GBMPlugin` (added automatically for ``body.dof > 6``); their states are
logged as ``output.bodies(1).positionGBM`` etc. (no WEC-Sim ``output`` counterpart: WEC-Sim only
logs them in the Flex Body's ``Flex_out`` To-Workspace block).

Validation: regular waves with constant hydrodynamic coefficients are a linear system, so the
steady-state time-domain response must equal the frequency-domain solution of
``(-w^2 (M + A(w)) + i w B(w) + K) X = F_exc(w)`` over the free DOFs (surge, heave, pitch and the
4 modes; structural mass/stiffness/damping of the modes from the .h5 ``properties``).
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "applications")))
from _common import cli, load_case, run_case, savefig  # noqa: E402

APP = "Generalized_Body_Modes"
FREE = [0, 2, 4, 6, 7, 8, 9]          # Floating (3DOF): surge, heave, pitch + generalized modes


def frequency_domain(model, body, waves):
    """Linear RAO of the 10-DOF flexible barge at the regular-wave frequency."""
    hf = model.bm[0].hf
    n = int(body.dof)
    w = 2 * np.pi / float(waves.period)
    A = float(waves.height) / 2
    M = np.zeros((n, n))
    M[:3, :3] = np.eye(3) * float(body.mass)
    M[3:6, 3:6] = np.diag(np.asarray(body.inertia, float))
    Am = np.asarray(hf.fAddedMass, float)[:n, :n].copy()
    Am[6:, 6:] = 0.0                                    # moved into gbm.mass_ff by hydroForcePre
    M += Am
    M[6:, 6:] += np.asarray(hf.gbm.mass_ff, float)
    K = np.asarray(hf.linearHydroRestCoef, float)[:n, :n].copy()
    K[6:, 6:] += np.asarray(hf.gbm.stiffness, float)
    B = np.asarray(hf.fDamping, float)[:n, :n].copy()
    B[6:, 6:] += np.asarray(hf.gbm.damping, float)
    F = A * (np.asarray(hf.fExt.re, float).ravel()[:n] + 1j * np.asarray(hf.fExt.im, float).ravel()[:n])
    Z = -w ** 2 * M + 1j * w * B + K
    X = np.zeros(n, complex)
    X[FREE] = np.linalg.solve(Z[np.ix_(FREE, FREE)], F[FREE])
    return w, X


def main(short=False, outdir=None, show=False):
    import matplotlib.pyplot as plt

    case = load_case(APP)
    simu, waves, body = case["simu"], case["waves"], case["body"][0]
    out = run_case(case, end_time=160.0 if short else None)
    b = out.bodies[0]
    assert int(body.dof) == 10 and b.positionGBM.shape[1] == 4
    for k in ("position", "positionGBM", "forceTotal"):
        assert np.all(np.isfinite(b[k]))
    # Floating (3DOF): sway, roll, yaw stay zero
    assert np.max(np.abs(b.position[:, [1, 3, 5]] - b.position[0, [1, 3, 5]])) < 1e-8

    w, X = frequency_domain(out.model, body, waves)
    t = b.time
    sel = t >= (t[-1] - 100.0 if not short else 130.0)
    Mx = np.c_[np.cos(w * t[sel]), np.sin(w * t[sel]), np.ones(sel.sum())]
    sig = np.c_[b.position[:, [0, 2, 4]], b.positionGBM]
    res, names = {}, ["surge", "heave", "pitch", "mode7", "mode8", "mode9", "mode10"]
    tol = 0.05 if short else 0.01
    print(f"{'DOF':<7s}{'time domain':>14s}{'freq. domain':>14s}{'rel diff':>10s}")
    for j, (k, nm) in enumerate(zip(FREE, names)):
        c = np.linalg.lstsq(Mx, sig[sel, j], rcond=None)[0]
        amp_td, amp_fd = float(np.hypot(c[0], c[1])), float(abs(X[k]))
        rel = amp_td / amp_fd - 1
        print(f"{nm:<7s}{amp_td:14.5g}{amp_fd:14.5g}{rel:10.2e}")
        res[f"amp_{nm}"] = amp_td
        res[f"amp_{nm}_freqdomain"] = amp_fd
        assert abs(rel) < tol, (nm, amp_td, amp_fd)

    # ------------------------------------------------------------- userDefinedFunctions.m
    savefig(waves.plotElevation(simu.rampTime), __file__, "waves_elevation", outdir, show)
    try:
        savefig(waves.plotSpectrum(), __file__, "waves_spectrum", outdir, show)
    except Exception:  # noqa: BLE001  (regular waves: MATLAB's try/catch)
        plt.close("all")
    savefig(out.plotResponse(1, 1), __file__, "body1_response_surge", outdir, show)
    savefig(out.plotResponse(1, 3), __file__, "body1_response_heave", outdir, show)
    savefig(out.plotForces(1, 3), __file__, "body1_forces_heave", outdir, show)
    fig, ax = plt.subplots(4, 1, figsize=(9, 8), sharex=True)
    for j in range(4):
        ax[j].plot(t, b.positionGBM[:, j])
        ax[j].set_ylabel(f"q{j + 7}")
        ax[j].grid(True)
    ax[0].set_title("Generalized body mode amplitudes")
    ax[-1].set_xlabel("Time (s)")
    savefig(fig, __file__, "body1_generalized_modes", outdir, show)
    return res


if __name__ == "__main__":
    cli(main)
