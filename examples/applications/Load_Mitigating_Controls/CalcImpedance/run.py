"""WEC-Sim_Applications/Load_Mitigating_Controls/CalcImpedance -- impedance identification of
the 3-DOF (surge/heave/pitch) WaveBot by multisine actuation.

WaveBot3Dof_ID.slx: user 'Subsystem' = From Workspace(``multisine``) -> Gain(``OpenLoopGains``)
-> Gain(``FFEnable``) -> ``Actuation`` inport of a modified Floating (3DOF) constraint (forces on
the planar joint ``Px, Py, Rz``; see ``../_lmc.py``). Ported as
:class:`_lmc.MultisineActuation` (constraint joint force plugin).

The MCR workflow (``wecSimMCR`` with ``mcrImpedanceRuns.mat``: header ``LoadFile``, cases
``multisine3DOFA`` ... ``F``) runs 6 tests whose multisines are cyclic permutations among the
DOFs; userDefinedFunctions.m logs velocity and actuation force, and Identify_Impedance.m solves
``Z(w) = FORCE(w)/VEL(w)`` (least squares over the 6 tests) on 200-500 s (one 300 s multisine
period). The result is compared with the stored identified model ``Z_included.mat`` and with
the BEM impedance.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "applications")))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import app_dir, load_case, savefig, cli  # noqa: E402
import _lmc  # noqa: E402

APP = "Load_Mitigating_Controls/CalcImpedance"


def run_mcr(end_time=None, n_jobs=6):
    """wecSimMCR over mcrImpedanceRuns.mat (in parallel, like wecSimPCT)."""
    from wecsim.mcr import wecSimMCR
    over = {"simu.endTime": float(end_time)} if end_time else None
    res = wecSimMCR(_lmc.calc_impedance_model, parallel=n_jobs > 1, n_jobs=n_jobs, summary=None,
                    overrides=over, userDefinedFunctionsMCR=_lmc.calc_impedance_udf)
    return res


def _bode(f_vec, Z, Zref, w_ref, pairs, colors, labels, ref_label, title):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 1, figsize=(8, 7), sharex=True)
    w = 2 * np.pi * f_vec
    for (i, j), c, lab in zip(pairs, colors, labels):
        ax[0].semilogx(w, 20 * np.log10(np.abs(Z[i, j])), c, lw=1.4, label=f"{lab} Z_i (pywecsim)")
        ax[0].semilogx(w_ref, 20 * np.log10(np.abs(Zref[i, j])), "--" + c, lw=1.4, label=f"{lab} {ref_label}")
        ax[1].semilogx(w, np.degrees(np.angle(Z[i, j])), c, lw=1.4)
        ax[1].semilogx(w_ref, np.degrees(np.angle(Zref[i, j])), "--" + c, lw=1.4)
    ax[0].set_ylabel("|Z| dB"); ax[1].set_ylabel("Phase (deg)"); ax[1].set_xlabel("Freq. (rad/s)")
    for a in ax:
        a.grid(True, which="both", alpha=0.4); a.set_xlim(0.5, 10)
    ax[0].legend(fontsize=7, ncol=2); ax[0].set_title(title)
    return fig


def main(short=False, outdir=None, show=False):
    import matplotlib.pyplot as plt
    from scipy.io import loadmat

    case = load_case(APP)
    ns = case["namespace"]
    d = app_dir(APP)
    res = run_mcr(end_time=20.0 if short else None)
    logs = [r["user"] for r in res]
    assert len(logs) == 6
    for r, lg in zip(res, logs):
        assert np.all(np.isfinite(lg["vel"])) and np.all(np.isfinite(lg["forces"]))
        assert np.abs(lg["vel"]).max() > 1e-3
    # each test's actuation force = OpenLoopGains .* multisine (pitch logged with -1)
    g = np.asarray(ns["OpenLoopGains"], float)
    lg = logs[0]
    t_ms, v_ms = _lmc.multisine_arrays(ns["multisine"])
    F_ref = g * np.column_stack([np.interp(lg["time"], t_ms, v_ms[:, k]) for k in range(3)])
    F_ref[:, 2] *= -1
    inside = lg["time"] <= t_ms[-1]          # (From Workspace extrapolates after 599.992 s)
    assert np.allclose(lg["forces"][inside], F_ref[inside], atol=1e-9 * np.abs(F_ref).max())
    out = {"n_cases": len(logs), "max_surge_vel": float(np.abs(lg["vel"][:, 0]).max()),
           "max_heave_vel": float(np.abs(lg["vel"][:, 1]).max()),
           "max_pitch_vel": float(np.abs(lg["vel"][:, 2]).max())}
    fig, ax = plt.subplots(3, 2, figsize=(10, 8), sharex=True)
    for i, name in enumerate(("surge", "heave", "pitch")):
        for k, l in enumerate(logs):
            ax[i, 0].plot(l["time"], l["forces"][:, i], lw=0.6, label="ABCDEF"[k])
            ax[i, 1].plot(l["time"], l["vel"][:, i], lw=0.6)
        ax[i, 0].set_ylabel(f"F_actuation {name}"); ax[i, 1].set_ylabel(f"velocity {name}")
    ax[0, 0].legend(fontsize=7, ncol=6, title="multisine3DOF*")
    ax[-1, 0].set_xlabel("Time (s)"); ax[-1, 1].set_xlabel("Time (s)")
    ax[-1, 0].set_xlim(0, min(60.0, lg["time"][-1]))
    savefig(fig, __file__, "multisine_tests", outdir, show)
    if short:
        return out

    f_vec, Z = _lmc.identify_impedance(logs)
    Zs = loadmat(d / "Z_included.mat")["Z"]
    fs = loadmat(d / "f_vec.mat", squeeze_me=True)["f_vec"]
    assert Z.shape == Zs.shape and np.allclose(f_vec, fs)
    w_bem, Z_bem = _lmc.bem_impedance(case)
    _, Z_lin = _lmc.bem_impedance(case, full=True)
    # comparison metrics on the controller band (spect.f_min..f_max = 0.2..1 Hz) and 0.08-1.5 Hz
    band = (f_vec >= 0.2) & (f_vec <= 1.0)
    wide = (f_vec >= 0.08) & (f_vec <= 1.5)
    for i, name in enumerate(("surge", "heave", "pitch")):
        rel = np.abs(Z[i, i] - Zs[i, i]) / np.abs(Zs[i, i])
        dmag = np.abs(20 * np.log10(np.abs(Z[i, i]) / np.abs(Zs[i, i])))
        dph = np.abs(np.degrees(np.angle(Z[i, i] / Zs[i, i])))
        out[f"Z{i+1}{i+1}_median_rel_err"] = float(np.median(rel[wide]))
        out[f"Z{i+1}{i+1}_max_dB_err_band"] = float(dmag[band].max())
        out[f"Z{i+1}{i+1}_max_deg_err_band"] = float(dph[band].max())
        print(f"{name:5s}: |Z_i - Z_included|/|Z_included| median {np.median(rel[wide]):.3%} (0.08-1.5 Hz); "
              f"0.2-1 Hz: max |dB| {dmag[band].max():.3f}, max phase {dph[band].max():.2f} deg")
    # off-diagonal surge<->heave/pitch couplings (incl. linearDamping(1:2:5) linear-index terms)
    for (i, j) in ((0, 2), (2, 0), (1, 0)):
        rel = np.abs(Z[i, j] - Zs[i, j]) / np.abs(Zs[i, j])
        out[f"Z{i+1}{j+1}_median_rel_err"] = float(np.median(rel[wide]))
        print(f"Z({i+1},{j+1}): median rel err {np.median(rel[wide]):.3%}")
    # full matrix error relative to the diagonal magnitude
    errF = np.linalg.norm(Z - Zs, axis=(0, 1)) / np.linalg.norm(Zs, axis=(0, 1))
    out["Z_frobenius_rel_err_median"] = float(np.median(errF[wide]))
    print(f"||Z_i - Z_included||_F / ||Z_included||_F: median {np.median(errF[wide]):.3%}, "
          f"max(0.2-1 Hz) {errF[band].max():.3%}")
    assert out["Z11_median_rel_err"] < 0.02 and out["Z22_median_rel_err"] < 0.02 \
        and out["Z33_median_rel_err"] < 0.02, out
    assert errF[band].max() < 0.05
    # and with the linear model of what is in the time-domain model (BEM + linear damping/mooring)
    Zl = np.stack([[np.interp(2 * np.pi * f_vec, w_bem, Z_lin[i, j].real)
                    + 1j * np.interp(2 * np.pi * f_vec, w_bem, Z_lin[i, j].imag) for j in range(3)]
                   for i in range(3)])
    for i in range(3):
        rel = np.abs(Z[i, i] - Zl[i, i]) / np.abs(Zl[i, i])
        out[f"Z{i+1}{i+1}_vs_linear_model_median_rel"] = float(np.median(rel[band]))

    # ---- Identify_Impedance.m figures
    savefig(_bode(f_vec, Z, Z_bem, w_bem, [(0, 0), (1, 1), (2, 2)], "rbg", ["Surge", "Heave", "Pitch"],
                  "Z_BEM", "Diagonal: identified (solid) vs BEM (dashed)"), __file__, "Z_diag_vs_BEM", outdir, show)
    savefig(_bode(f_vec, Z, Z_bem, w_bem, [(0, 2), (2, 0)], "mc", ["Pitch-to-surge", "Surge-to-pitch"],
                  "Z_BEM", "Off-diagonal: identified (solid) vs BEM (dashed)"), __file__, "Z_offdiag_vs_BEM", outdir, show)
    fig, ax = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
    for i, c, lab in zip(range(3), "brg", ("Z11 surge", "Z22 heave", "Z33 pitch")):
        ax[0].semilogx(2 * np.pi * f_vec, Z[i, i].real, c, lw=1.4, label=lab)
        ax[1].semilogx(2 * np.pi * f_vec, Z[i, i].imag, c, lw=1.4)
    ax[0].set_ylabel("Re"); ax[1].set_ylabel("Im"); ax[1].set_xlabel("Freq. (rad/s)"); ax[0].legend()
    for a in ax:
        a.grid(True, which="both", alpha=0.4); a.set_xlim(0.5, 10)
    savefig(fig, __file__, "Z_real_imag", outdir, show)
    # validation figure: identified vs stored Z_included.mat
    fig, ax = plt.subplots(2, 1, figsize=(8, 7), sharex=True)
    for (i, j), c in zip([(0, 0), (1, 1), (2, 2), (0, 2), (1, 0)], "rbgmk"):
        ax[0].semilogx(2 * np.pi * f_vec, 20 * np.log10(np.abs(Zs[i, j])), c, lw=2.5, alpha=0.35,
                       label=f"Z({i+1},{j+1}) Z_included.mat (WEC-Sim)")
        ax[0].semilogx(2 * np.pi * f_vec, 20 * np.log10(np.abs(Z[i, j])), "--" + c, lw=1.2, label=f"Z({i+1},{j+1}) pywecsim")
        ax[1].semilogx(2 * np.pi * f_vec, np.degrees(np.angle(Zs[i, j])), c, lw=2.5, alpha=0.35)
        ax[1].semilogx(2 * np.pi * f_vec, np.degrees(np.angle(Z[i, j])), "--" + c, lw=1.2)
    ax[0].set_ylabel("|Z| dB"); ax[1].set_ylabel("Phase (deg)"); ax[1].set_xlabel("Freq. (rad/s)")
    ax[0].legend(fontsize=6, ncol=2); ax[0].set_title("Identified impedance vs stored Z_included.mat")
    for a in ax:
        a.grid(True, which="both", alpha=0.4); a.set_xlim(0.09, 9.5)
    savefig(fig, __file__, "Z_vs_Z_included", outdir, show)
    out["f_vec"] = f_vec
    out["Z"] = Z
    return out


if __name__ == "__main__":
    cli(main)
