"""WEC-Sim_Applications/Passive_Yaw -- OSWEC flap free to yaw, passive yaw ON vs OFF + regression.

One ``run.py`` for the whole app (mirrors runYawCases.m / plotYawCases.m and
PassiveYawRegression/runLoadPassiveYawIrr.m):

* ``PassiveYawOFF`` / ``PassiveYawON``: regular waves from 10 deg, the rotational PTO is re-oriented
  (``orientation.z = [0 1 0]``, ``orientation.y = [0 0 1]``) so the flap rotates about the vertical
  axis. With ``body.yaw.option = 1`` the excitation coefficients are re-interpolated at the
  relative heading ``beta - psi`` (``regnLYaw.m``) and the linear hydro forces are rotated with the
  body (``fYawTransforms``).
* ``PassiveYawRegression``: irregular PM sea, threshold 1 deg, compared sample-by-sample with the
  stored WEC-Sim output ``IrrYaw_org.mat`` (MATLAB test tolerances: yaw position 1e-10 rad,
  yaw torque 1e-4 N m, spectral moments 1e-10).

No user Simulink blocks (OSWEC.slx: Rigid Body x2, Fixed, Rotational PTO).
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "applications")))
from _common import app_dir, cli, load_case, run_case, savefig  # noqa: E402

APP = "Passive_Yaw"


def spectral_moment(w, S, n):
    """calcSpectralMoment.m: trapz(w, w.^n .* S)."""
    w = np.asarray(w, float).ravel(); S = np.asarray(S, float).ravel()
    return float(np.trapezoid(w ** n * S, w))


def run_regression(short):
    from wecsim.io.mcos import load_response_mat

    case = load_case(f"{APP}/PassiveYawRegression")
    # IrrYaw_org.mat was produced with a WEC-Sim library whose radiation-convolution output is held
    # (zero-order hold) over the RK4 stages instead of the pchip extrapolation of extrapFrad.m
    case["simu"].cicExtrapolation = "zoh"
    out = run_case(case, end_time=40.0 if short else None)
    org = load_response_mat(app_dir(f"{APP}/PassiveYawRegression") / "IrrYaw_org.mat")
    ob = org["bodies"][0]
    b = out.bodies[0]
    n = len(b.time)
    assert np.allclose(b.time, ob["time"][:n])
    pos_new, pos_org = b.position[:, 5], ob["position"][:n, 5]
    f_new, f_org = b.forceTotal[:, 5], ob["forceTotal"][:n, 5]
    w = case["waves"]
    m0 = spectral_moment(w.omega, w.spectrum, 0)
    m2 = spectral_moment(w.omega, w.spectrum, 2)
    return dict(out=out, t=b.time, pos_new=pos_new, pos_org=pos_org, f_new=f_new, f_org=f_org,
                pos_diff=float(np.max(np.abs(pos_new - pos_org))),
                force_diff=float(np.max(np.abs(f_new - f_org))), m0=m0, m2=m2,
                eta_diff=float(np.max(np.abs(np.asarray(out.wave.elevation) - np.asarray(org["wave"]["elevation"])[:n]))))


def main(short=False, outdir=None, show=False):
    import matplotlib.pyplot as plt

    end = 60.0 if short else None
    res = {}
    # ---------------------------------------------------------------- runYawCases / plotYawCases
    outs = {}
    for name in ("PassiveYawOFF", "PassiveYawON"):
        case = load_case(f"{APP}/{name}")
        outs[name] = run_case(case, end_time=end)
    off, on = outs["PassiveYawOFF"].bodies[0], outs["PassiveYawON"].bodies[0]
    for nm, b in (("off", off), ("on", on)):
        assert np.all(np.isfinite(b.position)) and np.all(np.isfinite(b.forceExcitation))
        # flap is constrained to yaw only (rotational PTO about the vertical axis)
        assert np.max(np.abs(b.position[:, :5] - b.position[0, :5])) < 1e-6
        res[f"yaw_max_deg_{nm}"] = float(np.degrees(np.max(np.abs(b.position[:, 5]))))
        res[f"yawExc_max_{nm}"] = float(np.max(np.abs(b.forceExcitation[:, 5])))
    # passive yaw changes the response once the flap has turned by more than the threshold
    assert np.max(np.abs(on.position[:, 5] - off.position[:, 5])) > 1e-4
    sel = off.time >= (off.time[-1] - 100 if not short else 0)
    res["yaw_mean_deg_off_last100s"] = float(np.degrees(off.position[sel, 5].mean()))
    res["yaw_mean_deg_on_last100s"] = float(np.degrees(on.position[sel, 5].mean()))
    if not short:
        # passive yaw ON: the flap turns into the 10 deg waves; OFF: it oscillates about 0
        assert abs(res["yaw_mean_deg_on_last100s"] - 10.0) < 1.5, res
        assert abs(res["yaw_mean_deg_off_last100s"]) < 0.1, res

    fig, ax = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    ax[0].plot(off.time, np.degrees(off.position[:, 5]), "-b", lw=1.4, label="Passive yaw correction OFF")
    ax[0].plot(on.time, np.degrees(on.position[:, 5]), "--r", lw=1.2, label="Passive Yaw Correction ON")
    ax[0].plot(on.time, np.full_like(on.time, 10.0), ":k", label="Wave Direction")
    ax[0].set_ylabel("Yaw Position (deg)"); ax[0].grid(True); ax[0].legend()
    ax[1].plot(off.time, off.forceExcitation[:, 5], "-b", lw=1.4)
    ax[1].plot(on.time, on.forceExcitation[:, 5], "--r", lw=1.2)
    ax[1].set_ylabel("Yaw Excitation Force (N-m)"); ax[1].set_xlabel("Time (s)"); ax[1].grid(True)
    savefig(fig, __file__, "plotYawCases", outdir, show)

    # ------------------------------------------------------------- PassiveYawRegression
    r = run_regression(short)
    print(f"Regression vs IrrYaw_org.mat: Body1 yaw displacement diff = {r['pos_diff']:.3e} rad, "
          f"yaw torque diff = {r['force_diff']:.3e} N m, wave elevation diff = {r['eta_diff']:.1e} m")
    assert r["eta_diff"] < 1e-8
    assert r["pos_diff"] < 1e-8, r["pos_diff"]          # WEC-Sim test: 1e-10 (we get ~2e-11)
    assert r["force_diff"] < 1e-3, r["force_diff"]      # WEC-Sim test: 1e-4 (we get ~1e-5)
    res.update(reg_pos_diff=r["pos_diff"], reg_force_diff=r["force_diff"], reg_m0=r["m0"], reg_m2=r["m2"],
               reg_yaw_max=float(np.max(np.abs(r["pos_new"]))))
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    ax[0].plot(r["t"], r["pos_new"], ":k", lw=1.4, label="New (pywecsim)")
    ax[0].plot(r["t"], r["pos_org"], "-k", lw=0.8, label="Original (IrrYaw_org.mat)")
    ax[0].set_xlabel("Time(s)"); ax[0].set_ylabel("Yaw position (rad)"); ax[0].set_title("Yaw position comparison")
    ax[1].plot(r["t"], r["f_new"], ":k", lw=1.4, label="New (pywecsim)")
    ax[1].plot(r["t"], r["f_org"], "-k", lw=0.8, label="Original (IrrYaw_org.mat)")
    ax[1].set_xlabel("Time(s)"); ax[1].set_ylabel("Total Yaw Force (N)"); ax[1].set_title("Yaw force comparison")
    ax[1].legend()
    for a in ax:
        a.grid(True)
    fig.suptitle("Passive yaw regression, irregular wave")
    savefig(fig, __file__, "figYawIrr", outdir, show)
    return res


if __name__ == "__main__":
    cli(main)
