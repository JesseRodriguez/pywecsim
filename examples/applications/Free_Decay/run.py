"""Free_Decay: heave free decay of the IEA OES Task 10 sphere (runFreeDecay.m + plotFreeDecay.m).

Five sub-cases (one shared run.py, like runFreeDecay.m loops over them):
``0m, 1m, 3m, 5m`` = initial heave displacement z0, ``noWaveCIC``; ``1m-ME`` = 1 m plus a
Morison element (option 1, cd/ca only in x -> no force for pure heave motion).
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "applications")))
from _common import app_dir, cli, load_case, run_case, savefig  # noqa: E402

APP = "Free_Decay"
CASES = ["0m", "1m", "1m-ME", "3m", "5m"]


def _expected_period(case):
    """Undamped heave natural period from the BEM data: T = 2 pi sqrt((m + A33(w)) / C33),
    solved as a fixed point in w (A33 frequency dependent)."""
    import h5py

    b = case["body"][0]
    rho, g = case["simu"].rho, case["simu"].gravity
    with h5py.File(app_dir(f"{APP}/1m") / b.h5File if isinstance(b.h5File, str) else b.h5File[0]) as f:
        w = np.array(f["simulation_parameters/w"]).ravel()
        a33 = np.array(f["body1/hydro_coeffs/added_mass/all"])[2, 2, :] * rho
        c33 = float(np.array(f["body1/hydro_coeffs/linear_restoring_stiffness"])[2, 2]) * rho * g
    wn = np.sqrt(c33 / b.mass)
    for _ in range(50):
        wn = np.sqrt(c33 / (b.mass + np.interp(wn, w, a33)))
    return 2 * np.pi / wn


def main(short=False, outdir=None, show=False) -> dict:
    import matplotlib.pyplot as plt

    end_time = 15.0 if short else None
    z, t, res = {}, None, {}
    for name in CASES:
        case = load_case(f"{APP}/{name}")
        out = run_case(case, end_time=end_time)
        b = out.bodies[0]
        t = np.asarray(b.time)
        z[name] = np.asarray(b.position)[:, 2] - case["body"][0].centerGravity[2]
        assert np.all(np.isfinite(z[name]))
        if name == "1m":
            t_exp = _expected_period(case)
        if name == "1m-ME":
            assert case["body"][0].morisonElement["option"] == 1

    # sanity checks
    assert np.abs(z["0m"]).max() < 1e-9                       # at equilibrium -> stays there
    for name, z0 in (("1m", 1.0), ("3m", 3.0), ("5m", 5.0)):
        assert abs(z[name][0] - z0) < 1e-12
        assert np.allclose(z[name] / z0, z["1m"], atol=1e-9)     # linear hydrodynamics
    assert np.allclose(z["1m-ME"], z["1m"], atol=1e-9)         # x-only Morison: no heave force
    zz = z["1m"]
    assert zz.min() < -0.5 and np.abs(zz[t > t[-1] - 3]).max() < 0.5    # damped oscillation
    up = np.where((zz[:-1] < 0) & (zz[1:] >= 0))[0]
    tc = t[up] - zz[up] * (t[up + 1] - t[up]) / (zz[up + 1] - zz[up])
    t_sim = float(np.mean(np.diff(tc))) if len(tc) > 1 else float(2 * (t[np.argmin(zz)]))
    assert abs(t_sim / t_exp - 1) < 0.1, (t_sim, t_exp)
    res.update(period_sim=t_sim, period_bem_undamped=float(t_exp),
               first_trough_1m=float(zz.min()), final_abs_1m=float(abs(zz[-1])))

    # plotFreeDecay.m
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for name in CASES:
        ax.plot(t, z[name], "--" if name == "1m-ME" else "-", label=f"z_0 = {name}")
    ax.set_title("IEA OES Task 10")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Displacement (m)")
    ax.grid(alpha=0.3)
    ax.legend(loc="upper right")
    savefig(fig, __file__, "free_decay", outdir, show)
    return res


if __name__ == "__main__":
    cli(main)
