"""Multiple_Wave_Spectra: OSWEC in two superposed irregular (PM) sea states.

``waves(1)``: Hs = 2 m, Tp = 3 s, heading 0 deg; ``waves(2)``: Hs = 1 m, Tp = 3 s, heading 90 deg
(wave markers and passive yaw options are visual / inactive for the pitch-only flap).
The unmodified case runs with ``wecSim`` (waves list -> excitation of every spectrum summed).

Validation (linear model -> superposition): with fixed phase seeds, the response to both
spectra equals the sum of the responses to each spectrum alone; the 90 deg spectrum produces no
flap pitch (symmetry) but a sway excitation force.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "applications")))
from _common import cli, load_case, run_case, savefig  # noqa: E402

APP = "Multiple_Wave_Spectra"


def _run(keep=(0, 1), seeds=None, end_time=None):
    case = load_case(APP)
    ws = list(case["waves"])
    assert [w.type for w in ws] == ["irregular", "irregular"]
    if seeds is not None:
        for w, s in zip(ws, seeds):
            w.phaseSeed = s
    case["waves"] = [ws[k] for k in keep]
    return run_case(case, end_time=end_time), ws


def main(short=False, outdir=None, show=False) -> dict:
    import matplotlib.pyplot as plt

    end_time = 40.0 if short else None
    # 1) the unmodified case (phaseSeed = 0 -> random phases as in WEC-Sim)
    out, ws = _run(end_time=end_time)
    flap = out.bodies[0]
    t = np.asarray(flap.time)
    pitch = np.asarray(flap.position)[:, 4] - flap.position[0, 4]
    power = -np.asarray(out.ptos[0].powerInternalMechanics)[:, 4]
    assert np.all(np.isfinite(pitch)) and np.all(np.isfinite(power))
    assert np.abs(np.asarray(flap.position)[:, [1, 3, 5]]).max() < 1e-9      # pitch-only flap
    assert 0.0 < np.abs(pitch).max() < 0.5 and power.mean() > 0

    # 2) superposition check with fixed seeds
    r = {k: _run(keep, seeds=(1, 2), end_time=end_time)[0] for k, keep in
         {"both": (0, 1), "w1": (0,), "w2": (1,)}.items()}
    p = {k: np.asarray(o.bodies[0].position)[:, 4] - o.bodies[0].position[0, 4] for k, o in r.items()}
    fy = {k: np.asarray(o.bodies[0].forceExcitation)[:, 1] for k, o in r.items()}
    sup_err = np.abs(p["both"] - p["w1"] - p["w2"]).max() / np.abs(p["both"]).max()
    assert sup_err < 5e-3, sup_err
    assert np.abs(p["w2"]).max() < 1e-4 * np.abs(p["w1"]).max()          # 90 deg: no pitch
    assert np.std(fy["w2"]) > 0.1 * np.std(fy["w1"]) + 1.0                # ... but sway force
    assert np.allclose(fy["both"], fy["w1"] + fy["w2"], atol=1e-6 * np.abs(fy["both"]).max() + 1e-6)
    hs = {k: 4 * np.std(np.asarray(o.wave.elevation)[np.asarray(o.wave.time) > 5]) for k, o in r.items()}

    fig, ax = plt.subplots(3, 1, figsize=(9, 8), sharex=True)
    tt = np.asarray(r["w1"].wave.time)
    ax[0].plot(tt, r["w1"].wave.elevation, "r", lw=0.8, label="waves(1): Hs 2 m, 0 deg")
    ax[0].plot(np.asarray(r["w2"].wave.time), r["w2"].wave.elevation, "b", lw=0.8,
               label="waves(2): Hs 1 m, 90 deg")
    ax[0].set_ylabel("Elevation at origin [m]")
    ax[0].legend(loc="upper right")
    ax[1].plot(t, np.degrees(pitch), "k", lw=1, label="unmodified case (random phases)")
    ax[1].plot(t, np.degrees(p["both"]), "g", lw=1, label="seeds (1,2): both spectra")
    ax[1].plot(t, np.degrees(p["w1"] + p["w2"]), "m--", lw=1, label="waves(1) alone + waves(2) alone")
    ax[1].set_ylabel("Flap pitch [deg]")
    ax[1].legend(loc="upper right")
    ax[2].plot(t, fy["both"] / 1e3, "c", lw=0.8, label="sway excitation (both)")
    ax[2].plot(t, power / 1e3, "k", lw=0.8, label="PTO power (unmodified case)")
    ax[2].set_ylabel("[kN] / [kW]")
    ax[2].set_xlabel("Time [s]")
    ax[2].legend(loc="upper right")
    for a in ax:
        a.grid(alpha=0.3)
    savefig(fig, __file__, "multiple_wave_spectra", outdir, show)

    return {"superposition_rel_err": float(sup_err), "pitch_std_deg": float(np.degrees(np.std(pitch))),
            "mean_power_kW": float(power.mean() / 1e3), "Hs_waves1": float(hs["w1"]),
            "Hs_waves2": float(hs["w2"])}


if __name__ == "__main__":
    cli(main)
