"""Basin side walls: how much does the wall treatment matter, and which one do the probes support?

1. Image-sum convergence at the probes (rigid walls, R = 1): diffracted elevation vs the number of
   wall reflections included, for D1 alone and the 5-float array.
2. Wall-mediated hydrodynamic interaction: image floats inside the BEM (1-3 reflections) change the
   excitation moment and the radiation impedance of the real floats by how much?
3. Probe evidence: the diffracted field (Test 2 - Test 1) of regular waves in an early window
   (before any wave scattered by the floats can have returned from a side wall) and a late window,
   each against the absorbing-wall (R = 0) and rigid-wall (R = 1) models.

    python -I walls.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bem  # noqa: E402
import field  # noqa: E402
import swell_common as sc  # noqa: E402
from layer_b import P, model_at, nrmse, ref_probe  # noqa: E402


def convergence(res):
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 2, figsize=(12, 4))
    out = {}
    for ax, L in zip(axs, ["L0", "L7"]):
        devs = sc.LAYOUTS[L]
        raw = field.raw_transfer(devs, 16)
        w = raw["omega"]
        for om, c in zip([2 * np.pi / 0.9, 2 * np.pi / 1.2], ["C0", "C3"]):
            i = int(np.argmin(abs(w - om)))
            cum = np.cumsum(raw["eta_D"][:, i, :], axis=0)              # (orders, np)
            for p, ls in zip([3, 6, 13], ["-", "--", ":"]):
                ax.plot(range(17), np.abs(cum[:, p - 1]), c + ls, label=f"T={2 * np.pi / om:.1f} s WP{p}")
            out[f"{L}_T{2 * np.pi / om:.1f}"] = {"abs_by_order": np.abs(cum), "open": np.abs(cum[0])}
        ax.set_xlabel("wall reflections included")
        ax.set_ylabel("|eta_D / eta_I|")
        ax.set_title(f"{L}: rigid-wall image sum at the probes")
        ax.grid(alpha=0.3)
    axs[0].legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(sc.ASSETS / "walls_image_convergence.png", dpi=110)
    res["image_convergence"] = out


def hydro_images(res, cases=(("L0", (1, 2, 3)), ("L4", (1, 2)), ("L7", (1,)))):
    out = {}
    for L, orders in cases:
        devs = sc.LAYOUTS[L]
        r0 = bem.hydro(devs, 0)
        w = r0["omega"]
        m = (w >= 4) & (w <= 10)
        for n in orders:
            rn = bem.hydro(devs, n)
            dF = np.abs(rn["F_local"][m] - r0["F_local"][m]) / np.abs(r0["F_local"][m])
            Z0 = bem.impedance(r0)[m]
            Zn = bem.impedance(rn)[m]
            dZ = np.abs(np.einsum("wii->wi", Zn) - np.einsum("wii->wi", Z0)) / np.abs(np.einsum("wii->wi", Z0))
            th0 = np.linalg.solve(Z0, r0["F_local"][m][..., None])[..., 0]
            thn = np.linalg.solve(Zn, rn["F_local"][m][..., None])[..., 0]
            dth = np.abs(thn - th0) / np.abs(th0)
            out[f"{L}_order{n}"] = {"omega": w[m], "dF_rel_max": float(dF.max()), "dF_rel_median": float(np.median(dF)),
                                    "dZ_rel_median": float(np.median(dZ)),
                                    "dtheta_rel_median": float(np.median(dth)), "dtheta_rel_max": float(dth.max()),
                                    "dF_rel": dF, "dtheta_rel": dth}
            print(L, n, {k: round(v, 4) for k, v in out[f"{L}_order{n}"].items() if isinstance(v, float)})
    res["wall_mediated_interaction"] = out


def windows(res, layouts=("L1", "L4", "L6", "L7"), seas=("RSS3_1", "RSS4_1", "RSS4_2", "RSS4_3", "RSS5_1")):
    out = {}
    for L in layouts:
        devs = sc.LAYOUTS[L]
        raw = field.raw_transfer(devs, 16)
        for sname in seas:
            s = sc.SS[sname]
            d = sc.load_aligned(L, s)
            t = d["time"]
            om = 2 * np.pi / s.period
            cg = float(sc.group_velocity(om)[0])
            t_start = abs(sc.X_WAVEMAKER) / cg + 4 * s.period          # front + ramp at the device row
            t_wall = t_start + 2 * sc.Y_WALL_POS / cg                     # first possible side-wall return
            wins = {"early": (t_start, min(t_wall, t_start + 8 * s.period)), "late": (t_wall + 2 * s.period, t[-1] - 1)}
            row = {"t_start": t_start, "t_wall": t_wall}
            for name, (t0, t1) in wins.items():
                if t1 - t0 < 3 * s.period:
                    continue
                ref = sc.harmonic_fit(t, d["waveElevation_UD"][ref_probe(devs) - 1], om, t0, t1)[0]
                Dm = sc.harmonic_fit(t, d["waveElevation_WE"][P - 1] - d["waveElevation_UD"][P - 1], om, t0, t1)[:, 0] / ref
                n_tl = field.time_limited_order(om, t1 - t_start)
                mo = model_at(field.transfer(raw, 0.0), om, devs)[0]
                mw = model_at(field.transfer(raw, 1.0, max(n_tl, 1)), om, devs)[0]
                row[name] = {"window": (t0, t1), "nrmse_open": nrmse(mo, Dm), "nrmse_rigid": nrmse(mw, Dm),
                             "reflections": int(n_tl)}
            out[f"{L}_{sname}"] = row
            print(L, sname, {k: (v if not isinstance(v, dict) else
                                 (round(v["nrmse_open"], 2), round(v["nrmse_rigid"], 2), v["reflections"]))
                             for k, v in row.items()})
    res["time_windows"] = out


def main():
    import matplotlib
    matplotlib.use("Agg")
    res = {}
    convergence(res)
    windows(res)
    hydro_images(res)
    # tally of layer-b cases where the absorbing-wall model is closer
    import json
    lb = json.loads((sc.ASSETS / "layer_b.json").read_text())
    n_open = n_tot = 0
    for L, v in lb["layouts"].items():
        for sname, row in v["regular"].items():
            n_tot += 1
            n_open += row["open (R=0)"]["nrmse"] <= row["walls R=1, time-limited"]["nrmse"]
    res["layer_b_tally"] = {"regular_cases": n_tot, "absorbing_closer": n_open}
    print("absorbing-wall model closer in", n_open, "of", n_tot, "regular-wave cases")
    sc.save_json(res, "walls.json")


if __name__ == "__main__":
    main()
