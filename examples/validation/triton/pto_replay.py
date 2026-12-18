"""PTO-law replay: drive the identified PTO law with the *measured* tendon tension (no hydrodynamics).

    python examples/validation/triton/pto_replay.py [--data DIR] [--out docs/assets/triton]

For every tendon of the floating runs WT16-18 and the submerged runs WT23-28 the identified law of
``model_params.json`` (spring, end stop, pooled Carreau damper and friction, massless) is inverted
for the payout rate

    v_replay = (F_d + F_f)^-1 (T_meas - F0 - k s_meas - F_e(s_meas) - c)

(``c`` a constant static offset that makes the replayed mean payout rate equal the measured one)

and compared with the measured payout rate (std ratio, correlation) and the measured damper power
(mean F_damper v).  The floating runs are in-sample for the law (it was identified on them); the
submerged runs are a hydrodynamics-free out-of-sample test of the law at small strokes.  The ratio
replay / measured is the part of a simulated payout or power error that the PTO law alone
explains, whatever the hydrodynamic model.

The script also records the small-stroke statistics quoted on the validation page: payout and
payout-rate std, the fraction of time with |v| < 5 mm/s, the force-balance residual
T - (spring + damper + end-stop load cells), the effective linear damping sum(F_d v)/sum(v^2) of the
measured damper and of the identified law evaluated on the measured rates, and F_c / v_eps.

Output: ``pto_replay.json``.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
REPO = HERE.parents[2]
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

import triton_data as td  # noqa: E402
from wecsim.pto import TableInverse, carreau, endstop_force, friction_force  # noqa: E402

RUNS = ("WT16", "WT17", "WT18", "WT23", "WT24", "WT25", "WT26", "WT27", "WT28")
TENDONS = ("bow", "port", "stbd")


def replay(r, p, j):
    pto = p["pto"]
    cp = pto["carreau"][j]
    fr = pto["friction"]
    Fc, cv, ve = fr["Fc"][j], fr["c_v"][j], fr["v_eps"][j]
    law = (lambda v: carreau(v, cp["c0"], cp["vc"], cp["n"]) + friction_force(v, Fc, cv, ve))  # noqa: E731
    inv = TableInverse(law, vsmall=max(0.05, 20 * ve))
    t0, t1 = td.analysis_window(r)
    w = r.window(t0, t1)
    s, v, T = r.x_pto[w, j], r.v_pto[w, j], r.F_tether[w, j]
    Fin = T - pto["F0"][j] - pto["k"][j] * s - endstop_force(s, pto["endstop"]["k"], pto["endstop"]["x0"])
    # static offset (preload of the run's tether setting, load-cell zeros, the force-balance offset of
    # 4-6 N): chosen so that the replayed mean payout rate equals the measured one (no drift)
    from scipy.optimize import brentq
    off = brentq(lambda c: float(np.mean(inv(Fin - c)) - np.mean(v)), -200.0, 200.0)
    vr = inv(Fin - off)
    Fd_law_on_meas = carreau(v, cp["c0"], cp["vc"], cp["n"])
    Fd_m, Fs, Fe = r.F_damper[w, j], r.F_spring[w, j], r.F_endstop[w, j]
    P_meas = float(np.mean(Fd_m * v))
    P_rep = float(np.mean(carreau(vr, cp["c0"], cp["vc"], cp["n"]) * vr))
    vm, vrr = v - v.mean(), vr - vr.mean()
    return dict(
        v_std_ratio=float(vrr.std() / vm.std()), v_corr=float(np.corrcoef(vm, vrr)[0, 1]),
        power_meas=P_meas, power_replay=P_rep, power_ratio=float(P_rep / P_meas),
        x_std_mm=float(1e3 * s.std()), v_std_mm_s=float(1e3 * v.std()),
        frac_v_below_5mm_s=float(np.mean(np.abs(v) < 0.005)),
        balance_residual_std=float(np.std(T - Fs - Fd_m - Fe)), spring_force_std=float(np.std(Fs)),
        damper_force_std=float(np.std(Fd_m)),
        c_eff_meas=float(np.sum(Fd_m * v) / np.sum(v * v)),
        c_eff_law_on_meas_rates=float(np.sum(Fd_law_on_meas * v) / np.sum(v * v)),
        Fc_over_veps=float(Fc / ve), static_offset=float(off))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", default=str(td.DEFAULT_DATA))
    ap.add_argument("--out", default=str(REPO / "docs/assets/triton"))
    a = ap.parse_args()
    import triton_params as tp
    p = json.loads((tp.ASSETS / "model_params.json").read_text())
    res = {"law": "pooled WT16-18 Carreau + friction, massless", "runs": {}}
    for name in RUNS:
        r = td.load_run(name, a.data)
        res["runs"][name] = {tn: replay(r, p, j) for j, tn in enumerate(TENDONS)}
        print(name, {tn: (round(d["v_std_ratio"], 2), round(d["v_corr"], 2), round(d["power_ratio"], 2))
                     for tn, d in res["runs"][name].items()}, flush=True)
    Path(a.out, "pto_replay.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
