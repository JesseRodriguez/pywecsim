"""PTO characterisation from the SWELL ``Linear motors`` files and the Test-4 control signals.

1. Force tracking: chirp reference force vs load-cell force (IO_tests.mat, 15 and 17.5 N chirps,
   0.1-15 rad/s), H1 transfer function per motor; a first-order lag + delay fit.
2. Friction: load-cell force vs motor velocity/acceleration when the floater is moved by hand
   (Friction_tests.mat): ``F = m a + c v + Fc sign(v) + F0`` least squares.  Only the D1 file has a
   live load-cell channel (D2-D5 read a constant ~ -5850 N with quantised steps).
3. Test-4 control law: regression of the recorded torque reference on the recorded angle and
   angular velocity, to fix the sign convention against Table 5 of the paper.

    python -I pto.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import swell_common as sc  # noqa: E402


def tracking(dev):
    io = sc.load_motor(dev, "IO_tests")
    out = {}
    for c in (1, 2):
        r, m = io[f"referenceForce_chirp_{c}"], io[f"measuredForce_chirp_{c}"]
        w, H, C = sc.cross_tf(r, m, nperseg=2048)
        sel = (w >= 1.0) & (w <= 15.0)
        out[c] = (w[sel], H[sel], C[sel], float(np.sqrt(np.mean((m - r) ** 2))), float(np.sqrt(np.mean(r ** 2))))
    return out


def fit_lag_delay(w, H, band=(3.0, 10.0)):
    """|G| = g / sqrt(1 + (w T)^2), arg G = -atan(w T) + w tau (exp(-i w t) convention)."""
    from scipy.optimize import least_squares
    m = (w >= band[0]) & (w <= band[1])

    def res(p):
        g, T, tau = p
        G = g / (1 - 1j * w[m] * T) * np.exp(1j * w[m] * tau)
        return np.concatenate([(G - H[m]).real, (G - H[m]).imag])
    s = least_squares(res, [1.0, 0.01, 0.0], bounds=([0.2, 0.0, -0.2], [3.0, 0.5, 0.2]))
    return dict(gain=float(s.x[0]), T_lag_s=float(s.x[1]), delay_s=float(s.x[2]))


def friction_d1():
    fr = sc.load_motor(1, "Friction_tests")
    t, F, v, x = fr["time"], fr["loadcellForce"], fr["motorVel"], fr["motorPos"]
    a = np.gradient(v, t)
    sel = t > 5.0
    A = np.column_stack([a, v, np.tanh(v / 0.005), np.ones_like(v)])[sel]
    coef, *_ = np.linalg.lstsq(A, F[sel], rcond=None)
    pred = A @ coef
    r2 = 1 - np.sum((F[sel] - pred) ** 2) / np.sum((F[sel] - F[sel].mean()) ** 2)
    live = {d: float(np.ptp(np.percentile(sc.load_motor(d, "Friction_tests")["loadcellForce"][1000:], [1, 99])))
            for d in range(1, 6)}
    return {"m_eq_kg": float(coef[0]), "c_Ns_per_m": float(coef[1]), "Fc_N": float(coef[2]), "F0_N": float(coef[3]),
            "R2": float(r2), "loadcell_p1_p99_range_N": live}


def control_law():
    out = {}
    for L in ("L0", "L4"):
        for sea in ("ISS1_1", "ISS2_1", "ISS3_1"):
            d = sc.load(L, sea)
            t = d["time"]
            sel = t > 20
            for mode in ("P", "PI"):
                tq = d[f"controlTorque_CM_{mode}"][0][sel]
                th = d[f"angularPos_CM_{mode}"][0][sel]
                om = d[f"angularVel_CM_{mode}"][0][sel]
                A = np.column_stack([om, th])
                c, *_ = np.linalg.lstsq(A, tq, rcond=None)
                r2 = 1 - np.sum((tq - A @ c) ** 2) / np.sum((tq - tq.mean()) ** 2)
                fam = sea.split("_")[0]
                out[f"{L}_{sea}_{mode}"] = {"phi_fit": float(c[0]), "psi_fit": float(c[1]), "R2": float(r2),
                                            "phi_table": sc.CONTROL[fam][mode][0], "psi_table": sc.CONTROL[fam][mode][1]}
    return out


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    res = {"tracking": {}, "friction_D1": friction_d1(), "control_law": control_law()}
    fig, ax = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
    for dev in range(1, 6):
        tr = tracking(dev)
        w = np.concatenate([tr[1][0], tr[2][0]])
        H = np.concatenate([tr[1][1], tr[2][1]])
        fit = fit_lag_delay(w, H)
        m = (w >= 3) & (w <= 10)
        res["tracking"][f"D{dev}"] = {"fit": fit, "mean_gain_3_10": float(np.mean(np.abs(H[m]))),
                                      "mean_phase_deg_3_10": float(np.degrees(np.mean(np.angle(H[m])))),
                                      "rms_error_over_rms_ref": [tr[c][3] / tr[c][4] for c in (1, 2)]}
        ax[0].plot(tr[2][0], np.abs(tr[2][1]), ".-", ms=3, label=f"D{dev}")
        ax[1].plot(tr[2][0], np.degrees(np.angle(tr[2][1])), ".-", ms=3)
    ax[0].set_ylabel("|F_meas / F_ref|")
    ax[1].set_ylabel("phase (deg)")
    ax[1].set_xlabel("omega (rad/s)")
    ax[0].legend(fontsize=7)
    for a in ax:
        a.grid(alpha=0.3)
    ax[0].set_title("Linear-motor force tracking (17.5 N chirp)")
    fig.tight_layout()
    fig.savefig(sc.ASSETS / "pto_tracking.png", dpi=110)
    sc.save_json(res, "pto.json")
    for k, v in res["tracking"].items():
        print(k, v)
    print("friction D1", res["friction_D1"])
    for k, v in res["control_law"].items():
        print(k, {a: round(b, 3) for a, b in v.items()})


if __name__ == "__main__":
    main()
