"""Radiation_Force_Options: RM3 radiation force via constant coefficients, convolution, FIR, SS.

Port of compare_runs.m: the unmodified wecSimInputFile.m is loaded four times with the driver
variables ``enable_convolution / enable_FIR / enable_ss`` (``load_wecsim_case(variables=...)``):

* baseline     -> ``regular`` waves (constant A(w), B(w); no convolution)
* FIR          -> ``regularCIC`` + ``simu.FIR = 1``
* state_space  -> ``regularCIC`` + ``simu.stateSpace = 1``
* convolution  -> ``regularCIC`` (radiation convolution integral)

Prints run times normalised by the baseline and the RMSE of the float position vs the baseline.
"""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "applications")))
from _common import cli, load_case, run_case, savefig  # noqa: E402

APP = "Radiation_Force_Options"
OPTIONS = {  # name: (enable_convolution, enable_FIR, enable_ss)
    "baseline": (0, 0, 0),
    "FIR": (0, 1, 0),
    "state_space": (0, 0, 1),
    "convolution": (1, 0, 0),
}


def main(short=False, outdir=None, show=False) -> dict:
    import matplotlib.pyplot as plt

    end_time = 200.0 if short else None
    pos, run_time, t = {}, {}, None
    for name, (conv, fir, ss) in OPTIONS.items():
        case = load_case(APP, variables=dict(enable_convolution=conv, enable_FIR=fir, enable_ss=ss))
        simu, waves = case["simu"], case["waves"]
        assert (int(simu.FIR), int(simu.stateSpace)) == (fir, ss)
        assert waves.type == ("regular" if (conv, fir, ss) == (0, 0, 0) else "regularCIC")
        t0 = time.perf_counter()
        out = run_case(case, end_time=end_time)
        run_time[name] = time.perf_counter() - t0
        pos[name] = np.asarray(out.bodies[0].position)
        t = np.asarray(out.bodies[0].time)
        assert np.all(np.isfinite(pos[name]))
    base = pos["baseline"]
    rmse = {k: np.sqrt(np.mean((pos[k] - base) ** 2, axis=0)) for k in ("FIR", "state_space", "convolution")}
    norm_time = {k: v / run_time["baseline"] for k, v in run_time.items()}

    print("Normalised run times T_run / T_baseline:", {k: round(v, 2) for k, v in norm_time.items()})
    print("RMSE vs baseline  |Surge| Sway| Heave| Roll| Pitch| Yaw|")
    for k, v in rmse.items():
        print(f"  {k:12s}", np.array2string(v, precision=4))

    # sanity: steady heave amplitude ~ the same for all four methods (RM3 float, H = 2.5 m, T = 12 s)
    m = t >= t[-1] - 60.0
    amp = {k: 0.5 * np.ptp(p[m, 2]) for k, p in pos.items()}
    a0 = amp["baseline"]
    assert 0.8 < a0 / 1.25 < 1.3, a0           # near-unity heave RAO at T = 12 s
    for k, a in amp.items():
        assert abs(a / a0 - 1) < 0.03, (k, a, a0)
    # the three CIC methods solve the same radiation problem -> almost identical
    assert np.max(np.abs(pos["FIR"][:, 2] - pos["convolution"][:, 2])) < 0.01 * a0
    assert np.max(np.abs(pos["state_space"][:, 2] - pos["convolution"][:, 2])) < 0.03 * a0
    # all methods agree with the constant-coefficient baseline in steady state (heave RMSE << amplitude)
    for k, v in rmse.items():
        assert v[2] < 0.1 * a0, (k, v)

    fig, ax = plt.subplots(figsize=(9, 4.5))
    styles = {"baseline": ("-", "r"), "convolution": ("--", "b"), "FIR": ("-.", "k"), "state_space": (":", "g")}
    labels = {"baseline": "Baseline", "convolution": "Convolution", "FIR": "FIR Filter", "state_space": "State-Space"}
    for k in ("baseline", "convolution", "FIR", "state_space"):
        ax.plot(t, pos[k][:, 2], styles[k][0], color=styles[k][1], lw=2, label=labels[k])
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Position (m)")
    ax.set_title("RM3 float heave: radiation force options")
    ax.grid(True)
    ax.legend()
    savefig(fig, __file__, "heave_position_comparison", outdir, show)

    res = {f"rmse_heave_{k}": float(v[2]) for k, v in rmse.items()}
    res.update({f"run_time_norm_{k}": float(v) for k, v in norm_time.items()})
    res["heave_amplitude_baseline"] = float(a0)
    return res


if __name__ == "__main__":
    cli(main)
