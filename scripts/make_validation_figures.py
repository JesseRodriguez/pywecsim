"""Generate the validation figures used in the README / docs.

Compares pywecsim against WEC-Sim's own stored regression outputs
(``WEC-Sim/tests/RegressionTests/*/*_org.mat``) and writes PNGs to ``docs/assets/``.

    python scripts/make_validation_figures.py [--ref ../ref]
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import scipy.io as sio  # noqa: E402

from wecsim import bodyClass, constraintClass, ptoClass, simulationClass, waveClass, wecSim  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "assets"

INK = "#1b2733"
WS = "#9aa5b1"      # WEC-Sim reference
PY = "#0b7a75"      # pywecsim
ACC = "#e0702e"


def style():
    plt.rcParams.update({
        "figure.dpi": 150, "savefig.dpi": 200, "font.size": 10, "axes.titlesize": 11,
        "axes.labelcolor": INK, "axes.edgecolor": "#c9d1d9", "axes.titleweight": "bold",
        "xtick.color": "#57606a", "ytick.color": "#57606a", "axes.grid": True, "grid.color": "#eaeef2",
        "grid.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
        "legend.frameon": False, "font.family": "DejaVu Sans",
    })


def rm3(ref, case):
    h5 = str(ref / "WEC-Sim/examples/RM3/hydroData/rm3.h5")
    simu = simulationClass(); simu.rampTime = 100; simu.endTime = 200; simu.dt = 0.1; simu.verbose = 0
    if case.startswith("irr"):
        waves = waveClass("irregular"); waves.height = 2.5; waves.period = 8
        waves.spectrumType = "PM"; waves.phaseSeed = 1; simu.cicEndTime = 20
    else:
        waves = waveClass("regular" if case == "regular" else "regularCIC"); waves.height = 2.5; waves.period = 8
    if case.endswith("SS"):
        simu.stateSpace = 1
    body = [bodyClass(h5), bodyClass(h5)]
    body[0].mass = "equilibrium"; body[0].inertia = [20907301, 21306090.66, 37085481.11]
    body[1].mass = "equilibrium"; body[1].inertia = [94419614.57, 94407091.24, 28542224.82]
    c = constraintClass("Constraint1", "Translational", "world", 2); c.location = [0, 0, 0]
    p = ptoClass("PTO1", "Translational PTO", 2, 1); p.location = [0, 0, 0]; p.damping = 1.2e6
    t0 = time.perf_counter()
    out = wecSim(simu, waves, body, [c], [p], response=False)
    return out, time.perf_counter() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default=str(ROOT.parent / "ref"))
    a = ap.parse_args()
    ref = Path(a.ref)
    OUT.mkdir(parents=True, exist_ok=True)
    style()
    cases = ["regular", "regularCIC", "regularSS", "irregularCIC", "irregularSS"]
    labels = {"regular": "Regular waves\nconstant coefficients", "regularCIC": "Regular waves\nconvolution integral",
              "regularSS": "Regular waves\nstate-space radiation", "irregularCIC": "Irregular waves (PM)\nconvolution integral",
              "irregularSS": "Irregular waves (PM)\nstate-space radiation"}
    stats = {}
    fig, axes = plt.subplots(len(cases), 2, figsize=(11, 11.5), sharex=True)
    for r, case in enumerate(cases):
        folder = "IrregularWaves" if case.startswith("irr") else "RegularWaves"
        org = sio.loadmat(str(ref / f"WEC-Sim/tests/RegressionTests/{folder}/{case}/{case}_org.mat"),
                          squeeze_me=True, struct_as_record=False)["output"]
        out, dt = rm3(ref, case)
        stats[case] = {"runtime_s": round(dt, 2)}
        for i, name in enumerate(["Float", "Spar / plate"]):
            ax = axes[r, i]
            t = out["bodies"][i]["time"]
            a_ = out["bodies"][i]["position"][:, 2]; a_ = a_ - a_[0]
            b_ = org.bodies[i].position[:, 2]; b_ = b_ - b_[0]
            sel = t >= 100
            rel = float(np.sqrt(np.mean((a_ - b_)[sel] ** 2)) / np.std(b_[sel]))
            stats[case][name] = rel
            ax.plot(t, b_, color=WS, lw=3.2, label="WEC-Sim (MATLAB, stored)")
            ax.plot(t, a_, color=PY, lw=1.1, label="pywecsim")
            ax.axvspan(0, 100, color="#f6f8fa", zorder=-1)
            ax.text(0.99, 0.92, f"rel. RMS diff {rel * 100:.3f}%", transform=ax.transAxes, ha="right",
                    va="top", fontsize=8.5, color=ACC,
                    bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.9))
            if r == 0:
                ax.set_title(f"{name} heave")
            if i == 0:
                ax.set_ylabel(labels[case], fontsize=8.5)
    axes[-1, 0].set_xlabel("time [s]"); axes[-1, 1].set_xlabel("time [s]")
    axes[0, 0].legend(loc="lower left", fontsize=8)
    fig.suptitle("RM3 two-body point absorber — pywecsim vs. WEC-Sim regression outputs",
                 fontweight="bold", color=INK, y=0.995)
    fig.text(0.5, 0.005, "Shaded: wave ramp (0–100 s). Errors computed after the ramp. "
             "Same inputs, same .h5 hydrodynamic data, no MATLAB.", ha="center", fontsize=8.5, color="#57606a")
    fig.tight_layout(rect=(0, 0.015, 1, 0.98))
    fig.savefig(OUT / "validation_rm3.png")
    plt.close(fig)

    # zoomed hero plot (irregular)
    folder = "IrregularWaves"
    org = sio.loadmat(str(ref / f"WEC-Sim/tests/RegressionTests/{folder}/irregularCIC/irregularCIC_org.mat"),
                      squeeze_me=True, struct_as_record=False)["output"]
    out, _ = rm3(ref, "irregularCIC")
    fig, ax = plt.subplots(figsize=(9, 3.2))
    t = out["bodies"][0]["time"]
    a_ = out["bodies"][0]["position"][:, 2] - out["bodies"][0]["position"][0, 2]
    b_ = org.bodies[0].position[:, 2] - org.bodies[0].position[0, 2]
    ax.plot(t, b_, color=WS, lw=4, label="WEC-Sim (MATLAB/Simulink)")
    ax.plot(t, a_, color=PY, lw=1.3, label="pywecsim (pure Python)")
    ax.set_xlim(100, 200); ax.set_xlabel("time [s]"); ax.set_ylabel("float heave [m]")
    ax.legend(loc="upper left", ncol=2)
    ax.set_title("RM3 float heave in irregular waves (Hs = 2.5 m, Tp = 8 s)")
    fig.tight_layout()
    fig.savefig(OUT / "hero_rm3_irregular.png")
    plt.close(fig)
    (OUT / "validation_rm3.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
