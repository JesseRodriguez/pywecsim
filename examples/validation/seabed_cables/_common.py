"""Shared helpers for the seabed-contact / cable-bending validation scripts."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "docs" / "assets" / "seabed_cables"      # figures + JSON numbers (committed)
WORK = Path(__file__).resolve().parent / "results"   # scratch MoorDyn files (git-ignored)

INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e6e5e1"
SIM = "#2a78d6"       # pywecsim / MoorDyn result (categorical slot 1)
SIM2 = "#eb6834"      # second simulated series (slot 2)
SIM3 = "#1baf7a"      # third simulated series (slot 3)
REF = INK             # analytic reference: black, dashed


def style():
    plt.rcParams.update({
        "figure.dpi": 150, "savefig.dpi": 200, "font.size": 10, "axes.titlesize": 11,
        "axes.labelcolor": INK, "axes.edgecolor": "#c9c8c2", "xtick.color": MUTED, "ytick.color": MUTED,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.spines.top": False,
        "axes.spines.right": False, "legend.frameon": False, "lines.linewidth": 2.0,
        "lines.markersize": 6, "font.family": "DejaVu Sans", "figure.facecolor": "#fcfcfb",
        "axes.facecolor": "#fcfcfb", "savefig.facecolor": "#fcfcfb",
    })


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(OUT / name)
    plt.close(fig)
    print("wrote", OUT / name)


def dump(name, data):
    OUT.mkdir(parents=True, exist_ok=True)

    def conv(o):
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
        raise TypeError(type(o))

    (OUT / name).write_text(json.dumps(data, indent=1, default=conv))
    print("wrote", OUT / name)


def workdir():
    WORK.mkdir(parents=True, exist_ok=True)
    return WORK
