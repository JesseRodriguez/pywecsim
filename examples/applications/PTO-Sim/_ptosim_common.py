"""Shared helpers of the PTO-Sim application ports (PTO-Sim/{RM3,OSWEC}/*/run.py, Desalination,
Controls/ReactiveWithPTO)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "applications")))
from _common import cli, load_case, run_case, savefig  # noqa: E402,F401

from wecsim.ptosim import setup_ptosim  # noqa: E402


def load_ptosim_case(app: str) -> dict:
    """Unmodified WEC-Sim case + ``initializeWecSim``'s PTO-Sim part (number/checkInputs)."""
    case = load_case(app)
    setup_ptosim(case["ptoSim"])
    return case


def shorten(case, end_time=None, ramp_time=None, dt=None):
    """Quick-run settings (``short=True``): shorter ramp/end time and optionally a larger dt."""
    simu = case["simu"]
    if ramp_time is not None:
        simu.rampTime = float(ramp_time)
    if end_time is not None:
        simu.endTime = float(simu.startTime) + float(end_time)
    if dt is not None:
        simu.dt = float(dt)
        simu.dtOut = float(dt)
    return case


def line_figure(series, xlabel, ylabel, title, legend=None):
    """MATLAB-style figure: ``series`` = [(t, y), ...]."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for t, y in series:
        ax.plot(t, y)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    if legend:
        ax.legend(legend)
    ax.grid(True)
    return fig


def mean_last(t, y, T, n=10):
    """Mean of ``y`` over the last ``n`` periods ``T``."""
    t = np.asarray(t)
    m = t >= t[-1] - n * T
    return float(np.mean(np.asarray(y)[m]))


def energy_figure(terms: dict, title: str):
    """Horizontal bar chart of energy terms [J] (input first, then sinks)."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 0.5 * len(terms) + 1.5))
    names = list(terms)
    vals = np.array([terms[k] for k in names]) / 1e6
    ax.barh(names[::-1], vals[::-1], color=["C0" if k == names[0] else "C1" for k in names[::-1]])
    ax.set_xlabel("Energy (MJ)")
    ax.set_title(title)
    ax.grid(True, axis="x")
    return fig
