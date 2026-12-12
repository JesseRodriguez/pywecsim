"""Shared look & paths for the pywecsim tutorial notebooks.

    from _style import *        # palette, apply(), REF, gallery()
    apply()

* ``apply()``  -- matplotlib rcParams (quiet axes, thin lines, consistent palette)
* ``C``        -- categorical colours in a fixed order (series identity never depends on rank)
* ``SEQ``      -- single-hue sequential colormap for heatmaps (power matrices)
* ``REF``      -- the WEC-Sim reference repositories (``$PYWECSIM_REF`` or ``<repo>/../ref``)
* ``gallery(fig, name)`` -- also save a figure to ``docs/assets/gallery/<name>.png``
"""
from __future__ import annotations

import contextlib
import io
import os
import warnings
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from cycler import cycler
from matplotlib.colors import LinearSegmentedColormap

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
REF = Path(os.environ.get("PYWECSIM_REF", REPO.parent / "ref")).resolve()
GALLERY = REPO / "docs" / "assets" / "gallery"

# ---- colour ----------------------------------------------------------------------------------
INK = "#0b0b0b"        # primary text
INK2 = "#52514e"       # secondary text
MUTED = "#898781"      # ticks, annotations
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
SURFACE = "#fcfcfb"

# categorical slots (validated CVD-safe order; adjacent pairs distinguishable)
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = (
    "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948")
C = [BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED]
REFGREY = "#9a988f"    # "reference data" (WEC-Sim / WAMIT) drawn underneath pywecsim results

SEQ = LinearSegmentedColormap.from_list(
    "wec_blues", ["#f4f8fd", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"])
SEA = LinearSegmentedColormap.from_list("wec_sea", ["#104281", "#3987e5", "#b7d3f6"])

DOF = ["Surge", "Sway", "Heave", "Roll", "Pitch", "Yaw"]


def apply(dpi: int = 110):
    """Install the tutorial style (call once per notebook)."""
    plt.rcParams.update({
        "figure.dpi": dpi, "savefig.dpi": dpi, "figure.figsize": (8.6, 3.6),
        "figure.facecolor": "white", "axes.facecolor": SURFACE, "savefig.facecolor": "white",
        "font.family": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"], "font.size": 9.5,
        "axes.titlesize": 10.5, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.titlepad": 8, "axes.labelsize": 9.5, "axes.labelcolor": INK2, "text.color": INK,
        "axes.edgecolor": AXIS, "axes.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
        "xtick.major.size": 3, "ytick.major.size": 3,
        "axes.prop_cycle": cycler(color=C), "lines.linewidth": 1.6, "lines.markersize": 5,
        "legend.frameon": False, "legend.fontsize": 8.5, "legend.handlelength": 1.6,
        "figure.constrained_layout.use": True, "image.cmap": "wec_blues",
        "animation.html": "jshtml",
    })
    try:
        mpl.colormaps.register(SEQ)
    except ValueError:
        pass
    warnings.filterwarnings("ignore", category=UserWarning, module="wecsim")


def label_end(ax, x, y, text, color, dx=4, **kw):
    """Direct label at the end of a line (in points to the right of (x, y))."""
    ax.annotate(text, (x, y), xytext=(dx, 0), textcoords="offset points", va="center",
                color=INK2, fontsize=8.5, **kw)
    ax.plot([x], [y], "o", ms=3.5, color=color)


@contextlib.contextmanager
def quiet():
    """Silence console chatter inside a block: Python prints/warnings *and* C-level output
    (e.g. MoorDyn's banner), by pointing file descriptors 1 and 2 at /dev/null."""
    import ctypes
    import sys

    def _flush():
        sys.stdout.flush()
        sys.stderr.flush()
        try:
            ctypes.CDLL(None).fflush(None)
        except Exception:
            pass

    _flush()
    devnull = os.open(os.devnull, os.O_WRONLY)
    saved = (os.dup(1), os.dup(2))
    os.dup2(devnull, 1)
    os.dup2(devnull, 2)
    try:
        with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            yield
    finally:
        _flush()
        os.dup2(saved[0], 1)
        os.dup2(saved[1], 2)
        for fd in (*saved, devnull):
            os.close(fd)


def gallery(fig, name: str, dpi: int = 140):
    """Save ``fig`` to docs/assets/gallery/<name>.png (README gallery)."""
    GALLERY.mkdir(parents=True, exist_ok=True)
    p = GALLERY / f"{name}.png"
    fig.savefig(p, dpi=dpi, facecolor="white")
    return p


__all__ = ["apply", "C", "BLUE", "ORANGE", "AQUA", "YELLOW", "MAGENTA", "GREEN", "VIOLET", "RED", "REFGREY",
           "INK", "INK2", "MUTED", "GRID", "AXIS", "SEQ", "SEA", "DOF", "REF", "REPO", "HERE", "GALLERY", "gallery",
           "label_end", "quiet"]
