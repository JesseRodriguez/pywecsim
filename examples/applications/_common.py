"""Shared helpers for the WEC-Sim_Applications ports (``examples/applications/<AppPath>/run.py``).

Conventions for every ``run.py``:

* ``main(short=False, outdir=None, show=False) -> dict`` runs the app and returns key results;
  ``short=True`` is a quick version (shorter endTime / fewer cases) used by
  ``tests/test_applications.py``. ``main`` performs its own sanity checks (``assert``).
* A module-level ``SLOW = True`` marks apps whose *short* run still takes > ~30 s (the test is
  then marked ``slow``).
* Figures are written to ``<outdir or app dir>/figures/*.png`` (mirroring ``userDefinedFunctions.m``).
* The unmodified WEC-Sim case is loaded from ``ref/WEC-Sim_Applications/<AppPath>`` with
  :func:`wecsim.io.matlab_input.load_wecsim_case`; user Simulink blocks are added as plugins.
"""
from __future__ import annotations

import os
import sys
import warnings
from contextlib import contextmanager
from pathlib import Path

import matplotlib

matplotlib.use(os.environ.get("MPLBACKEND", "Agg"))
import matplotlib.pyplot as plt  # noqa: E402

APPS = Path(os.environ.get(
    "WECSIM_APPLICATIONS",
    Path(os.environ.get("PYWECSIM_REF", Path(__file__).resolve().parents[3] / "ref")) / "WEC-Sim_Applications"))


def app_dir(rel: str) -> Path:
    """Reference directory of an application, e.g. ``app_dir('Controls/Latching')``."""
    p = APPS / rel
    if not p.is_dir():
        raise FileNotFoundError(f"WEC-Sim_Applications case not found: {p}")
    return p


@contextmanager
def chdir(path):
    cwd = os.getcwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(cwd)


def load_case(rel: str, input_file: str = "wecSimInputFile.m", **kw) -> dict:
    """``load_wecsim_case`` on the unmodified reference case (``verbose`` off)."""
    from wecsim.io.matlab_input import load_wecsim_case

    d = app_dir(rel)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        case = load_wecsim_case(d, input_file, **kw)
    case["dir"] = d
    if case["simu"] is not None:
        case["simu"].verbose = 0
    return case


def run_case(case: dict, plugins=None, end_time: float | None = None, response: bool = True, **kw):
    """Run a loaded case with ``wecSim`` (inside the case directory, like WEC-Sim)."""
    from wecsim.run import wecSim

    simu = case["simu"]
    if end_time is not None:
        simu.endTime = min(float(simu.endTime), float(simu.startTime) + float(end_time))
    with chdir(case["dir"]), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return wecSim(simu, case["waves"], case["body"], case.get("constraint") or None,
                      case.get("pto") or None, case.get("mooring") or None, plugins=plugins,
                      response=response, cable=case.get("cable") or None, **kw)


def figdir(run_file: str, outdir=None) -> Path:
    d = Path(outdir) if outdir is not None else Path(run_file).resolve().parent
    d = d / "figures"
    d.mkdir(parents=True, exist_ok=True)
    return d


def savefig(fig, run_file: str, name: str, outdir=None, show: bool = False) -> Path:
    p = figdir(run_file, outdir) / f"{name}.png"
    fig.tight_layout()
    fig.savefig(p, dpi=110)
    if show:
        plt.show()
    plt.close(fig)
    return p


def cli(main):
    """``python run.py [--short] [--outdir DIR] [--show]``."""
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--short", action="store_true")
    ap.add_argument("--outdir", default=None)
    ap.add_argument("--show", action="store_true")
    a = ap.parse_args()
    res = main(short=a.short, outdir=a.outdir, show=a.show)
    for k, v in (res or {}).items():
        if isinstance(v, (int, float, str)):
            print(f"{k}: {v}")
    return res


# make ``import _common`` work from any run.py two or three levels below
sys.modules.setdefault("_common", sys.modules[__name__])
