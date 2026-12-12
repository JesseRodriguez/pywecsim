"""MOST: Matlab for Offshore Simulation Tool (floating offshore wind turbines in WEC-Sim).

Python port of WEC-Sim's MOST extension (MOREnergy Lab, Apache-2.0):

* :class:`windClass` (``objects/windClass.m``) and the TurbSim readers (:mod:`.wind`),
* :class:`windTurbineClass` (``objects/windTurbineClass.m``),
* the ``MOST_Lib.slx`` *Wind turbine* block as a solver plugin (:class:`WindTurbinePlugin`):
  tower / nacelle / hub / blade bodies, generator and yaw joints, BEM or look-up-table aero loads,
  Baseline or ROSCO control, tower/blade load sensors and the ``windTurbine<i>_out`` signals,
* the ``mostData/mostIO.m`` pre-processing (:mod:`.preprocess`).

Typical use (what ``initializeWecSim`` + the Simulink model do for a MOST case)::

    from wecsim.most import windClass, windTurbineClass, wecSimMOST
    output = wecSimMOST(simu, waves, body, constraint, None, mooring, wind=wind, windTurbine=[wt])
    output.windTurbine[0].towerBaseLoad
"""
from __future__ import annotations

import os
from pathlib import Path

from .turbine import windTurbineClass
from .wind import RunTurbsim, WindField, readfile_BTS, readTurbSimOutput, windClass

__all__ = ["windClass", "windTurbineClass", "WindTurbinePlugin", "initialize_most", "most_plugins",
           "wecSimMOST", "run_most_case", "readfile_BTS", "readTurbSimOutput", "RunTurbsim", "WindField",
           "mostIO"]


def __getattr__(name):
    if name == "WindTurbinePlugin":
        from .model import WindTurbinePlugin
        return WindTurbinePlugin
    if name == "mostIO":
        from .preprocess import mostIO
        return mostIO
    raise AttributeError(name)


def _aslist(x):
    if x is None:
        return []
    if isinstance(x, (list, tuple)):
        return [v for v in x if v is not None]
    if hasattr(x, "__iter__") and not isinstance(x, (str, windTurbineClass)):
        return [v for v in x if v is not None]
    return [x]


def _resolve(path, base):
    if not path or base is None:
        return path
    p = Path(str(path).replace("\\", "/"))
    return str(p if p.is_absolute() else Path(base) / p)


def initialize_most(simu, wind, windTurbine, case_dir=None):
    """MOST part of ``initializeWecSim.m``: ``wind.computeWindInput``, then per turbine
    ``setNumber / loadTurbineData / importControl / importAeroLoadsTable | createBEMstruct``.
    Relative file names are resolved against ``case_dir`` (default: ``simu.caseDir`` or cwd)."""
    turbines = _aslist(windTurbine)
    if turbines and wind is None:
        raise ValueError("If there are wind turbines, then there must be an instance of the wind class.")
    base = case_dir or getattr(simu, "caseDir", None) or os.getcwd()
    if wind is not None:
        if int(wind.constantWindFlag) == 0:
            wind.windDataFile = _resolve(wind.windDataFile, base)
        if wind.field is None:
            wind.computeWindInput(simu)
    for ii, wt in enumerate(turbines, start=1):
        for f in ("turbineName", "bladeDataName", "controlName", "aeroLoadsName"):
            setattr(wt, f, _resolve(getattr(wt, f), base))
        wt.setNumber(ii)
        wt.loadTurbineData()
        wt.importControl()
        if int(wt.aeroLoadsType) == 0:
            wt.importAeroLoadsTable()
        elif int(wt.aeroLoadsType) == 1:
            wt.createBEMstruct(wind.Xdiscr, wind.Ydiscr, wind.Zdiscr)
        else:
            raise ValueError("windTurbine.aeroLoadsType must be 0 (Look-up tables) or 1 (BEM)")
    return turbines


def most_plugins(simu, wind, windTurbine, case_dir=None):
    """Initialise the MOST objects and return one :class:`WindTurbinePlugin` per turbine."""
    from .model import WindTurbinePlugin
    turbines = initialize_most(simu, wind, windTurbine, case_dir)
    return [WindTurbinePlugin(wt, wind, simu) for wt in turbines]


def attach_outputs(output, plugins):
    """Append the ``windTurbine`` outputs of finished plugins to a responseClass / output dict."""
    from ..io.mlab import MStruct
    from ..io.response import WIND_DIMS, WIND_SIGNALS, _split_signals
    res = []
    for p in plugins:
        w = p.finalize()
        s = MStruct(name=w["name"], time=w["time"])
        s.update({k: (v[:, 0] if v.shape[1] == 1 else v)
                  for k, v in _split_signals(w, WIND_SIGNALS, dims=WIND_DIMS).items()})
        res.append(s)
    if isinstance(output, dict):
        output["windTurbine"] = res
    else:
        output.windTurbine = res
    return output


def wecSimMOST(simu, waves, body, constraint=None, pto=None, mooring=None, *, wind=None,
               windTurbine=None, plugins=None, case_dir=None, fast_mooring=True, **kw):
    """``wecSim`` with MOST wind turbines; returns the output with ``.windTurbine`` filled.

    ``fast_mooring``: solve MooringNLStatic catenaries with the (bit-identical) numba port."""
    from ..run import wecSim
    tplugs = most_plugins(simu, wind, windTurbine, case_dir)
    extra = list(plugins or []) + tplugs
    if fast_mooring:
        from .mooring_fast import NLStaticAccelerator
        extra.append(NLStaticAccelerator())
    out = wecSim(simu, waves, body, constraint, pto, mooring, plugins=extra, **kw)
    return attach_outputs(out, tplugs)


def run_most_case(case_dir, input_file="wecSimInputFile.m", overrides=None, **kw):
    """Run an unmodified WEC-Sim+MOST case folder (e.g. ``WEC-Sim_Applications/MOST``).

    ``overrides(case)`` may modify the loaded objects (dict from ``load_wecsim_case`` plus
    ``wind`` / ``windTurbine``) before the run (e.g. a shorter ``simu.endTime``)."""
    from ..io.matlab_input import load_wecsim_case
    case = load_wecsim_case(case_dir, input_file)
    ns = case.get("namespace") or {}
    if "wind" not in case:
        case["wind"] = ns.get("wind")
    wts = case.get("windTurbine") or _aslist(ns.get("windTurbine"))
    case["windTurbine"] = wts
    if overrides is not None:
        overrides(case)
    return wecSimMOST(case["simu"], case["waves"], case["body"], case.get("constraint"), case.get("pto"),
                      case.get("mooring"), wind=case["wind"], windTurbine=case["windTurbine"],
                      case_dir=case_dir, cable=case.get("cable"), **kw)
