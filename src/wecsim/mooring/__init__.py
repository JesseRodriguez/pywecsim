"""Mooring force models mirroring WEC-Sim's ``WECSim_Lib_Moorings`` blocks.

Use :func:`make_mooring_model` (one mooring) or :func:`make_mooring_models` (all moorings of a
simulation; MoorDyn moorings then share one MoorDyn instance, like ``callMoorDynLib``).
See :mod:`wecsim.mooring.base` for the pose/velocity/force conventions.
"""
from __future__ import annotations

from .base import (MooringModel, linearize_mooring_model, mooring_point_motion,
                   transfer_force_to_point)
from .matrix import MooringLookupTableModel, MooringMatrixModel
from .moordyn_coupling import (MoorDynCoupler, MoorDynModel, moordyn_linear_stiffness,
                               read_moordyn_output)
from .moordyn_input import (MoorDynInput, apply_moordyn_patch, build_moordyn_input,
                            read_seafloor_file, write_seafloor_file)
from .nlstatic import (NonlinearStaticMooringModel, fminsearch, nonLinearStaticMooring,
                       nonlinearStaticSetup)

__all__ = [
    "MooringModel", "MooringMatrixModel", "MooringLookupTableModel", "NonlinearStaticMooringModel",
    "MoorDynModel", "MoorDynCoupler", "make_mooring_model", "make_mooring_models",
    "linearize_mooring_model", "moordyn_linear_stiffness", "read_moordyn_output",
    "mooring_point_motion", "transfer_force_to_point", "fminsearch", "nonLinearStaticMooring",
    "nonlinearStaticSetup", "MoorDynInput", "apply_moordyn_patch", "build_moordyn_input",
    "read_seafloor_file", "write_seafloor_file",
]


def _kind(mooring) -> str:
    bt = str(mooring.blockType()).lower().replace(" ", "").replace("_", "")
    if "moordyn" in bt:
        return "moordyn"
    if "lookup" in bt:
        return "lookup"
    if "nonlinear" in bt or "nlstatic" in bt:
        return "nlstatic"
    if "matrix" in bt:
        return "matrix"
    raise ValueError(f"Unknown mooring block type {mooring.blockType()!r}")


def _get_coupler(simu):
    c = getattr(simu, "_moorDynCoupler", None)
    if c is None or c.instance is not None or c.finalized:
        c = MoorDynCoupler(simu)
        try:
            simu._moorDynCoupler = c
        except AttributeError:  # pragma: no cover
            pass
    return c


def make_mooring_model(mooring, simu, waves=None, **kw) -> MooringModel:
    """Dispatch on ``mooring.blockType()``. MoorDyn moorings created for the same ``simu`` (before
    any of them is initialised) share one MoorDyn instance (``simu._moorDynCoupler``)."""
    k = _kind(mooring)
    if k == "matrix":
        return MooringMatrixModel(mooring, simu, waves)
    if k == "lookup":
        return MooringLookupTableModel(mooring, simu, waves)
    if k == "nlstatic":
        return NonlinearStaticMooringModel(mooring, simu, waves, **kw)
    coupler = kw.pop("coupler", None) or _get_coupler(simu)
    return MoorDynModel(mooring, simu, waves, coupler=coupler, **kw)


def make_mooring_models(moorings, simu, waves=None) -> list[MooringModel]:
    """Build models for all moorings (WEC-Sim order); MoorDyn ones share one fresh coupler."""
    coupler = None
    out = []
    for m in moorings:
        if _kind(m) == "moordyn":
            if coupler is None:
                coupler = MoorDynCoupler(simu)
            out.append(MoorDynModel(m, simu, waves, coupler=coupler))
        else:
            out.append(make_mooring_model(m, simu, waves))
    return out
