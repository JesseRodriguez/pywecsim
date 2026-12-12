"""WEC-Sim class names available to translated input files.

Imports the pywecsim implementations when they exist; classes that are not (yet) implemented in
pywecsim are replaced by :class:`PlaceholderObject` subclasses that simply store whatever the
input file assigns (and warn once), so a ``wecSimInputFile.m`` still loads.
"""
from __future__ import annotations

import warnings

from .mlab import MStruct

__all__ = ["simulationClass", "bodyClass", "waveClass", "ptoClass", "constraintClass",
           "mooringClass", "cableClass", "ptoSimClass", "windTurbineClass", "windClass",
           "PlaceholderObject", "WECSIM_CLASSES", "IMPLEMENTED"]


class PlaceholderObject:
    """Attribute bag standing in for a WEC-Sim class not implemented in pywecsim."""

    _cls = "placeholder"

    def __init__(self, *args, **kw):
        warnings.warn(f"{self._cls} is not implemented in pywecsim; storing inputs only",
                      stacklevel=2)
        self.constructorArgs = args
        if args and isinstance(args[0], str):
            self.name = args[0]
        for k, v in kw.items():
            setattr(self, k, v)

    def __repr__(self):
        return f"<{self._cls} placeholder {vars(self)}>"


def _placeholder(name):
    return type(name, (PlaceholderObject,), {"_cls": name})


IMPLEMENTED: dict[str, bool] = {}

from ..objects.simulation import simulationClass  # noqa: E402
from ..objects.body import bodyClass  # noqa: E402
from ..objects.connections import ptoClass, constraintClass  # noqa: E402
from ..objects.mooring import mooringClass  # noqa: E402

for _n in ("simulationClass", "bodyClass", "ptoClass", "constraintClass", "mooringClass"):
    IMPLEMENTED[_n] = True

try:
    from ..waves import waveClass  # type: ignore  # noqa: E402
    IMPLEMENTED["waveClass"] = True
except Exception:  # pragma: no cover - depends on other modules being present
    waveClass = _placeholder("waveClass")
    IMPLEMENTED["waveClass"] = False

try:
    from ..objects.cable import cableClass  # type: ignore  # noqa: E402
    IMPLEMENTED["cableClass"] = True
except Exception:
    cableClass = _placeholder("cableClass")
    IMPLEMENTED["cableClass"] = False

try:
    from ..ptosim.ptosim_class import ptoSimClass  # noqa: E402
    IMPLEMENTED["ptoSimClass"] = True
except Exception:
    ptoSimClass = _placeholder("ptoSimClass")
    IMPLEMENTED["ptoSimClass"] = False

try:
    from ..most import windClass, windTurbineClass  # type: ignore  # noqa: E402
    IMPLEMENTED["windTurbineClass"] = IMPLEMENTED["windClass"] = True
except Exception:  # pragma: no cover
    windTurbineClass = _placeholder("windTurbineClass")
    windClass = _placeholder("windClass")
    IMPLEMENTED["windTurbineClass"] = IMPLEMENTED["windClass"] = False

WECSIM_CLASSES = {
    "simulationClass": simulationClass, "bodyClass": bodyClass, "waveClass": waveClass,
    "ptoClass": ptoClass, "constraintClass": constraintClass, "mooringClass": mooringClass,
    "cableClass": cableClass, "ptoSimClass": ptoSimClass, "windTurbineClass": windTurbineClass,
    "windClass": windClass,
}

_ = MStruct  # re-exported helper for placeholders
