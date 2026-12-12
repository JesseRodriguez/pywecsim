"""Small helpers shared by the object classes."""
from __future__ import annotations

from types import SimpleNamespace


def default_hardstops():
    return {
        "upperLimitSpecify": "off", "upperLimitBound": 1.0, "upperLimitStiffness": 1e6,
        "upperLimitDamping": 1e3, "upperLimitTransitionRegionWidth": 1e-4,
        "lowerLimitSpecify": "off", "lowerLimitBound": -1.0, "lowerLimitStiffness": 1e6,
        "lowerLimitDamping": 1e3, "lowerLimitTransitionRegionWidth": 1e-4,
    }


def get(obj, name, default=None):
    """Attribute-or-key access (hydro structs may be dicts or namespaces)."""
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def ns(**kw):
    return SimpleNamespace(**kw)
