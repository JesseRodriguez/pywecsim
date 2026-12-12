"""Registry of optional force plugins activated from body/simu settings."""
from __future__ import annotations


def auto_plugins(simu, waves_list, bodies):
    """Instantiate plugins required by the input (Morison elements, nonlinear hydro, QTFs...)."""
    out = []
    try:
        from . import advanced
    except ImportError:
        advanced = None
    if advanced is not None and hasattr(advanced, "auto_plugins"):
        out += advanced.auto_plugins(simu, waves_list, bodies)
    else:
        for b in bodies:
            if b.morisonElement["option"] or b.nonlinearHydro or b.QTFs or b.yaw["option"] \
                    or b.largeXYDisplacement["option"]:
                raise NotImplementedError(
                    f"body {b.name}: Morison/nonlinear hydro/QTF/yaw/largeXYDisplacement not available yet")
    return out
