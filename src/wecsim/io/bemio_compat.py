"""MATLAB-signature BEMIO functions for translated ``bemio.m`` scripts.

WEC-Sim's BEMIO readers take the (possibly empty) ``hydro`` struct array as first argument and
append a new element (``readWAMIT.m``: ``F = 1`` if ``hydro`` has no ``Nb`` field, else
``F = numel(hydro) + 1``). Here an empty/blank ``hydro`` (``struct()`` -> empty
:class:`~wecsim.io.mlab.MStruct`) yields a single :class:`~wecsim.bemio.HydroData`; reading into a
non-blank ``hydro`` yields a Python list ``[hydro_1, ..., hydro_new]`` (0-based list, which
is what translated code indexes ``hydro(2)`` -> ``hydro[1]`` with), to be merged with
``combineBEM``.

``writeBEMIOH5(hydro)`` writes ``<hydro.file>.h5`` into the current directory like MATLAB, or into
:data:`H5_OUTPUT_DIR` when set (used to regenerate files without overwriting shipped ones).
``plotBEMIO`` is a no-op unless :data:`PLOT` is true.

All computation is delegated to :mod:`wecsim.bemio`; ``[]`` arguments mean "default".
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from .mlab import MStruct

__all__ = ["readWAMIT", "readNEMOH", "readAQWA", "readCAPYTAINE", "radiationIRF",
           "radiationIRFSS", "excitationIRF", "writeBEMIOH5", "plotBEMIO", "combineBEM",
           "cleanBEM", "normalizeBEM", "addDefaultPlotVars", "calcWaveNumber", "BEMIO_FUNCS"]

#: directory for writeBEMIOH5 output (None = current directory, like MATLAB)
H5_OUTPUT_DIR: dict = {"value": None}
#: when True plotBEMIO really plots (matplotlib); default: skipped
PLOT: dict = {"value": False}
#: every file written by writeBEMIOH5 in this process (for reporting)
WRITTEN: list = []

BEMIO_FUNCS = {"readWAMIT", "readNEMOH", "readAQWA", "readCAPYTAINE", "radiationIRF",
               "radiationIRFSS", "excitationIRF", "combineBEM", "cleanBEM", "normalizeBEM",
               "addDefaultPlotVars"}


def _opt(v):
    """MATLAB ``[]`` -> None."""
    if v is None:
        return None
    if isinstance(v, np.ndarray) and v.size == 0:
        return None
    if isinstance(v, (list, tuple, str)) and len(v) == 0:
        return None
    if isinstance(v, np.ndarray) and v.size == 1:
        return v.item()
    return v


def _is_blank(h) -> bool:
    if h is None:
        return True
    if isinstance(h, dict):
        return "Nb" not in h
    if isinstance(h, (list, tuple)):
        return len(h) == 0
    return getattr(h, "Nb", None) in (None, 0) and getattr(h, "code", None) is None


def _append(hydro, new):
    if _is_blank(hydro):
        return new
    if isinstance(hydro, list):
        return list(hydro) + [new]
    return [hydro, new]


def _bemio():
    from .. import bemio
    return bemio


# --- readers ---------------------------------------------------------------------------------
def readWAMIT(hydro, filename, exCoeff=None):
    """``hydro = readWAMIT(hydro, filename, exCoeff)``."""
    return _append(hydro, _bemio().read_wamit(str(filename), _opt(exCoeff)))


def readNEMOH(hydro, filedir):
    """``hydro = readNEMOH(hydro, filedir)``."""
    return _append(hydro, _bemio().read_nemoh(str(filedir)))


def readAQWA(hydro, ah1Filename, lisFilename):
    """``hydro = readAQWA(hydro, ah1Filename, lisFilename)``."""
    return _append(hydro, _bemio().read_aqwa(str(ah1Filename), str(lisFilename)))


def readCAPYTAINE(hydro, filename, hydrostatics_sub_dir=None):
    """``hydro = readCAPYTAINE(hydro, filename, hydrostatics_sub_dir)``."""
    return _append(hydro, _bemio().read_capytaine(str(filename), _opt(hydrostatics_sub_dir)))


# --- processing ------------------------------------------------------------------------------
def _single(hydro, fname):
    if isinstance(hydro, list):
        if len(hydro) != 1:
            raise ValueError(f"{fname} needs a single hydro structure; use combineBEM first")
        return hydro[0]
    return hydro


def radiationIRF(hydro, tEnd=None, nDt=None, nDw=None, wMin=None, wMax=None):
    h = _single(hydro, "radiationIRF")
    return _bemio().radiation_irf(h, _opt(tEnd), _opt(nDt), _opt(nDw), _opt(wMin), _opt(wMax))


def excitationIRF(hydro, tEnd=None, nDt=None, nDw=None, wMin=None, wMax=None):
    h = _single(hydro, "excitationIRF")
    return _bemio().excitation_irf(h, _opt(tEnd), _opt(nDt), _opt(nDw), _opt(wMin), _opt(wMax))


def radiationIRFSS(hydro, Omax=None, R2t=None):
    h = _single(hydro, "radiationIRFSS")
    return _bemio().radiation_irf_ss(h, _opt(Omax), _opt(R2t))


def combineBEM(hydro):
    return _bemio().combine_bem(hydro if isinstance(hydro, list) else [hydro])


def cleanBEM(hydro, despike=None):
    if isinstance(despike, dict):
        despike = despike or None
    else:
        despike = _opt(despike)
    return _bemio().clean_bem(_single(hydro, "cleanBEM"), despike)


def normalizeBEM(hydro):
    return _bemio().normalize_bem(_single(hydro, "normalizeBEM"))


def addDefaultPlotVars(hydro):
    return _bemio().add_default_plot_vars(_single(hydro, "addDefaultPlotVars"))


def calcWaveNumber(w, h, g=9.81, deepWater=0):
    return _bemio().calc_wave_number(w, h, g, deepWater)


def writeBEMIOH5(hydro):
    """``writeBEMIOH5(hydro)`` -> ``<hydro.file>.h5`` in the cwd (or :data:`H5_OUTPUT_DIR`)."""
    h = _single(hydro, "writeBEMIOH5")
    fn = f"{h.file}.h5"
    if H5_OUTPUT_DIR["value"] is not None:
        fn = os.path.join(H5_OUTPUT_DIR["value"], os.path.basename(fn))
    out = _bemio().write_bemio_h5(h, fn)
    WRITTEN.append(str(Path(out).resolve()))
    return out


def plotBEMIO(*hydros, **kw):
    """Skipped unless ``bemio_compat.PLOT['value']`` is True."""
    if not PLOT["value"]:
        return None
    flat = []
    for h in hydros:
        flat.extend(h if isinstance(h, list) else [h])
    return _bemio().plot_bemio(*flat, **kw)


_ = MStruct
