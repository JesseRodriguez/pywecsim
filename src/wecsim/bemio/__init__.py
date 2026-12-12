"""BEMIO: Boundary Element Method Input/Output (port of WEC-Sim ``source/functions/BEMIO``).

Typical use (cf. ``examples/RM3/hydroData/bemio.m``)::

    from wecsim import bemio
    hydro = bemio.read_wamit("rm3.out")
    hydro = bemio.radiation_irf(hydro, 60)
    hydro = bemio.radiation_irf_ss(hydro)
    hydro = bemio.excitation_irf(hydro, 157)
    bemio.write_bemio_h5(hydro)                  # -> rm3.h5 (readable by MATLAB WEC-Sim)
    hydroData = bemio.read_bemio_h5("rm3.h5", 1, 0)   # per-body structure used by bodyClass

MATLAB-style camelCase aliases (``readWAMIT``, ``radiationIRF``, ...) are provided; note that the
Python readers return a new :class:`HydroData` instead of appending to a struct array.
"""
from ._util import Struct
from .clean import clean_bem
from .combine import combine_bem
from .h5io import read_bemio_h5, read_h5_to_struct, rebuild_hydro_struct, write_bemio_h5
from .hydrodata import HydroData
from .irf import excitation_irf, radiation_irf
from .normalize import add_default_plot_vars, normalize_bem
from .read_aqwa import read_aqwa
from .read_capytaine import read_capytaine
from .read_nemoh import read_nemoh
from .read_wamit import read_wamit
from .ss import radiation_irf_ss
from .wavenumber import calc_wave_number

# MATLAB names
readWAMIT = read_wamit
readNEMOH = read_nemoh
readCAPYTAINE = read_capytaine
readAQWA = read_aqwa
normalizeBEM = normalize_bem
addDefaultPlotVars = add_default_plot_vars
combineBEM = combine_bem
cleanBEM = clean_bem
radiationIRF = radiation_irf
radiationIRFSS = radiation_irf_ss
excitationIRF = excitation_irf
writeBEMIOH5 = write_bemio_h5
readBEMIOH5 = read_bemio_h5
readH5ToStruct = read_h5_to_struct
rebuildHydroStruct = rebuild_hydro_struct
calcWaveNumber = calc_wave_number


def plot_bemio(*hydros, **kw):
    """Plot added mass, damping, IRFs and excitation (plotBEMIO.m); see :mod:`.plotting`."""
    from .plotting import plot_bemio as _p

    return _p(*hydros, **kw)


plotBEMIO = plot_bemio

__all__ = [
    "HydroData", "Struct", "read_wamit", "read_nemoh", "read_capytaine", "read_aqwa", "normalize_bem",
    "add_default_plot_vars", "combine_bem", "clean_bem", "radiation_irf", "radiation_irf_ss",
    "excitation_irf", "write_bemio_h5", "read_bemio_h5", "read_h5_to_struct", "rebuild_hydro_struct",
    "calc_wave_number", "plot_bemio",
]
