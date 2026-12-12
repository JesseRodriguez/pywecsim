"""pywecsim BEM front end: the open-source replacement for the WAMIT step of WEC-Sim.

geometry (STL/GDF/...) -> :mod:`wecsim.bem.mesh` (clip, refine, lid, symmetry)
-> :func:`run_bem` (Capytaine, multibody, all CPU cores)
-> :func:`save_wecsim_nc` (Capytaine NetCDF in the layout read by WEC-Sim's
``readCAPYTAINE.m`` and ``wecsim.bemio.read_capytaine``).

Capytaine is an optional dependency (``pip install 'pywecsim[bem]'``); it is
imported lazily so that ``import wecsim.bem`` works without it.
"""
from .solve import (BodySpec, PreparedBody, prepare_body, run_bem, save_wecsim_nc, export_wamit,
                    write_hydrostatics_dat, default_n_jobs, RIGID_DOFS)
from .wamit_like import run_case, load_config
from . import mesh

__all__ = ["BodySpec", "PreparedBody", "prepare_body", "run_bem", "save_wecsim_nc", "export_wamit",
           "write_hydrostatics_dat", "default_n_jobs", "RIGID_DOFS", "run_case", "load_config", "mesh"]
