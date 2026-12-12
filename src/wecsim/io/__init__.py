"""pywecsim I/O: WEC-Sim input-file translation, Simulink (.slx) topology, outputs.

* :func:`load_wecsim_case`, :func:`translate_input_file` (``wecSimInputFile.m`` -> Python)
* :func:`read_slx`, :func:`slx_connections` (Simulink model topology)
* :class:`responseClass` (simulation output, .mat/.h5/.txt writers, MoorDyn reader)
* :class:`MList`, :class:`MStruct` (MATLAB-like containers)
"""
from .mlab import MList, MStruct
from .slx import read_slx, slx_connections
from .matlab_input import load_wecsim_case, translate_input_file, translate
from .response import responseClass
from .matlab_input import run_matlab_script
from .hydro_gen import generate_hydro_data

__all__ = ["MList", "MStruct", "read_slx", "slx_connections", "load_wecsim_case",
           "translate_input_file", "translate", "responseClass", "run_matlab_script",
           "generate_hydro_data"]
