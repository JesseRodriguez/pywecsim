"""pywecsim: a pure-Python, platform-agnostic re-implementation of WEC-Sim.

Typical use mirrors a ``wecSimInputFile.m``::

    from wecsim import *
    simu = simulationClass(); simu.endTime = 400; simu.dt = 0.1
    waves = waveClass('irregular'); waves.height = 2.5; waves.period = 8
    body = [bodyClass('hydroData/rm3.h5'), bodyClass('hydroData/rm3.h5')]
    ...
    constraint = [constraintClass('Constraint1', 'Floating (3DOF)', base='world', follower=2)]
    pto = [ptoClass('PTO1', 'Translational PTO', base=2, follower=1)]
    output = wecSim(simu, waves, body, constraint, pto)

or run an unmodified WEC-Sim case folder (``wecSimInputFile.m`` + ``.slx``)::

    output = run_case('path/to/RM3')
"""
__version__ = "0.1.0"

from .objects.simulation import simulationClass  # noqa: E402
from .objects.body import bodyClass  # noqa: E402
from .objects.connections import constraintClass, ptoClass  # noqa: E402
from .objects.mooring import mooringClass  # noqa: E402
from .waves import waveClass  # noqa: E402
from .run import wecSim  # noqa: E402


def run_case(case_dir, input_file="wecSimInputFile.m", **kw):
    """Run an unmodified WEC-Sim case directory (translates the .m input file and reads the .slx topology)."""
    from .io.matlab_input import load_wecsim_case
    m = load_wecsim_case(case_dir, input_file)
    return wecSim(m["simu"], m["waves"], m["body"], m.get("constraint"), m.get("pto"), m.get("mooring"), cable=m.get("cable"), **kw)


__all__ = ["simulationClass", "bodyClass", "constraintClass", "ptoClass", "mooringClass", "waveClass",
           "wecSim", "run_case", "__version__"]
