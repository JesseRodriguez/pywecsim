"""WEC arrays and the disturbed wave field.

A Python, open-source counterpart of the ProteusDS + SWAN framework of Zou et al. (2024,
*Renewable Energy* 229:120719), built on pywecsim, mainline SWAN and Capytaine:

* :mod:`wecsim.array.spectral`  -- intercepted power, frequency-resolved per Luczko et al. (2018),
  rebinning / redistribution, relative capture width and SWAN transmission coefficients
  ``Kt(f)`` / ``Kt(f, theta)``.
* :mod:`wecsim.array.swan`      -- a thin SWAN driver: input writer, runner, output readers.
* :mod:`wecsim.array.framework` -- the row-by-row WEC/SWAN coupling (low / mid / high fidelity
  models of Zou et al.) and the array power-quality metrics.
* :mod:`wecsim.array.linear`    -- a linear potential-flow "truth" for arrays (Capytaine
  multi-body diffraction/radiation, wave-field disturbance maps, energy balance).
"""
from .spectral import (  # noqa: F401
    group_velocity,
    incident_power_flux,
    intercepted_power,
    power_spectrum,
    rebin,
    redistribute,
    relative_capture_width,
    swan_frequencies,
    transmission_1d,
    transmission_2d,
)
from .framework import (  # noqa: F401
    ArrayResult,
    ArrayStudy,
    Device,
    DeviceRun,
    DirectionalSpectrum,
    make_multidirectional_h5,
    power_quality,
)
