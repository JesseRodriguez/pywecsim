"""Wave number from the linear dispersion relation (mirrors BEMIO/calcWaveNumber.m)."""
from __future__ import annotations

import numpy as np


def calc_wave_number(omega, water_depth, g: float = 9.81, deep_water: int | bool = 0):
    """Solve omega^2 = g k tanh(k h) by the same 100-step fixed-point iteration WEC-Sim uses.

    Mirrors ``calcWaveNumber.m`` exactly (including the fixed iteration count) so results are
    bit-for-bit comparable. ``deep_water`` truthy -> k = omega^2/g.
    """
    omega = np.asarray(omega, dtype=float)
    k = omega**2 / g
    if not deep_water:
        h = float(water_depth)
        for _ in range(100):
            k = omega**2 / g / np.tanh(k * h)
    return k


calcWaveNumber = calc_wave_number
