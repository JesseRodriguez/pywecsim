"""MooringMatrix and MooringLookupTable blocks (WECSim_Lib_Moorings.slx)."""
from __future__ import annotations

import numpy as np

from .base import MooringModel


class MooringMatrixModel(MooringModel):
    """``MooringMatrix/Mooring Matrix`` subsystem:

    ``x = disp - [mooring.location 0 0 0]`` ("Relative position from reference position";
    reference angular positions set to 0), ``F = -K x - C v + preTension`` (Sum ``--+``).

    ``disp`` is the absolute world pose of the mooring frame (sensor measured against the World
    Frame), so a nonzero ``mooring.initial.displacement`` yields ``-K*initial.displacement`` at t0.
    """

    blockName = "MooringMatrix"

    def __init__(self, mooring, simu, waves=None):
        super().__init__(mooring, simu, waves)
        self.K = np.asarray(mooring.matrix["stiffness"], float).reshape(6, 6)
        self.C = np.asarray(mooring.matrix["damping"], float).reshape(6, 6)
        self.T = np.asarray(mooring.matrix["preTension"], float).ravel()
        self.ref = self.reference_offset()

    def force(self, t, pose, vel):
        x = np.asarray(pose, float) - self.ref
        return -self.K @ x - self.C @ np.asarray(vel, float) + self.T


class MooringLookupTableModel(MooringModel):
    """``MooringLookupTable/Lookup Tables``: six 6-D ``Lookup_n-D`` blocks indexed by
    ``disp - [mooring.location 0 0 0]`` (breakpoints ``mooring.lookupTable.X..RZ``; angles fed in
    radians exactly as measured — the docs' "deg" is not applied by the block). Block defaults:
    linear interpolation, linear extrapolation. The table value *is* the force (no sign change).
    """

    blockName = "MooringLookupTable"
    _idx = ("X", "Y", "Z", "RX", "RY", "RZ")
    _frc = ("FX", "FY", "FZ", "MX", "MY", "MZ")

    def __init__(self, mooring, simu, waves=None):
        super().__init__(mooring, simu, waves)
        if mooring.lookupTable is None:
            mooring.loadLookupTable()
        tbl = mooring.lookupTable
        bps = [np.atleast_1d(np.asarray(tbl[k], float)).ravel() for k in self._idx]
        shape = tuple(len(b) for b in bps)
        # singleton breakpoints (squeezed by loadmat / MATLAB trailing-dim removal): drop the axis
        self._keep = [i for i, b in enumerate(bps) if len(b) > 1]
        from scipy.interpolate import RegularGridInterpolator
        self._interp = []
        for k in self._frc:
            vals = np.asarray(tbl[k], float).reshape(shape)
            vals = vals.reshape(tuple(shape[i] for i in self._keep)) if self._keep else vals.reshape(())
            if self._keep:
                self._interp.append(RegularGridInterpolator([bps[i] for i in self._keep], vals,
                                                            method="linear", bounds_error=False,
                                                            fill_value=None))
            else:
                self._interp.append(float(vals))
        self.ref = self.reference_offset()

    def force(self, t, pose, vel):
        x = np.asarray(pose, float) - self.ref
        if not self._keep:
            return np.array(self._interp, float)
        q = x[self._keep][None, :]
        return np.array([f(q)[0] for f in self._interp])
