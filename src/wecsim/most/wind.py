"""Wind input for MOST: TurbSim ``.bts`` reader, the MOST wind-table pre-processing and ``windClass``.

Mirrors

* ``source/functions/MOST/readfile_BTS.m`` (:func:`readfile_BTS`),
* ``source/functions/MOST/readTurbSimOutput.m`` (:func:`readTurbSimOutput`),
* ``WEC-Sim_Applications/MOST/mostData/turbSim/RunTurbsim.m`` (:func:`RunTurbsim`, the step of
  ``mostIO.m`` that turns a TurbSim box into the ``Wind`` table read by ``windClass``),
* ``source/objects/windClass.m`` (:class:`windClass`).

Memory note
-----------
``RunTurbsim.m`` stores ``Wind.SpatialDiscrUVW`` as a dense ``[nt x 3 x nX x nY x nZ]`` double
array (~700 MB for the 1000 s IEA-15MW case). It is only a re-indexing of the TurbSim box
(frozen turbulence: ``u(x, t) = u_box(t - x/U)``), so pywecsim keeps the box
(``velocityBTS``, ``[nt_bts x 3 x nY x nZ]``) plus the integer time-index table
(``timeIndex``, ``[nt x nX]``, 0-based) and evaluates the field lazily. Files written by
:func:`RunTurbsim` use this compact layout; dense MATLAB-generated ``WIND_*.mat`` files are read too.
"""
from __future__ import annotations

import math
import struct
from pathlib import Path

import numpy as np

__all__ = ["readfile_BTS", "readTurbSimOutput", "RunTurbsim", "WindField", "windClass"]


def _mround(x):
    """MATLAB ``round`` (half away from zero)."""
    x = np.asarray(x, float)
    return np.sign(x) * np.floor(np.abs(x) + 0.5)


# ------------------------------------------------------------------------------------------------
def readfile_BTS(FileName, fileFmt: str = "int16"):
    """Read a TurbSim binary full-field file (``readfile_BTS.m``, B. Jonkman, NREL).

    Returns ``dict(velocity, twrVelocity, y, z, zTwr, nz, ny, dz, dy, dt, zHub, z1, mffws)`` with
    ``velocity[it, k, iy, iz]`` (k = U, V, W) exactly as the MATLAB function (0-based axes).
    The header floats are float32 in the file; all arithmetic is done in float64 like MATLAB.
    """
    nffc = 3
    with open(FileName, "rb") as f:
        buf = f.read()
    o = 0
    (_fmt,) = struct.unpack_from("<h", buf, o); o += 2
    nz, ny, ntwr, nt = struct.unpack_from("<4i", buf, o); o += 16
    dz, dy, dt, mffws, zHub, z1 = (float(v) for v in struct.unpack_from("<6f", buf, o)); o += 24
    sc = struct.unpack_from("<6f", buf, o); o += 24
    Vslope = np.array([sc[0], sc[2], sc[4]], float)
    Voffset = np.array([sc[1], sc[3], sc[5]], float)
    (nchar,) = struct.unpack_from("<i", buf, o); o += 4
    o += nchar
    if fileFmt.lower() == "float32":
        Voffset = 0.0 * Voffset
        Vslope = np.ones(3)
        dtype, size = "<f4", 4
    else:
        dtype, size = "<i2", 2
    nv = nffc * ny * nz
    nvTwr = nffc * ntwr
    rec = nv + nvTwr
    need = nt * rec
    data = np.frombuffer(buf, dtype=dtype, count=need, offset=o).astype(float)
    if data.size < need:
        raise ValueError(f"Could not read entire file {FileName}")
    data = data.reshape(nt, rec)
    grid = data[:, :nv].reshape(nt, nz, ny, nffc)            # ip order: iz, iy, k
    velocity = (grid - Voffset) / Vslope                     # (nt, nz, ny, 3)
    velocity = np.ascontiguousarray(velocity.transpose(0, 3, 2, 1))  # (nt, 3, ny, nz)
    twr = np.zeros((nt, nffc, ntwr))
    if nvTwr > 0:
        tw = data[:, nv:].reshape(nt, ntwr, nffc)
        twr = ((tw - Voffset) / Vslope).transpose(0, 2, 1)
    y = np.arange(ny) * dy - dy * (ny - 1) / 2
    z = np.arange(nz) * dz + z1
    zTwr = z1 - np.arange(ntwr) * dz
    return dict(velocity=velocity, twrVelocity=twr, y=y, z=z, zTwr=zTwr, nz=nz, ny=ny, dz=dz,
                dy=dy, dt=dt, zHub=zHub, z1=z1, mffws=mffws)


def readTurbSimOutput(filename):
    """``readTurbSimOutput.m``: hub-plane U component table, saved to ``<filename>.mat`` (``wind``)."""
    from scipy.io import savemat

    d = readfile_BTS(str(filename) + ".bts")
    tmp = d["velocity"][:, 0, :, :]
    wind = dict(velocity=np.flip(tmp, axis=1), time=np.arange(tmp.shape[0]) * d["dt"],
                yDiscr=d["y"], zDiscr=d["z"], hubHeight=d["zHub"], meanVelocity=d["mffws"])
    savemat(str(filename) + ".mat", {"wind": wind}, do_compression=True)
    return wind


def _Ry(t):
    c, s = math.cos(t), math.sin(t)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def _Rz(t):
    c, s = math.cos(t), math.sin(t)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def RunTurbsim(directory=".", WINDvector=(8,), Xgrid=None, time_breakpoints=(0, 1000),
               elevations=(0.0, 0.0), azimuths=(0.0, 0.0), save=True):
    """Port of ``mostData/turbSim/RunTurbsim.m`` (TurbSim itself is not run: the ``.bts`` must exist).

    For each mean wind speed ``V`` reads ``WIND_<V>mps.bts``, applies the (time-varying) mean-flow
    rotation and builds the frozen-turbulence table on ``Xgrid`` (default ``-30:10:60``). Writes
    ``WIND_<V>mps.mat`` holding the struct ``Wind`` in pywecsim's compact layout (see module
    docstring) and returns the list of :class:`WindField` objects.
    """
    directory = Path(directory)
    Xgrid = np.arange(-30, 61, 10, dtype=float) if Xgrid is None else np.asarray(Xgrid, float)
    elevations = np.asarray(elevations, float) * np.pi / 180
    azimuths = np.asarray(azimuths, float) * np.pi / 180
    tb = np.asarray(time_breakpoints, float)
    out = []
    for V in np.atleast_1d(WINDvector):
        name = f"WIND_{_num2str(V)}mps"
        d = readfile_BTS(directory / f"{name}.bts")
        vel, dt, y, z = d["velocity"], d["dt"], d["y"], d["z"]
        n = vel.shape[0]
        tt = dt * np.arange(n)
        # interp1(...,'linear','extrap')
        elev = _interp_extrap(tb, elevations, tt)
        azim = _interp_extrap(tb, azimuths, tt)
        if np.any(elev != 0) or np.any(azim != 0):
            vel = vel.copy()
            for j in range(n):
                R = _Rz(azim[j]) @ _Ry(-elev[j])
                vel[j] = np.einsum("ab,byz->ayz", R, vel[j])
        disc = int(math.ceil(y[-1] / V / dt))
        nt = n - 2 * disc + 1
        i1 = np.arange(disc + 1, n - disc + 2)                  # MATLAB i (1-based)
        tidx = (_mround(i1[:, None] - Xgrid[None, :] / V / dt) - 1).astype(np.int64)
        if tidx.min() < 0 or tidx.max() >= n:
            raise ValueError("TurbSim box too short for the requested Xgrid")
        Wind = dict(t=np.arange(nt) * dt, Xdiscr=Xgrid, Ydiscr=y, Zdiscr=z,
                    elevation=elev[np.arange(nt)] * 180 / np.pi, azimuth=azim[np.arange(nt)] * 180 / np.pi,
                    velocityBTS=vel, timeIndex=tidx, format="pywecsim-compact")
        if save:
            from scipy.io import savemat
            savemat(str(directory / f"{name}.mat"), {"Wind": Wind}, do_compression=True)
        out.append(WindField.from_struct(Wind))
    return out


def _num2str(v):
    v = float(v)
    return str(int(v)) if v == int(v) else repr(v)


def _interp_extrap(x, y, xi):
    x = np.asarray(x, float); y = np.asarray(y, float)
    if x.size == 1:
        return np.full_like(xi, y[0])
    yi = np.interp(xi, x, y)
    lo, hi = xi < x[0], xi > x[-1]
    yi[lo] = y[0] + (xi[lo] - x[0]) * (y[1] - y[0]) / (x[1] - x[0])
    yi[hi] = y[-1] + (xi[hi] - x[-1]) * (y[-1] - y[-2]) / (x[-1] - x[-2])
    return yi


# ------------------------------------------------------------------------------------------------
class WindField:
    """Time-varying wind field ``U(t)[ix, iy, iz, k]`` on the grid ``(Xdiscr, Ydiscr, Zdiscr)``.

    Equivalent to ``wind.Input`` (``signals.values`` is ``[nX nY nZ 3 nt]``) fed through a
    Simulink *From Workspace* block (linear interpolation in time, final value held).
    """

    def __init__(self, time, X, Y, Z, values=None, box=None, tidx=None):
        self.time = np.asarray(time, float).ravel()
        self.X, self.Y, self.Z = (np.asarray(a, float).ravel() for a in (X, Y, Z))
        self._values = values          # dense (nt, nX, nY, nZ, 3) or None
        self._box = box                # (nt_bts, 3, nY, nZ)
        self._tidx = tidx              # (nt, nX)
        self._cache = {}

    @classmethod
    def from_struct(cls, W):
        g = lambda k: W[k] if isinstance(W, dict) else getattr(W, k)  # noqa: E731
        has = (lambda k: k in W) if isinstance(W, dict) else (lambda k: hasattr(W, k))  # noqa: E731
        if has("velocityBTS"):
            return cls(g("t"), g("Xdiscr"), g("Ydiscr"), g("Zdiscr"),
                       box=np.asarray(g("velocityBTS"), float), tidx=np.asarray(g("timeIndex"), np.int64))
        # dense MATLAB layout: SpatialDiscrUVW [nt x 3 x nX x nY x nZ]
        S = np.asarray(g("SpatialDiscrUVW"), float)
        vals = np.ascontiguousarray(S.transpose(0, 2, 3, 4, 1))
        return cls(g("t"), g("Xdiscr"), g("Ydiscr"), g("Zdiscr"), values=vals)

    @classmethod
    def constant(cls, time, X, Y, Z, uvw_t):
        """Spatially uniform field; ``uvw_t`` (nt, 3)."""
        nt = len(time)
        vals = np.broadcast_to(np.asarray(uvw_t, float)[:, None, None, None, :],
                               (nt, len(X), len(Y), len(Z), 3)).copy()
        return cls(time, X, Y, Z, values=vals)

    @property
    def nt(self):
        return self.time.size

    def sample(self, i):
        """Field at time sample ``i`` -> (nX, nY, nZ, 3)."""
        if self._values is not None:
            return self._values[i]
        c = self._cache.get(i)
        if c is None:
            box = self._box
            idx = self._tidx[i]                                  # (nX,)
            c = np.ascontiguousarray(box[idx].transpose(0, 2, 3, 1))  # (nX, nY, nZ, 3)
            if len(self._cache) > 8:
                self._cache.clear()
            self._cache[i] = c
        return c

    def at(self, t):
        """From Workspace output at time ``t`` (linear interpolation, hold final value)."""
        tt = self.time
        if t <= tt[0]:
            return self.sample(0)
        if t >= tt[-1]:
            return self.sample(self.nt - 1)
        i = int(np.searchsorted(tt, t, side="right") - 1)
        t0, t1 = tt[i], tt[i + 1]
        a = (t - t0) / (t1 - t0)
        if a == 0.0:
            return self.sample(i)
        return (1 - a) * self.sample(i) + a * self.sample(i + 1)

    def values(self):
        """Dense ``[nX nY nZ 3 nt]`` array (``wind.Input.signals.values``; large!)."""
        return np.stack([self.sample(i) for i in range(self.nt)], axis=-1)


# ------------------------------------------------------------------------------------------------
class windClass:
    """``windClass.m``: constant or turbulent (TurbSim) wind input."""

    def __init__(self):
        self.windDataFile = ""
        self.constantWindFlag = 0
        self.timeBreakpoints = []
        self.dt = []
        self.modules = [0, 0]
        self.directions = [[1, 0, 0], [1, 0, 0]]
        self.domainSizes = [1e4, 1e4, 1e4]
        # private
        self.Zdiscr = []
        self.Ydiscr = []
        self.Xdiscr = []
        self.Input = {}
        self.field: WindField | None = None

    def computeWindInput(self, simu):
        if self.dt is None or np.size(self.dt) == 0:
            self.dt = simu.dt
        if self.timeBreakpoints is None or np.size(self.timeBreakpoints) == 0:
            self.timeBreakpoints = [0, simu.endTime]
        if int(self.constantWindFlag) == 0:
            W = load_wind_struct(self.windDataFile)
            fld = WindField.from_struct(W)
            self.Xdiscr, self.Ydiscr, self.Zdiscr = fld.X, fld.Y, fld.Z
            self.Input = {"time": fld.time,
                          "signals": {"dimensions": [fld.X.size, fld.Y.size, fld.Z.size, 3]}}
        elif int(self.constantWindFlag) == 1:
            ds = np.asarray(self.domainSizes, float).ravel()
            self.Xdiscr = np.array([-ds[0] / 2, ds[0] / 2])
            self.Ydiscr = np.array([-ds[1] / 2, ds[1] / 2])
            self.Zdiscr = np.array([0.0, ds[2]])
            tb = np.asarray(self.timeBreakpoints, float).ravel()
            dt = float(self.dt)
            n = int(math.floor((tb[-1] - tb[0]) / dt + 1e-10)) + 1     # tb(1):dt:tb(end)
            time = tb[0] + dt * np.arange(n)
            mods = np.asarray(self.modules, float).ravel()
            dirs = np.asarray(self.directions, float).reshape(-1, 3)
            uvw = np.zeros((n, 3))
            for i, ti in enumerate(time):
                m = np.interp(ti, tb, mods)
                dvec = np.array([np.interp(ti, tb, dirs[:, k]) for k in range(3)])
                uvw[i] = m * dvec / np.linalg.norm(dvec)
            fld = WindField.constant(time, self.Xdiscr, self.Ydiscr, self.Zdiscr, uvw)
            self.Input = {"time": time, "signals": {"dimensions": [2, 2, 2, 3]}}
        else:
            raise ValueError("wind.ConstantWindFlag must be 0 (turbulent wind) or 1 (constant wind)")
        self.field = fld
        return self


def load_wind_struct(path):
    """``importdata`` of a ``WIND_*.mat`` file: returns the (single) struct inside."""
    from scipy.io import loadmat

    d = loadmat(str(path), squeeze_me=True, struct_as_record=False)
    keys = [k for k in d if not k.startswith("__")]
    if not keys:
        raise ValueError(f"no variable in {path}")
    W = d[keys[0]]
    if hasattr(W, "_fieldnames"):
        W = {k: getattr(W, k) for k in W._fieldnames}
    return W
