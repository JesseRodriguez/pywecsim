"""``responseClass``: WEC-Sim simulation output container (mirrors
``source/objects/responseClass.m``).

Construct it from plain dicts of numpy arrays (what the pywecsim solver produces)::

    output = responseClass(
        bodiesOutput=[{"name": "float", "time": t, "centerGravity": cg,
                       "position": X, "velocity": V, "acceleration": A,
                       "forceTotal": F, "forceExcitation": ..., ...}, ...],   # arrays [Nt x 6]
        ptosOutput=[{"name": "PTO1", "time": t, "position": ..., "forceActuation": ...}],
        constraintsOutput=[...], mooringOutput=[...], cablesOutput=[...],
        waveOutput={"type": "regular", "time": t, "elevation": eta},
    )

Each per-object dict may alternatively hold WEC-Sim's raw Simulink layout
``{"signals": {"values": [Nt x 6*nsignals]}}`` which is split exactly like responseClass.m does.

Attributes ``wave``, ``bodies``, ``ptos``, ``constraints``, ``mooring``, ``moorDyn``, ``cables``,
``ptoSim``, ``windTurbine`` hold :class:`~wecsim.io.mlab.MStruct` objects (dicts with attribute
access) with WEC-Sim's field names. Lists are 0-based in Python; methods that take a body number
(:meth:`plotResponse`, :meth:`plotForces`) use WEC-Sim's 1-based numbering.
"""
from __future__ import annotations

import os
import re
from pathlib import Path

import numpy as np

from .mlab import MStruct

__all__ = ["responseClass", "BODY_SIGNALS", "PTO_SIGNALS", "CONSTRAINT_SIGNALS",
           "MOORING_SIGNALS", "CABLE_SIGNALS"]

BODY_SIGNALS = ["position", "velocity", "acceleration", "forceTotal", "forceExcitation",
                "forceRadiationDamping", "forceAddedMass", "forceRestoring",
                "forceMorisonAndViscous", "forceLinearDamping"]
PTO_SIGNALS = ["position", "velocity", "acceleration", "forceTotal", "forceActuation",
               "forceConstraint", "forceInternalMechanics", "powerInternalMechanics"]
CONSTRAINT_SIGNALS = ["position", "velocity", "acceleration", "forceConstraint"]
MOORING_SIGNALS = ["position", "velocity", "forceMooring"]
CABLE_SIGNALS = ["position", "velocity", "acceleration", "forceTotal", "forceActuation",
                 "forceConstraint"]
WIND_SIGNALS = ["windSpeed", "turbinePower", "rotorSpeed", "bladePitch", "nacelleAcceleration",
                "NacXdot", "towerBaseLoad", "towerTopLoad", "blade1RootLoad", "genTorque",
                "azimuth", "blade1AeroLoad", "blade2AeroLoad", "blade3AeroLoad", "DeltaYaw"]
WIND_DIMS = [3, 1, 1, 1, 3, 1, 6, 6, 6, 1, 1, 6, 6, 6, 1]
PTOSIM_SIGNALS = {
    1: ["torqueEM", "shaftSpeed", "current", "voltage"],
    2: ["pressureA", "forcePTO", "pressureB"],
    3: ["pressure", "flowRate"],
    4: ["flowRateA", "flowRateB", "flowRateC", "flowRateD"],
    5: ["shaftSpeed", "torque", "deltaP", "flowRate"],
    6: ["ptoTorque", "angPosition", "angVelocity"],
    7: ["ptoTorque", "angPosition", "angVelocity"],
    8: ["flowCheckValve", "deltaPCheckValve"],
    9: ["absPower", "force", "fricForce", "Ia", "Ib", "Ic", "Va", "Vb", "Vc", "vel", "elecPower"],
    10: ["absPower", "Torque", "fricTorque", "Ia", "Ib", "Ic", "Va", "Vb", "Vc", "vel", "elecPower"],
    11: ["velocity", "absPower", "force", "inertiaForce", "fricForce", "genForce", "current",
         "voltage", "I2RLosses", "elecPower"],
}
_DOF = ["Surge", "Sway", "Heave", "Roll", "Pitch", "Yaw"]


def _get(d, k, default=None):
    if d is None:
        return default
    if isinstance(d, dict):
        return d.get(k, default)
    return getattr(d, k, default)


def _col(x):
    a = np.asarray(x, dtype=float)
    return a.reshape(-1) if a.ndim > 1 and 1 in a.shape else a


def _split_signals(src: dict, signals: list[str], width=6, dims=None) -> dict:
    """Return {signal: [Nt x width]} from either named arrays or src['signals']['values']."""
    out = {}
    sig = _get(src, "signals")
    vals = _get(sig, "values") if sig is not None else None
    if vals is not None:
        vals = np.asarray(vals, dtype=float)
        if vals.ndim == 3:  # [6*n x 1 x Nt] Simulink layout -> [Nt x 6*n]
            vals = np.squeeze(vals).T
        c0 = 0
        for k, s in enumerate(signals):
            w = dims[k] if dims is not None else width
            out[s] = vals[:, c0:c0 + w]
            c0 += w
        return out
    for s in signals:
        v = _get(src, s)
        if v is not None:
            v = np.asarray(v, dtype=float)
            out[s] = v[:, None] if v.ndim == 1 else v
    return out


def _euler_xyz_to_rotmat(phi, theta, psi):
    """eulXYZ2RotMat.m (see wecsim.core.rotations.euler_xyz_to_rotmat)."""
    from ..core.rotations import euler_xyz_to_rotmat
    return euler_xyz_to_rotmat(phi, theta, psi)


def _rotmat_xyz_to_euler(R):
    from ..core.rotations import rotmat_xyz_to_euler
    return rotmat_xyz_to_euler(R)


# ============================================================================================
class responseClass:
    """WEC-Sim ``output`` object (see module docstring)."""

    def __init__(self, bodiesOutput=None, ptosOutput=None, constraintsOutput=None,
                 ptosimOutput=None, cablesOutput=None, mooringOutput=None, waveOutput=None,
                 windTurbineOutput=None):
        self.wave = MStruct()
        self.bodies: list[MStruct] = []
        self.ptos: list[MStruct] = []
        self.constraints: list[MStruct] = []
        self.mooring: list[MStruct] = []
        self.moorDyn: list[MStruct] = []
        self.cables: list[MStruct] = []
        self.ptoSim: list[MStruct] = []
        self.windTurbine: list[MStruct] = []

        # Wave
        if waveOutput is not None:
            self.wave.type = _get(waveOutput, "type", "")
            wat = _get(waveOutput, "waveAmpTime")
            if wat is not None:
                wat = np.asarray(wat, dtype=float)
                self.wave.time = wat[:, 0]
                self.wave.elevation = wat[:, 1]
            else:
                self.wave.time = _col(_get(waveOutput, "time"))
                self.wave.elevation = _col(_get(waveOutput, "elevation"))
            for g in (1, 2, 3):
                v = _get(waveOutput, f"waveGauge{g}Elevation")
                if v is not None:
                    setattr(self.wave, f"waveGauge{g}Elevation", _col(v))

        # Bodies
        for ii, b in enumerate(bodiesOutput or []):
            s = MStruct()
            s.name = _get(b, "name", f"body{ii + 1}")
            s.time = _col(_get(b, "time", self.wave.get("time")))
            cg = _get(b, "centerGravity")
            s.centerGravity = np.zeros(3) if cg is None else np.asarray(cg, float).reshape(-1)
            s.update(_split_signals(b, BODY_SIGNALS))
            if _get(b, "yaw", 0) == 1 and "position" in s:
                self._yaw_local(s)
            hp = _get(b, "hspressure")
            if hp is not None:
                s.cellPressures_time = _col(_get(hp, "time"))
                s.cellPressures_hydrostatic = np.asarray(_get(_get(hp, "signals"), "values"))
                s.cellPressures_waveLinear = np.asarray(
                    _get(_get(_get(b, "wpressurel"), "signals"), "values"))
                s.cellPressures_waveNonLinear = np.asarray(
                    _get(_get(_get(b, "wpressurenl"), "signals"), "values"))
            else:
                for k in ("cellPressures_time", "cellPressures_hydrostatic",
                          "cellPressures_waveLinear", "cellPressures_waveNonLinear"):
                    v = _get(b, k)
                    s[k] = np.asarray(v) if v is not None else np.zeros(0)
            hfi = _get(b, "hydroForceIndex")
            s.hydroForceIndex = np.asarray(hfi) if hfi is not None else np.zeros(0)
            # pass through extra per-body signals logged by plugins (``body<i>_<name>`` keys,
            # e.g. GBM modal states ``positionGBM``), which have no WEC-Sim counterpart
            if isinstance(b, dict):
                for k, v in b.items():
                    if k not in s and k not in ("yaw", "variableHydroOption", "signals", "hspressure",
                                                "wpressurel", "wpressurenl") \
                            and isinstance(v, np.ndarray) and v.ndim >= 1 and len(v) == len(s.time):
                        s[k] = v
            self.bodies.append(s)

        def simple(objs, signals, target):
            for ii, o in enumerate(objs or []):
                s = MStruct(name=_get(o, "name", f"{ii + 1}"),
                            time=_col(_get(o, "time", self.wave.get("time"))))
                s.update(_split_signals(o, signals))
                target.append(s)

        simple(ptosOutput, PTO_SIGNALS, self.ptos)
        simple(constraintsOutput, CONSTRAINT_SIGNALS, self.constraints)
        simple(mooringOutput, MOORING_SIGNALS, self.mooring)
        simple(cablesOutput, CABLE_SIGNALS, self.cables)

        for ii, w in enumerate(windTurbineOutput or []):
            s = MStruct(name=_get(w, "name", f"windTurbine{ii + 1}"), time=_col(_get(w, "time")))
            s.update(_split_signals(w, WIND_SIGNALS, dims=WIND_DIMS))
            self.windTurbine.append(s)

        for ii, p in enumerate(ptosimOutput or []):
            s = MStruct(time=_col(_get(p, "time")), typeNum=_get(p, "typeNum"))
            names = PTOSIM_SIGNALS.get(int(s.typeNum)) if s.typeNum is not None else None
            vals = _get(_get(p, "signals"), "values")
            if names is not None and vals is not None:
                vals = np.asarray(vals, float)
                for jj, n in enumerate(names):
                    s[n] = vals[:, jj]
            else:
                for k, v in (p.items() if isinstance(p, dict) else vars(p).items()):
                    if k not in ("time", "typeNum", "signals"):
                        s[k] = v
            self.ptoSim.append(s)

    # ----------------------------------------------------------------------------------------
    @staticmethod
    def _yaw_local(s):
        """Kinematics in the yawed local frame (responseClass.m, yaw option)."""
        pos, vel, acc = s.position, s.velocity, s.acceleration
        n = pos.shape[0]
        pl, vl, al = np.zeros_like(pos), np.zeros_like(vel), np.zeros_like(acc)
        for t in range(n):
            Ryaw = _euler_xyz_to_rotmat(0.0, 0.0, pos[t, 5])
            Rg = _euler_xyz_to_rotmat(*pos[t, 3:6])
            Rl = Ryaw.T @ Rg
            pl[t, :3] = Ryaw.T @ pos[t, :3]
            pl[t, 3:] = _rotmat_xyz_to_euler(Rl)
            vl[t, :3] = Ryaw.T @ vel[t, :3]
            vl[t, 3:] = Ryaw.T @ vel[t, 3:]
            al[t, :3] = Ryaw.T @ acc[t, :3]
            al[t, 3:] = Ryaw.T @ acc[t, 3:]
        s.positionLocal, s.velocityLocal, s.accelerationLocal = pl, vl, al

    # ----------------------------------------------------------------------------------------
    def loadMoorDyn(self, linesNum: int, inputFile, iMoor: int = 1, previousLineCount: int = 0):
        """Read MoorDyn ``<root>.out`` and ``<root>_Line#.out`` (responseClass.loadMoorDyn).

        ``inputFile`` is ``mooring.moorDynInputFile`` (e.g. ``'Mooring/lines.txt'``); ``iMoor`` is
        the 1-based MoorDyn connection number. Results go to ``self.moorDyn[iMoor-1]`` with
        ``.Lines.<column>`` and ``.Line<k>.<column>`` arrays."""
        inputFile = str(inputFile)
        root, ext = os.path.splitext(inputFile)
        if "." in os.path.basename(root):
            raise ValueError('MoorDyn input file path and root cannot contain "." characters')
        while len(self.moorDyn) < iMoor:
            self.moorDyn.append(MStruct())
        md = self.moorDyn[iMoor - 1]
        md.Lines = _read_moordyn_out(root + ".out")
        for iline in range(1, int(linesNum) + 1):
            fn = f"{root}_Line{iline + previousLineCount}.out"
            try:
                md[f"Line{iline}"] = _read_moordyn_out(fn)
            except OSError:
                md[f"Line{iline}"] = MStruct()
                print(f"\n No moorDyn *.out file saved for Line{iline}")
        return self

    # ----------------------------------------------------------------------------------------
    def plotResponse(self, bodyNum: int, comp: int, ax=None):
        """Plot position/velocity/acceleration of body ``bodyNum`` (1-based), DOF ``comp`` (1-6)."""
        import matplotlib.pyplot as plt
        if comp not in range(1, 7):
            raise ValueError("comp must be in 1:6")
        b = self.bodies[bodyNum - 1]
        t = b.time
        c = comp - 1
        pos = b.position[:, c] - (b.centerGravity[c] if comp < 4 else 0.0)
        if ax is None:
            fig, ax = plt.subplots()
        else:
            fig = ax.figure
        ax.plot(t, pos, "k-", t, b.velocity[:, c], "b-", t, b.acceleration[:, c], "r-")
        ax.legend(["Pos", "Vel", "Acc"], loc="best")
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("(m) or (radians)")
        ax.set_title(f"Body{bodyNum} ({str(b.name).replace('_', '-')}) - {_DOF[c]} Response")
        ax.grid(True)
        return fig

    def plotForces(self, bodyNum: int, comp: int, ax=None):
        """Plot the hydrodynamic force components on body ``bodyNum`` (1-based), DOF ``comp``."""
        import matplotlib.pyplot as plt
        if comp not in range(1, 7):
            raise ValueError("comp must be in 1:6")
        b = self.bodies[bodyNum - 1]
        c = comp - 1
        t = b.time
        series = [b.forceTotal[:, c], b.forceExcitation[:, c],
                  -1 * b.forceRadiationDamping[:, c], -1 * b.forceAddedMass[:, c],
                  -1 * b.forceRestoring[:, c], -1 * b.forceMorisonAndViscous[:, c],
                  -1 * b.forceLinearDamping[:, c]]
        if ax is None:
            fig, ax = plt.subplots()
        else:
            fig = ax.figure
        for y in series:
            ax.plot(t, y)
        ax.legend(["forceTotal", "forceExcitation", "forceRadiationDamping", "forceAddedMass",
                   "forceRestoring", "forceViscous", "forceLinearDamping"], loc="best")
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("(N) or (Nm)")
        ax.set_title(f"Body{bodyNum} ({str(b.name).replace('_', '-')}) - {_DOF[c]} HydroForces")
        ax.grid(True)
        return fig

    # ----------------------------------------------------------------------------------------
    def writeText(self, outputDir="output"):
        """Write ASCII output files exactly like responseClass.writeText (``wave.txt``,
        ``body<i>_<name>.txt``, ``pto<i>_<name>.txt``, ``constraint<i>_<name>.txt``,
        ``mooring<i>_<name>.txt``, ``ptoSim.txt``, cell pressure files)."""
        out = Path(outputDir)
        out.mkdir(parents=True, exist_ok=True)
        # wave
        header = ["time", "elevation"]
        _write_table(out / "wave.txt", header, np.column_stack([self.wave.time, self.wave.elevation]),
                     max(len(h) for h in header) + 2)

        def write_group(items, prefix, signals):
            if not items:
                return
            numChar = max(len(s) for s in signals) + 2
            header = ["time"] + [f"{s}_{d}" for s in signals for d in range(1, 7)]
            for i, it in enumerate(items, 1):
                data = np.column_stack([np.asarray(it.time).reshape(-1)] +
                                       [np.asarray(it[s]) for s in signals])
                _write_table(out / f"{prefix}{i}_{it.name}.txt", header, data, numChar)

        write_group(self.bodies, "body", BODY_SIGNALS)
        for i, b in enumerate(self.bodies, 1):
            hs = np.asarray(b.get("cellPressures_hydrostatic", np.zeros(0)))
            if hs.size:
                ncell = hs.shape[1]
                header2 = ["time"] + [f"cell_{k}" for k in range(1, ncell + 1)]
                numChar = len(header2[-1]) + 2
                tcol = np.asarray(b.cellPressures_time).reshape(-1)
                for key, suffix in (("cellPressures_hydrostatic", "hydrostatic"),
                                    ("cellPressures_waveLinear", "waveLinear"),
                                    ("cellPressures_waveNonLinear", "waveNonLinear")):
                    _write_table(out / f"body{i}_{b.name}_cellPressure_{suffix}.txt", header2,
                                 np.column_stack([tcol, np.asarray(b[key])]), numChar)
        write_group(self.ptos, "pto", PTO_SIGNALS)
        write_group(self.constraints, "constraint", CONSTRAINT_SIGNALS)
        if self.ptoSim:
            header = ["time"]
            cols = [np.asarray(self.ptoSim[0].time).reshape(-1)]
            for i, p in enumerate(self.ptoSim, 1):
                for k, v in p.items():
                    if k in ("time", "typeNum"):
                        continue
                    header.append(f"ptoSim{i}_{k}")
                    cols.append(np.asarray(v, float).reshape(-1))
            _write_table(out / "ptoSim.txt", header, np.column_stack(cols),
                         max(len(h) for h in header) + 2)
        write_group(self.mooring, "mooring", MOORING_SIGNALS)

    # ----------------------------------------------------------------------------------------
    def to_dict(self) -> dict:
        """Nested dict/list representation of the ``output`` struct."""
        return {"wave": dict(self.wave), "bodies": [dict(b) for b in self.bodies],
                "ptos": [dict(p) for p in self.ptos],
                "constraints": [dict(c) for c in self.constraints],
                "mooring": [dict(m) for m in self.mooring],
                "moorDyn": [_deep_dict(m) for m in self.moorDyn],
                "cables": [dict(c) for c in self.cables],
                "ptoSim": [dict(p) for p in self.ptoSim],
                "windTurbine": [dict(w) for w in self.windTurbine]}

    def save_mat(self, path, varname: str = "output", fields=None, groups=None):
        """Save as a MATLAB .mat file holding struct ``output`` with WEC-Sim field names;
        ``output.bodies`` etc. are 1xN struct arrays and time series are column vectors
        (same layout as the regression ``*_org.mat`` files). ``fields`` restricts the saved
        per-object fields and ``groups`` the saved groups (``fields=['time', 'position'],
        groups=['bodies']`` reproduces the layout of ``regular_org.mat``)."""
        from scipy.io import savemat

        def conv(v):
            if isinstance(v, np.ndarray) and v.ndim == 1:
                return v.reshape(-1, 1)
            if isinstance(v, dict):
                return {k: conv(x) for k, x in v.items()}
            if v is None:
                return np.zeros((0, 0))
            return v

        def struct_array(items):
            if not items:
                return {}
            names = []
            for it in items:
                for k in it.keys():
                    if (fields is None or k in fields) and k not in names:
                        names.append(k)
            arr = np.empty((1, len(items)), dtype=[(n, object) for n in names])
            for i, it in enumerate(items):
                for n in names:
                    arr[0, i][n] = conv(it.get(n, np.zeros((0, 0))))
            return arr

        out = {}
        if fields is None or "wave" in (fields or ()):
            out["wave"] = {k: conv(v) for k, v in self.wave.items()}
        for key in ("bodies", "ptos", "constraints", "mooring", "cables", "ptoSim", "windTurbine"):
            items = getattr(self, key)
            if items or fields is None:
                out[key] = struct_array(items)
        if self.moorDyn:
            out["moorDyn"] = struct_array([MStruct({k: conv(_deep_dict(v)) for k, v in m.items()})
                                           for m in self.moorDyn])
        if fields is not None:
            out = {k: v for k, v in out.items() if not (isinstance(v, dict) and not v)}
        if groups is not None:
            out = {k: v for k, v in out.items() if k in groups}
        savemat(str(path), {varname: out}, long_field_names=True, do_compression=True)

    def save_h5(self, path):
        """Save to HDF5: ``/output/wave/*``, ``/output/bodies/body<i>/*`` (+ attribute name), ..."""
        import h5py
        with h5py.File(str(path), "w") as f:
            g = f.create_group("output")
            _h5_write(g.create_group("wave"), dict(self.wave))
            for key, prefix in (("bodies", "body"), ("ptos", "pto"), ("constraints", "constraint"),
                                ("mooring", "mooring"), ("cables", "cable"), ("ptoSim", "ptoSim"),
                                ("moorDyn", "moorDyn"), ("windTurbine", "windTurbine")):
                items = getattr(self, key)
                gg = g.create_group(key)
                for i, it in enumerate(items, 1):
                    _h5_write(gg.create_group(f"{prefix}{i}"), _deep_dict(it))

    # ----------------------------------------------------------------------------------------
    @classmethod
    def load_mat(cls, path, varname: str = "output") -> "responseClass":
        """Load an ``output`` struct from a .mat file (e.g. WEC-Sim regression ``*_org.mat``)."""
        from scipy.io import loadmat
        d = loadmat(str(path), squeeze_me=True, struct_as_record=False, simplify_cells=True)
        o = d[varname]
        self = cls()

        def as_list(v):
            if v is None:
                return []
            if isinstance(v, dict):
                return [MStruct(v)] if v else []
            if isinstance(v, (list, np.ndarray)):
                return [MStruct(x) for x in v]
            return []

        if isinstance(o.get("wave"), dict):
            self.wave = MStruct(o["wave"])
        for key in ("bodies", "ptos", "constraints", "mooring", "cables", "ptoSim", "moorDyn",
                    "windTurbine"):
            setattr(self, key, as_list(o.get(key)))
        return self

    def __repr__(self):
        return (f"<responseClass: {len(self.bodies)} bodies, {len(self.ptos)} ptos, "
                f"{len(self.constraints)} constraints, {len(self.mooring)} moorings>")


# ============================================================================================
def _deep_dict(v):
    if isinstance(v, dict):
        return {k: _deep_dict(x) for k, x in v.items()}
    return v


def _h5_write(g, d: dict):
    for k, v in d.items():
        if isinstance(v, dict):
            _h5_write(g.create_group(k), v)
        elif isinstance(v, str):
            g.attrs[k] = v
        elif v is None:
            continue
        else:
            a = np.asarray(v)
            if a.dtype == object:
                continue
            g.create_dataset(k, data=a)


def _write_table(path, header, data, numChar):
    """fprintf(fid, '%<numChar>s ', header{:}); fprintf('\\n'); fprintf('%10.5f ...\\n', data')"""
    data = np.atleast_2d(np.asarray(data, dtype=float))
    hfmt = f"%{numChar}s "
    with open(path, "w") as fh:
        fh.write("".join(hfmt % h for h in header))
        fh.write("\n")
        rowfmt = "%10.5f " * data.shape[1] + "\n"
        for row in data:
            fh.write(rowfmt % tuple(row))


_NUM_LINE = re.compile(r"^\s*[-+]?(\d|\.\d)")


def _read_moordyn_out(fn) -> MStruct:
    """Read a MoorDyn ``.out`` file: first line = column names; optional units line; data."""
    with open(fn) as fh:
        lines = fh.read().splitlines()
    if not lines:
        return MStruct()
    header = lines[0].split()
    rows = [ln for ln in lines[1:] if ln.strip() and _NUM_LINE.match(ln)]
    data = np.loadtxt(rows, ndmin=2) if rows else np.zeros((0, len(header)))
    out = MStruct()
    for k, h in enumerate(header[: data.shape[1]]):
        out[h] = data[:, k]
    return out
