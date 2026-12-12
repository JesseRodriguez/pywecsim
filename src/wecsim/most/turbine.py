"""``windTurbineClass`` (``source/objects/windTurbineClass.m``, MOREnergy Lab, Apache-2.0)."""
from __future__ import annotations

import math

import numpy as np

from .bem import BEMData, make_bem_data

__all__ = ["windTurbineClass"]


def _load(path):
    from .preprocess import load_struct
    return load_struct(path)


def _cosd(x):
    return math.cos(math.radians(x))


def _sind(x):
    return math.sin(math.radians(x))


class windTurbineClass:
    """Floating wind turbine (tower, nacelle, hub, 3 blades) attached to a WEC-Sim body.

    Public properties mirror the MATLAB class 1:1 (``turbineName``, ``offset_plane``, ``control``,
    ``YawControlFlag``, ``controlName``, ``omega0``, ``bladepitch0``, ``GenTorque0``,
    ``aeroLoadsType``, ``aeroLoadsName``, ``bladeDataName``, ``BEMdata``); the private ones are
    filled by :meth:`loadTurbineData`, :meth:`importControl`, :meth:`importAeroLoadsTable` and
    :meth:`createBEMstruct` (called by :func:`wecsim.most.initialize_most` like
    ``initializeWecSim.m``). ``body`` is pywecsim-specific: the WEC-Sim body the turbine's
    ``w.r.f`` port is connected to (default ``1``, as in the MOST application model).
    """

    def __init__(self, name=None):
        if name is None:
            raise ValueError("The windTurbineclass() function should be called first to initialize each "
                             "wind turbine with a name.")
        self.name = name
        self.turbineName = ""
        self.offset_plane = [0.0, 0.0]
        self.control = 0
        self.YawControlFlag = 0
        self.controlName = ""
        self.omega0 = []
        self.bladepitch0 = []
        self.GenTorque0 = []
        self.aeroLoadsType = 0
        self.aeroLoadsName = ""
        self.bladeDataName = ""
        self.BEMdata = dict(rho_air=1.225, bladenode_decimation_n=1, bladenode_decimation_tau=10,
                            root_tol_rel=1 / 40, maxit=15, func_tol2=1e-3, root_tol_rel2=1 / 40, maxit2=50,
                            eps=1e-6)
        self.body = 1
        # private
        self.aeroLoads = {}
        self.BEMstruct = {}
        self.generatorEfficiency = []
        self.geometryFileTower = ""
        self.geometryFileNacelle = ""
        self.geometryFileHub = ""
        self.geometryFileBlade = ""
        self.tower = dict(mass=0.0, inertia=[0, 0, 0], inertiaProducts=[0, 0, 0], cog_rel=[0, 0, 0],
                          height=0.0, offset=0.0)
        self.nacelle = dict(mass=0.0, inertia=[0, 0, 0], inertiaProducts=[0, 0, 0], Twr2Shft=0.0,
                            mass_yawBearing=0.0, cog_rel=[0, 0, 0], tiltangle=[0, 0, 0])
        self.hub = dict(mass=0.0, inertia=[0, 0, 0], inertiaProducts=[0, 0, 0], Rhub=0.0, height=0.0,
                        precone=[0, 0, 0], overhang=0.0)
        self.blade = dict(mass=0.0, inertia=[0, 0, 0], inertiaProducts=[0, 0, 0], cog_rel=[0, 0, 0],
                          bladeDiscr=[0, 0, 0], BlCrvAC=[], BlSwpAC=[], BlCrvAng=[])
        self.number = []
        self.ROSCO = {}
        self.Baseline = {}
        self.YawControl = {}

    # ------------------------------------------------------------------------------------------
    def setNumber(self, number):
        self.number = number

    def importAeroLoadsTable(self):
        data = _load(self.aeroLoadsName)
        if int(self.control) == 1:
            self.aeroLoads = data["ROSCO"]
        elif int(self.control) == 0:
            self.aeroLoads = data["Baseline"]
        else:
            raise ValueError("windTurbine.Control must be 0 (Baseline) or 1 (ROSCO)")

    def importControl(self):
        Ctrl = _load(self.controlName)
        key = {1: "ROSCO", 0: "Baseline"}.get(int(self.control))
        if key is None:
            raise ValueError("windTurbine.Control must be 0 (Baseline) or 1 (ROSCO)")
        C = Ctrl[key]
        setattr(self, key, C)
        if np.size(self.omega0) == 0:
            self.omega0 = float(C["SS"]["omega_rated"])
        if np.size(self.bladepitch0) == 0:
            self.bladepitch0 = float(C["SS"]["theta_rated"])
        if np.size(self.GenTorque0) == 0:
            self.GenTorque0 = float(np.max(C["SS"]["TORQUE"]))
        self.YawControl = Ctrl["YawControl"]

    def loadTurbineData(self):
        d1 = _load(self.turbineName)
        d2 = _load(self.bladeDataName)
        self.generatorEfficiency = float(d1["gen_eff"])
        self.geometryFileTower = d1["geometryFileTower"]
        self.geometryFileNacelle = d1["geometryFileNacelle"]
        self.geometryFileHub = d1["geometryFileHub"]
        self.geometryFileBlade = d1["geometryFileBlade"]
        a = lambda v: np.asarray(v, float).ravel()  # noqa: E731
        t, n, h, b = d1["tower"], d1["nacelle"], d1["hub"], d1["blade"]
        self.tower.update(mass=float(t["mass"]), inertia=a(t["Inertia"]), inertiaProduct=a(t["InertiaProduct"]),
                          cog_rel=a(t["cog_rel"]), height=float(t["height"]), offset=float(t["offset"]))
        self.nacelle.update(mass=float(n["mass"]), inertia=a(n["Inertia"]), inertiaProduct=a(n["InertiaProduct"]),
                            Twr2Shft=float(n["Twr2Shft"]), mass_yawBearing=float(n["mass_yawBearing"]),
                            cog_rel=a(n["cog_rel"]), tiltangle=float(n["tiltangle"]))
        self.hub.update(mass=float(h["mass"]), inertia=a(h["Inertia"]), inertiaProduct=a(h["InertiaProduct"]),
                        Rhub=float(h["Rhub"]), height=float(h["height"]), precone=float(h["precone"]),
                        overhang=float(h["overhang"]))
        disc = a(b["bladediscr"])
        r = a(d2["radius"])
        self.blade.update(mass=float(b["mass"]), inertia=a(b["Inertia"]), inertiaProducts=a(b["InertiaProduct"]),
                          cog_rel=a(b["cog_rel"]), bladeDiscr=disc,
                          BlCrvAC=np.interp(disc, r, a(d2["BlCrvAC"])),
                          BlSwpAC=np.interp(disc, r, a(d2["BlSwpAC"])),
                          BlCrvAng=np.interp(disc, r, a(d2["BlCrvAng"])) * np.pi / 180)

    def createBEMstruct(self, wind_Xdiscr, wind_Ydiscr, wind_Zdiscr):
        bd = _load(self.bladeDataName)
        n = np.asarray(bd["twist"]).size
        D = self.BEMdata
        tau, dn = float(D["bladenode_decimation_tau"]), int(D["bladenode_decimation_n"])
        if tau != 0 and dn > 1:
            idx = np.ceil(n * (1 - np.exp(-np.arange(1, n + 1) / tau))).astype(int)
            idx = np.unique(np.concatenate([[1], idx[::dn], [n]]))
        else:
            idx = np.arange(1, n + 1, dn)
        S = make_bem_data(bd, float(self.hub["precone"]), float(self.nacelle["tiltangle"]),
                          rho_air=D["rho_air"], root_tol_rel=D["root_tol_rel"], maxit=D["maxit"],
                          func_tol2=D["func_tol2"], root_tol_rel2=D["root_tol_rel2"], maxit2=D["maxit2"],
                          eps=D["eps"], idx=idx - 1)
        S["WIND_Xdiscr"] = np.asarray(wind_Xdiscr, float)
        S["WIND_Ydiscr"] = np.asarray(wind_Ydiscr, float)
        S["WIND_Zdiscr"] = np.asarray(wind_Zdiscr, float)
        # names of the MATLAB struct (bladedata_*, WT_*) for reference
        S["WT_cos_precone"] = _cosd(-float(self.hub["precone"]))
        S["WT_Ry_tilt"] = S["Ry_tilt"]
        S["WT_Ry_precone"] = S["Ry_precone"]
        self.BEMstruct = BEMData(S)
        return self.BEMstruct

    def __repr__(self):
        return f"<windTurbineClass {self.name!r}>"
