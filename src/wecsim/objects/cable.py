"""cableClass (mirrors source/objects/cableClass.m) and calcCableTens.m.

A WEC-Sim cable (``WECSim_Lib_Cables.slx``, spec 5.3) is a *Translational PTO Actuation Force*
joint between two small "drag bodies". The base drag body is rigidly attached to the cable's B
port, the follower drag body to its F port; in an input file the ports are wired to the frames of
two constraints/PTOs (``cableClass('Cable', 'constraint(2)', 'constraint(3)')``).

In pywecsim the cable is passed to :class:`~wecsim.core.solver.WecSimModel` (``cables=[...]``):
the solver adds the two drag bodies (mass ``cable.mass``, neutrally buoyant, quadratic drag
``cable.quadDrag.drag`` and linear damping ``diag(cable.linearDamping)``) and the prismatic joint at
``cable.location`` along ``cable.orientation.z``; the actuation force is the tension law of
``calcCableTens.m``. A constraint/PTO whose ``follower`` is the cable attaches to the base drag
body (cable B port), one whose ``base`` is the cable attaches to the follower drag body (F port).
"""
from __future__ import annotations

import numpy as np


def calc_cable_tension(stiffness, damping, length, initialLength, position, velocity):
    """``calcCableTens.m``: actuation force on the follower along +z of the cable joint.

    ``position``/``velocity`` are the joint coordinate and rate (index 3 of the 6-vectors)."""
    pm = abs(float(position) + initialLength)       # PTO position excludes the initial length
    if pm <= length:
        return 0.0
    return -stiffness * (pm - length) - damping * float(velocity)


def _loc(obj):
    if isinstance(obj, dict):
        return np.asarray(obj["location"], float)
    return np.asarray(getattr(obj, "location"), float)


class cableClass:
    def __init__(self, name, base, follower):
        """``base``/``follower``: the constraint/PTO objects (or dicts with ``location``) whose frames
        the cable's B/F ports connect to (WEC-Sim passes their names and evaluates ``.location``)."""
        self.name = name
        self.initial = {"displacement": np.zeros(3), "axis": np.array([0.0, 1.0, 0.0]), "angle": 0.0}
        self.orientation = {"z": np.array([0.0, 0.0, 1.0]), "y": np.array([0.0, 1.0, 0.0]),
                            "x": None, "rotationMatrix": None}
        self.quadDrag = {"area": np.zeros(6), "drag": np.zeros((6, 6)), "cd": np.zeros(6)}
        self.viz = {"color": [1, 0, 0.5], "opacity": 1}
        self.damping = 0.0
        self.inertia = np.array([1.0, 1.0, 1.0])
        self.inertiaProducts = np.zeros(3)
        self.cableLength = 0.0
        self.linearDamping = np.zeros(6)
        self.mass = 1.0
        self.paraview = 1
        self.preTension = 0.0
        self.stiffness = 0.0
        self.base = {"centerBuoyancy": np.zeros(3), "centerGravity": np.zeros(3),
                     "location": _loc(base), "name": getattr(base, "name", "base"), "object": base}
        self.follower = {"centerBuoyancy": np.zeros(3), "centerGravity": np.zeros(3),
                         "location": _loc(follower), "name": getattr(follower, "name", "follower"),
                         "object": follower}
        self.location = np.array([999.0, 999.0, 999.0])
        self.volume = None
        self.number = None
        self._prepared = False

    # ---- WEC-Sim methods ----------------------------------------------------------------
    def checkInputs(self):
        if self.orientation.get("x") is not None and np.size(self.orientation["x"]):
            pass

    def setNumber(self, number):
        self.number = number

    def setCg(self):
        self.base["centerGravity"] = np.asarray(self.base["location"], float).copy()
        self.follower["centerGravity"] = np.asarray(self.follower["location"], float).copy()

    def setCb(self):
        self.base["centerBuoyancy"] = self.base["centerGravity"].copy()
        self.follower["centerBuoyancy"] = self.follower["centerGravity"].copy()

    def setTransPTOLoc(self):
        if np.any(np.asarray(self.location) == 999):
            rotDiff = self.base["location"] - self.follower["location"]
            self.location = self.follower["location"] + rotDiff / 2

    def setLength(self):
        L0 = float(np.linalg.norm(self.base["location"] - self.follower["location"]))
        if not self.cableLength and not self.preTension:
            self.cableLength = L0
        elif not self.cableLength and self.preTension:
            self.cableLength = L0 - self.preTension / self.stiffness
        elif not self.preTension and self.cableLength:
            d = L0 - self.cableLength
            self.preTension = self.stiffness * d if d > 0 else 0.0
        else:
            raise ValueError("System overdefined. Please define cable(i).preTension OR cable(i).cableLength, not both.")

    def dragForcePre(self, rho):
        if not np.any(np.asarray(self.quadDrag["drag"])):
            self.quadDrag["drag"] = np.diag(0.5 * rho * np.asarray(self.quadDrag["cd"], float)
                                            * np.asarray(self.quadDrag["area"], float))

    def setVolume(self, rho):
        self.volume = self.mass / rho

    def setOrientation(self):
        z = np.asarray(self.orientation["z"], float); z = z / np.linalg.norm(z)
        y = np.asarray(self.orientation["y"], float); y = y / np.linalg.norm(y)
        if abs(np.dot(y, z)) > 0.001:
            raise ValueError("The Y and Z vectors defining the constraint's orientation must be orthogonal.")
        x = np.cross(y, z); x = x / np.linalg.norm(x)
        self.orientation.update(x=x, y=y, z=z, rotationMatrix=np.column_stack([x, y, z]))

    def linearDampingMatrix(self):
        ld = np.asarray(self.linearDamping, float)
        if ld.ndim == 1:
            self.linearDamping = np.diag(ld)

    def preprocess(self, rho, number=None):
        """The cable part of initializeWecSim.m (setCg, setCb, setTransPTOLoc, setLength,
        dragForcePre, setVolume, setOrientation, linearDampingMatrix). Idempotent."""
        if self._prepared:
            return
        self.checkInputs()
        if number is not None:
            self.setNumber(number)
        self.setCg(); self.setCb(); self.setTransPTOLoc(); self.setLength()
        self.dragForcePre(rho); self.setVolume(rho); self.setOrientation(); self.linearDampingMatrix()
        self._prepared = True

    def jointType(self):
        """The cable is a Translational PTO Actuation Force (prismatic joint)."""
        return "translational"

    @property
    def initialLength(self):
        """``norm(cable.base.location - cable.follower.location)`` (Constant4 of the library block)."""
        return float(np.linalg.norm(np.asarray(self.base["location"]) - np.asarray(self.follower["location"])))

    def inertia_matrix(self):
        Ixx, Iyy, Izz = np.asarray(self.inertia, float)
        Ixy, Ixz, Iyz = np.asarray(self.inertiaProducts, float)
        return np.array([[Ixx, Ixy, Ixz], [Ixy, Iyy, Iyz], [Ixz, Iyz, Izz]])

    def listInfo(self):
        print(f"\n\t***** Cable Name: {self.name} *****")
        print(f"\tCable Stiffness           (N/m;Nm/rad) = {self.stiffness:G}")
        print(f"\tCable Damping           (Ns/m;Nsm/rad) = {self.damping:G}")
