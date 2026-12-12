"""constraintClass / ptoClass (mirror source/objects/constraintClass.m, ptoClass.m).

In WEC-Sim the *type* of a constraint/PTO and what it connects are defined by the Simulink block
that is dragged into the model and how its base (B, left) and follower (F, right) ports are wired.
In pywecsim these are attributes of the object:

* ``type``     : Simulink library block name, e.g. ``'Floating (3DOF)'``, ``'Fixed'``,
                 ``'Translational PTO'``, ``'Rotational PTO'``, ``'Spherical'``, ...
* ``base``     : ``'world'`` | body object | 1-based body number (Simulink base port, B)
* ``follower`` : body object | 1-based body number (Simulink follower port, F)
"""
from __future__ import annotations

import numpy as np

from .._compat import default_hardstops

# Simulink library block name -> multibody joint type, by kind.
CONSTRAINT_BLOCKS = {
    "fixed": "fixed",
    "rigid": "rigid",
    "floating (3dof)": "floating3dof",
    "floating3dof": "floating3dof",
    "floating (6dof)": "floating6dof",
    "floating6dof": "floating6dof",
    "translational": "translational",
    "rotational": "rotational",
    "spherical": "spherical",
    "heave": "translational",
    "pitch": "rotational",
}
PTO_BLOCKS = {
    "translational pto": "translational",
    "translational pto actuation force": "translational",
    "translational pto actuation motion": "translational",
    "translational": "translational",
    "rotational pto": "rotational",
    "rotational pto actuation torque": "rotational",
    "rotational pto actuation motion": "rotational",
    "rotational": "rotational",
    "spherical pto": "spherical",
    "universal pto": "universal",
    "universal": "universal",
    "spherical": "spherical",
}


class _Connection:
    _kind = "connection"
    _blocks: dict = {}

    def __init__(self, name: str, type: str | None = None, base="world", follower=None):
        self.name = name
        self.type = type
        self.base = base
        self.follower = follower
        self.hardStops = default_hardstops()
        self.initial = {"displacement": np.zeros(3)}
        self.extension = {"PositionTargetSpecify": 0, "PositionTargetValue": 0.0,
                          "PositionTargetPriority": "High"}
        self.location = np.array([999.0, 999.0, 999.0])
        self.orientation = {"z": np.array([0.0, 0.0, 1.0]), "y": np.array([0.0, 1.0, 0.0]),
                            "x": None, "rotationMatrix": None}
        self.number = None

    # --- WEC-Sim methods ---------------------------------------------------------------------
    def checkInputs(self):
        if np.all(np.asarray(self.location) == 999):
            raise ValueError(f"For {self.name}: {self._kind}.location needs to be specified in the input file.")
        if self.type is None:
            raise ValueError(f"For {self.name}: specify the Simulink block type, e.g. "
                             f"{self._kind}.type = '{next(iter(self._blocks))}'.")
        self.jointType()  # validate

    def jointType(self) -> str:
        key = str(self.type).strip().lower()
        if key not in self._blocks:
            raise ValueError(f"Unknown {self._kind} block type {self.type!r}; known: {sorted(self._blocks)}")
        return self._blocks[key]

    def setOrientation(self):
        z = np.asarray(self.orientation["z"], float); z = z / np.linalg.norm(z)
        y = np.asarray(self.orientation["y"], float); y = y / np.linalg.norm(y)
        if abs(np.dot(y, z)) > 0.001:
            raise ValueError(f"The Y and Z vectors defining the {self._kind}'s orientation must be orthogonal.")
        x = np.cross(y, z); x = x / np.linalg.norm(x)
        self.orientation["z"], self.orientation["y"], self.orientation["x"] = z, y, x
        self.orientation["rotationMatrix"] = np.column_stack([x, y, z])

    def setInitDisp(self, relCoord, axisAngleList, addLinDisp):
        from ..core.rotations import axis_angle_to_rotmat
        axisAngleList = np.atleast_2d(axisAngleList)
        rotMat = np.eye(3)
        for row in axisAngleList:
            rotMat = axis_angle_to_rotmat(row[:3], row[3]) @ rotMat
        relCoord = np.asarray(relCoord, float)
        linDisp = relCoord @ rotMat.T - relCoord
        self.initial["displacement"] = linDisp + np.asarray(addLinDisp, float)

    def setNumber(self, number):
        self.number = number

    def listInfo(self):
        print(f"\n\t***** {self._kind.capitalize()} Name: {self.name} *****")


class constraintClass(_Connection):
    _kind = "constraint"
    _blocks = CONSTRAINT_BLOCKS


class ptoClass(_Connection):
    _kind = "pto"
    _blocks = PTO_BLOCKS

    def __init__(self, name: str, type: str | None = None, base="world", follower=None):
        super().__init__(name, type, base, follower)
        self.damping = 0.0
        self.equilibriumPosition = 0.0
        self.pretension = 0.0
        self.stiffness = 0.0
        #: optional user control law: callable(t, position, velocity) -> actuation force (added to k/c law)
        self.controller = None
        #: 'Actuation Motion' PTOs: callable(t) -> (position, velocity, acceleration) of the joint
        self.motion = None

    def checkInputs(self):
        super().checkInputs()
        if np.any(np.asarray(self.damping) < 0) or np.any(np.asarray(self.stiffness) < 0):
            raise ValueError("pto.damping and pto.stiffness must be non-negative")

    def setPretension(self):
        if self.equilibriumPosition == 0 and self.pretension != 0:
            self.equilibriumPosition = -self.pretension / self.stiffness
