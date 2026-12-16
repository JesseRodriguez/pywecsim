"""mooringClass (mirrors source/objects/mooringClass.m).

The Simulink block (MooringMatrix / MoorDyn / lookup table / nonlinear static) is selected with
``mooring.type`` (defaults: 'MoorDyn' if ``moorDyn == 1``, 'Mooring Lookup Table' if
``lookupTableFlag == 1``, 'Nonlinear Static' if ``nonlinearStaticData['flag'] == 1``, else
'MooringMatrix'). ``mooring.follower`` is the body the mooring attaches to (base is the world).
"""
from __future__ import annotations

import numpy as np

from ..core.rotations import axis_angle_to_rotmat, rotmat_to_axis_angle


class mooringClass:
    def __init__(self, name: str, type: str | None = None, follower=None):
        self.name = name
        self.type = type
        self.follower = follower
        self.base = "world"
        self.initial = {"displacement": np.zeros(3), "axis": np.array([0.0, 1.0, 0.0]), "angle": 0.0}
        self.location = np.zeros(3)
        self.matrix = {"damping": np.zeros((6, 6)), "stiffness": np.zeros((6, 6)), "preTension": np.zeros(6)}
        self.moorDyn = 0
        self.moorDynLines = 0
        self.moorDynNodes = []
        self.moorDynInputFile = "Mooring/lines.txt"
        #: Python-only: pass the simulation current (waves.currentProfile / waves.current) to the
        #: MoorDyn lines (wecsim.currents.write_moordyn_current); outputs go to moorDynCurrentDir
        #: (relative to the input file's folder).
        self.moorDynCurrent = False
        self.moorDynCurrentDir = "pywecsim_current"
        # pywecsim: optional MoorDyn input patch (seabed kBot/cBot, friction, SeafloorFile, line EI),
        # see wecsim.mooring.moordyn_input.apply_moordyn_patch; None = run the file unchanged
        self.moorDynPatch = None
        self.lookupTableFlag = 0
        self.lookupTableFile = ""
        self.nonlinearStaticData = {
            "flag": 0, "d": 0.0, "L": 0.0, "linearMassAir": 0.0, "nLines": 0,
            "nodes": np.zeros((3, 2)), "EA": 0.0, "CB": 0.0, "MaxIter": 0, "TolFun": 1e-7,
            "TolX": 1e-7, "HV0_try": np.zeros((3, 2)),
        }
        self.orientation = None
        self.number = None
        self.lookupTable = None

    def blockType(self) -> str:
        if self.type:
            return self.type
        if self.moorDyn == 1:
            return "MoorDyn"
        if self.lookupTableFlag == 1:
            return "Mooring Lookup Table"
        if self.nonlinearStaticData.get("flag", 0) == 1:
            return "Nonlinear Static Mooring"
        return "MooringMatrix"

    def checkInputs(self):
        if np.shape(self.matrix["damping"]) != (6, 6) or np.shape(self.matrix["stiffness"]) != (6, 6):
            raise ValueError("mooring.matrix.damping/stiffness must be 6x6")
        if np.size(self.matrix["preTension"]) != 6:
            raise ValueError("mooring.matrix.preTension must be 1x6")
        if self.moorDyn not in (0, 1):
            raise ValueError("mooring.moorDyn must be 0 or 1")

    def checkPath(self):
        import os
        if not os.path.isfile(self.moorDynInputFile):
            raise FileNotFoundError(f'The file "{self.moorDynInputFile}" does not exist')

    def setInitDisp(self, relCoord, axisAngleList, addLinDisp):
        axisAngleList = np.atleast_2d(axisAngleList)
        rotMat = np.eye(3)
        for row in axisAngleList:
            rotMat = axis_angle_to_rotmat(row[:3], row[3]) @ rotMat
        netAxis, netAngle = rotmat_to_axis_angle(rotMat)
        relCoord = np.asarray(relCoord, float)
        self.initial["displacement"] = relCoord @ rotMat.T - relCoord + np.asarray(addLinDisp, float)
        self.initial["axis"] = netAxis
        self.initial["angle"] = netAngle

    def loadLookupTable(self):
        from scipy.io import loadmat
        data = loadmat(self.lookupTableFile, squeeze_me=True, struct_as_record=False)
        keys = [k for k in data if not k.startswith("__")]
        tbl = data[keys[0]]
        self.lookupTable = {k: np.asarray(getattr(tbl, k)) for k in tbl._fieldnames}
        missing = [c for c in ("X", "Y", "Z", "RX", "RY", "RZ", "FX", "FY", "FZ", "MX", "MY", "MZ")
                   if c not in self.lookupTable]
        if missing:
            raise ValueError(f"Mooring look-up table does not contain components: {missing}")

    def setLoc(self):
        self.orientation = np.concatenate([np.asarray(self.location, float) + self.initial["displacement"],
                                           np.zeros(3)])

    def setNumber(self, number):
        self.number = number

    def listInfo(self):
        print(f"\n\t***** Mooring Name: {self.name} *****")
