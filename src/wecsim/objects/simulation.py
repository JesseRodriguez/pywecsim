"""simulationClass (mirrors source/objects/simulationClass.m)."""
from __future__ import annotations

import os
from datetime import datetime

import numpy as np

_SOLVERS = {"ode1", "ode1be", "ode2", "ode3", "ode4", "ode5", "ode8", "ode14x", "ode15s", "ode23",
            "ode23s", "ode23t", "ode23tb", "ode45", "ode113", "odeN", "daessc"}


class simulationClass:
    """Simulation settings. Property names and defaults are identical to WEC-Sim v7."""

    def __init__(self):
        self.b2b = 0
        self.cicDt = None
        self.cicEndTime = 60.0
        self.domainSize = 200.0
        self.dt = 0.1
        self.dtOut = None
        self.endTime = None
        self.explorer = "off"
        self.gravity = 9.81
        self.mcrMatFile = ""
        self.mcrExcelFile = ""
        self.mode = "normal"
        self.morisonDt = None
        self.nonlinearDt = None
        self.paraview = {"option": 0, "startTime": None, "endTime": None, "dt": None, "path": "vtk"}
        self.pressure = 0
        self.rampTime = 100.0
        self.rateTransition = "on"
        self.reloadH5Data = 0
        self.rho = 1000.0
        self.saveStructure = 0
        self.saveText = 0
        self.saveWorkspace = 0
        self.simMechanicsFile = "NOT DEFINED"
        self.solver = "ode4"
        self.stateSpace = 0
        self.FIR = 0
        self.startTime = 0.0
        self.zeroCross = "DisableAll"
        self.outputDir = "output"
        # pywecsim-specific options -------------------------------------------------------
        #: 'wecsim'  -> reproduce WEC-Sim's added-mass splitting (body.adjMassFactor) exactly
        #: 'implicit'-> put the full added-mass matrix in the system mass matrix (exact Cummins)
        self.addedMassMethod = "wecsim"
        self.verbose = 1
        # internal
        self.caseDir = os.getcwd()
        self.numCables = 0
        self.numConstraints = 0
        self.numDragBodies = 0
        self.numHydroBodies = 0
        self.numMoorDyn = 0
        self.numMoorings = 0
        self.numPtos = 0
        self.numPtoSim = 0
        self.time = None
        self.cicLength = None
        self.cicTime = None
        self.maxIt = None
        self.date = datetime.now()
        self.wsVersion = "7.1.0 (pywecsim)"

    def checkInputs(self):
        if self.solver not in _SOLVERS:
            raise ValueError(f"simu.solver must be one of {sorted(_SOLVERS)}")
        if self.b2b not in (0, 1):
            raise ValueError("simu.b2b must be 0 or 1")
        if self.stateSpace not in (0, 1) or self.FIR not in (0, 1):
            raise ValueError("simu.stateSpace / simu.FIR must be 0 or 1")
        if self.endTime is None or self.endTime < self.startTime:
            raise ValueError("simu.endTime must be specified and be greater than simu.startTime.")
        if self.addedMassMethod not in ("wecsim", "implicit"):
            raise ValueError("simu.addedMassMethod must be 'wecsim' or 'implicit'")

    def setup(self):
        n = int(round((self.endTime - self.startTime) / self.dt))
        self.time = self.startTime + self.dt * np.arange(n + 1)
        self.maxIt = int(np.floor((self.endTime - self.startTime) / self.dt + 1e-9))
        if self.dtOut is None or self.dtOut < self.dt:
            self.dtOut = self.dt
        if self.nonlinearDt is None or self.nonlinearDt < self.dt:
            self.nonlinearDt = self.dt
        if self.cicDt is None or self.cicDt < self.dt:
            self.cicDt = self.dt
        if self.morisonDt is None or self.morisonDt < self.dt:
            self.morisonDt = self.dt
        if self.paraview.get("dt") is None or self.paraview["dt"] < self.dtOut:
            self.paraview["dt"] = self.dtOut
        m = int(np.floor(self.cicEndTime / self.cicDt + 1e-9))
        self.cicTime = self.cicDt * np.arange(m + 1)
        self.cicLength = len(self.cicTime)

    def listInfo(self, waveTypeNum=None):
        print("\nWEC-Sim (pywecsim) Simulation Settings:")
        print(f"\tStart Time                     (sec) = {self.startTime:g}")
        print(f"\tEnd Time                       (sec) = {self.endTime:g}")
        print(f"\tTime Step Size                 (sec) = {self.dt:g}")
        print(f"\tRamp Function Time             (sec) = {self.rampTime:g}")
        if waveTypeNum is not None and waveTypeNum > 10:
            print(f"\tConvolution Integral Interval  (sec) = {self.cicEndTime:g}")
        print(f"\tTotal Number of Time Steps           = {self.maxIt}")
