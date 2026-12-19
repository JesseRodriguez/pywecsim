"""bodyClass (mirrors source/objects/bodyClass.m).

Only the pre-processing lives here (hydroForcePre & friends, which produce ``body.hydroForce``);
the time-domain force evaluation is in :mod:`wecsim.core.forces`.
"""
from __future__ import annotations

import copy
import os
from types import SimpleNamespace

import numpy as np
from scipy.interpolate import CubicSpline, RegularGridInterpolator, interp1d

from .._compat import get


def _spline(x, y, xq):
    """MATLAB interp1(x, y, xq, 'spline') (not-a-knot, extrapolating)."""
    x = np.asarray(x, float).ravel()
    y = np.asarray(y, float)
    if x.size == 1:
        return np.broadcast_to(y.ravel()[0], np.shape(xq)).astype(float)
    if x.size < 4:
        # MATLAB falls back to lower order polynomial through all points
        p = np.polyfit(x, y, x.size - 1)
        return np.polyval(p, xq)
    return CubicSpline(x, y, axis=-1, bc_type="not-a-knot", extrapolate=True)(xq)


def _interp2_linear(xg, yg, Z, xq, yq):
    """MATLAB interp2(X,Y,Z,xq,yq) linear, Z shape (len(yg), len(xg)); NaN outside."""
    f = RegularGridInterpolator((np.asarray(yg, float), np.asarray(xg, float)), np.asarray(Z, float),
                                bounds_error=False, fill_value=np.nan)
    xq, yq = np.broadcast_arrays(np.asarray(xq, float), np.asarray(yq, float))
    return f(np.stack([yq.ravel(), xq.ravel()], -1)).reshape(xq.shape)


def _wrap180(a):
    a = np.asarray(a, float)
    w = np.mod(a + 180.0, 360.0) - 180.0
    # MATLAB wrapTo180 maps positive odd multiples of 180 to 180
    w = np.where((w == -180.0) & (a > 0), 180.0, w)
    return w


class bodyClass:
    def __init__(self, hydroInput=None):
        self.adjMassFactor = 2.0
        self.centerBuoyancy = None
        self.centerGravity = None
        self.dof = 6
        self.excitationIRF = None
        self.flex = 0
        self.gbmDOF = None
        self.geometryFile = "NONE"
        self.h5File = ""
        self.hydroStiffness = np.zeros((6, 6))
        self.hydroStruct = None
        self.inertia = None
        self.inertiaProducts = np.zeros(3)
        self.initial = {"displacement": np.zeros(3), "axis": np.array([0.0, 1.0, 0.0]), "angle": 0.0}
        self.largeXYDisplacement = {"option": 0}
        self.linearDamping = np.zeros((6, 6))
        self.mass = None
        self.meanDrift = 0
        self.morisonElement = {"option": 0, "cd": np.zeros((1, 3)), "ca": np.zeros((1, 3)),
                               "area": np.zeros((1, 3)), "VME": 0.0, "rgME": np.zeros((1, 3)),
                               "z": np.array([[0.0, 0.0, 1.0]])}
        self.name = ""
        self.nonHydro = 0
        self.nonlinearHydro = 0
        # panel-wise Morison drag on the STL mesh (pywecsim extension, see core.advanced.PanelDragPlugin):
        # None (off) or dict(cd=[cdx, cdy, cdz], formulation='relative'|'paper', mesh=None (geometryFile),
        #                    wetted='instantaneous'|'mean', max_panels=None, update='step'|'continuous',
        #                    side='both'|'upstream')
        self.panelDrag = None
        # wind drag on the dry panels of the mesh (pywecsim extension, see core.wind_loads.WindLoadPlugin):
        # None (off) or dict(wind=windFieldClass, cd=[cdx, cdy, cdz], rho=None, mesh=None,
        #                    dry='instantaneous'|'mean', side='upstream'|'both', relative=True, max_panels=None)
        self.windLoad = None
        # panel-wise Morison inertia (Froude-Krylov + added mass) for bodies without BEM data
        # (pywecsim extension, see core.advanced.PanelInertiaPlugin): None (off) or dict(ca=...)
        self.panelInertia = None
        # rigid-body seabed contact (pywecsim extension, see core.seabed.SeabedContactPlugin):
        # None (off) or dict(stiffness=K [Pa/m], damping=C1, damping_depth=C2, mu, vdz,
        #                    friction='deadzone'|'tanh', points=None (mesh panels)|(N,3), areas,
        #                    mesh, max_panels, seabed=None (flat at -waterDepth)|z|Seabed|file)
        self.seabedContact = None
        # body-specific incident wave (pywecsim extension, see setIncidentWave and the waves guide,
        # "Body-specific incident waves"): None (default: the global wave object drives the
        # excitation) or a waveClass whose elevation/phase is defined at ``incidentReference``
        self.incidentWave = None
        #: (x, y) point at which ``incidentWave`` is defined; None = the global origin
        self.incidentReference = None
        self.quadDrag = {"drag": np.zeros((6, 6)), "cd": np.zeros(6), "area": np.zeros(6)}
        self.QTFs = 0
        self.paraview = 1
        self.useH5 = True
        self.variableHydro = {"option": 0, "hydroForceIndexInitial": 1, "radiationIrfSurface": None,
                              "mass": None, "inertia": None, "inertiaProducts": None}
        self.viz = {"color": [1, 1, 0], "opacity": 1}
        self.volume = None
        self.yaw = {"option": 0, "threshold": 1.0}
        # internal / h5
        self.dofEnd = None
        self.dofStart = None
        self.hydroData = []
        self.b2bDOF = None
        self.hydroForce = {}
        self.massCalcMethod = None
        self.number = None
        self.total = None
        self.geometry = SimpleNamespace(numFace=None, numVertex=None, vertex=None, face=None,
                                        norm=None, area=None, center=None)
        if hydroInput is None or (isinstance(hydroInput, str) and hydroInput == ""):
            self.useH5 = False
            self.nonHydro = 1 if hydroInput is None else self.nonHydro
            self.h5File = ""
        elif isinstance(hydroInput, (str, os.PathLike)):
            self.h5File = [str(hydroInput)]
        elif isinstance(hydroInput, (list, tuple)) and all(isinstance(h, (str, os.PathLike)) for h in hydroInput):
            self.h5File = [str(h) for h in hydroInput]
        else:  # hydro struct(s)
            self.useH5 = False
            self.hydroStruct = list(hydroInput) if isinstance(hydroInput, (list, tuple)) else [hydroInput]

    # ------------------------------------------------------------------------------------------
    def checkInputs(self, explorer=None, stateSpace=0, FIR=0, typeNum=None):
        if self.mass is None:
            raise ValueError(f"body {self.name or self.number}: body.mass must be specified (number or 'equilibrium')")
        if self.inertia is None:
            raise ValueError(f"body {self.name or self.number}: body.inertia must be specified")
        if self.nonHydro == 0 and not self.h5File and self.hydroStruct is None:
            raise ValueError("hydro bodies need an h5 file or hydro struct")
        if isinstance(self.mass, str) and self.mass != "equilibrium":
            raise ValueError("body.mass must be numeric or 'equilibrium'")
        if self.nonHydro == 0:
            self._checkVariableHydro(stateSpace, FIR)
        if self.QTFs != 0 and self.meanDrift != 0:
            # bodyClass.checkInputs: the QTF slow-drift force already contains the mean drift
            self.meanDrift = 0

    def _checkVariableHydro(self, stateSpace=0, FIR=0):
        """Variable-hydro part of bodyClass.checkInputs (expand/trim per-hydroForce inputs)."""
        import warnings
        vh = self.variableHydro
        files = self.h5File if self.useH5 else (self.hydroStruct or [])
        nH = len(files) if isinstance(files, (list, tuple)) else 1
        qds = self.quadDrag if isinstance(self.quadDrag, list) else [self.quadDrag]
        ld = np.asarray(self.linearDamping, float)
        ks = np.asarray(self.hydroStiffness, float)
        if vh["option"] == 1 and nH == 1:
            vh["option"] = 0
            warnings.warn("Only one h5File supplied. Turning variable hydro off.")
        if vh["option"] == 0:
            ind = int(vh["hydroForceIndexInitial"])
            vh["hydroForceIndexInitial"] = 1
            if nH > 1:
                if self.useH5:
                    self.h5File = [self.h5File[ind - 1]]
                else:
                    self.hydroStruct = [self.hydroStruct[ind - 1]]
                warnings.warn("Variable hydro flag is off. Extra h5 files ignored.")
            if len(qds) > 1:
                self.quadDrag = qds[ind - 1]
            if ld.ndim == 3 and ld.shape[2] > 1:
                self.linearDamping = ld[:, :, ind - 1]
            if ks.ndim == 3 and ks.shape[2] > 1:
                self.hydroStiffness = ks[:, :, ind - 1]
        else:
            if len(qds) == 1:
                self.quadDrag = [copy.deepcopy(qds[0]) for _ in range(nH)]
            if ld.ndim == 2:
                self.linearDamping = np.repeat(ld[:, :, None], nH, axis=2)
            if ks.ndim == 2:
                self.hydroStiffness = np.repeat(ks[:, :, None], nH, axis=2)
            if stateSpace == 1:
                raise ValueError("The state space radiation force method is not compatible with variable hydrodynamics.")
            if FIR == 1:
                raise ValueError("The FIR filter radiation force method is not compatible with variable hydrodynamics.")

    def setNumber(self, number):
        self.number = number

    def setDOF(self, numHydroBodies, b2b):
        self.total = numHydroBodies
        self.b2bDOF = 6 * numHydroBodies if b2b == 1 else 6

    def loadHydroData(self, hydroData, iH: int):
        """iH is 1-based like WEC-Sim."""
        if iH == 1:
            self.hydroData = [hydroData]
        else:
            while len(self.hydroData) < iH:
                self.hydroData.append(None)
            self.hydroData[iH - 1] = hydroData
        if iH == self.variableHydro["hydroForceIndexInitial"]:
            p = hydroData.properties
            self.centerGravity = np.asarray(p.centerGravity, float).ravel()
            self.centerBuoyancy = np.asarray(p.centerBuoyancy, float).ravel()
            self.volume = float(np.asarray(p.volume).ravel()[0])
            if not self.name:
                self.name = p.name if isinstance(p.name, str) else str(p.name)
            self.dof = int(np.asarray(p.dof).ravel()[0])
            self.dofStart = int(np.asarray(p.dofStart).ravel()[0])
            self.dofEnd = int(np.asarray(p.dofEnd).ravel()[0])
            self.gbmDOF = self.dof - 6

    # ------------------------------------------------------------------------------------------
    def _hd(self, iH):
        return self.hydroData[iH - 1]

    def _hf(self, iH) -> SimpleNamespace:
        key = f"hf{iH}"
        if key not in self.hydroForce:
            self.hydroForce[key] = SimpleNamespace()
        return self.hydroForce[key]

    def nonHydroForcePre(self, rho):
        self.setMassMatrix(rho)

    def dragForcePre(self, rho):
        self.setMassMatrix(rho)
        hf = self._hf(1)
        qd = self.quadDrag if isinstance(self.quadDrag, dict) else self.quadDrag[0]
        drag = np.asarray(qd["drag"], float)
        if np.any(drag):
            hf.quadDrag = drag
        else:
            hf.quadDrag = np.diag(0.5 * rho * np.asarray(qd["cd"], float) * np.asarray(qd["area"], float))
        hf.linearDamping = np.asarray(self.linearDamping, float)
        self.dof = len(np.asarray(qd["drag"]))

    def hydroForcePre(self, waves, simu, iH: int = 1):
        """bodyClass.hydroForcePre. ``waves`` is a waveClass or list of them."""
        wavesList = waves if isinstance(waves, (list, tuple)) else [waves]
        wv = wavesList[0]
        w = wv.omega
        # pywecsim extension: a body-specific incident wave drives the excitation (the global wave
        # still sets the radiation treatment); see setIncidentWave
        ew = wv
        if self.incidentWave is not None:
            self.checkIncidentWave(wavesList)
            ew = self.incidentWave
        direction = ew.direction
        # Python-only wave-current interaction option: excitation coefficients at the intrinsic
        # frequency sigma (exact for Froude-Krylov on a uniform current; see wecsim.currents)
        w_exc = ew.omega
        if getattr(ew, "waveCurrentInteraction", False) and getattr(ew, "currentExcitation", "absolute") == "intrinsic":
            w_exc = ew.intrinsicOmega
        rho, g = simu.rho, simu.gravity
        B2B = simu.b2b
        hf = self._hf(iH)
        hd = self._hd(iH)
        if iH == self.variableHydro["hydroForceIndexInitial"]:
            self.setMassMatrix(rho)
        if self.gbmDOF and self.gbmDOF > 0:
            ld = np.asarray(self.linearDamping, float)
            new = np.zeros((self.dof, self.dof) + ld.shape[2:])
            new[:ld.shape[0], :ld.shape[1]] = ld
            self.linearDamping = new
            qds = self.quadDrag if isinstance(self.quadDrag, list) else [self.quadDrag]
            for qd in qds:
                d = np.asarray(qd["drag"], float)
                nd = np.zeros((self.dof, self.dof)); nd[:d.shape[0], :d.shape[1]] = d
                qd["drag"] = nd
                qd["cd"] = np.concatenate([np.ravel(qd["cd"]), np.zeros(self.dof - np.size(qd["cd"]))])
                qd["area"] = np.concatenate([np.ravel(qd["area"]), np.zeros(self.dof - np.size(qd["area"]))])
        Khs = np.asarray(self.hydroStiffness, float)
        Khs_i = Khs[:, :, iH - 1] if Khs.ndim == 3 else Khs
        if np.any(Khs_i):
            hf.linearHydroRestCoef = Khs_i
        else:
            k = np.asarray(hd.hydro_coeffs.linear_restoring_stiffness, float)
            hf.linearHydroRestCoef = k * rho * g
            hf.userDefinedFe = 0
        qds = self.quadDrag if isinstance(self.quadDrag, list) else [self.quadDrag]
        qd = qds[iH - 1]
        if np.any(np.asarray(qd["drag"])):
            hf.quadDrag = np.asarray(qd["drag"], float)
        else:
            hf.quadDrag = np.diag(0.5 * rho * np.asarray(qd["cd"], float) * np.asarray(qd["area"], float))
        ld = np.asarray(self.linearDamping, float)
        hf.linearDamping = ld[:, :, iH - 1] if ld.ndim == 3 else ld
        hf.volume = float(np.asarray(hd.properties.volume).ravel()[0])
        hf.centerBuoyancy = np.asarray(hd.properties.centerBuoyancy, float).ravel()
        hf.centerGravity = np.asarray(hd.properties.centerGravity, float).ravel()
        wtype = wv.type
        etype = ew.type
        if wtype not in ("noWave", "noWaveCIC", "regular", "regularCIC", "irregular", "spectrumImport",
                         "spectrumImportFullDir", "elevationImport"):
            raise ValueError(f"unknown wave type {wtype}")
        # excitation: from the body's incident wave (the global wave unless incidentWave is set)
        ref = self._incidentReferenceXY()
        if etype in ("noWave", "noWaveCIC"):
            self.noExcitation(iH)
        elif etype in ("regular", "regularCIC"):
            self.regExcitation(w_exc, direction, rho, g, iH)
        elif etype in ("irregular", "spectrumImport", "spectrumImportFullDir"):
            dirBins = None
            fds = getattr(ew, "fullDirectionalSpectrum", None)
            if fds is not None:
                dirBins = get(fds, "directions")
                if isinstance(dirBins, str) or (dirBins is not None and np.size(dirBins) == 0):
                    dirBins = None
            self.irrExcitation(w_exc, ew.bem["count"] if isinstance(ew.bem, dict) else ew.bem.count,
                               direction, rho, g, dirBins, iH)
        elif etype == "elevationImport":
            hf.userDefinedFe = np.zeros((len(ew.waveAmpTime[:, 1]), self.dof))
            self.userDefinedExcitation(ew.waveAmpTime, simu.dt, direction, rho, g, iH, reference=ref,
                                       waterDepth=ew.waterDepth, deepWater=ew.deepWater)
        else:
            raise ValueError(f"unknown wave type {etype}")
        if ref is not None and etype in ("regular", "regularCIC", "irregular", "spectrumImport"):
            self._shiftExcitationReference(hf.fExt, ew, ref)
        # radiation: set by the global wave type
        if wtype in ("noWave", "regular"):
            self.constAddedMassAndDamping(w, rho, B2B, iH)
        else:
            self.irfInfAddedMassAndDamping(simu.cicTime, simu.stateSpace, rho, B2B, iH)
        if self.gbmDOF and self.gbmDOF > 0:
            gbm = hd.gbm
            hf.gbm = SimpleNamespace()
            hf.gbm.stiffness = np.asarray(gbm.stiffness, float)
            hf.gbm.damping = np.asarray(gbm.damping, float)
            s0 = self.dofStart - 1
            hf.gbm.mass_ff = hf.fAddedMass[6:self.dof, s0 + 6:self.dofEnd] + np.asarray(gbm.mass, float)
            hf.fAddedMass[6:self.dof, s0 + 6:self.dofEnd] = 0
            hf.gbm.mass_ff_inv = np.linalg.inv(hf.gbm.mass_ff)
            n = self.gbmDOF
            Minv = hf.gbm.mass_ff_inv
            hf.gbm.state_space = SimpleNamespace(
                A=np.block([[np.zeros((n, n)), np.eye(n)], [-Minv @ hf.gbm.stiffness, -Minv @ hf.gbm.damping]]),
                B=np.eye(2 * n), C=np.eye(2 * n), D=np.zeros((2 * n, 2 * n)))
            self.flex = 1
            self.nonHydro = 0
        if self.QTFs >= 1:
            from ..core.qtf import qtf_excitation
            qtf_excitation(self, wavesList, iH)

    # ---------------------------------------------------------------- body-specific incident wave
    def setIncidentWave(self, wave, reference=None):
        """Drive this body's linear excitation with its own incident wave (pywecsim extension).

        ``wave`` is a :class:`~wecsim.waves.waveClass` (any type but ``spectrumImportFullDir``;
        ``elevationImport`` may be given an in-memory ``(n, 2)`` array as ``elevationFile``).
        Its elevation and phases are taken to be those of the incident wave at the horizontal
        point ``reference = (x, y)`` (global frame; ``None`` = the global origin, i.e. the wave
        object simply replaces the global one for this body).

        The BEM excitation coefficients ``X(omega, beta)`` are per unit incident amplitude *at
        the global origin*. For a wave defined at ``r`` they are re-referenced to that point,
        ``X_r = X exp(+i k (x cos(beta) + y sin(beta)))`` (WEC-Sim's ``eta = A cos(w t - k.x + phi)``),
        so a body fed the record of a uniform wave measured at ``r`` gets exactly the excitation
        it would get from that wave defined at the origin. For ``elevationImport`` the
        excitation impulse response is recomputed from the re-referenced coefficients
        (``wecsim.bemio.excitation_irf`` formula, same time and frequency grids as stored).

        Scope: the linear BEM excitation (and mean drift) only. The radiation treatment
        follows the global wave; the global wave still drives everything else (outputs,
        moorings, visualisation). Not supported with passive yaw, QTFs,
        nonlinear hydro, Morison elements, panel drag or full directional spectra. Each body needs
        its own wave object (it is set up on that body's BEM frequency grid). The interaction part of
        the BEM excitation (waves scattered by the other bodies) is re-scaled with this body's
        incident wave too: a local-plane-wave approximation, exact for a uniform wave.
        """
        self.incidentWave = wave
        self.incidentReference = None if reference is None else tuple(np.asarray(reference, float).ravel()[:2])
        return self

    def _incidentReferenceXY(self):
        if self.incidentWave is None or self.incidentReference is None:
            return None
        r = np.asarray(self.incidentReference, float).ravel()
        if r.size < 2:
            raise ValueError("body.incidentReference must be an (x, y) point")
        return float(r[0]), float(r[1])

    def checkIncidentWave(self, waves):
        """Validate ``incidentWave`` against the global wave and the body options."""
        wavesList = waves if isinstance(waves, (list, tuple)) else [waves]
        wv, ew = wavesList[0], self.incidentWave
        if not hasattr(ew, "type") or not hasattr(ew, "setup"):
            raise TypeError("body.incidentWave must be a waveClass")
        if ew.type == "spectrumImportFullDir" or wv.type == "spectrumImportFullDir":
            raise NotImplementedError("body-specific incident waves are not supported with full directional spectra")
        if wv.type in ("noWave", "regular"):
            # constant (frequency-domain) radiation coefficients at the global wave frequency
            if ew.type != "regular" or wv.type != "regular" or \
                    not np.isclose(float(np.atleast_1d(ew.omega)[0]), float(np.atleast_1d(wv.omega)[0])):
                raise ValueError("with a 'regular' (or 'noWave') global wave, body.incidentWave must be a "
                                 "'regular' wave of the same frequency (use the *CIC types otherwise)")
        elif ew.type == "regular":
            raise ValueError("body.incidentWave of type 'regular' needs a 'regular' global wave; use 'regularCIC'")
        if int(self.yaw.get("option", 0)) == 1:
            raise NotImplementedError("body-specific incident waves are not supported with passive yaw")
        if self.QTFs:
            raise NotImplementedError("body-specific incident waves are not supported with QTFs")
        if self.nonlinearHydro:
            raise NotImplementedError("body-specific incident waves are not supported with nonlinear hydro")
        if int(np.asarray(self.morisonElement.get("option", 0)).ravel()[0]):
            raise NotImplementedError("body-specific incident waves are not supported with Morison elements")
        if self.panelDrag:
            raise NotImplementedError("body-specific incident waves are not supported with panel drag "
                                      "(it would use the global wave kinematics)")

    @staticmethod
    def _referencePhase(k, direction_deg, ref):
        """``k (x cos(beta) + y sin(beta))``, broadcast as ``(ndir, nk)``."""
        beta = np.deg2rad(np.atleast_1d(np.asarray(direction_deg, float)).ravel())
        k = np.atleast_1d(np.asarray(k, float)).ravel()
        return k[None, :] * (ref[0] * np.cos(beta)[:, None] + ref[1] * np.sin(beta)[:, None])

    def _shiftExcitationReference(self, fExt, ew, ref):
        """Re-reference the excitation coefficients (regular / irregular) to the point ``ref``."""
        re = np.asarray(fExt.re, float)
        im = np.asarray(fExt.im, float)
        ph = self._referencePhase(ew.wavenumber, ew.direction, ref)        # (ndir, nw)
        if re.ndim == 1:                                                    # regular: (dof,)
            ph = ph[0, 0]
        else:                                                               # (ndir, nw, dof)
            if ph.shape[0] != re.shape[0]:
                ph = np.broadcast_to(ph[:1], re.shape[:2])
            ph = ph[:, :, None]
        c, s = np.cos(ph), np.sin(ph)
        fExt.re, fExt.im = re * c - im * s, re * s + im * c

    def _shiftedExcitationIRF(self, iH, ref, direction, rho, g, waterDepth, deepWater):
        """Excitation IRF (dof, ndir_bem, nt) of the coefficients re-referenced to ``ref``,
        recomputed with the ``excitation_irf`` formula on the stored time grid (and frequency
        grid if stored, else BEMIO's default 1001 points over the BEM range).  ``ref = (0, 0)``
        reproduces the stored IRF."""
        from ..bemio._util import interp1_linear
        from ..bemio.wavenumber import calc_wave_number
        hd = self._hd(iH)
        ex = hd.hydro_coeffs.excitation
        irf = ex.impulse_response_fun
        t = np.asarray(irf.t, float).ravel()
        bw = np.asarray(hd.simulation_parameters.w, float).ravel()
        wg = get(irf, "w", None)
        wg = np.linspace(bw.min(), bw.max(), 1001) if wg is None or np.size(wg) == 0 else np.asarray(wg, float).ravel()
        # re-reference at the BEM frequencies, then interpolate: the re-referenced coefficients are
        # smooth in omega, whereas X itself rotates by k.r between BEM frequencies (interpolating it
        # linearly, as the stored IRF of an offset body does, loses ~(dk.r)^2/8 of amplitude)
        k = calc_wave_number(bw, waterDepth, g, deepWater)
        ph = self._referencePhase(k, np.atleast_1d(direction)[0], ref)[0]     # (nf,)
        c, s = np.cos(ph), np.sin(ph)
        re0, im0 = np.asarray(ex.re, float), np.asarray(ex.im, float)          # (dof, ndir, nf)
        re = interp1_linear(bw, re0 * c - im0 * s, wg)                        # (dof, ndir, nw)
        im = interp1_linear(bw, re0 * s + im0 * c, wg)
        C = np.cos(wg[None, :] * t[:, None])
        S = np.sin(wg[None, :] * t[:, None])
        dw = np.diff(wg)
        K = np.zeros(re.shape[:2] + (t.size,))
        for i in range(re.shape[0]):
            for j in range(re.shape[1]):
                Y = re[i, j][None, :] * C - im[i, j][None, :] * S
                K[i, j, :] = (1 / np.pi) * (((Y[:, :-1] + Y[:, 1:]) @ dw) / 2.0)
        return K * rho * g

    # ---------------------------------------------------------------- excitation preprocessing
    def noExcitation(self, iH):
        hf = self._hf(iH)
        hf.fExt = SimpleNamespace(re=np.zeros(self.dof), im=np.zeros(self.dof), md=np.zeros(self.dof))

    def _exc_arrays(self, iH, rho, g):
        hd = self._hd(iH)
        ex = hd.hydro_coeffs.excitation
        re = np.asarray(ex.re, float) * rho * g
        im = np.asarray(ex.im, float) * rho * g
        md = get(hd.hydro_coeffs, "mean_drift", None)
        md = np.zeros_like(re) if md is None else np.asarray(md, float) * rho * g
        if md.shape != re.shape:
            md = np.zeros_like(re)
        return re, im, md

    def regExcitation(self, w, direction, rho, g, iH):
        hf = self._hf(iH)
        hd = self._hd(iH)
        re, im, md = self._exc_arrays(iH, rho, g)
        sp = hd.simulation_parameters
        bw = np.asarray(sp.w, float).ravel()
        bdir = np.atleast_1d(np.asarray(sp.direction, float).ravel())
        nDOF = self.dof
        hf.fExt = SimpleNamespace(re=np.zeros(nDOF), im=np.zeros(nDOF), md=np.zeros(nDOF))
        direction = np.atleast_1d(direction)
        for ii in range(nDOF):
            if bdir.size > 1:
                hf.fExt.re[ii] = _interp2_linear(bw, bdir, re[ii], w, direction[0])
                hf.fExt.im[ii] = _interp2_linear(bw, bdir, im[ii], w, direction[0])
                hf.fExt.md[ii] = _interp2_linear(bw, bdir, md[ii], w, direction[0])
            elif bdir[0] == direction[0]:
                hf.fExt.re[ii] = _spline(bw, re[ii, 0, :], w)
                hf.fExt.im[ii] = _spline(bw, im[ii, 0, :], w)
                hf.fExt.md[ii] = _spline(bw, md[ii, 0, :], w)
        if self.yaw["option"] == 1:
            self._yaw_tables(iH, rho, g, np.atleast_1d(w), method="linear")

    def irrExcitation(self, wv, bemCount, direction, rho, g, dirBins, iH):
        hf = self._hf(iH)
        hd = self._hd(iH)
        re, im, md = self._exc_arrays(iH, rho, g)
        sp = hd.simulation_parameters
        bw = np.asarray(sp.w, float).ravel()
        bdir = np.atleast_1d(np.asarray(sp.direction, float).ravel())
        wv = np.asarray(wv, float).ravel()
        direction = np.atleast_1d(np.asarray(direction, float))
        nDOF = self.dof
        nW = len(wv)
        if dirBins is not None:
            dirBins = np.asarray(dirBins, float)
            nd = dirBins.shape[1] if dirBins.ndim == 2 else len(dirBins)
        else:
            nd = len(direction)
        hf.fExt = SimpleNamespace(re=np.zeros((nd, nW, nDOF)), im=np.zeros((nd, nW, nDOF)),
                                  md=np.zeros((nd, nW, nDOF)))
        for ii in range(nDOF):
            if bdir.size > 1:
                W, D = np.meshgrid(wv, direction)
                hf.fExt.re[:, :, ii] = _interp2_linear(bw, bdir, re[ii], W, D)
                hf.fExt.im[:, :, ii] = _interp2_linear(bw, bdir, im[ii], W, D)
                hf.fExt.md[:, :, ii] = _interp2_linear(bw, bdir, md[ii], W, D)
            elif dirBins is not None:
                raise NotImplementedError("full directional spectra require multi-direction BEM data")
            elif bdir[0] == direction[0] or direction.size == 1:
                hf.fExt.re[:, :, ii] = _spline(bw, re[ii, 0, :], wv)[None, :]
                hf.fExt.im[:, :, ii] = _spline(bw, im[ii, 0, :], wv)[None, :]
                hf.fExt.md[:, :, ii] = _spline(bw, md[ii, 0, :], wv)[None, :]
        if self.yaw["option"] == 1 or dirBins is not None:
            self._yaw_tables(iH, rho, g, wv, method="cubic")

    def _yaw_tables(self, iH, rho, g, wq, method="linear"):
        """Tables for passive-yaw / full-directional interpolation (interpn over dof,dir,w)."""
        hf = self._hf(iH)
        hd = self._hd(iH)
        re, im, md = self._exc_arrays(iH, rho, g)
        bdir = np.atleast_1d(np.asarray(hd.simulation_parameters.direction, float).ravel())
        bw = np.asarray(hd.simulation_parameters.w, float).ravel()
        wrapped = _wrap180(bdir)
        # make span -180..180
        if wrapped.min() > -180:
            if wrapped.max() < 180:
                raise ValueError("BEM directions need to include -180 or 180 degrees when using passive yaw "
                                 "or full directional spectra to avoid extrapolation.")
            idx = np.where(wrapped == 180)[0]
            wrapped = np.concatenate([[-180.0], wrapped]); re = np.concatenate([re[:, idx], re], 1)
            im = np.concatenate([im[:, idx], im], 1); md = np.concatenate([md[:, idx], md], 1)
        if wrapped.max() < 180:
            idx = np.where(wrapped == -180)[0]
            wrapped = np.concatenate([wrapped, [180.0]]); re = np.concatenate([re, re[:, idx]], 1)
            im = np.concatenate([im, im[:, idx]], 1); md = np.concatenate([md, md[:, idx]], 1)
        order = np.argsort(wrapped, kind="stable")
        hf.wrappedDirection = wrapped[order]
        m = "linear" if method == "linear" else "cubic"
        # interpolate onto the wave frequencies along w (exact on the BEM direction grid)
        def onto_w(arr):
            arr = arr[:, order, :]
            if m == "linear":
                return interp1d(bw, arr, axis=2, bounds_error=False, fill_value=np.nan)(wq)
            return CubicSpline(bw, arr, axis=2, bc_type="not-a-knot")(wq)
        hf.fExt.fEHRE = onto_w(re)
        hf.fExt.fEHIM = onto_w(im)
        hf.fExt.fEHMD = onto_w(md)

    def userDefinedExcitation(self, waveAmpTime, dt, direction, rho, g, iH, reference=None, waterDepth=None,
                              deepWater=0):
        hf = self._hf(iH)
        hd = self._hd(iH)
        irf = hd.hydro_coeffs.excitation.impulse_response_fun
        if reference is None:
            kf = np.asarray(irf.f, float) * rho * g
        else:   # body-specific incident record defined at ``reference`` (setIncidentWave)
            if waterDepth is None:
                waterDepth = float(np.asarray(hd.simulation_parameters.waterDepth).ravel()[0])
            kf = self._shiftedExcitationIRF(iH, reference, direction, rho, g, waterDepth, deepWater)
        kt = np.asarray(irf.t, float).ravel()
        n = int(np.floor((kt.max() - kt.min()) / dt + 1e-9))
        t = kt.min() + dt * np.arange(n + 1)
        bdir = np.atleast_1d(np.asarray(hd.simulation_parameters.direction, float).ravel())
        direction = np.atleast_1d(direction)
        eta = np.asarray(waveAmpTime, float)[:, 1]
        for ii in range(self.dof):
            if bdir.size > 1:
                T, D = np.meshgrid(t, direction[:1])
                kern = _interp2_linear(kt, bdir, kf[ii], T, D).ravel()
            elif np.isclose(bdir[0], direction[0], rtol=0, atol=1e-9):    # h5 round-off
                kern = np.interp(t, kt, kf[ii, 0, :])
            else:
                raise ValueError("Default wave direction different from hydro database value.")
            hf.excitationIRF = kern
            full = np.convolve(eta, kern) * dt
            # MATLAB conv(...,'same'): central part, size of first argument
            start = (len(kern) - 1) // 2 + ((len(kern) - 1) % 2)
            start = len(kern) // 2
            hf.userDefinedFe[:, ii] = full[start:start + len(eta)]
        hf.fExt = SimpleNamespace(re=np.zeros(self.dof), im=np.zeros(self.dof), md=np.zeros(self.dof))

    # ------------------------------------------------------------- radiation preprocessing
    def constAddedMassAndDamping(self, w, rho, B2B, iH):
        hf = self._hf(iH)
        hd = self._hd(iH)
        bw = np.asarray(hd.simulation_parameters.w, float).ravel()
        am = np.asarray(hd.hydro_coeffs.added_mass.all, float) * rho
        rd = np.asarray(hd.hydro_coeffs.radiation_damping.all, float) * rho * bw[None, None, :]
        if B2B == 1:
            cols = slice(0, self.b2bDOF)
            nr = 6
        else:
            cols = slice(self.dofStart - 1, self.dofStart - 1 + self.dof)
            nr = self.dof
        hf.fAddedMass = _spline(bw, am[:nr, cols, :], w)
        hf.fDamping = _spline(bw, rd[:nr, cols, :], w)
        hf.totDOF = np.zeros_like(hf.fAddedMass)

    def irfInfAddedMassAndDamping(self, cicTime, stateSpace, rho, B2B, iH):
        hf = self._hf(iH)
        hd = self._hd(iH)
        nDOF = self.dof
        LDOF = self.total * 6 if B2B == 1 else self.dof
        ainf = np.asarray(hd.hydro_coeffs.added_mass.inf_freq, float)
        if B2B == 1:
            hf.fAddedMass = ainf * rho
            cols = slice(0, LDOF)
        else:
            cols = slice(self.dofStart - 1, self.dofEnd)
            hf.fAddedMass = ainf[:, cols] * rho
        hf.fDamping = np.zeros((nDOF, LDOF))
        irf = hd.hydro_coeffs.radiation_damping.impulse_response_fun
        irfk = np.asarray(irf.K, float) * rho
        irft = np.asarray(irf.t, float).ravel()
        # irkb: [nt, nDOF, LDOF]
        K = irfk[:nDOF, cols, :]
        hf.irkb = np.moveaxis(_spline(irft, K, np.asarray(cicTime, float)), -1, 0)
        if self.variableHydro["option"] == 1:
            pass  # surfaces assembled by the solver from all hf structures
        if stateSpace == 1:
            ss = hd.hydro_coeffs.radiation_damping.state_space
            A_all = np.asarray(ss.A.all, float); B_all = np.asarray(ss.B.all, float)
            C_all = np.asarray(ss.C.all, float); it = np.asarray(ss.it).astype(int)
            if B_all.ndim == 3:   # MATLAB drops the trailing singleton dimension
                B_all = B_all[..., None]
            if C_all.ndim == 3:
                C_all = C_all[:, :, None, :]
            col_ids = range(LDOF) if B2B == 1 else range(self.dofStart - 1, self.dofEnd)
            blocksA, Bcols, Crows = [], [], []
            for ii in range(nDOF):
                for jInd, jj in enumerate(col_ids):
                    n = int(it[ii, jj])
                    if n <= 0:
                        continue
                    blocksA.append(A_all[ii, jj, :n, :n])
                    Bcols.append((jInd, B_all[ii, jj, :n, 0]))
                    Crows.append((ii, C_all[ii, jj, 0, :n]))
            ntot = sum(b.shape[0] for b in blocksA)
            Af = np.zeros((ntot, ntot)); Bf = np.zeros((ntot, LDOF)); Cf = np.zeros((nDOF, ntot))
            k = 0
            for Ab, (jInd, bcol), (ii, crow) in zip(blocksA, Bcols, Crows):
                n = Ab.shape[0]
                Af[k:k + n, k:k + n] = Ab
                Bf[k:k + n, jInd] = bcol
                Cf[ii, k:k + n] = crow
                k += n
            hf.ssRadf = SimpleNamespace(A=Af, B=Bf, C=Cf * rho, D=np.zeros((nDOF, LDOF)))

    # ------------------------------------------------------------------- mass properties
    def setMassMatrix(self, rho):
        if isinstance(self.mass, str) and self.mass == "equilibrium":
            self.massCalcMethod = "equilibrium"
            if self.nonHydro == 0 and self.nonlinearHydro == 0:
                hd = self._hd(self.variableHydro["hydroForceIndexInitial"])
                self.mass = float(np.asarray(hd.properties.volume).ravel()[0]) * rho
            elif self.nonHydro == 0 and self.nonlinearHydro != 0:
                cg = np.asarray(self.hydroData[0].properties.centerGravity, float).ravel()
                z = self.geometry.center[:, 2] + cg[2]
                z = np.minimum(z, 0)
                area = self.geometry.area
                av = area[:, None] * -self.geometry.norm
                tmp = rho * z[:, None] * -av
                self.mass = float(np.sum(tmp[:, 2]))
            else:
                self.mass = self.volume * rho
        else:
            self.massCalcMethod = "user"

    def adjustMassMatrix(self, B2B, rho):
        """Merge (part of) the added-mass diagonal into the body mass (WEC-Sim algebraic-loop trick)."""
        iBod = self.number
        for key, hf in self.hydroForce.items():
            hf.storage = SimpleNamespace(fAddedMass=hf.fAddedMass.copy())
        for iH in range(1, len(self.hydroData) + 1):
            hf = self._hf(iH)
            c0 = 6 * (iBod - 1) if B2B == 1 else 0
            FA = hf.fAddedMass
            adjF = np.array([FA[i, c0 + i] for i in range(6)])
            adjMass = np.sum(adjF[:3]) * self.adjMassFactor
            adjIP = np.array([FA[3, c0 + 4], FA[3, c0 + 5], FA[4, c0 + 5]])
            vh = self.variableHydro
            if vh["mass"] is not None:
                hf.mass = vh["mass"][iH - 1]
                hf.adjustedMass = hf.mass + adjMass
                hf.adjustedInertia = np.asarray(vh["inertia"], float)[iH - 1] + adjF[3:6]
                ip = vh["inertiaProducts"] if vh["inertiaProducts"] is not None else np.zeros(3)
                hf.adjustedInertiaProducts = np.asarray(ip, float) + adjIP
            elif self.massCalcMethod == "equilibrium" and vh["inertia"] is not None:
                vol = float(np.asarray(self._hd(iH).properties.volume).ravel()[0])
                hf.mass = vol * rho
                hf.adjustedMass = hf.mass + adjMass
                hf.adjustedInertia = np.asarray(vh["inertia"], float)[iH - 1] + adjF[3:6]
                ip = vh["inertiaProducts"] if vh["inertiaProducts"] is not None else np.zeros(3)
                hf.adjustedInertiaProducts = np.asarray(ip, float) + adjIP
            else:
                hf.mass = self.mass
                hf.adjustedMass = self.mass + adjMass
                hf.adjustedInertia = np.asarray(self.inertia, float) + adjF[3:6]
                hf.adjustedInertiaProducts = np.asarray(self.inertiaProducts, float) + adjIP
            for i in range(3):
                FA[i, c0 + i] -= adjMass
            for i in range(3, 6):
                FA[i, c0 + i] -= adjF[i]
            FA[3, c0 + 4] -= adjIP[0]; FA[3, c0 + 5] -= adjIP[1]; FA[4, c0 + 5] -= adjIP[2]
            FA[4, c0 + 3] -= adjIP[0]; FA[5, c0 + 3] -= adjIP[1]; FA[5, c0 + 4] -= adjIP[2]

    def restoreMassMatrix(self):
        for hf in self.hydroForce.values():
            cur = hf.fAddedMass
            hf.fAddedMass = hf.storage.fAddedMass
            hf.storage = SimpleNamespace(hydroForce_fAddedMass=cur)

    def setInitDisp(self, relCoord, axisAngleList, addLinDisp):
        """bodyClass.setInitDisp: initial displacement for rotations about a common point.

        relCoord = cg - x_rot ; axisAngleList rows [nx ny nz angle(rad)] applied in order."""
        from ..core.rotations import axis_angle_to_rotmat, rotmat_to_axis_angle
        rotMat = np.eye(3)
        for row in np.atleast_2d(np.asarray(axisAngleList, float)):
            rotMat = axis_angle_to_rotmat(row[:3], row[3]) @ rotMat
        netAxis, netAngle = rotmat_to_axis_angle(rotMat)
        relCoord = np.asarray(relCoord, float).ravel()
        self.initial["displacement"] = relCoord @ rotMat.T - relCoord + np.asarray(addLinDisp, float).ravel()
        self.initial["axis"] = np.asarray(netAxis, float)
        self.initial["angle"] = float(netAngle)

    def inertia_matrix(self):
        """3x3 inertia tensor from [Ixx Iyy Izz] and products [Ixy Ixz Iyz]."""
        Ixx, Iyy, Izz = np.asarray(self.inertia, float)
        Ixy, Ixz, Iyz = np.asarray(self.inertiaProducts, float)
        return np.array([[Ixx, Ixy, Ixz], [Ixy, Iyy, Iyz], [Ixz, Iyz, Izz]])

    def listInfo(self):
        print(f"\n\t***** Body Number {self.number}, Name: {self.name} *****")
        if self.mass is not None and not isinstance(self.mass, str):
            print(f"\tBody Mass                        (kg) = {self.mass:.6g}")
        if self.volume is not None:
            print(f"\tBody Volume                     (m^3) = {self.volume:.6g}")

    # ------------------------------------------------------------------- geometry
    def importBodyGeometry(self, domainSize=200):
        from ..io.stl import read_stl
        if self.geometryFile in (None, "", "NONE"):
            raise ValueError(f"body {self.name}: geometryFile required for nonlinear hydro / visualization")
        V, F = read_stl(self.geometryFile)
        self.geometry.vertex = V
        self.geometry.face = F
        self.geometry.numVertex = len(V)
        self.geometry.numFace = len(F)
        self.triArea()
        self.triCenter()

    def triArea(self):
        V, F = self.geometry.vertex, self.geometry.face
        a = V[F[:, 1]] - V[F[:, 0]]
        b = V[F[:, 2]] - V[F[:, 0]]
        c = np.cross(a, b)
        n = np.linalg.norm(c, axis=1)
        self.geometry.area = 0.5 * n
        with np.errstate(invalid="ignore", divide="ignore"):
            self.geometry.norm = np.where(n[:, None] > 0, c / n[:, None], 0.0)

    def triCenter(self):
        V, F = self.geometry.vertex, self.geometry.face
        self.geometry.center = V[F].mean(axis=1)

    def copy(self):
        return copy.deepcopy(self)
