"""Hydrodynamic force components of the WEC-Sim body block (linear hydro).

Each component mirrors a subsystem of ``WECSim_Lib_Body_Elements/Rigid Body``. Inputs are the
body displacement ``X`` (6, from the initial/equilibrium position) and velocity ``V`` (6, world
frame, rotations as small angles), outputs are 6-vectors in the world frame acting at the CG.
"""
from __future__ import annotations

import numpy as np
from scipy.interpolate import PchipInterpolator


def ramp(t, rampTime):
    """WEC-Sim ramp: 0.5(1+cos(pi + pi t/tr)) for t<tr, else 1."""
    if rampTime <= 0:
        return 1.0
    if t >= rampTime:
        return 1.0
    return 0.5 * (1.0 + np.cos(np.pi + np.pi * t / rampTime))


# ------------------------------------------------------------------------------------------
# Excitation
# ------------------------------------------------------------------------------------------
class Excitation:
    """Wave excitation (+ mean drift) for one body; evaluated at arbitrary t."""

    def __init__(self, body, waves_list, simu, iH=1):
        hf = body._hf(iH)
        self.waves_list = waves_list
        wv = waves_list[0]
        self.type = wv.type
        self.rampTime = simu.rampTime
        self.dof = body.dof
        self.meanDrift = body.meanDrift
        fe = hf.fExt
        if self.type in ("regular", "regularCIC"):
            self.A = wv.amplitude
            self.w = float(np.atleast_1d(wv.omega)[0])
            self.re = np.asarray(fe.re, float)
            self.im = np.asarray(fe.im, float)
            self.md = np.asarray(fe.md, float)
        elif self.type in ("irregular", "spectrumImport", "spectrumImportFullDir"):
            # Sum over all wave objects (multiple spectra); WEC-Sim builds the same sum
            self.comps = []
            for wvi in waves_list:
                A = np.asarray(wvi.amplitude, float).ravel()       # 2*S(w)
                w = np.asarray(wvi.omega, float).ravel()
                dw = np.asarray(wvi.dOmega, float).ravel() if np.size(wvi.dOmega) > 1 else \
                    np.full_like(w, float(np.asarray(wvi.dOmega).ravel()[0]))
                phase = np.asarray(wvi.phase, float)
                if phase.ndim == 1:
                    phase = phase[:, None]
                spread = np.atleast_1d(np.asarray(wvi.spread, float))
                re = np.asarray(fe.re, float)  # (ndir, nw, dof)
                im = np.asarray(fe.im, float)
                md = np.asarray(fe.md, float)
                # amplitude per (dir, freq)
                C1 = np.sqrt(A[None, :] * spread[:, None] * dw[None, :])  # (ndir, nw)
                C0 = A[None, :] * spread[:, None] * dw[None, :]
                self.comps.append(dict(w=w, phase=phase.T, C1=C1, C0=C0, re=re, im=im, md=md))
        elif self.type == "elevationImport":
            self.userFe = np.asarray(hf.userDefinedFe, float)
            self.tvec = np.asarray(wv.waveAmpTime[:, 0], float)
        else:
            self.type = "noWave"

    def __call__(self, t):
        r = ramp(t, self.rampTime)
        if self.type in ("regular", "regularCIC"):
            ph = self.w * t
            F = r * self.A * (self.re * np.cos(ph) - self.im * np.sin(ph))
            if self.meanDrift:
                F = F + r * self.A ** 2 * self.md
            return F
        if self.type in ("irregular", "spectrumImport", "spectrumImportFullDir"):
            F = np.zeros(self.dof)
            for c in self.comps:
                ph = c["w"][None, :] * t + c["phase"]           # (ndir, nw)
                cs, sn = np.cos(ph), np.sin(ph)
                F += np.einsum("dw,dwk->k", c["C1"] * cs, c["re"]) - np.einsum("dw,dwk->k", c["C1"] * sn, c["im"])
                if self.meanDrift:
                    F += np.einsum("dw,dwk->k", c["C0"], c["md"])
            return r * F
        if self.type == "elevationImport":
            # interpolate the precomputed convolution of elevation with excitation IRF
            return np.array([np.interp(t, self.tvec, self.userFe[:, k]) for k in range(self.dof)])
        return np.zeros(self.dof)


# ------------------------------------------------------------------------------------------
# Radiation memory
# ------------------------------------------------------------------------------------------
class ConvolutionRadiation:
    """Radiation memory via WEC-Sim's convolution integral.

    Mirrors ``convolutionIntegralInterp.m`` (discrete block at ``cicDt``: shift the velocity
    history, F = trapz(cicTime, sum_j K_ij v_j)) and ``extrapFrad.m`` (continuous-time force =
    ``interp1(timeHistory, FradHistory, t, 'pchip', 'extrap')`` through the last 3 samples).
    """

    def __init__(self, irkb, cicTime, nvel):
        self.irkb = np.asarray(irkb, float)           # [nt, nDOF, LDOF]
        self.cicTime = np.asarray(cicTime, float)
        nt = len(cicTime)
        self.dtc = cicTime[1] - cicTime[0] if nt > 1 else 1.0
        self.hist = np.zeros((nt, nvel))
        # trapz weights (uniform grid) folded into the kernel
        w = np.full(nt, self.dtc)
        w[0] = w[-1] = 0.5 * self.dtc
        self.wK = self.irkb * w[:, None, None]
        ndof = self.irkb.shape[1]
        self.tH = np.array([-1.0, -2.0, -3.0]) * self.dtc   # newest first, as in MATLAB
        self.FH = np.zeros((3, ndof))
        self._interp = None
        self._last_t = None

    def major_update(self, t, vel):
        if self._last_t is not None and t <= self._last_t + 1e-12:
            return
        self._last_t = t
        self.hist = np.roll(self.hist, 1, axis=0)
        self.hist[0] = vel
        F = np.einsum("tij,tj->i", self.wK, self.hist)
        self.tH = np.roll(self.tH, 1); self.tH[0] = t
        self.FH = np.roll(self.FH, 1, axis=0); self.FH[0] = F
        self._interp = PchipInterpolator(self.tH[::-1], self.FH[::-1], axis=0, extrapolate=True)

    def force(self, t):
        if self._interp is None:
            return np.zeros(self.FH.shape[1])
        return self._interp(t)


class StateSpaceRadiation:
    """Radiation memory via state-space realization: xr' = A xr + B v ; F = C xr + D v."""

    def __init__(self, A, B, C, D):
        self.A, self.B, self.C, self.D = (np.asarray(m, float) for m in (A, B, C, D))
        self.n = self.A.shape[0]

    def deriv(self, xr, vel):
        return self.A @ xr + self.B @ vel

    def force(self, xr, vel):
        return self.C @ xr + self.D @ vel
