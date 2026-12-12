"""Hydrodynamic force components of the WEC-Sim body block (linear hydro).

Each component mirrors a subsystem of ``WECSim_Lib_Body_Elements/Rigid Body``. Inputs are the
body displacement ``X`` (6, from the initial/equilibrium position) and velocity ``V`` (6, world
frame, rotations as small angles), outputs are 6-vectors in the world frame acting at the CG.
"""
from __future__ import annotations

import numpy as np
from scipy.interpolate import PchipInterpolator  # noqa: F401  (reference implementation)


def _edge_slope(h0, h1, m0, m1):
    d = ((2 * h0 + h1) * m0 - h0 * m1) / (h0 + h1)
    d = np.where(np.sign(d) != np.sign(m0), 0.0, d)
    return np.where((np.sign(m0) != np.sign(m1)) & (np.abs(d) > np.abs(3 * m0)), 3 * m0, d)


class _Pchip3:
    """Closed-form PCHIP through 3 points with extrapolation (== MATLAB interp1 'pchip','extrap'
    and scipy PchipInterpolator, Fritsch-Carlson slopes, non-centered 3-point end formulae)."""

    __slots__ = ("x", "y", "d", "h")

    def __init__(self, x, y):
        x = np.asarray(x, float); y = np.asarray(y, float)
        h = np.diff(x)
        m = (y[1:] - y[:-1]) / h[:, None]
        w1 = 2 * h[1] + h[0]; w2 = h[1] + 2 * h[0]
        with np.errstate(divide="ignore", invalid="ignore"):
            dmid = (w1 + w2) / (w1 / m[0] + w2 / m[1])
        dmid = np.where((np.sign(m[0]) != np.sign(m[1])) | (m[0] == 0) | (m[1] == 0), 0.0, dmid)
        d0 = _edge_slope(h[0], h[1], m[0], m[1])
        d2 = _edge_slope(h[1], h[0], m[1], m[0])
        self.x, self.y, self.h = x, y, h
        self.d = np.stack([d0, dmid, d2])

    def __call__(self, t):
        k = 0 if t <= self.x[1] else 1
        h = self.h[k]
        s = (t - self.x[k]) / h
        y0, y1, d0, d1 = self.y[k], self.y[k + 1], self.d[k], self.d[k + 1]
        h00 = (1 + 2 * s) * (1 - s) ** 2; h10 = s * (1 - s) ** 2
        h01 = s * s * (3 - 2 * s); h11 = s * s * (s - 1)
        return h00 * y0 + h10 * h * d0 + h01 * y1 + h11 * h * d1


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
        # body.largeXYDisplacement (calcDispPhase.m): extra phase -k (x cos(b) + y sin(b)) with
        # x = disp - body.centerGravity (Simulink constant), per frequency and direction
        self.dispPhase = int(np.asarray(body.largeXYDisplacement.get("option", 0)).ravel()[0]) == 1
        self.cg = np.asarray(body.centerGravity, float).ravel()
        fe = hf.fExt
        if self.type in ("regular", "regularCIC"):
            self.A = wv.amplitude
            self.w = float(np.atleast_1d(wv.omega)[0])
            self.re = np.asarray(fe.re, float)
            self.im = np.asarray(fe.im, float)
            self.md = np.asarray(fe.md, float)
            self.k = float(np.atleast_1d(wv.wavenumber)[0]) if wv.wavenumber is not None else 0.0
            self.beta = np.deg2rad(float(np.atleast_1d(wv.direction)[0]))
        elif self.type == "spectrumImportFullDir":
            self.type = "fullDir"   # irregExcFullDirF: see core.advanced.FullDirExcitationPlugin
        elif self.type in ("irregular", "spectrumImport"):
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
                k = np.asarray(wvi.wavenumber, float).ravel() if wvi.wavenumber is not None else np.zeros_like(w)
                beta = np.deg2rad(np.atleast_1d(np.asarray(wvi.direction, float)).ravel())
                self.comps.append(dict(w=w, phase=phase.T, C1=C1, C0=C0, re=re, im=im, md=md, k=k, beta=beta))
        elif self.type == "elevationImport":
            self.userFe = np.asarray(hf.userDefinedFe, float)
            self.tvec = np.asarray(wv.waveAmpTime[:, 0], float)
        else:
            self.type = "noWave"

    def __call__(self, t, disp=None):
        r = ramp(t, self.rampTime)
        use_dp = self.dispPhase and disp is not None
        if use_dp:
            xc = disp[0] - self.cg[0]
            yc = disp[1] - self.cg[1]
        if self.type in ("regular", "regularCIC"):
            ph = self.w * t
            if use_dp:
                ph = ph - self.k * (xc * np.cos(self.beta) + yc * np.sin(self.beta))
            F = r * self.A * (self.re * np.cos(ph) - self.im * np.sin(ph))
            if self.meanDrift:
                F = F + r * self.A ** 2 * self.md
            return F
        if self.type in ("irregular", "spectrumImport"):
            F = np.zeros(self.dof)
            for c in self.comps:
                ph = c["w"][None, :] * t + c["phase"]           # (ndir, nw)
                if use_dp:
                    ph = ph - c["k"][None, :] * (xc * np.cos(c["beta"])[:, None] + yc * np.sin(c["beta"])[:, None])
                cs, sn = np.cos(ph), np.sin(ph)
                F += np.einsum("dw,dwk->k", c["C1"] * cs, c["re"]) - np.einsum("dw,dwk->k", c["C1"] * sn, c["im"])
                if self.meanDrift:
                    F += np.einsum("dw,dwk->k", c["C0"], c["md"])
            return r * F
        if self.type == "elevationImport":
            # From Workspace [waveAmpTime(:,1), userDefinedFe] (linear interpolation), then the
            # excitation ramp R(t) is applied *again* (waveAmpTime is already ramped; spec 2.3.5)
            return r * np.array([np.interp(t, self.tvec, self.userFe[:, k]) for k in range(self.dof)])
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

    def __init__(self, irkb, cicTime, nvel, extrapolation="pchip"):
        #: 'pchip' (extrapFrad.m, WEC-Sim >= 6.x) or 'zoh' (discrete output held over RK stages,
        #: as in older WEC-Sim libraries -- reproduces e.g. Passive_Yaw/IrrYaw_org.mat)
        self.extrapolation = extrapolation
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
        self._interp = _Pchip3(self.tH[::-1], self.FH[::-1])

    def force(self, t):
        if self._interp is None:
            return np.zeros(self.FH.shape[1])
        if self.extrapolation == "zoh":
            return self.FH[0].copy()
        return self._interp(t)


class ConvolutionSurface(ConvolutionRadiation):
    """``convolutionIntegralSurface.m`` (variable hydro): every velocity-history row remembers the
    hydroForceIndex that was active when it was stored, and is convolved with that kernel."""

    def __init__(self, irkbs, cicTime, nvel, idx0, extrapolation="pchip"):
        super().__init__(irkbs[idx0 - 1], cicTime, nvel, extrapolation)
        nt = len(cicTime)
        w = np.full(nt, self.dtc)
        w[0] = w[-1] = 0.5 * self.dtc
        self.wKs = [np.asarray(k, float) * w[:, None, None] for k in irkbs]
        self.idx_hist = np.full(nt, idx0, int)          # 1-based, initialised with the initial index

    def major_update(self, t, vel, idx=None):
        if self._last_t is not None and t <= self._last_t + 1e-12:
            return
        self._last_t = t
        self.hist = np.roll(self.hist, 1, axis=0)
        self.hist[0] = vel
        self.idx_hist = np.roll(self.idx_hist, 1)
        self.idx_hist[0] = self.idx_hist[1] if idx is None else idx
        F = np.zeros(self.FH.shape[1])
        for k in np.unique(self.idx_hist):
            rows = self.idx_hist == k
            F += np.einsum("tij,tj->i", self.wKs[k - 1][rows], self.hist[rows])
        self.tH = np.roll(self.tH, 1); self.tH[0] = t
        self.FH = np.roll(self.FH, 1, axis=0); self.FH[0] = F
        self._interp = _Pchip3(self.tH[::-1], self.FH[::-1])


class StateSpaceRadiation:
    """Radiation memory via state-space realization: xr' = A xr + B v ; F = C xr + D v."""

    def __init__(self, A, B, C, D):
        self.A, self.B, self.C, self.D = (np.asarray(m, float) for m in (A, B, C, D))
        self.n = self.A.shape[0]

    def deriv(self, xr, vel):
        return self.A @ xr + self.B @ vel

    def force(self, xr, vel):
        return self.C @ xr + self.D @ vel
