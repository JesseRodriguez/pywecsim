"""Shared definitions for the SWELL array validation (Faedo et al. 2023, Renew. Energy 212:699-716;
data: Mendeley doi:10.17632/n34wcksmts.2, CC BY 4.0).  See docs/validation/swell.md.

Model frame (right-handed, z up): ``X`` along the wave direction (paper ``y``), ``Y`` along the
wavemaker (paper ``x``), origin at the centre of device D1 on the still-water level.  All
coordinates below are read off Fig. 2 of the paper (dimensioned schematic).
"""
from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
# the scripts run with ``python -I`` (they read downloaded files): use this checkout's package
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))
ASSETS = REPO / "docs" / "assets" / "swell"
CACHE = HERE / "_cache"
_data = os.environ.get("SWELL_DATA")
DATA = Path(_data) if _data else None          # set $SWELL_DATA (or run_all.py --data) to the SWELL folder


def _data_dir() -> Path:
    if DATA is None:
        raise RuntimeError("set the environment variable SWELL_DATA to the extracted SWELL folder "
                           "(the one holding 'Tests' and 'Linear motors'), or use run_all.py --data")
    return DATA

RHO, G, DEPTH = 1000.0, 9.81, 0.9
FS = 200.0                                     # Hz, all channels (paper Sec. 2.2)

# ---------------------------------------------------------------------------
# Basin (Fig. 2): active area 13 m (along the wavemaker) x 8 m (wave direction), h = 0.9 m
# ---------------------------------------------------------------------------
SPACING = 0.39                                 # D1-D4 centre-to-centre (m)
X_WAVEMAKER = -4.20                            # wavemaker face (D2 centre is 4.20 m from it)
X_BACK = 0.87 + 2.93                           # passive absorber (D5 centre + 2.93 m)
Y_WALL_POS = 6.21                              # side wall on the D1 side (6.21 m from D1)
Y_WALL_NEG = -3 * SPACING - 5.62               # side wall on the D4 side (5.62 m from D4)
BASIN_WIDTH = Y_WALL_POS - Y_WALL_NEG          # 13.0 m

# devices: (X, Y) of the float axis.  Device-local frame: hinge A on the local +x side of the float.
# D1-D4 have their hinge on the upwave side (heading 180, as in the WECCCOMP model of the same
# prototype), D5 is "flipped" (heading 0, hinge downwave).  The paper does not state the side; it is
# fixed by the D1/D5 excitation ratio at RSS1-RSS3 (see swell.md, "Device orientation").
DEVICE_XY = {1: (0.0, 0.0), 2: (0.0, -SPACING), 3: (0.0, -2 * SPACING), 4: (0.0, -3 * SPACING),
             5: (0.87, -SPACING)}
DEVICE_HEADING = {1: 180.0, 2: 180.0, 3: 180.0, 4: 180.0, 5: 0.0}
# SWELL angle/torque sign: positive angularPos = float DOWN (checked at RSS5: theta ~ -eta/0.437).
# The model dof (rotation about the hinge axis) is positive for the float moving UP.
DATA_SIGN = -1.0

_XR = 0.408                                     # rear probe row (WP9-12) behind the device row
PROBE_XY = {
    1: (-0.905 - 0.20 - 0.25, 0.0), 2: (-0.905 - 0.20, 0.0), 3: (-0.905, 0.0),
    4: (0.0, 0.5 * SPACING), 5: (0.0, -0.5 * SPACING), 6: (0.0, -1.5 * SPACING), 7: (0.0, -2.5 * SPACING),
    8: (0.0, -3.5 * SPACING),
    9: (_XR, 0.0), 10: (_XR, -SPACING), 11: (_XR, -2 * SPACING), 12: (_XR, -3 * SPACING),
    13: (0.87 + 0.80, -SPACING), 14: (0.0, 0.5 * SPACING + 3.35),
    15: DEVICE_XY[1], 16: DEVICE_XY[2], 17: DEVICE_XY[3], 18: DEVICE_XY[4], 19: DEVICE_XY[5],
}
CENTRE_PROBE = {1: 15, 2: 16, 3: 17, 4: 18, 5: 19}   # Test-1 probe at each device centre

LAYOUTS = {"L0": [1], "L1": [1, 2], "L2": [1, 3], "L3": [1, 4], "L4": [1, 2, 3], "L5": [1, 3, 5],
           "L6": [1, 2, 3, 4], "L7": [1, 2, 3, 4, 5], "L8": [5]}

# ---------------------------------------------------------------------------
# Device (Table 1; float profile from the WECCCOMP Float.STL of the same 1:20 Wavestar model)
# ---------------------------------------------------------------------------
HINGE_DX = 0.437          # horizontal distance hinge A -> float axis (A-E in y, = CoB y)
HINGE_DZ = 0.28           # A above SWL: A-E in z (0.210) + lid above SWL (0.07, Float.STL with draft 0.110)
DRAFT = 0.110
I_FLOAT_A = 1.0           # floater moment of inertia about A (kg m^2)
I_ARM_A = 0.060           # arm moment of inertia about A (kg m^2)
M_FLOAT, M_ARM = 4.0, 1.157
ZG_A = -0.206             # CoG below A (Table 1)
THETA0 = 0.523            # arm angle at equilibrium (rad)
L_AC, L_CB0, L_AB, L_AE = 0.412, 0.381, 0.200, 0.484

# float profile r(z) with z measured up from the keel (WECCCOMP Float.STL slices, every 1 cm)
FLOAT_PROFILE = np.array([
    [0.000, 0.000], [0.010, 0.0455], [0.020, 0.0675], [0.030, 0.0805], [0.040, 0.092], [0.050, 0.1015],
    [0.060, 0.108], [0.070, 0.1135], [0.080, 0.1205], [0.090, 0.124], [0.100, 0.127], [0.110, 0.1285],
    [0.120, 0.130], [0.130, 0.1305], [0.140, 0.1315], [0.150, 0.1325]])

# Test-4 controller gains (Table 5): tau_ref = phi * dtheta (+ psi * theta)
CONTROL = {"ISS1": {"P": (9.57, 0.0), "PI": (2.74, -32.31)},
           "ISS2": {"P": (16.74, 0.0), "PI": (4.14, -24.73)},
           "ISS3": {"P": (2.81, 0.0), "PI": (2.79, -2.59)}}


@dataclass(frozen=True)
class SeaState:
    idx: int
    name: str
    kind: str
    period: float | tuple | None
    height: float
    gamma: float | None
    length: float

    @property
    def file(self) -> str:
        return f"{self.idx:02d}_{self.name}.mat"

    @property
    def family(self) -> str:
        return self.name.split("_")[0]


SEA_STATES = [
    SeaState(1, "RSS1_1", "regular", 0.8, 0.05, None, 60), SeaState(2, "RSS2_1", "regular", 0.9, 0.05, None, 60),
    SeaState(3, "RSS2_2", "regular", 0.9, 0.05, None, 60), SeaState(4, "RSS2_3", "regular", 0.9, 0.05, None, 60),
    SeaState(5, "RSS3_1", "regular", 1.0, 0.05, None, 60), SeaState(6, "RSS4_1", "regular", 1.2, 0.05, None, 60),
    SeaState(7, "RSS4_2", "regular", 1.2, 0.05, None, 60), SeaState(8, "RSS4_3", "regular", 1.2, 0.05, None, 60),
    SeaState(9, "RSS5_1", "regular", 1.5, 0.05, None, 60), SeaState(10, "BMSS1", "bimodal", (0.9, 1.2), 0.05, None, 60),
    SeaState(11, "ISS1_1", "irregular", 1.412, 0.063, 3.3, 300), SeaState(12, "ISS1_2", "irregular", 1.412, 0.063, 3.3, 300),
    SeaState(13, "ISS2_1", "irregular", 1.836, 0.104, 3.3, 300), SeaState(14, "ISS2_2", "irregular", 1.836, 0.104, 3.3, 300),
    SeaState(15, "ISS3_1", "irregular", 0.988, 0.0208, 1.0, 300), SeaState(16, "ISS3_2", "irregular", 0.988, 0.0208, 1.0, 300),
    SeaState(17, "WNSS1_1", "white", None, 0.01, None, 300), SeaState(18, "WNSS2_1", "white", None, 0.03, None, 300),
    SeaState(19, "WNSS3_1", "white", None, 0.05, None, 300)]
SS = {s.name: s for s in SEA_STATES}
REGULAR = [s for s in SEA_STATES if s.kind == "regular"]
WHITE = [s for s in SEA_STATES if s.kind == "white"]


def load(layout: str, sea: str | SeaState) -> dict:
    """One SWELL file as a dict of float arrays (``time`` 1-D; device channels ``(n_dev, n_t)``)."""
    import scipy.io as sio
    s = SS[sea] if isinstance(sea, str) else sea
    d = sio.loadmat(_data_dir() / "Tests" / layout / s.file)
    out = {k: np.asarray(v, float) for k, v in d.items() if not k.startswith("__")}
    out["time"] = out["time"].ravel()
    out["devices"] = LAYOUTS[layout]
    return out


def load_motor(dev: int, name: str) -> dict:
    import scipy.io as sio
    d = sio.loadmat(_data_dir() / "Linear motors" / f"D{dev}" / f"{name}.mat")
    return {k: np.asarray(v, float).ravel() for k, v in d.items() if not k.startswith("__")}


# ---------------------------------------------------------------------------
# Signal processing
# ---------------------------------------------------------------------------

def wavenumber(w, h=DEPTH, g=G):
    w = np.atleast_1d(np.asarray(w, float))
    k = w ** 2 / g
    for _ in range(60):
        k = k - (g * k * np.tanh(k * h) - w ** 2) / (g * np.tanh(k * h) + g * k * h / np.cosh(k * h) ** 2)
    return k


def group_velocity(w, h=DEPTH):
    k = wavenumber(w, h)
    return 0.5 * (w / k) * (1 + 2 * k * h / np.sinh(2 * k * h))


def harmonic_fit(t, x, omega, t0, t1, n_harm=1):
    """Least-squares complex amplitudes ``X_n`` of ``x = Re sum_n X_n exp(-i n omega t)`` on [t0, t1]
    (the BEM time convention); ``x`` may be ``(..., n_t)``.  Returns ``(..., n_harm)``."""
    sel = (t >= t0) & (t <= t1)
    tt = t[sel]
    cols = [np.ones_like(tt)]
    for n in range(1, n_harm + 1):
        cols += [np.cos(n * omega * tt), np.sin(n * omega * tt)]
    A = np.column_stack(cols)
    xs = np.atleast_2d(x)[..., sel]
    coef, *_ = np.linalg.lstsq(A, xs.reshape(-1, sel.sum()).T, rcond=None)
    coef = coef.T.reshape(xs.shape[:-1] + (-1,))
    # Re(X e^{-i w t}) = Re X cos + Im X sin
    X = coef[..., 1::2] + 1j * coef[..., 2::2]
    return X.reshape(np.shape(x)[:-1] + (n_harm,))


def steady_window(t, s: SeaState, x_from_wavemaker: float, n_periods: int = 20):
    """Window of a regular-wave record after the front (group velocity) has passed and the
    ramp is over, ending before the first reflection from the far absorber could return."""
    w = 2 * np.pi / s.period
    cg = float(group_velocity(w))
    t_arrive = x_from_wavemaker / cg + 6 * s.period      # ramp of a few periods
    t1 = min(t[-1] - 1.0, t_arrive + n_periods * s.period)
    return t_arrive, t1


def cross_tf(x, y, fs=FS, nperseg=4096):
    """H1 transfer function y/x and coherence (Welch), with the BEM time convention exp(-i w t):
    scipy's csd uses exp(+i w t), so the H1 estimate is conjugated."""
    from scipy.signal import csd, welch, coherence
    f, Sxy = csd(x, y, fs=fs, nperseg=nperseg)
    _, Sxx = welch(x, fs=fs, nperseg=nperseg)
    _, C = coherence(x, y, fs=fs, nperseg=nperseg)
    return 2 * np.pi * f, np.conj(Sxy / Sxx), C


RUNS = ("WE", "UM", "CM_P", "CM_PI")       # Test 2, Test 3, Test 4 passive, Test 4 reactive
CONTROL_PROBE = 14                          # WP14: away from the devices, on the device row (X = 0)


def run_delays(d, sea: SeaState, probe: int = CONTROL_PROBE, band=(3.0, 9.0), expected=None):
    """Time offset (s) of each run relative to the Test-1 run, from the control probe WP14.

    The tests of one file are separate runs synchronised on the wavemaker trigger, but the waves at
    WP14 arrive -93...+91 ms apart from run to run (the offset grows with wave amplitude: about
    -15 ms in WNSS1, -80 ms in WNSS3).  Regular waves: phase difference of the fitted first harmonic;
    others: slope of the cross-spectrum phase over ``band`` (coherence > 0.95).
    ``y_run(t) ~ y_T1(t - tau)``.

    WP14 is not free of scattered waves: the BEM puts a diffracted field of 3-10 % and a radiated
    field of up to ~20 % of the incident amplitude there.  ``expected`` (optional) maps a run name to
    a callable ``f(omega) -> complex`` giving the modelled ratio eta_run / eta_T1 at WP14; its phase
    is removed before the delay is estimated (used for the alignment-sensitivity band).
    """
    t = d["time"]
    ref = d["waveElevation_UD"][probe - 1]
    out = {}
    for r in RUNS:
        key = f"waveElevation_{r}"
        if key not in d:
            continue
        y = d[key][probe - 1]
        ex = None if expected is None else expected.get(r)
        if sea.kind == "regular":
            om = 2 * np.pi / sea.period
            t0, t1 = 15.0, min(45.0, t[-1] - 1)
            X = harmonic_fit(t, np.vstack([ref, y]), om, t0, t1)[:, 0]
            ph = np.angle(X[1] / X[0])
            if ex is not None:
                ph = np.angle(np.exp(1j * ph) / ex(np.array([om]))[0])
            out[r] = float(ph / om)
        else:
            sel = t > 10.0
            w, H, C = cross_tf(ref[sel], y[sel])
            m = (w > band[0]) & (w < band[1]) & (C > 0.95)
            if m.sum() < 5:
                out[r] = 0.0
                continue
            Hm = H[m] if ex is None else H[m] / ex(w[m])
            ph = np.unwrap(np.angle(Hm))
            out[r] = float(np.polyfit(w[m], ph, 1)[0])
    return out


def shift(x, tau, fs=FS):
    """``x(t + tau)`` (Fourier shift along the last axis)."""
    n = x.shape[-1]
    nf = 2 * n
    X = np.fft.rfft(x, nf, axis=-1)
    f = np.fft.rfftfreq(nf, 1 / fs)
    return np.fft.irfft(X * np.exp(2j * np.pi * f * tau), nf, axis=-1)[..., :n]


def load_aligned(layout: str, sea: str | SeaState, expected=None) -> dict:
    """:func:`load` with the wave-probe channels of the Test-2/3/4 runs shifted onto the Test-1
    probe time base (lag at the control probe WP14, :func:`run_delays`; ``expected`` as there).

    Only the probe channels are shifted: the device channels (torque, motion) are already
    consistent with the Test-1 probes (the phase of torque / Test-1 elevation agrees within 1-6 deg
    between WNSS1-3), whereas the Test-2/3/4 probe records are offset from the Test-1 record by
    -93...+91 ms at WP14, which would swamp the diffracted/radiated differences (swell.md, "Timing").
    WP14 itself is therefore excluded from the probe-field error metrics."""
    s = SS[sea] if isinstance(sea, str) else sea
    d = load(layout, s)
    tau = run_delays(d, s, expected=expected)
    for r in RUNS:
        k = f"waveElevation_{r}"
        if k in d:
            d[k] = shift(d[k], tau[r])
    d["run_delays_s"] = tau
    return d


def rel_err(model, meas):
    return float(np.abs(model - meas) / np.abs(meas))


def save_json(obj, name):
    ASSETS.mkdir(parents=True, exist_ok=True)

    def conv(o):
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, complex):
            return [o.real, o.imag]
        raise TypeError(type(o))
    (ASSETS / name).write_text(json.dumps(obj, indent=1, default=conv))
