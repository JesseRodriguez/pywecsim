"""Reader for the Oscilla Power Triton 1:30 tank-test data (MHKDR submission 302).

Mundon, T. & Rosenberg, B. (2018), "Triton: 1:30 scale tank testing", Marine and Hydrokinetic
Data Repository, submission 302, doi:10.15473/1513777.  The ``WT*.mat`` files are *not*
distributed with pywecsim; download them from the MHKDR and pass the folder with ``--data``.

All channels are returned in **model scale, SI units, tendon-equivalent where it matters**:

=================  =======================================================================
``t``              time [s] (100 Hz)
``eta``            (N, 4) wave elevation at WG1..WG4 [m] (x = 17.8, 21.5, 25.1, 28.8 m)
``moor``           (N, 2) mooring tension [N], columns (bow, stern)
``theta``/``omega``  (N, 3) sheave rotation [rad] / rate [rad/s], columns (bow, port, stbd)
``x_pto``/``v_pto``  tendon payout = r_sheave * theta [m] / rate [m/s], r_sheave = 0.030 m
``F_damper``       damper force at the tendon [N] = load cell * 0.055 / 0.030
``F_spring``       spring force at the tendon [N] = load cell / 2.45 (sprocket ratio)
``F_endstop``      end-stop force at the tendon [N] = load cell * 1.1417 (cam radius 34.25 mm)
``F_tether``       tendon tension at the ring end [N] (load cell between tendon and ring)
``tm``, ``mot``    PhaseSpace time [s] and (M, 6) float motion: x, y, z [m], roll, pitch,
                   yaw [rad] in the flume frame (x from the paddle, z up)
=================  =======================================================================

The tendon-equivalent factors are those OPI used to produce the full-scale ``.FS`` fields
(``FS/Model`` = 27 x factor for forces; Froude scale 30, fresh-water density); they are
re-derived from the files by :func:`check_scale_factors`.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

DEFAULT_DATA = Path("/Users/scsl/Documents/WECStuff/data/triton_mhkdr302")
RUNS = ("WT16", "WT17", "WT18")

# geometry / PTO constants from D6/D9 (model scale)
R_SHEAVE = 0.030            # sheave radius (D = 60 mm), D9 p.5 and D6 drawing 6
DAMPER_ARM = 0.055          # torque-arm length of the damper load cell, D9 p.6
SPROCKET_RATIO = 2.45       # D_sheave / D_sprocket, D6 drawing 6
ENDSTOP_FACTOR = 30.825 / 27.0   # from the .FS/.Model ratio of the end-stop channel
GAUGE_X = np.array([17.8, 21.5, 25.1, 28.8])  # WG1..WG4 from the paddle [m], D9 Table 2
WEC_X = 25.1
DEPTH = 2.7
# nominal significant wave height / peak period (model scale), D6 waves sheet / D10
NOMINAL = {"WT16": (0.158, 1.68), "WT17": (0.175, 2.96), "WT18": (0.208, 3.47)}
# D10 "UTC timestamp after wave ramping" minus "start of test" [s]
RAMP_END = {"WT16": 79.2, "WT17": 69.8, "WT18": 64.6,
            # submerged (survival) configuration, D10 rows 16-21 (device configuration 2)
            "WT23": 69.7, "WT24": 70.7, "WT25": 59.7, "WT26": 69.8, "WT27": 64.5, "WT28": 74.9}
# submerged runs (waves log: "Submerged Mooring"); WT23-25 repeat the seas of WT16-18 (WC-I7..I9),
# WT26-28 are the 50-year contour WC-I10..I12; WT27 trial 02 and WT28 have no PhaseSpace
RUNS_SUB = ("WT23", "WT24", "WT25", "WT26", "WT27", "WT28")
NOMINAL.update({"WT23": (0.158, 1.68), "WT24": (0.175, 2.96), "WT25": (0.208, 3.47),
                "WT26": (0.208, 1.94), "WT27": (0.275, 2.70), "WT28": (0.325, 3.47)})
TRIAL = {"WT27": "02"}          # WT27 trial 01: PhaseSpace LEDs fell off; trial 02 is the complete record


@dataclass
class TritonRun:
    name: str
    t: np.ndarray
    eta: np.ndarray
    moor: np.ndarray
    theta: np.ndarray
    omega: np.ndarray
    F_damper: np.ndarray
    F_spring: np.ndarray
    F_endstop: np.ndarray
    F_tether: np.ndarray
    tm: np.ndarray
    mot: np.ndarray
    raw: dict = field(default_factory=dict, repr=False)

    @property
    def x_pto(self):
        return R_SHEAVE * self.theta

    @property
    def v_pto(self):
        return R_SHEAVE * self.omega

    @property
    def has_motion(self):
        return self.mot.ndim == 2 and self.mot.shape[1] == 6 and np.isfinite(self.tm).any()

    @property
    def dt(self):
        return float(self.t[1] - self.t[0])

    def window(self, t0, t1):
        """Boolean mask of the instrument time base for t0 <= t < t1."""
        return (self.t >= t0) & (self.t < t1)

    def mot_on_t(self):
        """Float motion interpolated on the instrument time base (NaN outside PhaseSpace span)."""
        out = np.full((self.t.size, 6), np.nan)
        if not self.has_motion:
            return out
        ok = np.all(np.isfinite(self.mot), axis=1)
        for j in range(6):
            out[:, j] = np.interp(self.t, self.tm[ok], self.mot[ok, j], left=np.nan, right=np.nan)
        return out


def _load_mat(path):
    import scipy.io as sio
    return sio.loadmat(str(path), squeeze_me=True, struct_as_record=False)


def mat_path(name, data=DEFAULT_DATA):
    data = Path(data)
    tr = TRIAL.get(name, "01")
    for cand in (data / "data" / f"{name}-{tr}.mat", data / f"{name}-{tr}.mat"):
        if cand.exists():
            return cand
    raise FileNotFoundError(f"{name}-01.mat not found under {data} (use --data)")


def load_run(name, data=DEFAULT_DATA) -> TritonRun:
    m = _load_mat(mat_path(name, data))
    M = lambda k: np.asarray(getattr(m[k], "Model"), float)  # noqa: E731
    t = M("t").ravel()
    run = TritonRun(
        name=name, t=t, eta=M("wave"), moor=M("moor"), theta=M("disp"), omega=M("vel"),
        F_damper=M("damper") * DAMPER_ARM / R_SHEAVE,
        F_spring=M("spring") / SPROCKET_RATIO,
        F_endstop=M("endStop") * ENDSTOP_FACTOR,
        F_tether=M("tether"),
        tm=np.asarray(m["t"].ModelMot, float).ravel(), mot=np.atleast_2d(M("floatMot")),
        raw={"m": m},
    )
    return run


def check_scale_factors(run: TritonRun) -> dict:
    """Ratios FS/Model of every channel (documents the conversion used by OPI)."""
    m = run.raw["m"]
    out = {}
    for k in ("moor", "disp", "vel", "damper", "tether", "spring", "endStop", "wave"):
        Mo = np.asarray(m[k].Model, float).reshape(len(run.t), -1)
        Fs = np.asarray(m[k].FS, float).reshape(len(run.t), -1)
        ok = np.abs(Mo[:, 0]) > 1e-3 * np.abs(Mo[:, 0]).max()
        out[k] = float(np.median(Fs[ok, 0] / Mo[ok, 0]))
    return out


def wave_on_window(run: TritonRun, pad=10.0, thresh=0.1):
    """(t_start, t_end) of the wave train at WG3 (first/last time the 10-s running std exceeds
    ``thresh`` x its plateau value)."""
    n = int(round(pad / run.dt))
    e = run.eta[:, 2] - np.mean(run.eta[: n, 2])
    k = np.ones(n) / n
    s = np.sqrt(np.convolve(e * e, k, mode="same"))
    plateau = np.median(s[s > 0.5 * s.max()])
    on = np.nonzero(s > thresh * plateau)[0]
    return float(run.t[on[0]]), float(run.t[on[-1]])


def analysis_window(run: TritonRun):
    """Steady analysis window: from the end of the D10 ramp (wave arrival at the WEC + 60 s)
    to the end of the measured float motion, and before the wave train stops at WG3."""
    t_on, t_off = wave_on_window(run)
    t0 = max(t_on + 60.0, RAMP_END[run.name] + 20.0)
    t_end = run.tm[-1] if (run.has_motion and run.tm[-1] < run.t[-1]) else run.t[-1]
    t1 = min(t_off - 5.0, t_end - 1.0)
    return float(t0), float(t1)


def static_values(run: TritonRun, t_end=None):
    """Means over the still-water segment before the waves reach the WEC."""
    t_on, _ = wave_on_window(run)
    t_end = t_on - 2.0 if t_end is None else t_end
    s = run.t < t_end
    sm = run.tm < t_end
    return dict(
        t_still=float(t_end), moor=run.moor[s].mean(0).tolist(), F_tether=run.F_tether[s].mean(0).tolist(),
        F_spring=run.F_spring[s].mean(0).tolist(), theta=run.theta[s].mean(0).tolist(),
        F_damper=run.F_damper[s].mean(0).tolist(),
        mot=np.nanmean(run.mot[sm], 0).tolist() if sm.any() else None,
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", default=str(DEFAULT_DATA))
    a = ap.parse_args()
    for name in RUNS:
        r = load_run(name, a.data)
        print(name, "duration", r.t[-1], "s; scale factors", check_scale_factors(r))
        print("  wave train at WG3:", wave_on_window(r), " analysis window:", analysis_window(r))
        print("  still water:", static_values(r))


if __name__ == "__main__":
    main()
