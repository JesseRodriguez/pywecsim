"""Shared helpers for Mooring/MoorDyn and Mooring/MooringMatrix (RM3 in imported waves)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "applications")))
from _common import savefig  # noqa: E402


def check_elevation(case, out):
    """``elevationImport``: the simulated elevation equals the ramped imported record."""
    from scipy.io import loadmat

    d = loadmat(case["waves"].elevationFile)["etaData"]
    t = np.asarray(out.wave.time)
    eta = np.asarray(out.wave.elevation)
    m = t >= case["simu"].rampTime
    ref = np.interp(t[m], d[:, 0], d[:, 1])
    err = np.abs(eta[m] - ref).max() / np.abs(ref).max()
    assert err < 1e-6, err
    return float(err)


def check_common(case, out):
    """Sanity common to both mooring options."""
    for b in out.bodies:
        assert np.all(np.isfinite(b.position))
    t = np.asarray(out.bodies[0].time)
    float_heave = np.asarray(out.bodies[0].position)[:, 2] - out.bodies[0].position[0, 2]
    eta = np.asarray(out.wave.elevation)
    m = t >= case["simu"].rampTime
    # long-crested waves along +x: no sway / roll / yaw
    for b in out.bodies:
        assert np.abs(np.asarray(b.position)[:, [1, 3, 5]]).max() < 1e-6
    # float heave of the order of the wave elevation (RM3 float RAO ~ 1 at these periods)
    ratio = np.std(float_heave[m]) / np.std(eta[m])
    assert 0.3 < ratio < 2.0, ratio
    return {"float_heave_std": float(np.std(float_heave[m])), "eta_std": float(np.std(eta[m])),
            "heave_eta_std_ratio": float(ratio)}


def udf_plots(case, out, run_file, outdir, show):
    """userDefinedFunctions.m: plotElevation, plotResponse(1,3), (2,3), plotForces(1,3), (2,5)."""
    waves = case["waves"]
    savefig(waves.plotElevation(case["simu"].rampTime), run_file, "elevation", outdir, show)
    savefig(out.plotResponse(1, 3), run_file, "response_body1_heave", outdir, show)
    savefig(out.plotResponse(2, 3), run_file, "response_body2_heave", outdir, show)
    savefig(out.plotForces(1, 3), run_file, "forces_body1_heave", outdir, show)
    savefig(out.plotForces(2, 5), run_file, "forces_body2_pitch", outdir, show)
