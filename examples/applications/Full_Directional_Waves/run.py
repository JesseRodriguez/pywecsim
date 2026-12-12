"""WEC-Sim_Applications/Full_Directional_Waves -- OSWEC in a frequency-dependent directional sea.

OSWEC.slx: Rigid Body x2, Fixed (world -> base), Rotational PTO (base -> flap, c = 12 kN m s/rad);
no user blocks. ``waves = waveClass('spectrumImportFullDir')`` reads ``fullDirSpectrum.mat``
(47 frequencies x 180 direction bins 0:2:358 deg, spread normalised per radian); the excitation is
:class:`wecsim.core.advanced.FullDirExcitationPlugin` (``irregExcFullDirF.m``).

Validation:

* wave elevation: re-computed from ``waveElevFullDir`` (sample-by-sample) and, in the full run,
  the sample std after the ramp vs the imported spectrum (Hs = 4 sqrt(m0));
* excitation force: re-implemented from ``irregExcFullDirF.m`` with ``numpy.interp`` (fixed flap
  heading, ``passiveYaw = 0``) and compared sample-by-sample with ``output.bodies(1).forceExcitation``.
  This reproduces two WEC-Sim quirks of that function (kept on purpose, see README): the bin
  width ``dTheta`` is not applied to the excitation (the elevation uses it), and bins outside the
  BEM direction range are wrapped to [-180, 180) and *sorted*, so coefficients are paired with
  bins in sorted order;
* the flap pitches (dominant DOF), the fixed base stays at rest.

The commented-out OOI branch of wecSimInputFile.m (``convertOOIToIEC.m``) is ported as
:func:`convert_ooi_to_iec` and plotted (not simulated).
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "applications")))
from _common import app_dir, cli, load_case, run_case, savefig  # noqa: E402

APP = "Full_Directional_Waves"


def wrap180(d):
    """MATLAB wrapTo180 (positive odd multiples of 180 map to +180)."""
    d = np.asarray(d, float)
    w = (d + 180.0) % 360.0 - 180.0
    return np.where((w == -180.0) & (d > 0), 180.0, w)


def convert_ooi_to_iec(spectrumDataOOI, directionBins):
    """convertOOIToIEC.m: OOI [f, S, mean dir, spread(deg)] -> IEC full directional spectrum
    with a wrapped-Gaussian spread normalised over the direction bins (per radian)."""
    directionBins = wrap180(directionBins)
    if np.any(directionBins == 180) and np.any(directionBins == -180):
        directionBins = directionBins[directionBins != -180]
    f, S, dOOI, sOOI = (spectrumDataOOI[:, i] for i in range(4))
    spread = np.zeros((f.size, directionBins.size))
    for ii in range(f.size):
        d = np.deg2rad(wrap180(directionBins - wrap180(dOOI[ii])))
        sig = np.deg2rad(sOOI[ii])
        e = 1.0 / (sig * np.sqrt(2 * np.pi)) * np.exp(-d ** 2 / (2 * sig ** 2))
        spread[ii] = e / np.trapezoid(e, np.deg2rad(directionBins))
    return f, S, spread, directionBins


def excitation_reference(t, waves, hf, rampTime, dofs=6):
    """irregExcFullDirF.m (passiveYaw = 0, disp(6) = 0) with numpy.interp in direction."""
    g = np.asarray(hf.wrappedDirection, float).ravel()
    dirs = np.asarray(waves.fullDirectionalSpectrum.directions, float).ravel()
    rel = dirs.copy()
    if rel.max() > g.max() or rel.min() < g.min():
        rel = np.sort(wrap180(rel))                      # WEC-Sim: wrapTo180 + sort
    A = np.asarray(waves.amplitude, float)               # (nw, nb)
    dw = np.asarray(waves.dOmega, float).ravel()
    w = np.asarray(waves.omega, float).ravel()
    ph = np.asarray(waves.phase, float)
    C0, C1 = A * dw[:, None], np.sqrt(A * dw[:, None])
    fe = hf.fExt
    out = np.zeros((len(t), dofs))
    for k in range(dofs):
        MD, RE, IM = (np.array([np.interp(rel, g, np.asarray(T, float)[k, :, iw]) for iw in range(w.size)])
                      for T in (fe.fEHMD, fe.fEHRE, fe.fEHIM))      # (nw, nb)
        for n, tt in enumerate(t):
            arg = w[:, None] * tt + ph
            F = np.sum(MD * C0 + RE * C1 * np.cos(arg) - IM * C1 * np.sin(arg))
            r = 0.5 * (1 + np.cos(np.pi + np.pi * tt / rampTime)) if tt < rampTime else 1.0
            out[n, k] = r * F
    return out


def main(short=False, outdir=None, show=False):
    import matplotlib.pyplot as plt
    import scipy.io as sio

    case = load_case(APP)
    simu, waves = case["simu"], case["waves"]
    assert waves.type == "spectrumImportFullDir"
    out = run_case(case, end_time=130.0 if short else None)
    flap, base = out.bodies
    for b in out.bodies:
        assert np.all(np.isfinite(b.position)) and np.all(np.isfinite(b.forceTotal))
    assert np.max(np.abs(base.position - base.position[0])) < 1e-9
    t = flap.time
    sel = t >= simu.rampTime

    # wave elevation vs imported spectrum
    m = sio.loadmat(app_dir(APP) / "fullDirSpectrum.mat", squeeze_me=True)
    Hs_file = 4 * np.sqrt(np.trapezoid(np.asarray(m["spectrum"], float), np.asarray(m["frequencies"], float)))
    eta = np.asarray(out.wave.elevation, float).ravel()
    Hs_sim = 4 * float(np.std(eta[sel]))
    print(f"Hs: imported spectrum {Hs_file:.4f} m, simulated elevation 4*std {Hs_sim:.4f} m")
    if not short:                     # 30 s after the ramp are too short for a variance estimate
        assert abs(Hs_sim / Hs_file - 1) < 0.05
    # elevation = waveElevFullDir: R(t) sum_{w,b} sqrt(A dw dTheta) cos(w t + phi)
    A = np.asarray(waves.amplitude, float)
    amp = np.sqrt(A * np.asarray(waves.dOmega, float).ravel()[:, None] * np.asarray(waves.dTheta, float).ravel()[None, :])
    wv = np.asarray(waves.omega, float).ravel()
    ph = np.asarray(waves.phase, float)
    ii = np.arange(0, len(t), 50)
    rr = np.where(t[ii] < simu.rampTime, 0.5 * (1 + np.cos(np.pi + np.pi * t[ii] / simu.rampTime)), 1.0)
    eta_ref = rr * np.array([np.sum(amp * np.cos(wv[:, None] * tt + ph)) for tt in t[ii]])
    assert np.max(np.abs(eta[ii] - eta_ref)) < 1e-9 * np.max(np.abs(eta_ref))

    # excitation vs irregExcFullDirF.m re-implementation
    hf = out.model.bm[0].hf
    idx = np.linspace(0, len(t) - 1, 25 if short else 120).astype(int)
    ref = excitation_reference(t[idx], waves, hf, simu.rampTime)
    err = np.max(np.abs(flap.forceExcitation[idx] - ref), axis=0) / np.max(np.abs(ref), axis=0)
    print("excitation vs irregExcFullDirF.m re-implementation, max rel. error per DOF:",
          np.array2string(err, precision=2))
    assert np.all(err < 1e-8), err
    # size of the missing-dTheta quirk (amplitude factor of the excitation)
    dth = np.asarray(waves.dTheta, float).ravel()
    res = dict(Hs_file=float(Hs_file), Hs_sim=Hs_sim, dTheta_quirk_factor=float(1 / np.sqrt(dth.mean())),
               pitch_std=float(np.std(flap.position[sel, 4])),
               ptoPower_mean=float(-np.mean(out.ptos[0].powerInternalMechanics[sel, 4])))
    # the flap mainly pitches; PTO absorbs power
    assert res["pitch_std"] > 0 and res["ptoPower_mean"] > 0
    print(f"flap pitch std {res['pitch_std']:.4f} rad, mean PTO power {res['ptoPower_mean']:.4g} W")

    # ------------------------------------------------------------- userDefinedFunctions.m
    savefig(waves.plotElevation(simu.rampTime), __file__, "waves_elevation", outdir, show)
    try:
        savefig(waves.plotSpectrum(), __file__, "waves_spectrum", outdir, show)
    except Exception:  # noqa: BLE001  (MATLAB try/catch)
        plt.close("all")
    savefig(out.plotForces(1, 5), __file__, "body1_forces_pitch", outdir, show)
    savefig(out.plotResponse(1, 5), __file__, "body1_response_pitch", outdir, show)
    savefig(out.plotForces(2, 1), __file__, "body2_forces_surge", outdir, show)
    # imported directional spectrum + convertOOIToIEC.m (plotFlag = 1) on dirSpectrumOOI.mat
    dirs = np.asarray(m["directions"], float)
    fig, ax = plt.subplots(subplot_kw={"projection": "polar"}, figsize=(6, 6))
    D, F = np.meshgrid(np.deg2rad(dirs), np.asarray(m["frequencies"], float))
    sc = ax.scatter(D.ravel(), F.ravel(), 4, (np.asarray(m["spread"]) * np.asarray(m["spectrum"])[:, None]).ravel())
    fig.colorbar(sc, label="Spectrum (m^2/Hz/rad)")
    ax.set_title("fullDirSpectrum.mat")
    savefig(fig, __file__, "fullDirSpectrum", outdir, show)
    ooi = sio.loadmat(app_dir(APP) / "dirSpectrumOOI.mat", squeeze_me=True)
    key = next(k for k in ooi if not k.startswith("__"))
    f, S, spread, dI = convert_ooi_to_iec(np.asarray(ooi[key], float), np.arange(-179, 180, 2))
    assert np.allclose(np.trapezoid(spread, np.deg2rad(dI), axis=1), 1.0)
    mean_dir = np.sum(wrap180(np.asarray(ooi[key], float)[:, 2]) * S) / np.sum(S)
    fig, ax = plt.subplots(subplot_kw={"projection": "polar"}, figsize=(6, 6))
    D, F = np.meshgrid(np.deg2rad(dI), f)
    sc = ax.scatter(D.ravel(), F.ravel(), 4, (spread * S[:, None]).ravel())
    ax.plot(np.deg2rad([mean_dir, mean_dir]), [0, f.max()], "k--", label="approx. mean direction")
    fig.colorbar(sc, label="Spectrum (m^2/Hz/rad)")
    ax.set_title("Elevation variance spectrum (convertOOIToIEC)")
    ax.legend(loc="upper left")
    savefig(fig, __file__, "convertOOIToIEC", outdir, show)
    return res


if __name__ == "__main__":
    cli(main)
