"""Shared code of the Controls/{Passive (P), Reactive (PI), Latching, Declutching} ports.

* :func:`sphere_impedance`  == the common part of ``optimalGainCalc.m`` / ``optimalTimeCalc.m``
* :func:`controller_out`    == ``controller1_out`` (To Workspace block inside the controller subsystem)
* :func:`mcr_factory` / :func:`mcr_summary` == ``wecSimMCR`` + ``userDefinedFunctionsMCR.m``
"""
from __future__ import annotations

import functools
import sys
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "applications")))
from _common import app_dir, load_case  # noqa: E402

from wecsim.bemio.h5io import read_bemio_h5  # noqa: E402
from wecsim.controls import from_wecsim_controller  # noqa: E402

RHO, G = 1000.0, 9.81          # simulationClass defaults (simu.rho, simu.gravity)


def _spline(x, y, xi):
    """MATLAB ``interp1(x, y, xi, 'spline', 'extrap')`` (not-a-knot cubic spline)."""
    x = np.asarray(x, float)
    order = np.argsort(x)
    return CubicSpline(x[order], np.asarray(y)[order], bc_type="not-a-knot", extrapolate=True)(xi)


def sphere_impedance(app: str, H: float, T: float, dof: int = 3, added_mass: str = "interp"):
    """Heave intrinsic impedance of the sphere (optimalGainCalc.m / optimalTimeCalc.m).

    ``added_mass='inf'`` reproduces Passive (P)/optimalGainCalc.m, which overwrites the
    interpolated added mass with ``added_mass.inf_freq`` (a scalar) before building ``Zi``.
    Returns a dict with the MATLAB variable names.
    """
    h5 = app_dir(app).parents[1] / "_Common_Input_Files/Sphere/hydroData/sphere.h5"
    hydro = read_bemio_h5(str(h5), 1, 0)
    k = dof - 1
    w = np.asarray(hydro.simulation_parameters.w, float).ravel()
    A = H / 2
    omega = 2 * np.pi / T
    w_ext = np.sort(np.append(w, omega))
    iw = int(np.flatnonzero(w_ext == omega)[0])
    amp = np.zeros(w_ext.size)
    amp[iw] = A
    hc = hydro.hydro_coeffs
    Fe = (np.asarray(hc.excitation.re)[k, 0, :] + 1j * np.asarray(hc.excitation.im)[k, 0, :]) * RHO * G
    Fe_i = _spline(w, Fe.real, w_ext) + 1j * _spline(w, Fe.imag, w_ext)
    Fexc = amp * Fe_i
    mass = RHO * float(np.ravel(hydro.properties.volume)[0])
    am = _spline(w, np.asarray(hc.added_mass.all)[k, k, :] * RHO, w_ext)
    if added_mass == "inf":
        am = np.full_like(am, float(np.asarray(hc.added_mass.inf_freq)[k, k]) * RHO)
    B = _spline(w, np.asarray(hc.radiation_damping.all)[k, k, :] * w * RHO, w_ext)
    K = float(np.asarray(hc.linear_restoring_stiffness)[k, k]) * RHO * G
    Gi = -(w_ext ** 2) * (mass + am) + 1j * w_ext * B + K
    Zi = Gi / (1j * w_ext)
    Phase = np.angle(Zi) * 180 / np.pi
    resonantFreq = float(_spline(Phase, w_ext, 0.0))
    return dict(w_ext=w_ext, omegaIndex=iw, omega=omega, T=T, Fexc=Fexc, mass=mass, addedMass=am,
                radiationDamping=B, hydrostaticStiffness=K, Zi=Zi, Mag=20 * np.log10(np.abs(Zi)),
                Phase=Phase, resonantFreq=resonantFreq, resonantPeriod=2 * np.pi / resonantFreq,
                P_max=float(-np.sum(np.abs(Fexc) ** 2 / (8 * np.real(Zi)))))


def expected_power(imp, Kp, Ki=0.0):
    """Linear-theory power of a PI PTO ``Zpto = Kp + Ki/(j w)`` (optimalGainCalc.m)."""
    Zpto = Kp + Ki / (1j * imp["omega"])
    return float(-np.sum(0.5 * np.real(Zpto) * np.abs(imp["Fexc"]) ** 2 / np.abs(Zpto + imp["Zi"]) ** 2))


def bode_figure(imp, title=""):
    import matplotlib.pyplot as plt

    f = imp["w_ext"] / (2 * np.pi)
    fig, ax = plt.subplots(2, 1, figsize=(7, 6), sharex=True)
    for a, y, lab in ((ax[0], imp["Mag"], "mag (dB)"), (ax[1], imp["Phase"], "phase (deg)")):
        a.semilogx(f, y)
        a.axvline(imp["resonantFreq"] / (2 * np.pi), color="k", label="Resonant Frequency")
        a.axvline(1 / imp["T"], color="k", ls="--", label="Wave Frequency")
        a.set_ylabel(lab)
        a.grid(True, which="both")
        a.legend(loc="best")
    ax[1].set_xlabel("freq (Hz)")
    ax[0].set_title(title or "Intrinsic impedance (heave)")
    return fig


def controller_out(out):
    """``controller1_out``: force and power (= force * velocity) of the controlled PTO (heave)."""
    p = out["ptos"][0] if isinstance(out, dict) else out.ptos[0]
    get = (lambda k: p[k]) if isinstance(p, dict) else (lambda k: getattr(p, k))
    t = np.asarray(get("time"), float).ravel()
    force = np.asarray(get("forceActuation"), float)[:, 2]
    power = force * np.asarray(get("velocity"), float)[:, 2]
    return t, force, power


def last_periods(t, period, n=10):
    """``startInd`` of userDefinedFunctions(MCR).m: closest sample to t_end - n*T."""
    return int(np.argmin(np.abs(t - (t[-1] - n * period))))


def mcr_summary(out, period):
    """userDefinedFunctionsMCR.m (Declutching uses max(abs(.)) - both are returned)."""
    t, f, p = controller_out(out)
    i = last_periods(t, period)
    return dict(meanPower=float(p[i:].mean()), meanForce=float(f[i:].mean()),
                maxPower=float(p[i:].max()), maxForce=float(f[i:].max()),
                maxAbsPower=float(np.abs(p[i:]).max()), maxAbsForce=float(np.abs(f[i:]).max()))


def _case_with_controller(app, end_time=None):
    """Model factory for wecSimMCR: the unmodified case + its controller subsystem as a plugin."""
    m = load_case(app)
    if end_time is not None:
        m["simu"].endTime = float(end_time)
    # built after the MCR row was applied (``controller(1).*`` columns)
    m["plugins"] = lambda mm: [from_wecsim_controller(mm["namespace"]["controller"][1], mm["pto"][0])]
    return m


def mcr_factory(app, end_time=None):
    return functools.partial(_case_with_controller, app, end_time)


def run_mcr(app, mcr, end_time=None, parallel=True):
    from wecsim.mcr import wecSimMCR

    base = load_case(app)
    period = float(base["waves"].period)
    res = wecSimMCR(mcr_factory(app, end_time), mcr=mcr, parallel=parallel,
                    summary=functools.partial(mcr_summary, period=period))
    return {k: np.array([r["summary"][k] for r in res]) for k in res[0]["summary"]}


def standard_figures(case, output, run_file, outdir=None, show=False):
    """userDefinedFunctions.m: elevation, (spectrum), heave response, heave forces, controller power."""
    import matplotlib.pyplot as plt
    from _common import savefig

    simu, waves = case["simu"], case["waves"]
    savefig(waves.plotElevation(simu.rampTime), run_file, "wave_elevation", outdir, show)
    if waves.type not in ("regular", "regularCIC", "noWave", "noWaveCIC"):
        savefig(waves.plotSpectrum(), run_file, "wave_spectrum", outdir, show)
    savefig(output.plotResponse(1, 3), run_file, "body1_heave_response", outdir, show)
    savefig(output.plotForces(1, 3), run_file, "body1_heave_forces", outdir, show)
    t, f, p = controller_out(output)
    fig, ax = plt.subplots()
    ax.plot(t, p)
    ax.set_title("Controller Power")
    ax.set_ylabel("Power (W)")
    ax.set_xlabel("Time (s)")
    savefig(fig, run_file, "controller_power", outdir, show)
    return t, f, p


def run_app(app, run_file, short=False, outdir=None, show=False, short_end=60.0):
    """Load the unmodified case, add the controller subsystem as a plugin, run, plot.

    Returns ``(case, output, controller_plugin, meanPower_last10periods)``.
    """
    from _common import run_case

    case = load_case(app)
    ctl = from_wecsim_controller(case["namespace"]["controller"][1], case["pto"][0])
    out = run_case(case, plugins=[ctl], end_time=short_end if short else None)
    t, f, p = standard_figures(case, out, run_file, outdir, show)
    assert np.all(np.isfinite(p))
    # the controller force logged by the plugin == PTO actuation force in the output
    ft = np.interp(t, ctl.log["time"], ctl.log["force"])
    assert np.allclose(ft, f, rtol=1e-9, atol=1e-6 * max(1.0, np.abs(f).max()))
    meanP = float(p[last_periods(t, float(case["waves"].period)):].mean())
    return case, out, ctl, meanP


def mcr_figure(x, y, xlabel, title, xopt, run_file, outdir=None, show=False, name="mcr_mean_power"):
    import matplotlib.pyplot as plt
    from _common import savefig

    fig, ax = plt.subplots()
    ax.plot(x, y, "o-")
    ax.axvline(xopt, ls="--", color="k", label="Theoretical Optimal")
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Mean Power (W)")
    ax.legend()
    ax.grid(True)
    return savefig(fig, run_file, name, outdir, show)
