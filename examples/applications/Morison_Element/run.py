"""WEC-Sim_Applications/Morison_Element -- fixed offshore-wind monopile + tower.

One ``run.py`` for both sub-cases (mirrors runMorisonElement.m + plotMorisonElement.m):

* ``morisonElement``: the monopile is a *drag body* (``nonHydro = 2``, no BEM data) loaded only by
  one Morison element (``morisonElement.option = 1``, xyz formulation, ``rgME = [0 0 10]``) in a
  3-direction spread irregular sea (``waves.bem.range``, ``waves.waterDepth`` given explicitly).
* ``monopile``: the same monopile as a BEM hydro body (``hydroData/monopile.h5``), long-crested.

Both are welded to the sea bed and the tower (``nonHydro = 1``) with Fixed constraints
(monopile.slx: Rigid Body x2, Fixed x2; no user blocks), so nothing moves and the logged forces
are pure wave loads.

Validation: the Morison force of the drag body is recomputed independently from the WEC-Sim
source ``irregWaveMorison.m`` (fixed body: Disp = [cg 0 0 0], Vel = Accel = 0) at a subset of
the logged samples and compared with ``-output.bodies(1).forceMorisonAndViscous``; the BEM
excitation and the Morison loads must have the same order of magnitude (they are *not* expected
to agree: different directional seas and frequency discretisations, D/lambda ~ 0.25 is in the
diffraction regime, the single element sits at z = -5 m, and the input file sets
``VME = pi*10^2*30`` although the monopile diameter is 10 m, i.e. 4x the displaced volume, so the
Morison inertia force is expected to be several times larger than the BEM excitation).
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "applications")))
from _common import cli, load_case, run_case, savefig  # noqa: E402

APP = "Morison_Element"


def irreg_wave_morison(t, cg, me, waves, rho, g, rampTime):
    """``irregWaveMorison.m`` for a body at rest at its CG (Disp=[cg,0,0,0], Vel=Accel=0),
    ``morisonElement.option = 1``, no current. Includes the WEC-Sim quirk that every direction
    uses the phases of the first direction (``randPhase(jj,1)``)."""
    r = np.atleast_2d(me["rgME"]).astype(float)
    Cd, Ca = np.atleast_2d(me["cd"]).astype(float), np.atleast_2d(me["ca"]).astype(float)
    Area = np.atleast_2d(me["area"]).astype(float)
    Vol = np.atleast_1d(me["VME"]).astype(float)
    w = np.asarray(waves.omega, float).ravel()
    k = np.asarray(waves.wavenumber, float).ravel()
    A = np.asarray(waves.amplitude, float).ravel()
    dw = np.asarray(waves.dOmega, float).ravel()
    ph = np.asarray(waves.phase, float)
    ph = ph[:, 0] if ph.ndim == 2 else ph
    dirs = np.atleast_1d(np.asarray(waves.direction, float))
    spread = np.atleast_1d(np.asarray(waves.spread, float))
    h = float(waves.waterDepth)
    f = np.zeros(6)
    for ii in range(r.shape[0]):
        p = np.asarray(cg, float) + r[ii]
        dirF = np.zeros(3)
        for a, s in zip(dirs, spread):
            b = np.deg2rad(a)
            arg = w * t - k * (p[0] * np.cos(b) + p[1] * np.sin(b)) + ph
            kh, kz = k * h, k * p[2]
            ch = np.where(kh > np.pi, np.exp(kz), np.cosh(kz + kh) / np.cosh(kh))
            cv = np.where(kh > np.pi, np.exp(kz), np.sinh(kz + kh) / np.cosh(kh))
            amp = np.sqrt(s * A * dw) * (0.5 * (1 + np.cos(np.pi + np.pi / rampTime * t)) if t < rampTime else 1.0)
            u = np.sum(amp * ch * np.cos(arg) * g * k / w) * np.array([np.cos(b), np.sin(b), 0.0])
            u[2] = np.sum(-amp * cv * np.sin(arg) * g * k / w)
            ua = np.sum(-amp * ch * np.sin(arg) * g * k) * np.array([np.cos(b), np.sin(b), 0.0])
            ua[2] = np.sum(-amp * cv * np.cos(arg) * g * k)
            F = 0.5 * np.abs(u) * u * rho * np.abs(Cd[ii]) * np.abs(Area[ii]) \
                + ua * rho * Vol[ii] * np.abs(Ca[ii]) + ua * Vol[ii] * rho
            dirF += F
        if p[2] <= 0:
            f += np.concatenate([dirF, np.cross(r[ii], dirF)])
    return f


def main(short=False, outdir=None, show=False):
    import matplotlib.pyplot as plt

    end = 30.0 if short else None
    outs, cases = {}, {}
    for name in ("morisonElement", "monopile"):
        cases[name] = load_case(f"{APP}/{name}")
        outs[name] = run_case(cases[name], end_time=end)
    me_out, hy_out = outs["morisonElement"], outs["monopile"]
    res = {}
    for name, o in outs.items():
        for b in o.bodies:
            assert np.all(np.isfinite(b.forceTotal))
            # welded to the sea bed: no motion at all
            assert np.max(np.abs(b.position - b.position[0])) < 1e-9, name
    assert cases["morisonElement"]["body"][0].nonHydro == 2 and cases["monopile"]["body"][0].nonHydro == 0

    # ---------------------------------------- independent Morison force (irregWaveMorison.m)
    case = cases["morisonElement"]
    simu, waves, body = case["simu"], case["waves"], case["body"][0]
    b = me_out.bodies[0]
    F_me = -b.forceMorisonAndViscous                       # Morison force on the body
    idx = np.linspace(0, len(b.time) - 1, 40 if short else 200).astype(int)
    ref = np.array([irreg_wave_morison(b.time[i], body.centerGravity, body.morisonElement, waves,
                                       simu.rho, simu.gravity, simu.rampTime) for i in idx])
    err = np.max(np.abs(F_me[idx] - ref), axis=0) / np.maximum(np.max(np.abs(ref), axis=0), 1.0)
    print("Morison force vs irregWaveMorison.m re-implementation, max rel. error per DOF:",
          np.array2string(err, precision=2))
    assert np.all(err[[0, 1, 2, 3, 4]] < 1e-8), err
    assert np.max(np.abs(F_me[:, 5])) < 1e-6 * np.max(np.abs(F_me[:, 0]))   # no yaw moment

    # -------------------------------------------- hydro body vs Morison element (loose)
    bh = hy_out.bodies[0]
    sel = b.time >= min(simu.rampTime, b.time[-1] / 2)
    for c, nm in ((0, "surge"), (4, "pitch")):
        s_me = float(np.std(F_me[sel, c]))
        s_hy = float(np.std(bh.forceExcitation[sel, c]))
        res[f"std_{nm}_morison"], res[f"std_{nm}_hydroExcitation"] = s_me, s_hy
        print(f"{nm}: std Morison {s_me:.4g}, std BEM excitation {s_hy:.4g}")
        res[f"ratio_{nm}"] = s_me / s_hy
        assert 1.0 < s_me / s_hy < 30.0, (nm, s_me, s_hy)
    # BEM excitation of the hydro body: time-domain std vs spectral prediction
    # var = sum 1/2 |X(w_i)|^2 A_i dw_i  (A_i = waves.amplitude = 2 S(w_i), X = fExt per unit amp.)
    hf = hy_out.model.bm[0].hf
    wv = cases["monopile"]["waves"]
    X = np.abs(np.asarray(hf.fExt.re, float)[0] + 1j * np.asarray(hf.fExt.im, float)[0])   # (nw, 6)
    a2 = np.asarray(wv.amplitude, float).ravel() * np.asarray(wv.dOmega, float).ravel()
    std_th = np.sqrt(0.5 * (X ** 2 * a2[:, None]).sum(0))
    if not short:
        for c, nm in ((0, "surge"), (4, "pitch")):
            s_hy = float(np.std(bh.forceExcitation[sel, c]))
            print(f"{nm}: BEM excitation std {s_hy:.4g} vs spectral prediction {std_th[c]:.4g}")
            res[f"std_{nm}_hydroExcitation_theory"] = float(std_th[c])
            assert abs(s_hy / std_th[c] - 1) < 0.1
    # constraint force at the sea bed carries the whole load (tower is massive but static)
    res["max_surge_morison"] = float(np.max(np.abs(F_me[:, 0])))
    res["max_surge_hydro"] = float(np.max(np.abs(bh.forceExcitation[:, 0])))

    # ------------------------------------------------------------ plotMorisonElement.m
    for comp, ttl in ((1, "Surge Forcing"), (5, "Heave Forcing")):
        fig = hy_out.plotForces(1, comp)
        ax = fig.axes[0]
        ax.plot(b.time, F_me[:, comp - 1], "k--", label="Traditional Morison Element - Viscous and ME Force")
        ax.legend(fontsize=7)
        ax.set_title("Comparison of Hydrodynamic Body and Traditional Morison Element:\n" + ttl)
        savefig(fig, __file__, f"comparison_{ttl.split()[0].lower()}", outdir, show)
    return res


if __name__ == "__main__":
    cli(main)
