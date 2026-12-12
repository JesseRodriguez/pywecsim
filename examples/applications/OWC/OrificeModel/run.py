"""WEC-Sim_Applications/OWC/OrificeModel -- moon-pool OWC (generalized body mode) with an orifice.

The orifice is a MATLAB Function (``dPOrifice``) hidden inside the de-linked "Flex Body" block of
OWC_GBM.slx; it is ported as :class:`orifice.OrificePlugin` (see orifice.py for the wiring). The
50 Hz low-pass filters ``lpf50``/``LPF50`` built with ``tf`` in the input file are not used by the
model (they now translate through :mod:`wecsim.lti`). The orifice-area study (mcrOrifice.mat:
A2 x waves.period) is run with ``wecsim.mcr.wecSimMCR`` and post-processed as in
userDefinedFunctions.m (median orifice power / flow / dP / compressibility flag).
"""
import functools
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(next(p for p in HERE.parents if p.name == "applications")))
sys.path.insert(0, str(HERE))
from _common import cli, load_case, run_case, savefig  # noqa: E402
from orifice import OrificePlugin  # noqa: E402

APP = "OWC/OrificeModel"
#: simu.solver = 'ode23t' in the input file. pywecsim maps it to scipy's Radau, which fails on
#: the transport-delayed added-mass loop of this model; the fixed-step ode4 at simu.dt is used.
SOLVER = "ode4"


def _factory(end_time=None):
    m = load_case(APP)
    m["simu"].solver = SOLVER
    if end_time is not None:
        m["simu"].endTime = float(end_time)
    m["plugins"] = lambda mm: [OrificePlugin.from_namespace(mm["namespace"])]
    return m


def _summary(out):
    d = np.asarray(out["bodies"][0]["orificeData"])
    if not np.all(np.isfinite(d)):
        return dict(ok=False)
    med = np.median(d, axis=0)
    return dict(ok=True, avgOrifPower=med[4], avgOrifQ=med[3], avgOrifdP=med[2], avgOrifCFlag=med[1],
                t=np.asarray(out["bodies"][0]["time"]), dP=d[:, 2], Q=d[:, 3])


def _safe_run(args):
    from wecsim.mcr import _run_one
    try:
        return _run_one(args)
    except Exception as e:                       # divergent case
        return {"imcr": args[3], "case": dict(zip(args[1], args[2])), "summary": dict(ok=False, error=f"{type(e).__name__}: {str(e)[:60]}")}


def main(short=False, outdir=None, show=False):
    import matplotlib.pyplot as plt
    from concurrent.futures import ProcessPoolExecutor
    from scipy.io import loadmat

    if short:
        case = _factory(30.0)
        ns = case["namespace"]
        ns["A2"] = np.pi * 0.04 ** 2
        out = run_case(case, plugins=[OrificePlugin.from_namespace(ns)], response=False)
        s = _summary(out)
        assert s["ok"]
        runs = [((ns["A2"], 4.0), s)]
    else:
        mcr = loadmat(str(load_case(APP)["dir"] / "mcrOrifice.mat"), squeeze_me=True, struct_as_record=False)["mcr"]
        header = [str(h) for h in mcr.header]
        cases = np.atleast_2d(mcr.cases)
        mcrd = {"header": header, "cases": cases}
        jobs = [(functools.partial(_factory), header, row, i + 1, False, _summary, None, None, mcrd)
                for i, row in enumerate(cases)]
        with ProcessPoolExecutor() as ex:
            res = list(ex.map(_safe_run, jobs))
        runs = [((r["case"]["A2"], r["case"]["waves.period"]), r["summary"]) for r in res]
    pdVec = np.arange(3, 8)
    AVec = np.pi * np.array([0.01, 0.02, 0.03, 0.04]) ** 2
    P = np.full((pdVec.size, AVec.size), np.nan)
    figs = {}
    for (A2, T), s in runs:
        wi, ai = int(np.argmin(np.abs(pdVec - T))), int(np.argmin(np.abs(AVec - A2)))
        r = np.sqrt(A2 / np.pi)
        print(f"T = {T:g} s, orifice radius {r:.2f} m: " +
              ("DIVERGED " + s.get("error", "") if not s["ok"] else
               f"median power {s['avgOrifPower']:.4g} kW, median Q {s['avgOrifQ']:.3g} m3/s, "
               f"median dP {s['avgOrifdP']:.3g} kPa, Comp flag {s['avgOrifCFlag']:.0f}"))
        if not s["ok"]:
            continue
        P[wi, ai] = s["avgOrifPower"]
        if wi not in figs:
            figs[wi] = plt.subplots(2, 1, sharex=True)
        f, ax = figs[wi]
        ax[0].plot(s["t"], s["dP"], label=f"r = {r:.2f} m"); ax[1].plot(s["t"], s["Q"])
        ax[0].set_ylabel("dP (kPa)"); ax[1].set_ylabel("Q (m^3 / s)"); ax[1].set_xlabel("time (s)")
        ax[0].set_title(f"{T:g}s Period"); ax[0].legend(fontsize=7)
        for a in ax:
            a.grid(True)
    for wi, (f, ax) in figs.items():
        savefig(f, __file__, f"orifice_{pdVec[wi]}s_period", outdir, show)
    ok = [s for _, s in runs if s["ok"]]
    assert ok, "no stable case"
    for s in ok:   # incompressible orifice law
        assert np.all(np.sign(s["dP"]) == np.sign(s["Q"]))
    if not short:
        fig, ax = plt.subplots()
        A2G, TG = np.meshgrid(AVec, pdVec)
        Pn = P / np.nanmax(P, axis=1, keepdims=True)
        cs = ax.pcolormesh(TG, A2G, Pn, shading="nearest")
        fig.colorbar(cs, label="median orifice power / row max")
        ax.set_xlabel("wave period (s)"); ax.set_ylabel("orifice area A2 (m^2)")
        ax.set_title("Orifice area study (blank = diverged)")
        savefig(fig, __file__, "orifice_area_study", outdir, show)
    return dict(n_cases=len(runs), n_stable=len(ok))


if __name__ == "__main__":
    cli(main)
