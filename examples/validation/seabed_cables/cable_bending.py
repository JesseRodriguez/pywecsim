"""MoorDyn line bending stiffness (EI) vs the exact large-deflection elastica.

A neutrally buoyant MoorDyn line (L = 10 m, EI = 1e5 N m^2, EA = 1e7 N) is clamped horizontally
at a fixed rod end (``AttachA = R1B`` -> cantilevered end) and loaded by a weight P at a free tip
point (gravity acts only on the tip mass, the line itself has zero submerged weight). The static
shape from MoorDyn's dynamic-relaxation initialisation is compared with

* the exact inextensible elastica (:func:`wecsim.mooring.analytic.cantilever_elastica`, elliptic
  integrals; the problem tabulated by Mattiasson 1981, doi:10.1002/nme.1620170113) for
  alpha = P L^2 / EI = 0.1 ... 10, and
* the linear Euler-Bernoulli tip deflection P L^3 / (3 EI) (small-deflection check).

The MoorDyn file is generated with :func:`wecsim.mooring.build_moordyn_input` and the bending
stiffness is set from Python with :meth:`wecsim.mooring.MoorDynInput.set_line_type`.

    PYTHONPATH=src python examples/validation/seabed_cables/cable_bending.py
"""
from __future__ import annotations

import time

import numpy as np

from _common import REF, SIM, SIM2, SIM3, dump, plt, save, style, workdir
from wecsim.mooring import MoorDynInput, build_moordyn_input
from wecsim.mooring.analytic import cantilever_elastica, cantilever_elastica_shape

RHO, G = 1025.0, 9.81
L, EI, D, EA = 10.0, 1e5, 0.1, 1e7
Z0 = -20.0


def moordyn_cantilever(alpha, nseg=20, dtM=None, tag="cant"):
    import moordyn
    P = alpha * EI / L ** 2
    mpl = RHO * np.pi * D ** 2 / 4          # neutrally buoyant line
    dtM = dtM or min(1e-4, 2e-3 / nseg)
    md = build_moordyn_input(
        line_types=[dict(name="beam", diam=D, mass=mpl, EA=EA, BA=-1.0, EI=0.0, Cd=1.2, Ca=0.0, CdAx=0.0, CaAx=0.0)],
        rod_types=[dict(name="clamp", diam=0.2, mass=10.0)],
        rods=[dict(id=1, type="clamp", attachment="Fixed", xa=-1.0, ya=0, za=Z0, xb=0.0, yb=0, zb=Z0, nseg=1)],
        points=[dict(id=1, attachment="Free", x=L, y=0, z=Z0, mass=P / G, volume=0.0, CdA=0.1, Ca=0.0)],
        lines=[dict(id=1, type="beam", a="R1B", b=1, length=L, nseg=nseg)],
        options={"writeLog": 0, "g": G, "WtrDnsty": RHO, "WtrDpth": 100.0, "dtM": dtM, "TmaxIC": 400.0,
                 "threshIC": 1e-7, "dtIC": 2.0, "CdScaleIC": 5.0, "ICgenDynamic": 1, "disableOutTime": 1})
    md.set_line_type("beam", EI=EI)          # the passthrough under test
    path = md.write(workdir() / f"{tag}_a{alpha:g}_n{nseg}.txt")
    assert float(MoorDynInput.read(path).line_types()["beam"]["EI"]) == EI
    s = moordyn.Create(str(path))
    moordyn.SetVerbosity(s, moordyn.LEVEL_ERR)
    moordyn.Init(s, [], [])
    ln = moordyn.GetLine(s, 1)
    X = np.array([moordyn.GetLineNodePos(ln, i) for i in range(moordyn.GetLineNumberNodes(ln))])
    moordyn.Close(s)
    return X[:, 0] / L, -(X[:, 2] - Z0) / L


def main():
    style()
    t0 = time.perf_counter()
    alphas = [0.1, 0.5, 1.0, 2.0, 5.0, 10.0]
    rows, shapes = [], {}
    for a in alphas:
        x, y = moordyn_cantilever(a, 20)
        ex = cantilever_elastica(a)
        rows.append({"alpha": a, "nseg": 20, "x_tip_md": x[-1], "y_tip_md": y[-1], "x_tip_exact": ex["x_tip"],
                     "y_tip_exact": ex["y_tip"], "y_tip_linear": a / 3,
                     "err_y_over_L": y[-1] - ex["y_tip"], "err_x_over_L": x[-1] - ex["x_tip"],
                     "rel_err_y": y[-1] / ex["y_tip"] - 1})
        shapes[a] = (x, y)
        print(rows[-1])
    conv = []
    for n in (10, 20, 40):
        x, y = moordyn_cantilever(2.0, n)
        ex = cantilever_elastica(2.0)
        conv.append({"alpha": 2.0, "nseg": n, "y_tip_md": y[-1], "y_tip_exact": ex["y_tip"],
                     "rel_err_y": y[-1] / ex["y_tip"] - 1, "x_tip_md": x[-1], "x_tip_exact": ex["x_tip"]})
        print(conv[-1])
    print(f"runtime {time.perf_counter() - t0:.1f} s")

    fig, ax = plt.subplots(1, 3, figsize=(13, 3.9))
    for k, a in enumerate([0.5, 2.0, 10.0]):
        s, xe, ye, _ = cantilever_elastica_shape(a)
        ax[0].plot(xe, -ye, "--", color=REF, lw=1.2, label="exact elastica" if k == 0 else None)
        x, y = shapes[a]
        ax[0].plot(x, -y, "o", ms=4, color=(SIM, SIM2, SIM3)[k], label=f"MoorDyn, α = {a:g}")
    ax[0].set(xlabel="x / L", ylabel="z / L", title="Deflected shapes (20 segments)", aspect="equal")
    ax[0].legend(fontsize=8)
    aa = np.linspace(0.02, 10.5, 200)
    ax[1].plot(aa, [cantilever_elastica(a)["y_tip"] for a in aa], "--", color=REF, lw=1.2, label="exact, vertical δ/L")
    ax[1].plot(aa, [cantilever_elastica(a)["u_tip"] for a in aa], ":", color=REF, lw=1.2, label="exact, horizontal u/L")
    ax[1].plot(aa, aa / 3, "-", color="#c3c2b7", lw=1, label="linear PL³/3EI")
    ax[1].plot(alphas, [r["y_tip_md"] for r in rows], "o", color=SIM, label="MoorDyn δ/L")
    ax[1].plot(alphas, [1 - r["x_tip_md"] for r in rows], "s", color=SIM2, label="MoorDyn u/L")
    ax[1].set(xlabel="α = P L² / EI", ylabel="tip displacement / L", ylim=(0, 1), title="Tip displacements")
    ax[1].legend(fontsize=8)
    ax[2].loglog([c["nseg"] for c in conv], [abs(c["rel_err_y"]) for c in conv], "o-", color=SIM,
                 label="|δ_MD/δ_exact - 1|, α = 2")
    nn = np.array([10, 40])
    ax[2].loglog(nn, abs(conv[0]["rel_err_y"]) * (10 / nn) ** 2, "--", color=REF, lw=1.2, label="1/N²")
    ax[2].set(xlabel="segments N", ylabel="relative tip error", title="Convergence")
    ax[2].legend(fontsize=8)
    save(fig, "cable_bending.png")
    dump("cable_bending.json", {"sweep": rows, "convergence": conv,
                                "params": {"L": L, "EI": EI, "EA": EA, "D": D}})


if __name__ == "__main__":
    main()
