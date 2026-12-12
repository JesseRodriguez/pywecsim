"""Command-line interface: ``pywecsim <command> ...``

Commands
--------
run <case_dir> [--input wecSimInputFile.m] [--save out.mat] [--h5 out.h5] [--plot] [--paraview]
    Run an unmodified WEC-Sim case folder (wecSimInputFile.m + .slx).
mcr <case_dir> [--parallel] [--jobs N] [--csv results.csv]
    Multiple condition runs (wecSimMCR / wecSimPCT).
bemio <bemio.m | case_dir>
    Run a WEC-Sim BEMIO script (readWAMIT/radiationIRF/.../writeBEMIOH5) to produce .h5 files.
bem <config.yaml|json> [--h5 [name.h5]] [--irf-tend 60]
    Open-source BEM solve with Capytaine (WAMIT replacement) -> WEC-Sim .h5.
translate <wecSimInputFile.m> [-o out.py]
    Translate a MATLAB input file into an equivalent pywecsim Python script.
slx <model.slx>
    Print the WEC-Sim topology (bodies, constraints, PTOs, moorings) found in a Simulink model.
"""
from __future__ import annotations

import argparse
import os
import sys


def _run(a):
    from . import wecSim
    from .io.matlab_input import load_wecsim_case
    m = load_wecsim_case(a.case_dir, a.input)
    cwd = os.getcwd()
    os.chdir(a.case_dir)
    try:
        out = wecSim(m["simu"], m["waves"], m["body"], m.get("constraint"), m.get("pto"), m.get("mooring"))
    finally:
        os.chdir(cwd)
    for i, b in enumerate(out.bodies, 1):
        pos = b.position
        print(f"body({i}) {b.name}: max |disp| = {abs(pos - pos[0]).max(0).round(4)}")
    for p in out.ptos:
        n = len(p.time) // 2
        print(f"{p.name}: mean absorbed power (2nd half) = {-p.powerInternalMechanics[n:].sum(1).mean():.6g} W")
    if a.save:
        out.save_mat(a.save)
    if a.h5:
        out.save_h5(a.h5)
    if a.paraview:
        from .io.paraview import write_paraview
        pvd = write_paraview(out, m["simu"], m["body"], m["waves"] if not isinstance(m["waves"], list) else m["waves"][0],
                             path=os.path.join(a.case_dir, "vtk"))
        print("ParaView collection:", pvd)
    if a.plot:
        import matplotlib.pyplot as plt
        out.plotResponse(1, 3)
        plt.show()


def _mcr(a):
    from .mcr import wecSimMCR
    res = wecSimMCR(a.case_dir, parallel=a.parallel, n_jobs=a.jobs)
    rows = []
    for r in res:
        row = {**{k: (v.item() if hasattr(v, "item") else v) for k, v in r["case"].items()}, **r.get("summary", {})}
        rows.append(row)
        print(row)
    if a.csv:
        import csv
        with open(a.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader(); w.writerows(rows)


def _bemio(a):
    from .io import bemio_compat
    target = a.target
    if os.path.isdir(target):
        out = bemio_compat.generate_hydro_data(target)
    else:
        from .io.matlab_input import run_matlab_script
        out = run_matlab_script(target)
    print(out)


def _bem(a):
    from .bem.wamit_like import run_case
    from .bemio import excitation_irf, radiation_irf, radiation_irf_ss, read_capytaine, write_bemio_h5
    _, outputs = run_case(a.config)
    nc = outputs["nc"]
    print("BEM results:", nc)
    if a.h5 is not None:
        hydro = read_capytaine(str(nc))
        hydro = radiation_irf(hydro, a.irf_tend)
        hydro = radiation_irf_ss(hydro)
        hydro = excitation_irf(hydro, a.irf_tend)
        print("WEC-Sim h5:", write_bemio_h5(hydro, a.h5 or None))


def _translate(a):
    from .io.matlab_input import translate_input_file
    code = translate_input_file(a.input, strict=False)
    if a.o:
        open(a.o, "w").write(code)
    else:
        print(code)


def _slx(a):
    from .io.slx import read_slx
    print(read_slx(a.model).summary())


def main(argv=None):
    p = argparse.ArgumentParser(prog="pywecsim", description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run"); r.add_argument("case_dir"); r.add_argument("--input", default="wecSimInputFile.m")
    r.add_argument("--save"); r.add_argument("--h5"); r.add_argument("--plot", action="store_true")
    r.add_argument("--paraview", action="store_true"); r.set_defaults(fn=_run)
    m = sub.add_parser("mcr"); m.add_argument("case_dir"); m.add_argument("--parallel", action="store_true")
    m.add_argument("--jobs", type=int); m.add_argument("--csv"); m.set_defaults(fn=_mcr)
    b = sub.add_parser("bemio"); b.add_argument("target"); b.set_defaults(fn=_bemio)
    c = sub.add_parser("bem"); c.add_argument("config")
    c.add_argument("--h5", nargs="?", const="", default=None, help="also post-process into a WEC-Sim .h5")
    c.add_argument("--irf-tend", type=float, default=60.0); c.set_defaults(fn=_bem)
    t = sub.add_parser("translate"); t.add_argument("input"); t.add_argument("-o"); t.set_defaults(fn=_translate)
    s = sub.add_parser("slx"); s.add_argument("model"); s.set_defaults(fn=_slx)
    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
