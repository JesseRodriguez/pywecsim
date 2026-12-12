"""Paraview_Visualization/RM3_MoorDyn_Viz: RM3 + 3 catenary MoorDyn lines, ParaView export.

Irregular JONSWAP sea (Hs 2 m, Tp 8 s, 'Traditional' frequencies), ``ode45``, dt = 0.01 s,
``mooring(1).moorDyn = 1`` with 3 lines of 20 segments (``Mooring/lines.txt``),
``simu.paraview.option = 1``, ``simu.domainSize = 300``. MoorDyn writes ``*.out`` next to its
input file, so ``lines.txt`` is copied to a scratch directory (the reference folder is never
written). The ParaView collection (bodies, wave surface, mooring-line polylines with segment
tensions) is written by :func:`wecsim.io.paraview.write_paraview` into
``<outdir or app>/figures/vtk``.
"""
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "applications")))
from _common import app_dir, cli, figdir, load_case, run_case, savefig  # noqa: E402

APP = "Paraview_Visualization/RM3_MoorDyn_Viz"
FAIRLEADS = {1: (-3.0, 0.0, -10.0), 2: (1.5, 2.598, -10.0), 3: (1.5, -2.598, -10.0)}  # lines.txt


def main(short=False, outdir=None, show=False) -> dict:
    import matplotlib.pyplot as plt

    from wecsim.core.rotations import euler_xyz_to_rotmat
    from wecsim.io.paraview import write_paraview

    case = load_case(APP)
    simu, moor = case["simu"], case["mooring"][0]
    assert simu.solver == "ode45" and simu.paraview["option"] == 1 and moor.moorDynLines == 3
    src = Path(moor.moorDynInputFile)
    assert src.resolve() == (app_dir(APP) / "Mooring" / "lines.txt").resolve()
    with tempfile.TemporaryDirectory(prefix="moordyn_") as work:
        inp = Path(work) / "Mooring" / src.name
        inp.parent.mkdir()
        shutil.copy(src, inp)
        moor.moorDynInputFile = str(inp)
        out = run_case(case, end_time=20.0 if short else None)
        if not out.moorDyn:
            out.loadMoorDyn(moor.moorDynLines, str(inp), 1, 0)
    md = out.moorDyn[0]
    tl = np.asarray(md.Lines["Time"])
    ten = {k: np.asarray(md.Lines[f"FairTen{k}"]) for k in (1, 2, 3)}
    for b in out.bodies:
        assert np.all(np.isfinite(b.position))
    for v in ten.values():
        assert np.all(np.isfinite(v)) and v.min() > 0
    # lines 2 and 3 mirror each other about the x axis; head seas (0 deg) keep that symmetry
    sym = np.abs(ten[2] - ten[3]).max() / ten[2].max()
    assert sym < 1e-3, sym

    # coupling kinematics: the fairlead node of each line follows the spar (mooring reference
    # point X = mooring.orientation + disp; fairlead = X[:3] + R(X[3:]) p_local)
    mo = out.mooring[0]
    tm, X = np.asarray(mo["time"]), np.asarray(mo["position"])
    kin_err = 0.0
    for il, p_loc in FAIRLEADS.items():
        L = md[f"Line{il}"]
        nn = max(int(k[4:-2]) for k in L if k.startswith("Node") and k.endswith("px"))
        tt = np.asarray(L["Time"])
        for ti in np.linspace(tt[1], tt[-1], 5):
            j = int(np.argmin(np.abs(tm - ti)))
            node = np.array([np.interp(tm[j], tt, np.asarray(L[f"Node{nn}p{c}"])) for c in "xyz"])
            fl = X[j, :3] + euler_xyz_to_rotmat(*X[j, 3:]) @ np.asarray(p_loc)
            kin_err = max(kin_err, float(np.linalg.norm(node - fl)))
    assert kin_err < 0.02, kin_err

    # userDefinedFunctions.m
    savefig(case["waves"].plotElevation(), __file__, "elevation", outdir, show)
    savefig(out.plotResponse(1, 3), __file__, "response_body1_heave", outdir, show)
    savefig(out.plotResponse(2, 3), __file__, "response_body2_heave", outdir, show)
    savefig(out.plotForces(1, 3), __file__, "forces_body1_heave", outdir, show)
    savefig(out.plotForces(2, 5), __file__, "forces_body2_pitch", outdir, show)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for k, ls in zip((1, 2, 3), ("-", "--", "-.")):
        ax.plot(tl, ten[k] / 1e3, ls, label=f"FairTen {k}")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Fairlead Tension (kN)")
    ax.legend()
    ax.grid(alpha=0.3)
    savefig(fig, __file__, "fairlead_tensions", outdir, show)

    # ParaView export every 2 s (WEC-Sim writes every dtOut = 0.1 s; kept coarse for the repo)
    vtk = figdir(__file__, outdir) / "vtk" / Path(__file__).parent.name
    pvd = write_paraview(out, simu, case["body"], case["waves"], path=vtk, dt=2.0,
                         domainSize=simu.domainSize, case_name="RM3_MoorDyn_Viz")
    lines_vtp = sorted((vtk / "mooring").glob("mooring1_Line*/*.vtp"))
    assert pvd.exists() and lines_vtp and 'Name="tension"' in lines_vtp[0].read_text()
    return {"fairten1_max_kN": float(ten[1].max() / 1e3), "fairten2_max_kN": float(ten[2].max() / 1e3),
            "line_symmetry_rel": float(sym), "fairlead_kinematics_err_m": kin_err,
            "float_heave_std": float(np.std(np.asarray(out.bodies[0].position)[:, 2])),
            "n_vtp_files": len(list(vtk.rglob("*.vtp")))}


if __name__ == "__main__":
    cli(main)
