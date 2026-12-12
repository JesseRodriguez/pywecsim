"""Paraview_Visualization/OSWEC_NonLinear_Viz: OSWEC flap with nonlinear hydro + pressure output.

``body(1).nonlinearHydro = 2`` (nonlinear buoyancy + Froude-Krylov on the instantaneous wetted
STL surface), ``body(2)`` non-hydro base, ``simu.pressure = 1`` (cell pressures logged) and
``simu.paraview.option = 1``. The ParaView files are written with
:func:`wecsim.io.paraview.write_paraview` (bodies with per-cell pressures + wave surface) into
``<outdir or app>/figures/vtk``; the pressure patch plots of userDefinedFunctions.m are drawn
with matplotlib.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "applications")))
from _common import cli, figdir, load_case, run_case, savefig  # noqa: E402

APP = "Paraview_Visualization/OSWEC_NonLinear_Viz"


def _geo(b, k):
    g = b.geometry
    return np.asarray(g[k] if isinstance(g, dict) else getattr(g, k), float)


def _patch(body, col, title, run_file, name, outdir, show):
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    v, f = _geo(body, "vertex"), _geo(body, "face").astype(int)
    if f.min() == 1:
        f = f - 1
    fig = plt.figure(figsize=(7, 5))
    ax = fig.add_subplot(projection="3d")
    pc = Poly3DCollection(v[f], cmap="jet", edgecolor="none")
    pc.set_array(np.asarray(col, float))
    ax.add_collection3d(pc)
    ax.set_xlim(v[:, 0].min(), v[:, 0].max())
    ax.set_ylim(v[:, 1].min(), v[:, 1].max())
    ax.set_zlim(v[:, 2].min(), v[:, 2].max())
    ax.set_box_aspect(np.ptp(v, axis=0))
    ax.view_init(30, -37.5 - 90)
    ax.set_xlabel("Length(m)")
    ax.set_ylabel("Width(m)")
    ax.set_zlabel("Height(m)")
    fig.colorbar(pc, ax=ax, shrink=0.7, label="pressure (Pa)")
    ax.set_title(title)
    savefig(fig, run_file, name, outdir, show)


def main(short=False, outdir=None, show=False) -> dict:
    from wecsim.io.paraview import write_paraview

    end_time = 64.0 if short else None
    case = load_case(APP)
    simu, flap = case["simu"], case["body"][0]
    assert simu.pressure == 1 and simu.paraview["option"] == 1
    assert flap.nonlinearHydro == 2 and case["body"][1].nonHydro == 1
    out = run_case(case, end_time=end_time)
    b = out.bodies[0]
    t = np.asarray(b.time)
    ph, pl, pnl = (np.asarray(b[k]) for k in ("cellPressures_hydrostatic", "cellPressures_waveLinear",
                                               "cellPressures_waveNonLinear"))
    nf = len(_geo(flap, "face"))
    assert ph.shape == pl.shape == pnl.shape == (len(t), nf)
    assert np.all(np.isfinite(ph)) and np.all(np.isfinite(pnl)) and np.all(np.isfinite(b.position))

    # hydrostatic pressures at rest integrate to the buoyancy (STL vs BEM volume within 10 %)
    norm, area = _geo(flap, "norm"), _geo(flap, "area").ravel()
    fz0 = -(ph[0] * norm[:, 2] * area).sum()
    rgv = simu.rho * simu.gravity * flap.volume
    assert abs(fz0 / rgv - 1) < 0.1, (fz0, rgv)
    # ... and the logged restoring force is that buoyancy minus the weight
    fr0 = np.asarray(b.forceRestoring)[0, 2]
    assert abs((fz0 - flap.mass * simu.gravity) / -fr0 - 1) < 1e-6, (fz0, fr0)
    # wave pressure amplitude ~ rho g a at the surface (regular wave H = 2.5 m)
    a = 0.5 * case["waves"].height
    m = t >= simu.rampTime
    pmax = np.abs(pnl[m]).max()
    assert 0.5 * simu.rho * simu.gravity * a < pmax < 1.5 * simu.rho * simu.gravity * a, pmax

    # nonlinear vs linear hydro: same order of flap pitch response
    lin = load_case(APP)
    lin["body"][0].nonlinearHydro = 0
    lin["simu"].pressure = 0
    out_lin = run_case(lin, end_time=end_time)
    amp_nl = 0.5 * np.ptp(np.asarray(b.position)[m, 4])
    amp_l = 0.5 * np.ptp(np.asarray(out_lin.bodies[0].position)[np.asarray(out_lin.bodies[0].time) >= simu.rampTime, 4])
    assert 0.6 < amp_nl / amp_l < 1.6, (amp_nl, amp_l)

    # userDefinedFunctions.m
    savefig(out.plotForces(1, 5), __file__, "forces_body1_pitch", outdir, show)
    savefig(out.plotResponse(1, 5), __file__, "response_body1_pitch", outdir, show)
    savefig(out.plotForces(2, 1), __file__, "forces_body2_surge", outdir, show)
    for col, title, name in ((ph.max(0), "Maximum hydrostatic pressure", "p_max_hydrostatic"),
                             (pl.max(0), "Maximum Linear pressure", "p_max_linear"),
                             (pnl.max(0), "Maximum Non-Linear pressure", "p_max_nonlinear"),
                             ((ph + pl).max(0), "Maximum Total Pressure: Hydrostatic + Linear", "p_max_total_linear"),
                             ((ph + pnl).max(0), "Maximum Total pressure: Hydrostatic + Non-Linear",
                              "p_max_total_nonlinear")):
        _patch(flap, col, title, __file__, name, outdir, show)

    # ParaView export every 2 s (WEC-Sim writes every output step; kept coarse for the repo)
    vtk = figdir(__file__, outdir) / "vtk" / Path(__file__).parent.name
    pvd = write_paraview(out, simu, case["body"], case["waves"], path=vtk, dt=2.0,
                         case_name="OSWEC_NonLinear_Viz")
    vtp = sorted((vtk / "bodies").glob("body1_*/*.vtp"))
    assert pvd.exists() and vtp and "nonlinear_wave_pressure" in vtp[-1].read_text()
    return {"pitch_amp_nonlinear_deg": float(np.degrees(amp_nl)), "pitch_amp_linear_deg": float(np.degrees(amp_l)),
            "buoyancy_from_pressures_MN": float(fz0 / 1e6), "rho_g_V_MN": float(rgv / 1e6),
            "max_nonlinear_wave_pressure_kPa": float(pmax / 1e3), "n_vtp_files": len(list(vtk.rglob("*.vtp")))}


if __name__ == "__main__":
    cli(main)
