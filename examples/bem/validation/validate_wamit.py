"""Validate pywecsim's BEM front end (Capytaine) against WEC-Sim's WAMIT data.

Cases (run all with ``python validate_wamit.py``, or pick ``--case rm3_gdf`` ...):

* ``rm3_gdf``  : RM3 float + spar, WAMIT's own panels (BEMIO/WAMIT/RM3/*.gdf, incl. the
                 IRR=1 free-surface panels), vs ``examples/RM3/hydroData/rm3.h5``.
* ``rm3_stl``  : RM3 from the WEC-Sim visualisation STLs (geometry/float.stl, plate.stl;
                 body frame = cg), refined, auto symmetry, generated lids, vs rm3.h5.
* ``rm3_cpt``  : the Capytaine RM3 case shipped with WEC-Sim (BEMIO/CAPYTAINE/rm3), re-run with
                 pywecsim and compared with the stored ``rm3_hydrodynamics.nc`` (Capytaine 2.3.1).
* ``oswec_gdf``/``oswec_stl`` : OSWEC flap + base (h = 10.9 m) vs ``examples/OSWEC/hydroData/oswec.h5``.

The WAMIT .h5 coefficients are normalized as in WEC-Sim's BEMIO (normalizeBEM.m):
A/rho, B/(rho*w), Fexc/(rho*g); they are re-dimensionalized here.
Plots (PNG) and ``summary.json`` are written next to this script.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import time
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import xarray as xr  # noqa: E402

os.environ.setdefault("CAPYTAINE_PROGRESS_BAR", "False")
import capytaine as cpt  # noqa: E402

from wecsim.bem import BodySpec, mesh as M, run_bem, save_wecsim_nc  # noqa: E402

HERE = Path(__file__).resolve().parent
import os
REF = Path(os.environ.get("PYWECSIM_REF", Path(__file__).resolve().parents[4] / "ref")) / "WEC-Sim" / "examples"
OUT = HERE / "results"
DOFS = ["Surge", "Sway", "Heave", "Roll", "Pitch", "Yaw"]
RHO, G = 1000.0, 9.81


def read_wamit_h5(path):
    """Dimensional WAMIT coefficients from a WEC-Sim BEMIO .h5 file (h5py dims = MATLAB order)."""
    h = h5py.File(path, "r")
    w = h["simulation_parameters/w"][()].ravel()
    nb = len([k for k in h if k.startswith("body")])
    out = {"w": w, "dirs": h["simulation_parameters/wave_dir"][()].ravel(), "bodies": []}
    for b in range(1, nb + 1):
        g = h[f"body{b}"]
        A = g["hydro_coeffs/added_mass/all"][()] * RHO                      # (6, 6Nb, Nw)
        B = g["hydro_coeffs/radiation_damping/all"][()] * RHO * w[None, None, :]
        Fe = (g["hydro_coeffs/excitation/re"][()] + 1j * g["hydro_coeffs/excitation/im"][()]) * RHO * G
        out["bodies"].append(dict(name=g["properties/name"][()].decode(), A=A, B=B, Fe=Fe,
                                  cg=g["properties/cg"][()].ravel(), cb=g["properties/cb"][()].ravel(),
                                  V=float(g["properties/disp_vol"][()].ravel()[0]),
                                  K=g["hydro_coeffs/linear_restoring_stiffness"][()] * RHO * G))
    return out


def pyw_coeffs(ds, names, ib, jb=None):
    """(A, B, Fe) of body ib as arrays (6, 6, Nw), (6, 6, Nw), (6, Ndir, Nw); jb = radiating body."""
    jb = ib if jb is None else jb
    nb = len(names)

    def dof(b, d):
        return d if nb == 1 else f"{names[b]}__{d}"
    ri = [dof(ib, d) for d in DOFS]
    rj = [dof(jb, d) for d in DOFS]
    A = ds.added_mass.sel(influenced_dof=ri, radiating_dof=rj).transpose("influenced_dof", "radiating_dof", "omega").values
    B = ds.radiation_damping.sel(influenced_dof=ri, radiating_dof=rj).transpose("influenced_dof", "radiating_dof", "omega").values
    F = ds.excitation_force.sel(influenced_dof=ri).transpose("influenced_dof", "wave_direction", "omega").values
    return A, B, F


def err_stats(a, b, w=None, wmax=None):
    """Errors normalized by the peak of the reference curve: median and max over frequency."""
    a, b = np.asarray(a), np.asarray(b)
    m = np.ones_like(b, bool) if (w is None or wmax is None) else (w <= wmax)
    m = m & np.isfinite(a)  # Capytaine returns NaN for kh < ~0.1 in finite depth (removed by readCAPYTAINE)
    den = np.max(np.abs(b[m])) + 1e-300
    e = np.abs(a[m] - b[m]) / den
    return float(np.median(e)), float(np.max(e))


def compare(ds, ref, names, *, title, png, wmax, label="pywecsim (Capytaine)", extra=None):
    """Compare A33, B33, |F1|, |F3|, |F5| (and A55/B55) of each body with the WAMIT reference."""
    w_ref = ref["w"]
    w = ds.omega.values
    nb = len(names)
    rows = [("A33", "added mass heave [kg]"), ("B33", "damping heave [Ns/m]"), ("A55", "added inertia pitch [kg m2]"),
            ("B55", "damping pitch [Nms]"), ("F1", "|Fexc| surge [N/m]"), ("F3", "|Fexc| heave [N/m]"),
            ("F5", "|Fexc| pitch [N]")]
    fig, axs = plt.subplots(len(rows), nb, figsize=(6 * nb, 2.3 * len(rows)), sharex=True, squeeze=False)
    stats = {}
    for ib in range(nb):
        A, B, F = pyw_coeffs(ds, names, ib)
        rb = ref["bodies"][ib]
        Ar = rb["A"][:, 6 * ib:6 * ib + 6, :]
        Br = rb["B"][:, 6 * ib:6 * ib + 6, :]
        Fr = rb["Fe"][:, 0, :]
        idir = int(np.argmin(np.abs(np.degrees(ds.wave_direction.values) - ref["dirs"][0])))
        series = {
            "A33": (A[2, 2], Ar[2, 2]), "B33": (B[2, 2], Br[2, 2]), "A55": (A[4, 4], Ar[4, 4]),
            "B55": (B[4, 4], Br[4, 4]), "F1": (np.abs(F[0, idir]), np.abs(Fr[0])),
            "F3": (np.abs(F[2, idir]), np.abs(Fr[2])), "F5": (np.abs(F[4, idir]), np.abs(Fr[4])),
        }
        st = {}
        for r, (key, lab) in enumerate(rows):
            ours, theirs = series[key]
            ref_on_w = np.interp(w, w_ref, theirs)
            st[key] = err_stats(ours, ref_on_w, w, wmax)
            ax = axs[r, ib]
            ax.plot(w_ref, theirs, "k-", lw=1.5, label="WAMIT (rm3/oswec.h5)")
            ax.plot(w, ours, "o-", ms=2.5, lw=1, color="C0", label=label)
            if extra is not None:
                ea, eb = extra[0], extra[1]
                if ib < len(eb["names"]):
                    Ae, Be, Fe_ = pyw_coeffs(ea, eb["names"], ib)
                    ser_e = {"A33": Ae[2, 2], "B33": Be[2, 2], "A55": Ae[4, 4], "B55": Be[4, 4],
                             "F1": np.abs(Fe_[0, 0]), "F3": np.abs(Fe_[2, 0]), "F5": np.abs(Fe_[4, 0])}
                    ax.plot(ea.omega.values, ser_e[key], "--", lw=1, color="C3", label=eb["label"])
            ax.set_ylabel(lab, fontsize=8)
            ax.axvline(wmax, color="0.7", lw=0.8, ls=":")
            ax.grid(alpha=0.3)
            ax.set_title(f"{names[ib]} {key}: median/max err {100*st[key][0]:.1f}% / {100*st[key][1]:.1f}%",
                         fontsize=8)
        axs[-1, ib].set_xlabel("omega [rad/s]")
        stats[names[ib]] = st
    axs[0, 0].legend(fontsize=7)
    fig.suptitle(title + f"  (errors relative to peak of WAMIT curve, omega <= {wmax:g} rad/s)", fontsize=10)
    fig.tight_layout()
    fig.savefig(png, dpi=110)
    plt.close(fig)
    return stats


def coupling_stats(ds, ref, names, wmax):
    """Body-to-body coupling: A(float heave, spar heave), B(...)."""
    if len(names) < 2:
        return {}
    A, B, _ = pyw_coeffs(ds, names, 0, 1)
    rb = ref["bodies"][0]
    w = ds.omega.values
    return {"A39": err_stats(A[2, 2], np.interp(w, ref["w"], rb["A"][2, 8]), w, wmax),
            "B39": err_stats(B[2, 2], np.interp(w, ref["w"], rb["B"][2, 8]), w, wmax)}


def hydrostatics_table(ds, ref, names):
    rows = {}
    for ib, n in enumerate(names):
        rb = ref["bodies"][ib]
        V = float(np.atleast_1d(ds.volume.values)[ib])
        cb = np.atleast_2d(ds.center_of_buoyancy.values)[ib]
        dofs = DOFS if len(names) == 1 else [f"{n}__{d}" for d in DOFS]
        K = ds.hydrostatic_stiffness.sel(influenced_dof=dofs, radiating_dof=dofs).values
        rows[n] = {"V": [V, rb["V"]], "cb_z": [float(cb[2]), float(rb["cb"][2])],
                   "K33": [float(K[2, 2]), float(rb["K"][2, 2])], "K55": [float(K[4, 4]), float(rb["K"][4, 4])]}
    return rows


# ---------------------------------------------------------------------------

def case_rm3_gdf(n_freq_step=1):
    ref = read_wamit_h5(REF / "RM3/hydroData/rm3.h5")
    W = REF / "BEMIO/WAMIT/RM3"
    w = ref["w"][::n_freq_step]
    specs = [BodySpec(mesh=W / "float.gdf", name="float", cg=(0, 0, -0.72), mesh_origin="cg", symmetry="auto"),
             BodySpec(mesh=W / "spar.gdf", name="spar", cg=(0, 0, -21.29), mesh_origin="cg", symmetry="auto")]
    return ref, specs, dict(omega=w, water_depth=np.inf, wave_directions=[0.0]), 3.9


def case_rm3_stl(n_freq_step=2):
    ref = read_wamit_h5(REF / "RM3/hydroData/rm3.h5")
    w = ref["w"][::n_freq_step]
    specs = [BodySpec(mesh=REF / "RM3/geometry/float.stl", name="float", cg=(0, 0, -0.72), mesh_origin="cg",
                      symmetry="auto", max_panel_size=0.7),
             BodySpec(mesh=REF / "RM3/geometry/plate.stl", name="spar", cg=(0, 0, -21.29), mesh_origin="cg",
                      symmetry="auto", max_panel_size=1.2)]
    return ref, specs, dict(omega=w, water_depth=np.inf, wave_directions=[0.0]), 3.5


def case_oswec_gdf(n_freq_step=4):
    ref = read_wamit_h5(REF / "OSWEC/hydroData/oswec.h5")
    W = REF / "BEMIO/WAMIT/OSWEC"
    w = ref["w"][ref["w"] <= 6.0][::n_freq_step]
    specs = [BodySpec(mesh=W / "flap.GDF", name="flap", cg=(0, 0, -3.9), mesh_origin="cg", symmetry="auto"),
             BodySpec(mesh=W / "base.GDF", name="base", cg=(0, 0, -10.9), mesh_origin="cg", symmetry="auto")]
    return ref, specs, dict(omega=w, water_depth=10.9, wave_directions=[0.0]), 4.0


def case_oswec_stl(n_freq_step=4):
    ref = read_wamit_h5(REF / "OSWEC/hydroData/oswec.h5")
    w = ref["w"][ref["w"] <= 6.0][::n_freq_step]
    specs = [BodySpec(mesh=REF / "OSWEC/geometry/flap.stl", name="flap", cg=(0, 0, -3.9), mesh_origin="cg",
                      symmetry="auto", max_panel_size=0.5),
             BodySpec(mesh=REF / "OSWEC/geometry/base.stl", name="base", cg=(0, 0, -10.9), mesh_origin="cg",
                      symmetry="auto", max_panel_size=0.5)]
    return ref, specs, dict(omega=w, water_depth=10.9, wave_directions=[0.0]), 4.0


def run_wamit_case(key, builder, summary, method="direct"):
    ref, specs, kw, wmax = builder()
    kw["method"] = method
    if method != "direct":
        key = f"{key}_{method}"
    t0 = time.perf_counter()
    ds = run_bem(specs, **kw)
    dt = time.perf_counter() - t0
    save_wecsim_nc(ds, OUT / key / f"{key}.nc")
    names = [s.name for s in specs]
    stats = compare(ds, ref, names, title=f"{key}: pywecsim/Capytaine vs WAMIT", png=HERE / f"{key}.png", wmax=wmax)
    summary[key] = {"runtime_s": round(dt, 1), "solve_s": ds.attrs["time_solve_s"], "n_omega": int(ds.sizes["omega"]),
                    "panels": ds.attrs["nb_panels"], "lid_panels": ds.attrs["nb_lid_panels"],
                    "errors(median,max)": stats, "coupling": coupling_stats(ds, ref, names, wmax),
                    "hydrostatics(pywecsim,WAMIT)": hydrostatics_table(ds, ref, names), "wmax": wmax}
    print(json.dumps({key: summary[key]}, indent=1))
    return ds


def run_rm3_cpt(summary):
    """Re-run the Capytaine RM3 example of WEC-Sim and compare with the stored .nc."""
    from capytaine.io.xarray import merge_complex_values
    d = REF / "BEMIO/CAPYTAINE/rm3"
    refds = merge_complex_values(xr.load_dataset(d / "outputs/rm3_hydrodynamics.nc"))
    om = refds.omega.values[4::8]
    specs = [BodySpec(mesh=d / "float.dat", name="rm3_float", cg=(0, 0, -0.72), lid_faces_max_radius=0.4),
             BodySpec(mesh=d / "spar.dat", name="rm3_spar", cg=(0, 0, -21.29), lid_faces_max_radius=0.4)]
    t0 = time.perf_counter()
    ds = run_bem(specs, omega=om, water_depth=np.inf, wave_directions=[0.0], green_function="capytaine",
                 method="indirect")  # same settings as BEMIO/CAPYTAINE/rm3/main.py
    dt = time.perf_counter() - t0
    res = {}
    for v in ("added_mass", "radiation_damping", "excitation_force", "hydrostatic_stiffness", "inertia_matrix"):
        a = ds[v]
        b = refds[v].sel(omega=om) if "omega" in refds[v].dims else refds[v]
        b = b.transpose(*a.dims).values
        a = a.values
        res[v] = float(np.max(np.abs(a - b)) / np.max(np.abs(b)))
    per_dof = {}
    for b in ("rm3_float", "rm3_spar"):
        for d in ("Surge", "Heave", "Pitch"):
            k = f"{b}__{d}"
            sel = dict(radiating_dof=k, influenced_dof=k)
            for v in ("added_mass", "radiation_damping"):
                a = ds[v].sel(**sel).values
                r = refds[v].sel(omega=om).sel(**sel).values
                per_dof[f"{v[:5]}_{k}"] = float(np.max(np.abs(a - r)) / np.max(np.abs(r)))
            a = np.abs(ds.excitation_force.sel(influenced_dof=k).isel(wave_direction=0).values)
            r = np.abs(refds.excitation_force.sel(omega=om, influenced_dof=k).isel(wave_direction=0).values)
            per_dof[f"Fexc_{k}"] = float(np.max(np.abs(a - r)) / np.max(np.abs(r)))
    summary["rm3_cpt"] = {"runtime_s": round(dt, 1), "n_omega": len(om), "max_err_rel_to_peak_vs_stored_nc": res,
                          "per_dof_max_err_vs_stored_nc": per_dof}
    ref = read_wamit_h5(REF / "RM3/hydroData/rm3.h5")
    names = ["rm3_float", "rm3_spar"]
    # full stored Capytaine dataset vs WAMIT, for context
    stats = compare(refds.assign_coords(radiating_dof=refds.radiating_dof.astype(str),
                                        influenced_dof=refds.influenced_dof.astype(str)),
                    ref, names, title="Capytaine 2.3.1 stored RM3 (WEC-Sim BEMIO/CAPYTAINE) vs WAMIT",
                    png=HERE / "rm3_cpt_stored_vs_wamit.png", wmax=3.9, label="stored Capytaine nc",
                    extra=(ds, {"names": names, "label": "pywecsim re-run"}))
    summary["rm3_cpt"]["stored_nc_vs_wamit(median,max)"] = stats
    print(json.dumps({"rm3_cpt": summary["rm3_cpt"]}, indent=1))


CASES = {"rm3_gdf": case_rm3_gdf, "rm3_stl": case_rm3_stl, "oswec_gdf": case_oswec_gdf, "oswec_stl": case_oswec_stl}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--case", action="append", choices=list(CASES) + ["rm3_cpt"])
    p.add_argument("--method", default="direct", choices=["indirect", "direct"])
    a = p.parse_args()
    logging.basicConfig(level=logging.WARNING)
    cpt.set_logging("ERROR")
    cases = a.case or ["rm3_cpt"] + list(CASES)
    sfile = HERE / "summary.json"
    summary = json.loads(sfile.read_text()) if sfile.exists() else {}
    for c in cases:
        if c == "rm3_cpt":
            run_rm3_cpt(summary)
        else:
            run_wamit_case(c, CASES[c], summary, method=a.method)
        sfile.write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
