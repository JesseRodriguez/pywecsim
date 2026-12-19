"""SW-11: short-wave convergence of the BEM probe fields, excitation and radiation coefficients.

At the five SWELL regular-wave periods (T = 0.8, 0.9, 1.0, 1.2, 1.5 s) this script

1. re-solves the BEM of L0 (D1), L8 (D5), L5 (D1 D3 D5) and L7 (D1-D5) with axisymmetric float
   meshes from 16 x 5 to 128 x 40 panels (azimuth x profile), with and without an interior lid;
2. evaluates the diffracted field eta_D and the radiated fields eta_R at WP1-13 with the default
   field evaluation (John's eigenfunction expansion) and with three alternatives: tighter series
   tolerances, Capytaine's Green function for the near probes, Capytaine's Green function
   everywhere;
3. compares the field change under refinement (finest mesh and Richardson extrapolation as the
   reference) with the measurement repeatability of layer (b)/(c), and reports the NRMSE against
   the measured diffracted/radiated fields for every mesh;
4. ``--stage sens``: report-only sensitivity of the field to device-position offsets, float draft,
   hinge position and probe-position uncertainty (nothing is fitted to the probe fields);
   ``--stage sigma`` repeats the position draws at sigma = 3 cm to test the scaling with sigma.

Results: ``docs/assets/swell/convergence.{json,png}`` and ``convergence_sensitivity.json``.  BEM files: ``_cache/conv/``.

    python -I convergence.py [--stage all|bem|report|sens] [--jobs 5]
"""
from __future__ import annotations

import argparse
import contextlib
import functools
import json
import logging
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bem  # noqa: E402
import swell_common as sc  # noqa: E402
from layer_b import P, WIN, _conv, meas_regular, nrmse, ref_probe  # noqa: E402

OMEGA = np.array(sorted({round(2 * np.pi / s.period, 10) for s in sc.REGULAR}))
LAYOUTS = ["L0", "L8", "L5", "L7"]
LEVELS = [(16, 5), (32, 10), (64, 20), (128, 40)]     # refinement ratio 2 in both directions
BASE = (32, 10)                                       # the mesh used by bem.py / layers (a)-(e)
CDIR = sc.CACHE / "conv"
PROBES = list(range(1, 14))                           # WP1-13
SHORT = (0.8, 0.9)
FIELD_VARIANTS = ("eigen", "eigen_tight", "near_capytaine", "capytaine")


# ---------------------------------------------------------------------------
# BEM
# ---------------------------------------------------------------------------

@contextlib.contextmanager
def geometry(draft=None, hinge_dx=None, hinge_dz=None):
    """Temporarily change the float draft / hinge position used by :mod:`bem`."""
    old = sc.DRAFT, sc.HINGE_DX, sc.HINGE_DZ
    try:
        sc.DRAFT = old[0] if draft is None else draft
        sc.HINGE_DX = old[1] if hinge_dx is None else hinge_dx
        sc.HINGE_DZ = old[2] if hinge_dz is None else hinge_dz
        yield
    finally:
        sc.DRAFT, sc.HINGE_DX, sc.HINGE_DZ = old


def device_spec(n_theta, n_z, lid=False):
    from wecsim.array.linear import DeviceSpec
    from wecsim.bem import BodySpec
    mesh = bem.float_mesh(n_theta, n_z)
    body = BodySpec(mesh=mesh, name="float", cg=(0.0, 0.0, -0.05), dofs=["Pitch"],
                    rotation_center=tuple(bem.hinge_point(0.0)), mass=sc.M_FLOAT,
                    inertia=np.array([[sc.I_FLOAT_A + sc.I_ARM_A]]), symmetry=False, lid=bool(lid))
    return DeviceSpec(bodies=[body], name="wavestar", contact_rtol=0.0)


def solve(devices, n_theta, n_z, lid=False, offsets=None, heading_offset=None, tag_extra="",
          n_jobs=5, draft=None, hinge_dx=None, hinge_dz=None):
    """Cached ArrayBEM of ``devices`` at the regular-wave frequencies (no wall images)."""
    from wecsim.array.linear import ArrayBEM
    with geometry(draft, hinge_dx, hinge_dz):
        pos, head, parent = bem.layout_positions(devices, 0)
        if offsets is not None:
            pos = pos + np.asarray(offsets, float)
        if heading_offset is not None:
            head = head + np.asarray(heading_offset, float)
        arr = ArrayBEM(device_spec(n_theta, n_z, lid), pos, OMEGA, wave_directions=[0.0],
                       water_depth=sc.DEPTH, rho=sc.RHO, g=sc.G, lid=bool(lid), orientations=head)
        arr.parent = parent
        tag = "D" + "".join(map(str, devices)) + f"_m{n_theta}x{n_z}_lid{int(lid)}{tag_extra}"
        CDIR.mkdir(parents=True, exist_ok=True)
        arr.solve(cache=CDIR / f"bem_{tag}.nc", n_jobs=n_jobs)
        arr._prepare_templates()        # build the mesh inside the geometry context
        _ = arr.body
    return arr


@contextlib.contextmanager
def tight_series(tol_panel=1e-11, tol_multipole=1e-12):
    """Tighter truncation of the eigenfunction / cylindrical-harmonic series in ``free_surface_transfer``."""
    import wecsim.array.linear as lin
    f0, m0 = lin._finite_depth_potential, lin._multipole_potential
    lin._finite_depth_potential = functools.partial(f0, tol=tol_panel)
    lin._multipole_potential = functools.partial(m0, tol=tol_multipole)
    try:
        yield
    finally:
        lin._finite_depth_potential, lin._multipole_potential = f0, m0


def probe_xy(probes=PROBES):
    return np.array([sc.PROBE_XY[p] for p in probes], float)


def fields(arr, variant="eigen", pts=None):
    """``eta_D`` ``(nw, np)`` per unit incident at the origin, ``eta_R`` ``(nw, n_dev, np)``."""
    pts = probe_xy() if pts is None else pts
    kw = {}
    ctx = contextlib.nullcontext()
    if variant == "eigen_tight":
        ctx = tight_series()
    elif variant == "near_capytaine":
        kw = {"near_distance": 0.15}            # every probe within 0.15 m of a panel: exact panel integration
    elif variant == "capytaine":
        kw = {"field_method": "bem"}
    with ctx:
        fs = arr.free_surface_transfer(pts, mask_inside=True, **kw)
    return fs.eta_diffraction.values[:, 0, :], fs.eta_radiation.values


def coefficients(arr):
    r = bem.reduce_images(arr)
    n = r["n_real"]
    return {"F": r["F"], "A": r["A"][:, np.arange(n), np.arange(n)], "B": r["B"][:, np.arange(n), np.arange(n)],
            "A_full": r["A"], "B_full": r["B"]}


# ---------------------------------------------------------------------------
# measurements (validation data: only compared against, never fitted)
# ---------------------------------------------------------------------------

def measured(L):
    f = sc.CACHE / f"conv_meas_{L}.npz"
    if f.exists():
        z = np.load(f, allow_pickle=True)
        return {k: z[k] for k in z.files}
    devs = sc.LAYOUTS[L]
    names, oms, D, R, TH = [], [], [], [], []
    for s in sc.REGULAR:
        om, Dm, d = meas_regular(L, s)
        t = d["time"]
        ref = sc.harmonic_fit(t, d["waveElevation_UD"][ref_probe(devs) - 1], om, *WIN)[0]
        Rm = sc.harmonic_fit(t, d["waveElevation_UM"][P - 1] - d["waveElevation_WE"][P - 1], om, *WIN)[:, 0] / ref
        th = sc.DATA_SIGN * sc.harmonic_fit(t, d["angularPos_UM"], om, *WIN)[:, 0] / ref
        names.append(s.name)
        oms.append(om)
        D.append(Dm)
        R.append(Rm)
        TH.append(th)
    out = {"names": np.array(names), "omega": np.array(oms), "D": np.array(D), "R": np.array(R),
           "theta": np.array(TH)}
    sc.CACHE.mkdir(parents=True, exist_ok=True)
    np.savez(f, **out)
    return out


def model_fields(eD, eR, meas, devices):
    """Model diffracted (per unit incident at the first device) and radiated (measured motion) fields
    at WP1-13 for every regular record: ``(n_rec, 13)`` each."""
    X0 = sc.DEVICE_XY[devices[0]][0]
    MD, MR = [], []
    for om, th in zip(meas["omega"], meas["theta"]):
        i = int(np.argmin(np.abs(OMEGA - om)))
        k = float(sc.wavenumber(om)[0])
        MD.append(eD[i] * np.exp(-1j * k * X0))
        MR.append(th @ eR[i])
    return np.array(MD), np.array(MR)


def period_of(name):
    return sc.SS[str(name)].period


def richardson(f1, f2, f3, r=2.0):
    """Richardson extrapolation of the vector sequence f1 (coarse) -> f3 (fine) with the observed order."""
    e21, e32 = np.linalg.norm(f2 - f1), np.linalg.norm(f3 - f2)
    p = float(np.log(e21 / e32) / np.log(r)) if e32 > 0 and e21 > 0 else np.nan
    p_use = p if np.isfinite(p) and 0.5 < p < 4.0 else 2.0
    return f3 + (f3 - f2) / (r ** p_use - 1.0), p


# ---------------------------------------------------------------------------
# stages
# ---------------------------------------------------------------------------

def stage_bem(n_jobs):
    for L in LAYOUTS:
        devs = sc.LAYOUTS[L]
        for nt, nz in LEVELS:
            jobs = n_jobs if nt * nz * len(devs) <= 7000 else max(1, min(n_jobs, 2))
            solve(devs, nt, nz, False, n_jobs=jobs)
        for nt, nz in [(32, 10), (64, 20)]:
            solve(devs, nt, nz, True, n_jobs=n_jobs)


def repeatability():
    b = json.loads((sc.ASSETS / "layer_b.json").read_text())["layouts"]
    c = json.loads((sc.ASSETS / "layer_c.json").read_text())["layouts"]
    return {L: {"D_RSS2": b[L]["repeatability"]["RSS2"], "D_RSS4": b[L]["repeatability"]["RSS4"],
                "D_RSS2_rms": b[L]["repeatability"]["RSS2_rms"], "D_RSS4_rms": b[L]["repeatability"]["RSS4_rms"],
                "R_RSS2": c[L]["repeatability"]["RSS2"], "R_RSS4": c[L]["repeatability"]["RSS4"]}
            for L in LAYOUTS}


def _norm_change(M, Mref, meas):
    """Field change per record, normalised like the NRMSE: ||M - Mref|| / ||meas||."""
    return np.sqrt(np.sum(np.abs(M - Mref) ** 2, 1) / np.sum(np.abs(meas) ** 2, 1))


def stage_report():
    rep = repeatability()
    out = {"omega": OMEGA, "periods_s": 2 * np.pi / OMEGA, "levels": [f"{a}x{b}" for a, b in LEVELS],
           "base": f"{BASE[0]}x{BASE[1]}", "probes": PROBES, "layouts": {}, "repeatability": rep}
    lam = 2 * np.pi / sc.wavenumber(OMEGA.max())[0]
    out["wavelength_min_m"] = float(lam)
    for L in LAYOUTS:
        devs = sc.LAYOUTS[L]
        meas = measured(L)
        per = np.array([period_of(n) for n in meas["names"]])
        res = {"records": meas["names"].tolist(), "period": per, "levels": {}, "lid": {}, "field_eval": {}}
        F, Dm, Rm = {}, {}, {}
        for nt, nz in LEVELS:
            arr = solve(devs, nt, nz, False)
            eD, eR = fields(arr)
            MD, MR = model_fields(eD, eR, meas, devs)
            co = coefficients(arr)
            key = f"{nt}x{nz}"
            F[key], Dm[key], Rm[key] = co, MD, MR
            mesh = arr.body.mesh
            size = float(np.sqrt(np.asarray(mesh.faces_areas).max()))
            res["levels"][key] = {"panels_per_float": nt * nz, "max_panel_size_m": size,
                                  "panel_over_lambda_min": size / lam,
                                  "nrmse_D": [nrmse(a, b) for a, b in zip(MD, meas["D"])],
                                  "nrmse_R": [nrmse(a, b) for a, b in zip(MR, meas["R"])]}
        keys = list(Dm)
        ref = keys[-1]
        DR, p_D = richardson(*(Dm[k].ravel() for k in keys[-3:]))
        RR, p_R = richardson(*(Rm[k].ravel() for k in keys[-3:]))
        DR, RR = DR.reshape(Dm[ref].shape), RR.reshape(Rm[ref].shape)
        res["richardson_order"] = {"D": p_D, "R": p_R}
        res["richardson_nrmse_D"] = [nrmse(a, b) for a, b in zip(DR, meas["D"])]
        res["richardson_nrmse_R"] = [nrmse(a, b) for a, b in zip(RR, meas["R"])]
        for k in keys:
            lv = res["levels"][k]
            lv["dD_vs_finest"] = _norm_change(Dm[k], Dm[ref], meas["D"])
            lv["dR_vs_finest"] = _norm_change(Rm[k], Rm[ref], meas["R"])
            lv["dD_vs_richardson"] = _norm_change(Dm[k], DR, meas["D"])
            lv["dR_vs_richardson"] = _norm_change(Rm[k], RR, meas["R"])
            lv["dD_rel_model"] = np.sqrt(np.sum(np.abs(Dm[k] - Dm[ref]) ** 2, 1) / np.sum(np.abs(Dm[ref]) ** 2, 1))
            lv["dF_rel"] = np.abs(F[k]["F"] / F[ref]["F"] - 1).max(1)          # per omega, worst device
            lv["dA_rel"] = (np.abs(F[k]["A"] - F[ref]["A"]) / np.abs(F[ref]["A"])).max(1)
            lv["dB_rel"] = (np.abs(F[k]["B"] - F[ref]["B"]) / np.abs(F[ref]["B"])).max(1)
            # coupling terms of the arrays: change relative to the largest diagonal term
            nd = len(devs)
            if nd > 1:
                off = ~np.eye(nd, dtype=bool)
                lv["dB_offdiag_rel"] = (np.abs(F[k]["B_full"] - F[ref]["B_full"])[:, off].max(1)
                                        / np.abs(F[ref]["B"]).max(1))
                lv["dA_offdiag_rel"] = (np.abs(F[k]["A_full"] - F[ref]["A_full"])[:, off].max(1)
                                        / np.abs(F[ref]["A"]).max(1))
        # lid on/off
        for nt, nz in [(32, 10), (64, 20)]:
            a0, a1 = solve(devs, nt, nz, False), solve(devs, nt, nz, True)
            D0, R0 = model_fields(*fields(a0), meas, devs)
            D1, R1 = model_fields(*fields(a1), meas, devs)
            c0, c1 = coefficients(a0), coefficients(a1)
            res["lid"][f"{nt}x{nz}"] = {
                "dD": _norm_change(D1, D0, meas["D"]), "dR": _norm_change(R1, R0, meas["R"]),
                "dF_rel": np.abs(c1["F"] / c0["F"] - 1).max(1),
                "dB_rel": (np.abs(c1["B"] - c0["B"]) / np.abs(c0["B"])).max(1),
                "nrmse_D": [nrmse(a, b) for a, b in zip(D1, meas["D"])]}
        # field evaluation
        for nt, nz in [BASE, LEVELS[-1]]:
            arr = solve(devs, nt, nz, False)
            base = model_fields(*fields(arr, "eigen"), meas, devs)
            row = {}
            for v in FIELD_VARIANTS[1:]:
                Dv, Rv = model_fields(*fields(arr, v), meas, devs)
                row[v] = {"dD": _norm_change(Dv, base[0], meas["D"]), "dR": _norm_change(Rv, base[1], meas["R"])}
            res["field_eval"][f"{nt}x{nz}"] = row
        out["layouts"][L] = res
        b = res["levels"][f"{BASE[0]}x{BASE[1]}"]
        print(L, "p_D=%.2f" % p_D, "base dD(finest) max short %.3f ctrl %.3f | rep RSS2 %.3f RSS4 %.3f" % (
            np.max(b["dD_vs_finest"][np.isin(per, SHORT)]), np.max(b["dD_vs_finest"][~np.isin(per, SHORT)]),
            rep[L]["D_RSS2"], rep[L]["D_RSS4"]), flush=True)
    sc.save_json(out, "convergence.json")
    figure(out)
    return out


# ---------------------------------------------------------------------------
# sensitivity (report only)
# ---------------------------------------------------------------------------

def stage_sens(n_jobs, n_draws=12, sigma_dev=0.01, sigma_probe=0.01, seed=11, geometry_checks=True,
               out_name="convergence_sensitivity.json"):
    """Report-only sensitivity.  ``stage_sigma`` reruns the position draws (same seed, so the same
    standard-normal draws scaled by sigma) at a second sigma to test the linear scaling."""
    rng = np.random.default_rng(seed)
    out = {"sigma_device_m": sigma_dev, "sigma_probe_m": sigma_probe, "n_draws": n_draws, "layouts": {}}
    for L in LAYOUTS:
        devs = sc.LAYOUTS[L]
        meas = measured(L)
        per = np.array([period_of(n) for n in meas["names"]])
        nt, nz = BASE
        arr = solve(devs, nt, nz, False, n_jobs=n_jobs)
        D0, R0 = model_fields(*fields(arr), meas, devs)
        res = {"records": meas["names"].tolist(), "period": per,
               "nrmse_D_nominal": [nrmse(a, b) for a, b in zip(D0, meas["D"])],
               "nrmse_R_nominal": [nrmse(a, b) for a, b in zip(R0, meas["R"])]}

        def summarise(Ds, Rs):
            # draws that put a probe inside a float (NaN field; only at sigma >~ 2 cm) are dropped
            ok = [j for j in range(len(Ds)) if np.all(np.isfinite(Ds[j])) and np.all(np.isfinite(Rs[j]))]
            Ds, Rs = [Ds[j] for j in ok], [Rs[j] for j in ok]
            dD = np.array([_norm_change(D, D0, meas["D"]) for D in Ds])
            dR = np.array([_norm_change(R, R0, meas["R"]) for R in Rs])
            nD = np.array([[nrmse(a, b) for a, b in zip(D, meas["D"])] for D in Ds])
            return {"dD_rms": np.sqrt(np.mean(dD ** 2, 0)), "dR_rms": np.sqrt(np.mean(dR ** 2, 0)),
                    "nrmse_D_p05": np.percentile(nD, 5, 0), "nrmse_D_p95": np.percentile(nD, 95, 0),
                    "nrmse_D_min": nD.min(0), "n_valid": len(ok)}

        # (1) device positions: independent N(0, sigma) offsets of every device in x and y
        Ds, Rs = [], []
        for j in range(n_draws):
            off = rng.normal(0.0, sigma_dev, (len(devs), 2))
            a = solve(devs, nt, nz, False, offsets=off, tag_extra=f"_pos{seed}_{j}" + ("" if sigma_dev == 0.01 else f"_s{sigma_dev:g}"), n_jobs=n_jobs)
            D, R = model_fields(*fields(a), meas, devs)
            Ds.append(D)
            Rs.append(R)
        res["device_position"] = summarise(Ds, Rs)
        # (2) float draft +-5 mm, hinge position +-1 cm (deterministic one-at-a-time)
        geo = {}
        for name, kw in ({} if not geometry_checks else {"draft-5mm": {"draft": sc.DRAFT - 0.005}, "draft+5mm": {"draft": sc.DRAFT + 0.005},
                         "hinge_dx-1cm": {"hinge_dx": sc.HINGE_DX - 0.01}, "hinge_dx+1cm": {"hinge_dx": sc.HINGE_DX + 0.01},
                         "hinge_dz-1cm": {"hinge_dz": sc.HINGE_DZ - 0.01}, "hinge_dz+1cm": {"hinge_dz": sc.HINGE_DZ + 0.01}
                         }).items():
            a = solve(devs, nt, nz, False, tag_extra="_" + name, n_jobs=n_jobs, **kw)
            with geometry(**kw):
                D, R = model_fields(*fields(a), meas, devs)
            c0, c1 = coefficients(arr), coefficients(a)
            geo[name] = {"dD": _norm_change(D, D0, meas["D"]), "dR": _norm_change(R, R0, meas["R"]),
                         "nrmse_D": [nrmse(x, y) for x, y in zip(D, meas["D"])],
                         "dF_rel": np.abs(c1["F"] / c0["F"] - 1).max(1)}
        if geometry_checks:
            res["geometry"] = geo
        # (3) probe positions: WP1-13 and the reference probe, independent N(0, sigma) in x and y
        pts0 = probe_xy()
        Ds = []
        Rs = []
        allpts = []
        refdx = []
        for j in range(n_draws * 4):
            allpts.append(pts0 + rng.normal(0.0, sigma_probe, pts0.shape))
            refdx.append(rng.normal(0.0, sigma_probe))
        eD, eR = fields(arr, pts=np.vstack(allpts))
        npb = len(pts0)
        for j in range(len(allpts)):
            sl = slice(j * npb, (j + 1) * npb)
            D, R = model_fields(eD[:, sl], eR[:, :, sl], meas, devs)
            # the field is normalised by the Test-1 elevation at the reference probe: an x error of
            # that probe shifts the phase of the whole measured field by k dx
            kk = sc.wavenumber(meas["omega"])[:, None]
            Ds.append(D * np.exp(-1j * kk * refdx[j]))
            Rs.append(R * np.exp(-1j * kk * refdx[j]))
        res["probe_position"] = summarise(Ds, Rs)
        out["layouts"][L] = res
        print(L, "dD rms: device %s probe %s" % (np.round(res["device_position"]["dD_rms"], 3),
                                                 np.round(res["probe_position"]["dD_rms"], 3)), flush=True)
    sc.save_json(out, out_name)
    if geometry_checks:
        figure(json.loads((sc.ASSETS / "convergence.json").read_text()), json.loads(json.dumps(out, default=_conv)))
    return out


def stage_sigma(n_jobs, sigma=0.03):
    """Second position sigma (device and probe), to check that the field change scales linearly
    with sigma (the 1 cm results are extrapolated in swell.md).  Writes
    ``convergence_sensitivity_sigma{mm}mm.json``."""
    return stage_sens(n_jobs, sigma_dev=sigma, sigma_probe=sigma, geometry_checks=False,
                      out_name=f"convergence_sensitivity_sigma{int(round(sigma * 1000))}mm.json")


# ---------------------------------------------------------------------------
# figure
# ---------------------------------------------------------------------------

def figure(out, sens=None):
    """Four panels: field change under refinement, NRMSE against the measurement, coefficient
    change, and (if ``sens`` is given) the other short-wave candidates against repeatability."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    if sens is None and (sc.ASSETS / "convergence_sensitivity.json").exists():
        sens = json.loads((sc.ASSETS / "convergence_sensitivity.json").read_text())
    fig, axs = plt.subplots(1, 4, figsize=(19, 4.8))
    npan = [out["layouts"]["L0"]["levels"][k]["panels_per_float"] for k in out["levels"]]
    nb = BASE[0] * BASE[1]
    for i, L in enumerate(LAYOUTS):
        res = out["layouts"][L]
        per = np.asarray(res["period"])
        sh = np.isin(per, SHORT)
        rep = out["repeatability"][L]
        for grp, ls, sel in (("T 0.8-0.9 s", "-", sh), ("T 1.0-1.5 s", "--", ~sh)):
            d = [np.max(np.asarray(res["levels"][k]["dD_vs_richardson"])[sel]) for k in out["levels"]]
            axs[0].loglog(npan, d, f"C{i}{ls}o", ms=4, label=f"{L} {grp}")
            n = [np.median(np.asarray(res["levels"][k]["nrmse_D"])[sel]) for k in out["levels"]]
            axs[1].semilogx(npan, n, f"C{i}{ls}o", ms=4, label=f"{L} {grp}")
        axs[0].axhline(rep["D_RSS2"], color=f"C{i}", lw=0.8, ls=":")
        axs[0].plot(nb * 1.08, np.max(res["lid"][f"{BASE[0]}x{BASE[1]}"]["dD"]), f"C{i}x", ms=7)
        axs[0].plot(nb * 0.92, np.max(res["field_eval"][f"{BASE[0]}x{BASE[1]}"]["capytaine"]["dD"]), f"C{i}+", ms=8)
        dF = [np.max(res["levels"][k]["dF_rel"]) for k in out["levels"][:-1]]
        dB = [np.max(res["levels"][k]["dB_rel"]) for k in out["levels"][:-1]]
        axs[2].loglog(npan[:-1], dF, f"C{i}-o", ms=4, label=f"{L} |F|")
        axs[2].loglog(npan[:-1], dB, f"C{i}--s", ms=4, label=f"{L} B")
    axs[0].plot([], [], "kx", label="lid on vs off (32x10)")
    axs[0].plot([], [], "k+", label="Capytaine GF field (32x10)")
    axs[0].plot([], [], "k:", label="RSS2 repeatability")
    axs[0].set_title("Diffracted-field change vs Richardson limit\n(max over records, / ||measured||)")
    axs[1].set_title("NRMSE against measured diffracted field\n(median over records)")
    axs[2].set_title("Excitation / radiation damping\nchange vs 128x40 (max over T)")
    for a in axs[:3]:
        a.set_xlabel("panels per float")
        a.grid(alpha=0.3, which="both")
        a.axvline(nb, color="k", lw=0.6)
    axs[0].legend(fontsize=6, ncol=2, loc="center right")
    axs[2].legend(fontsize=6, ncol=2)
    if sens is not None:
        ax = axs[3]
        cats = ["mesh 32x10", "device pos.", "probe pos.", "draft ±5 mm", "repeat RSS2", "NRMSE"]
        w = 0.2
        for i, L in enumerate(LAYOUTS):
            res, sr = out["layouts"][L], sens["layouts"][L]
            sh = np.isin(np.asarray(res["period"]), SHORT)
            geo = max(np.max(np.asarray(sr["geometry"][g]["dD"])[sh]) for g in ("draft-5mm", "draft+5mm"))
            vals = [np.max(np.asarray(res["levels"][f"{BASE[0]}x{BASE[1]}"]["dD_vs_richardson"])[sh]),
                    np.max(np.asarray(sr["device_position"]["dD_rms"])[sh]),
                    np.max(np.asarray(sr["probe_position"]["dD_rms"])[sh]), geo,
                    out["repeatability"][L]["D_RSS2"], np.median(np.asarray(res["levels"][f"{BASE[0]}x{BASE[1]}"]["nrmse_D"])[sh])]
            ax.bar(np.arange(len(cats)) + (i - 1.5) * w, vals, w, color=f"C{i}", label=L)
        ax.set_xticks(np.arange(len(cats)), cats, rotation=30, fontsize=8)
        ax.set_yscale("log")
        ax.set_title("T = 0.8-0.9 s, diffracted field: change\nper candidate (σ = 1 cm), repeatability, NRMSE")
        ax.grid(alpha=0.3, axis="y", which="both")
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(sc.ASSETS / "convergence.png", dpi=110)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--stage", default="all", choices=["all", "bem", "report", "sens", "sigma"])
    ap.add_argument("--jobs", type=int, default=5)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    if a.stage in ("all", "bem"):
        stage_bem(a.jobs)
    if a.stage in ("all", "report"):
        stage_report()
    if a.stage in ("all", "sens"):
        stage_sens(a.jobs)
    if a.stage in ("all", "sigma"):
        stage_sigma(a.jobs)


if __name__ == "__main__":
    main()
