"""Triton 1:30 in the submerged (survival) configuration: WT23-28 (MHKDR 302).

    python submerged.py [--data DIR] [--out docs/assets/triton] [--variants wp4 wp1] [--jobs 24]

Configuration (D6 test plan p.4, D9 Sect. 4 and Table 1, waves log):

* the float is ballasted with 60.5 kg of lead (D9) until the system sinks and hangs from the two
  mooring floats; the hull is pressurised, so its full closed volume displaces water.  The lead
  position is not documented: it is put in the sump (z = -0.15 m, as the 1 kg trim ballast);
* the tendons are "slightly shortened" (D6) so that the ring clears the flume floor; the amount is
  not documented.  ``TENDON_SHORTENING`` = 0.25 m is the smallest value that keeps the ring 3 cm
  off the floor at the deepest submergence measured (0.84 m below the floating draft);
* survival mooring (D9 Table 1): upper line 1.67 m Spectra (stiff), lower line 8.8 m with a
  1.1 lb/in steel spring, anchors on the 20 m circle, the same 1.5 L line floats.

Hull depth.  The 31 hull pressure transducers (vented, psig) give the submergence: the median
over the transducers of (p - p_floating_still) rho^-1 g^-1, relative to the floating draft
(WT16 still water).  D9 reports that this agrees with PhaseSpace; the PhaseSpace z offset is
not consistent between the test days, so pressure is used.  The hull oscillates slowly
(period ~35 s model scale, D9: "~200 s full scale") between 0.16 and 0.84 m below the floating
draft, so a single BEM depth cannot represent a run.  The model is therefore solved at three
depths (``DEPTHS``, each a separate Capytaine run of the closed hull + ring at finite depth,
no symmetry) and every output is interpolated linearly in depth to the measured, low-passed
(0.05 Hz) submergence of each sample ("depth-matched" series; a quasi-static treatment of the
slow vertical motion, which the linear model does not excite).  Comparisons use the wave-
frequency band (> 0.2 Hz) for the motions.

WT23-25 are the seas of WT16-18 (WC-I7..I9), WT26-28 the 50-year contour (WC-I10..I12).  WT27
(trial 02) and WT28 have no PhaseSpace: only loads, strokes and pressures.
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
REPO = HERE.parents[2]
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

import triton_common as tc  # noqa: E402
import triton_data as td  # noqa: E402

CACHE = HERE / "_cache"
T_PRE = 100.0
LEAD_MASS = 60.5                 # D9 p.7
LEAD_Z = -0.15                   # assumed (sump), as the 1 kg trim ballast
TENDON_SHORTENING = 0.25         # assumed, see module docstring
DEPTHS = (0.25, 0.45, 0.65)      # BEM submergences below the floating draft [m]
SUB_K_UPPER = 2.0e4              # Spectra upper line (stiff; estimate)
SUB_K_LOWER = 1.1 * 175.127      # 1.1 lb/in steel spring in the lower line (D9 Table 1)
SUB_L_UPPER = 1.67               # D9 Table 1
SUB_L_LOWER = 8.8                # D9 Table 1
PAIRS = {"WT23": "WT16", "WT24": "WT17", "WT25": "WT18"}
#: D9 Table 5 (full scale, pk-pk): bow tendon tension fluctuation [kN] and bow PTO displacement [m]
D9_TABLE5 = {"WT16": dict(T_pp=8030.0, x_pp=2.82), "WT23": dict(T_pp=3960.0, x_pp=0.92),
             "WT17": dict(T_pp=7160.0, x_pp=2.54), "WT24": dict(T_pp=3560.0, x_pp=0.73)}
SCALE_F = 27000.0                # FS / model force factor used by OPI (Froude 30, fresh water)
SCALE_L = 30.0
from compare import VARIANTS  # noqa: E402

#: static-balance sensitivity cases (``--sens``).  With the documented lead mass the model is
#: 79-88 N too heavy in water and the StaticBalancePlugin holds it up with a constant lift on the
#: float; ``wp1_lead`` removes that weight from the lead (8.4 kg: the lead is inside the
#: pressurised hull, so its volume is already in the displaced volume), ``wp1_line`` uses the
#: documented 1.67 m upper mooring lines instead of the 1.05-1.26 m solved from the measured
#: still-water mooring tension, ``wp1_lead_line`` both.
LEAD_DEFICIT = 8.4
SENS = {"wp1_lead": dict(VARIANTS["wp1"], lead_mass=LEAD_MASS - LEAD_DEFICIT),
        "wp1_line": dict(VARIANTS["wp1"], line_fixed=True),
        "wp1_lead_line": dict(VARIANTS["wp1"], lead_mass=LEAD_MASS - LEAD_DEFICIT, line_fixed=True)}
SENS_RUNS = ("WT23", "WT24")

# ------------------------------------------------------------------------------ data
_P0 = None


def floating_pressure_reference(data=td.DEFAULT_DATA):
    global _P0
    if _P0 is None:
        r = td.load_run("WT16", data)
        P = np.asarray(r.raw["m"]["pressure"].Model, float)
        t_on, _ = td.wave_on_window(r)
        _P0 = P[r.t < t_on - 2.0].mean(0)
    return _P0


def hull_depth(run, data=td.DEFAULT_DATA, fc=0.05):
    """(depth, low-passed depth) below the floating draft [m] from the hull pressure transducers."""
    from scipy.signal import butter, sosfiltfilt
    P = np.asarray(run.raw["m"]["pressure"].Model, float)
    d = np.median((P - floating_pressure_reference(data)) * 6894.757 / (1000.0 * 9.81), axis=1)
    sos = butter(4, fc, fs=1.0 / run.dt, output="sos")
    return d, sosfiltfilt(sos, d)


# ------------------------------------------------------------------------------ model
def sub_params(p, depth, lead_mass=LEAD_MASS):
    """Model parameters of the submerged configuration with the hull ``depth`` below its floating
    draft: float + lead, ring raised by the tendon shortening relative to the float."""
    LEAD = float(lead_mass)
    import triton_params as tp
    q = json.loads(json.dumps(p))
    f = q["float"]
    m0, cg0 = f["mass"], np.asarray(f["cg"], float)
    lead = np.array([cg0[0], 0.0, LEAD_Z])
    m = m0 + LEAD
    cg = (m0 * cg0 + LEAD * lead) / m
    I = np.asarray(f["inertia"], float)
    d0, d1 = cg0 - cg, lead - cg
    par = lambda mm, r: mm * np.array([r[1] ** 2 + r[2] ** 2, r[0] ** 2 + r[2] ** 2, r[0] ** 2 + r[1] ** 2])  # noqa: E731
    I = I + par(m0, d0) + par(LEAD, d1)
    P = tp.mb.float_closed_panels(f["q"])
    f.update(mass=m, inertia=I.tolist(), dz=-depth, cg=(cg + [0, 0, -depth]).tolist(),
             closed_volume=tc.closed_volume(P), lead_mass=LEAD)
    dz_r = -depth + TENDON_SHORTENING
    r = q["ring"]
    r["cg"] = (np.asarray(r["cg"]) + [0, 0, dz_r]).tolist()
    r["dz"] = dz_r
    t = q["tendons"]
    t["fairlead"] = (np.asarray(t["fairlead"]) + [0, 0, -depth]).tolist()
    t["ring_attach"] = (np.asarray(t["ring_attach"]) + [0, 0, dz_r]).tolist()
    q["submerged"] = dict(depth=depth, tendon_shortening=TENDON_SHORTENING,
                          ring_bottom=tp.mb.RING_BOTTOM + dz_r)
    return q


def tag(depth):
    return f"sub{int(round(depth * 100)):02d}"


def bem_sub(depth, p, nw=60, n_jobs=-1, force=False):
    """Capytaine run of the closed hull + ring at ``depth`` (finite depth, no symmetry)."""
    import triton_params as tp
    from wecsim import bemio
    from wecsim.bem import BodySpec, run_bem, save_wecsim_nc
    h5 = CACHE / f"triton_{tag(depth)}.h5"
    if h5.exists() and not force:
        return h5
    q = sub_params(p, depth)
    fp = tp.mb.float_closed_panels(q["float"]["q"], nx=40, n_side=6, n_bot=3, n_top=3, n_deck=4) + [0, 0, -depth]
    rp = tp.mb.ring_panels(n_theta=60, n_r=2, n_z=5) + np.array([q["ring"]["dx"], 0.0, q["ring"]["dz"]])
    tc.write_stl(fp, CACHE / f"float_{tag(depth)}.stl", shift=-np.asarray(q["float"]["cg"]), name="float")
    tc.write_stl(rp, CACHE / f"ring_{tag(depth)}.stl", shift=-np.asarray(q["ring"]["cg"]), name="ring")
    bodies = [BodySpec(mesh=tc.to_mesh(fp, "float"), name="float", cg=q["float"]["cg"], mass=q["float"]["mass"],
                       inertia=np.diag(q["float"]["inertia"]), symmetry=None, lid=False),
              BodySpec(mesh=tc.to_mesh(rp, "ring"), name="ring", cg=q["ring"]["cg"], mass=q["ring"]["mass"],
                       inertia=np.diag(q["ring"]["inertia"]), symmetry=None, lid=False)]
    w = np.linspace(0.4, 14.0, nw)
    ds = run_bem(bodies, omega=w, wave_directions=[180.0], water_depth=td.DEPTH, rho=tp.RHO, g=tp.G,
                 infinite_frequency=True, n_jobs=n_jobs)
    nc = save_wecsim_nc(ds, CACHE / f"triton_{tag(depth)}.nc")
    hydro = bemio.read_capytaine(str(nc))
    hydro = bemio.radiation_irf(hydro, 10.0)
    hydro = bemio.radiation_irf_ss(hydro)
    hydro = bemio.excitation_irf(hydro, 10.0)
    bemio.write_bemio_h5(hydro, h5)
    A = ds.added_mass.sel(omega=2.0, method="nearest")
    am = lambda a, b: float(A.sel(radiating_dof=a, influenced_dof=b))  # noqa: E731
    info = dict(depth=depth, float_panels=len(fp), ring_panels=len(rp),
                ring_added_mass_heave=am("ring__Heave", "ring__Heave"), ring_added_mass_surge=am("ring__Surge", "ring__Surge"),
                float_added_mass_heave=am("float__Heave", "float__Heave"),
                float_added_mass_surge=am("float__Surge", "float__Surge"))
    (CACHE / f"bem_info_{tag(depth)}.json").write_text(json.dumps(info, indent=1))
    return h5


def mooring_sub(p, T0, fixed=False):
    """Survival mooring: bow and stern legs from the hull eyes (at the hull depth) via the line
    float to the floor anchors.  The upper length is solved for the measured still-water tension;
    it comes out at 1.05-1.26 m (1.05-1.11 / 1.10-1.17 / 1.18-1.26 m at the 0.25 / 0.45 / 0.65 m
    BEM depths), *not* the documented 1.67 m (``upper_line_length`` in the JSON),
    so the line-float geometry of the model is not that of the tank.  ``fixed=True`` uses the
    documented 1.67 m instead (sensitivity case).  If the calibration fails, the documented length
    is used and a warning is raised."""
    m = p["mooring"]
    dz = p["float"]["dz"]
    legs, fair = [], []
    for sgn, T in zip((1.0, -1.0), T0):
        F = np.array([sgn * m["fairlead_x"], 0.0, dz])
        leg = tc.MooringLeg([sgn * m["anchor_x"], 0.0, -p["depth"]], SUB_K_UPPER, SUB_K_LOWER, SUB_L_UPPER,
                            SUB_L_LOWER, m["buoy_volume"], m["buoy_diameter"], m["buoy_mass"], p["rho"], p["g"],
                            buoy_guess=lambda hd, _h=p["depth"]: (hd - 1.5, _h))
        if fixed:
            leg.Lu, leg.xb = SUB_L_UPPER, None
        else:
            try:
                tc.calibrate_leg_tension(leg, F, T, Lu_range=(0.3, 3.0))
            except ValueError:
                import warnings
                warnings.warn("mooring_sub: upper-line calibration failed; using the documented 1.67 m")
                leg.Lu, leg.xb = SUB_L_UPPER, None
        legs.append(leg)
        fair.append(F.tolist())
    return tc.QuasiStaticMooringPlugin(legs, fair)


def simulate(run, variant, depth, data, force=False, opts_override=None, label=None, max_dur=None):
    import model as M
    import triton_params as tp
    cache = CACHE / f"simsub_{run}_{label or variant}_{tag(depth)}.npz"
    if cache.exists() and not force:
        return str(cache)
    p = json.loads((tp.ASSETS / "model_params.json").read_text())
    opts = dict(VARIANTS.get(variant) or SENS[variant]) if opts_override is None else dict(opts_override)
    q = sub_params(p, depth, lead_mass=opts.pop("lead_mass", LEAD_MASS))
    line_fixed = opts.pop("line_fixed", False)
    h5 = bem_sub(depth, p)
    r = td.load_run(run, data)
    t0, t1 = td.analysis_window(r)
    if max_dur:
        t1 = min(t1, t0 + max_dur)
    st = td.static_values(r)
    wf = CACHE / f"waves_{run}_{label or variant}_{tag(depth)}.txt"
    M.spectrum_file(r, t0, t1, wf, src=1, t_pre=T_PRE)
    moor = mooring_sub(q, st["moor"], fixed=line_fixed)
    opts.pop("nonlinear", None)          # fully submerged: no waterplane
    if opts.get("float_drag") == "panel":
        opts["float_stl"] = CACHE / f"float_{tag(depth)}.stl"
    case = M.build_case(run, q, h5, wf, t_end=T_PRE + (t1 - t0), mooring=moor,
                        ring_stl=CACHE / f"ring_{tag(depth)}.stl",
                        **({"float_stl": CACHE / f"float_{tag(depth)}.stl"} | opts))
    out, bal = M.run_case(case)
    b0, b1 = out.bodies[0], out.bodies[1]
    np.savez_compressed(
        cache, t=np.asarray(b0.time).ravel(), t0=t0, t1=t1, pos_f=np.asarray(b0.position),
        T=np.asarray(b0.tendonTension), s=np.asarray(b0.ptoPayout), sdot=np.asarray(b0.ptoVelocity),
        Fd=np.asarray(b0.damperForce), Fe=np.asarray(b0.endstopForce), moor=np.asarray(b0.mooringTension),
        corr=bal.corr, Lu=[leg.Lu for leg in moor.legs], cg=q["float"]["cg"])
    return str(cache)


def _job(args):
    return simulate(*args)


# ------------------------------------------------------------------------------ comparison
def depth_matched(run, variant, data, depths=DEPTHS):
    """Model series interpolated in depth to the measured low-passed submergence (on the
    measurement clock of the analysis window)."""
    import compare as C
    r = td.load_run(run, data)
    sims = [dict(np.load(CACHE / f"simsub_{run}_{variant}_{tag(d)}.npz")) for d in depths]
    t0, t1 = float(sims[0]["t0"]), float(sims[0]["t1"])
    w = r.window(t0, t1)
    tm = r.t[w]
    _, dlp = hull_depth(r, data)
    dd = np.clip(dlp[w], depths[0], depths[-1])
    chans = {}
    for k, sim in enumerate(sims):
        ts = sim["t"] - T_PRE + t0
        get = lambda a: np.interp(tm, ts, a)  # noqa: E731
        mot = C.sim_on_flume(dict(pos_f=sim["pos_f"]), sim["cg"])
        ch = {"heave": mot[:, 2], "pitch": mot[:, 4], "surge": mot[:, 0]}
        for j, nm in enumerate(("bow", "port", "stbd")):
            ch[f"payout_{nm}"] = sim["s"][:, j]
            ch[f"tension_{nm}"] = sim["T"][:, j]
            ch[f"damper_{nm}"] = sim["Fd"][:, j]
            ch[f"power_{nm}"] = sim["Fd"][:, j] * sim["sdot"][:, j]
            ch[f"endstop_{nm}"] = sim["Fe"][:, j]
        for j, nm in enumerate(("bow", "stern")):
            ch[f"mooring_{nm}"] = sim["moor"][:, j]
        for key, val in ch.items():
            chans.setdefault(key, []).append(get(val))
    out = {}
    D = np.asarray(depths)
    i = np.clip(np.searchsorted(D, dd) - 1, 0, len(D) - 2)
    wgt = (dd - D[i]) / (D[i + 1] - D[i])
    for key, lst in chans.items():
        A = np.asarray(lst)
        out[key] = (1 - wgt) * A[i, np.arange(tm.size)] + wgt * A[i + 1, np.arange(tm.size)]
    return tm, out, dlp[w], sims


def compare_sub(run, variant, data):
    r = td.load_run(run, data)
    tm, sim, dep, sims = depth_matched(run, variant, data)
    w = r.window(tm[0], tm[-1] + 1e-6)
    n = min(w.sum(), tm.size)
    idx = np.nonzero(w)[0][:n]
    tm = tm[:n]
    res = {"window": [float(tm[0]), float(tm[-1])], "depth": dict(mean=float(dep.mean()), std=float(dep.std()),
                                                                  min=float(dep.min()), max=float(dep.max())),
           "channels": {}, "upper_line_length": [float(x) for x in sims[0]["Lu"]],
           "static_correction": {tag(d): np.asarray(s["corr"]).tolist() for d, s in zip(DEPTHS, sims)}}
    ch = res["channels"]
    if r.has_motion:
        mot = r.mot_on_t()[idx]
        ok = np.all(np.isfinite(mot), axis=1)
        for j, nm in ((2, "heave"), (4, "pitch"), (0, "surge")):
            ch[nm] = tc.channel_metrics(mot[ok, j], sim[nm][:n][ok], hp=0.2)
    for j, nm in enumerate(("bow", "port", "stbd")):
        ch[f"payout_{nm}"] = tc.channel_metrics(r.x_pto[idx, j], sim[f"payout_{nm}"][:n], hp=0.2)
        ch[f"tension_{nm}"] = tc.channel_metrics(r.F_tether[idx, j], sim[f"tension_{nm}"][:n], hp=0.2)
    for j, nm in enumerate(("bow", "stern")):
        ch[f"mooring_{nm}"] = tc.channel_metrics(r.moor[idx, j], sim[f"mooring_{nm}"][:n], hp=0.2)
    Pm = r.F_damper[idx] * r.v_pto[idx]
    Ps = np.column_stack([sim[f"power_{nm}"][:n] for nm in ("bow", "port", "stbd")])
    res["power"] = dict(meas=Pm.mean(0).tolist(), sim=Ps.mean(0).tolist(), meas_total=float(Pm.sum(1).mean()),
                        sim_total=float(Ps.sum(1).mean()), ratio_total=float(Ps.sum(1).mean() / Pm.sum(1).mean()))
    Ts = np.column_stack([sim[f"tension_{nm}"][:n] for nm in ("bow", "port", "stbd")])
    Xs = np.column_stack([sim[f"payout_{nm}"][:n] for nm in ("bow", "port", "stbd")])
    Es = np.column_stack([sim[f"endstop_{nm}"][:n] for nm in ("bow", "port", "stbd")])
    res["extremes"] = dict(
        T_pp_bow_meas=float(np.ptp(r.F_tether[idx, 0])), T_pp_bow_sim=float(np.ptp(Ts[:, 0])),
        x_pp_bow_meas=float(np.ptp(r.x_pto[idx, 0])), x_pp_bow_sim=float(np.ptp(Xs[:, 0])),
        max_tension_meas=float(r.F_tether[idx].max()), max_tension_sim=float(Ts.max()),
        min_tension_meas=float(r.F_tether[idx].min()), min_tension_sim=float(Ts.min()),
        max_payout_meas=float(np.abs(r.x_pto[idx]).max()), max_payout_sim=float(np.abs(Xs).max()),
        slack_events_meas=[tc.events(r.F_tether[idx, j] < 5.0, tm) for j in range(3)],
        slack_events_sim=[tc.events(Ts[:, j] < 5.0, tm) for j in range(3)],
        endstop_events_meas=[tc.events(r.F_endstop[idx, j] > 2.0, tm) for j in range(3)],
        endstop_events_sim=[tc.events(np.abs(Es[:, j]) > 2.0, tm) for j in range(3)],
        max_mooring_meas=float(r.moor[idx].max()), max_mooring_sim=float(sim["mooring_bow"][:n].max()))
    series = dict(t=tm, depth=dep[:n], T_m=r.F_tether[idx], T_s=Ts, x_m=r.x_pto[idx], x_s=Xs)
    return res, series


def floating_pp(run, variant):
    """Bow tension / payout pk-pk of a floating-run simulation (compare.py cache)."""
    s = np.load(HERE / "_cache" / f"sim_{run}_{variant}.npz")
    ts = s["t"] - T_PRE
    k = ts >= 0
    return float(np.ptp(s["T"][k, 0])), float(np.ptp(s["s"][k, 0]))


def figure(series, results, out, variant):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    runs = [r for r in series]
    fig, ax = plt.subplots(3, len(runs), figsize=(3.4 * len(runs), 7.5), squeeze=False)
    for c, rn in enumerate(runs):
        s = series[rn]
        t = s["t"]
        ax[0, c].plot(t, s["depth"], "k", lw=0.8)
        for d in DEPTHS:
            ax[0, c].axhline(d, color="C0", ls=":", lw=0.7)
        ax[0, c].set_title(f"{rn}: hull depth below floating draft [m]", fontsize=8)
        ax[0, c].invert_yaxis()
        t_a = t[0] + 0.5 * (t[-1] - t[0])
        m = (t >= t_a) & (t < t_a + 30)
        ax[1, c].plot(t[m], s["T_m"][m, 0], "k", lw=1.0, label="measured")
        ax[1, c].plot(t[m], s["T_s"][m, 0], "C3", lw=0.8, label="pywecsim (depth-matched)")
        ax[1, c].set_title("bow tendon tension [N]", fontsize=8)
        ax[2, c].plot(t[m], s["x_m"][m, 0] * 1e3, "k", lw=1.0)
        ax[2, c].plot(t[m], s["x_s"][m, 0] * 1e3, "C3", lw=0.8)
        ax[2, c].set_title("bow payout [mm]", fontsize=8)
        ax[2, c].set_xlabel("t [s]")
    ax[1, 0].legend(fontsize=7)
    for a in ax.flat:
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(Path(out) / "submerged.png", dpi=100)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", default=str(td.DEFAULT_DATA))
    ap.add_argument("--out", default=str(REPO / "docs/assets/triton"))
    ap.add_argument("--runs", nargs="+", default=list(td.RUNS_SUB))
    ap.add_argument("--variants", nargs="+", default=["wp4", "wp1"])
    ap.add_argument("--headline", default="wp1")
    ap.add_argument("--jobs", type=int, default=24)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--sens", action="store_true",
                    help="also run the static-balance sensitivity cases SENS on SENS_RUNS")
    a = ap.parse_args()
    import triton_params as tp
    p = json.loads((tp.ASSETS / "model_params.json").read_text())
    for d in DEPTHS:                      # BEM first (each uses all cores)
        print("BEM", bem_sub(d, p), flush=True)
    jobs = [(rn, v, d, a.data, a.force) for v in a.variants for rn in a.runs for d in DEPTHS]
    if a.sens:
        jobs += [(rn, v, d, a.data, a.force) for v in SENS for rn in SENS_RUNS for d in DEPTHS]
    with ProcessPoolExecutor(max_workers=a.jobs) as ex:
        for path in ex.map(_job, jobs):
            print("done", path, flush=True)
    results, series = {}, {}
    for v in a.variants:
        results[v] = {}
        for rn in a.runs:
            results[v][rn], ser = compare_sub(rn, v, a.data)
            if v == a.headline:
                series[rn] = ser
    # D9 Table 5 check: floating vs submerged pk-pk reductions (measured, D9, model)
    d9 = {}
    for sub, flo in PAIRS.items():
        rf = td.load_run(flo, a.data)
        t0, t1 = td.analysis_window(rf)
        wf = rf.window(t0, t1)
        rr = results[a.headline][sub]["extremes"]
        Tf_m, xf_m = float(np.ptp(rf.F_tether[wf, 0])), float(np.ptp(rf.x_pto[wf, 0]))
        entry = dict(floating=flo, T_pp_float_meas=Tf_m, x_pp_float_meas=xf_m,
                     T_pp_sub_meas=rr["T_pp_bow_meas"], x_pp_sub_meas=rr["x_pp_bow_meas"],
                     T_reduction_meas=1 - rr["T_pp_bow_meas"] / Tf_m, x_reduction_meas=1 - rr["x_pp_bow_meas"] / xf_m)
        for v in a.variants:
            try:
                Tf_s, xf_s = floating_pp(flo, v)
            except FileNotFoundError:
                continue
            rv = results[v][sub]["extremes"]
            entry[f"T_reduction_sim_{v}"] = 1 - rv["T_pp_bow_sim"] / Tf_s
            entry[f"x_reduction_sim_{v}"] = 1 - rv["x_pp_bow_sim"] / xf_s
        if flo in D9_TABLE5:
            f9, s9 = D9_TABLE5[flo], D9_TABLE5[sub]
            entry.update(T_reduction_D9=1 - s9["T_pp"] / f9["T_pp"], x_reduction_D9=1 - s9["x_pp"] / f9["x_pp"],
                         T_pp_float_D9_model_scale=f9["T_pp"] * 1e3 / SCALE_F, x_pp_float_D9_model_scale=f9["x_pp"] / SCALE_L,
                         T_pp_sub_D9_model_scale=s9["T_pp"] * 1e3 / SCALE_F, x_pp_sub_D9_model_scale=s9["x_pp"] / SCALE_L)
        d9[sub] = entry
    sens = {}
    if a.sens:
        for v in SENS:
            sens[v] = {}
            for rn in SENS_RUNS:
                rr, _ = compare_sub(rn, v, a.data)
                sens[v][rn] = dict(power_ratio=rr["power"]["ratio_total"], upper_line_length=rr["upper_line_length"],
                                   static_correction_float_heave={k: c[0][2] for k, c in rr["static_correction"].items()},
                                   std_ratio={k: c.get("std_sim_wf", 0) / c.get("std_meas_wf", 1)
                                              for k, c in rr["channels"].items()},
                                   corr={k: c.get("corr_wf", 0) for k, c in rr["channels"].items()})
                print(v, rn, json.dumps(sens[v][rn]), flush=True)
    figure(series, results[a.headline], a.out, a.headline)
    payload = dict(config=dict(lead_mass=LEAD_MASS, lead_z=LEAD_Z, tendon_shortening=TENDON_SHORTENING, depths=DEPTHS,
                               k_upper=SUB_K_UPPER, k_lower=SUB_K_LOWER, L_upper=SUB_L_UPPER, L_lower=SUB_L_LOWER),
                   headline=a.headline, runs=results, d9_table5=d9, static_sensitivity=sens or None)
    Path(a.out, "submerged.json").write_text(json.dumps(payload, indent=1))
    for v in a.variants:
        for rn in a.runs:
            rr = results[v][rn]
            print(v, rn, "depth", round(rr["depth"]["mean"], 3),
                  {k: (round(c.get("std_sim_wf", 0) / c.get("std_meas_wf", 1), 3), round(c.get("corr_wf", 0), 3))
                   for k, c in rr["channels"].items()}, "P", round(rr["power"]["ratio_total"], 3))
    print(json.dumps(d9, indent=1))


if __name__ == "__main__":
    main()
