"""Triton 1:50 (Wave Energy Prize, MHKDR 187) regular-wave check against a Froude-scaled copy of
the 1:20 pywecsim model.  **Explicitly assumption-laden**: MHKDR 187 contains no description of
the 1:50 device (no drawings, masses, tether lengths, PTO kinematics or mooring layout).

Is it the same design?  The photos show the same hull family (deep blunt end tapering to a
shallow wedge, flat deck, an annular trough heave plate hung on three tethers) but a different
topside PTO (three arms with linear dampers, springs and LVDTs) and a two-line bow/stern
mooring.  Hull and plate proportions agree with the 1:20 drawings to within what photos allow
(~10 %), so the 1:20 model is scaled by 20/50 = 0.4 (Froude: masses x 0.064, stiffness x 0.16,
linear damping x 0.4^2.5), with these 1:50-specific inputs from the data:

* per-tether PTO at the tether (``identify_pto``): linear damper c_j from the "Dynamic PTO"
  force / "Kinematic PTO" velocity (the WEP power definition), per session (s40 / s80), and
  spring stiffness k_j from the tether tension load cell (410-470 N/m, i.e. 2.2 x the
  Froude-scaled 1:20 air spring: the 1:50 PTO hardware is different);
* water depth 5.0 m (W2 basin); tether length: the Froude-scaled 75 % setting (1.04 m) -
  not documented;
* mooring: a soft linear horizontal spring (5 N/m surge/sway, 0.5 N m/rad yaw) standing in for
  the undocumented bow/stern lines (the measured mooring tension amplitudes are < 1 N).

The tension load cells change their zero between sessions (24 N or 59-64 N static per tether
while the spring load cells read 51-53 N in every case), so absolute tether tensions are not
compared.  Wave probes: positions not documented, so only RAO *magnitudes* are compared.

Measured channels: steady-state complex amplitudes at the wave frequency (least-squares
harmonic fit over 100-220 s of each 240 s record).  Float motion RAOs come from the
inverse-steepness-40 runs only: in the 0 deg / steepness-80 set the motion columns of
M2-M5 hold the next case's motion (M5 and M6 are sample-identical, checked below).

    python wep50.py [--data DIR] [--out docs/assets/triton_wep]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
REPO = HERE.parents[2]
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

import mesh20 as mb  # noqa: E402
import triton_common as tc  # noqa: E402
import wep50_data as d5  # noqa: E402

LAM = 20.0 / 50.0                  # 1:20 -> 1:50 length factor
DEPTH50 = 5.0
CASES40 = [f"M{i} s 40, 0" for i in range(1, 6)]
CASES80 = [f"M{i} s 80, 0" for i in range(1, 8)]
WIN = (100.0, 220.0)
CACHE = HERE / "_cache"
SSTF = "SSTF submission Oscilla.xlsm"


# ------------------------------------------------------------------------------ measured
def harmonic(t, x, f0, win=WIN):
    """Complex amplitude of x at f0 (x ~ Re(X exp(i 2 pi f0 t))) and the mean, LS fit on win."""
    m = (t >= win[0]) & (t < win[1]) & np.isfinite(x)
    w = 2 * np.pi * f0 * t[m]
    A = np.column_stack([np.cos(w), -np.sin(w), np.ones_like(w)])
    c, *_ = np.linalg.lstsq(A, x[m], rcond=None)
    return complex(c[0], c[1]), float(c[2])


def wave_freq(c, win=WIN):
    m = (c.t_wave >= win[0]) & (c.t_wave < win[1])
    e = c.eta[m, 0] - c.eta[m, 0].mean()
    dt = np.median(np.diff(c.t_wave))
    n = 8 * e.size
    f = np.fft.rfftfreq(n, dt)
    E = np.abs(np.fft.rfft(e, n))
    return float(f[np.argmax(E[1:]) + 1])


def measured(case, data):
    c = d5.load_case(case, data)
    f0 = wave_freq(c)
    a = [abs(harmonic(c.t_wave, c.eta[:, k], f0)[0]) for k in (0, 1)]
    out = dict(case=case, f0=f0, T=1 / f0, a_probe=a, a=float(np.mean(a)))
    for j in range(3):
        out[f"vel{j + 1}"] = abs(harmonic(c.t_pto, c.vel[:, j], f0)[0])
        out[f"force{j + 1}"] = abs(harmonic(c.t_pto, c.force[:, j], f0)[0])
        m = (c.t_pto >= WIN[0]) & (c.t_pto < WIN[1])
        out[f"power{j + 1}"] = float(np.mean(c.power[m, j]))
    out["power"] = sum(out[f"power{j + 1}"] for j in range(3))
    for k, nm in ((0, "surge"), (2, "heave"), (4, "pitch")):
        out[nm] = abs(harmonic(c.t_pos, c.pos[:, k], f0)[0])
    return out, c


def motion_defect(data):
    """Max |difference| between the motion columns of M5 and M6 (s80, 0 deg) and of M5 s40 / M5 s80."""
    a, b = d5.load_case("M5 s 80, 0", data), d5.load_case("M6 s 80, 0", data)
    n = min(a.pos.shape[0], b.pos.shape[0])
    return dict(M5_vs_M6_s80_max_abs_diff=float(np.nanmax(np.abs(a.pos[:n] - b.pos[:n]))),
                M5_vs_M6_s80_waves_differ=float(abs(wave_freq(a) - wave_freq(b))))


def identify_pto(data):
    """Tether-level PTO laws of the 1:50 model from the harmonic amplitudes of each regular case.

    The "Kinematic PTO" velocity is positive when the tether is hauled in, so the payout is
    x = -integral(v).  Per tether: damper c from the "Dynamic PTO" force / velocity ratio (its
    sign is opposite to the velocity; power = -F v > 0), separately for the s40 and s80 sessions
    (the dials differ); stiffness k (and an effective mass) from the tether tension load cell,
    T/X = k - w^2 m + i w c', pooled over all cases (its zero drifts, but not its gain)."""
    out = {"c40": [], "c80": [], "k": [], "m_eff": [], "c_tension": [], "lvdt_ratio": [], "per_case": {}}
    for j in range(3):
        A, b, cs = [], [], {"40": [], "80": []}
        lv = []
        for case in CASES40 + CASES80:
            m, c = measured(case, data)
            w = 2 * np.pi * m["f0"]
            V, _ = harmonic(c.t_pto, c.vel[:, j], m["f0"])
            X = -V / (1j * w)
            Tn, _ = harmonic(c.t_add, c.tension[:, j], m["f0"])
            Fd, _ = harmonic(c.t_pto, c.force[:, j], m["f0"])
            Lv, _ = harmonic(c.t_add, c.lvdt[:, j], m["f0"])
            Z = Tn / X
            A += [[1.0, -w * w, 0.0], [0.0, 0.0, w]]
            b += [Z.real, Z.imag]
            cs["40" if "s 40" in case else "80"].append(float((-Fd / V).real))
            lv.append(float(abs(Lv) * 1e-3 / abs(X)))
            out["per_case"].setdefault(case, {})[f"c{j + 1}"] = float((-Fd / V).real)
        sol, *_ = np.linalg.lstsq(np.array(A), np.array(b), rcond=None)
        out["k"].append(float(sol[0]))
        out["m_eff"].append(float(sol[1]))
        out["c_tension"].append(float(sol[2]))
        out["c40"].append(float(np.mean(cs["40"])))
        out["c80"].append(float(np.mean(cs["80"])))
        out["lvdt_ratio"].append(float(np.median(lv)))
    return out


def team_model(data):
    """Team's numerical-model and measured power (full scale) from the SSTF summary sheet."""
    sys.path.insert(0, str(HERE))
    from xlsx_lite import read_sheet
    rows = read_sheet(Path(data) / SSTF, "Summary and Results")
    out = {}
    for r in range(3, 16):
        row = rows.get(r, {})
        wid, d = row.get(2), row.get(3)
        if not isinstance(wid, str) or d != 0.0:
            continue
        out[wid.replace("s 80", "s 80, 0").replace("s 40", "s 40, 0")] = dict(modeled_fs=row.get(4), measured_fs=row.get(5))
    return out


# ------------------------------------------------------------------------------ model
def params50(pto50):
    """Froude-scaled 1:20 parameters (representative IWS2 run, 75 % tethers)."""
    import wep20_params as wp
    p20 = json.loads((wp.ASSETS / "model_params.json").read_text())["15"]
    m3, m5 = LAM ** 3, LAM ** 5
    p = dict(rho=1000.0, g=9.81, depth=DEPTH50, lam=LAM)
    p["float"] = dict(mass=p20["float"]["mass"] * m3, cg=(np.asarray(p20["float"]["cg"]) * LAM).tolist(),
                      inertia=(np.asarray(p20["float"]["inertia"]) * m5).tolist(), depth_scale=p20["float"]["depth_scale"],
                      Awp=p20["float"]["Awp"] * LAM ** 2)
    p["plate"] = dict(mass=p20["plate"]["mass"] * m3, cg=(np.asarray(p20["plate"]["cg"]) * LAM).tolist(),
                      inertia=(np.asarray(p20["plate"]["inertia"]) * m5).tolist(), z_top=p20["plate"]["z_top"] * LAM,
                      dx=p20["plate"]["dx"] * LAM)
    p["tendons"] = dict(fairlead=(np.asarray(p20["tendons"]["fairlead"]) * LAM).tolist(),
                        padeye=(np.asarray(p20["tendons"]["padeye"]) * LAM).tolist(), k_t=p20["tendons"]["k_t"] * LAM ** 2)
    p["pto"] = dict(F0=(np.asarray(p20["pto"]["F0"]) * m3).tolist(), k=list(pto50["k"]), c40=list(pto50["c40"]),
                    c80=list(pto50["c80"]), k_scaled_from_20=(np.asarray(p20["pto"]["k"]) * LAM ** 2).tolist(),
                    c_scaled_from_20=(np.asarray(p20["pto"]["linear"]) * LAM ** 2.5).tolist(),
                    endstop=dict(k=p20["pto"]["endstop"]["k"] * LAM ** 2, x0=p20["pto"]["endstop"]["x0"] * LAM))
    return p


def bem50(p, nw=50):
    from wecsim import bemio
    from wecsim.bem import BodySpec, run_bem, save_wecsim_nc
    CACHE.mkdir(parents=True, exist_ok=True)
    h5 = CACHE / "triton50.h5"
    fp = mb.float_panels(p["float"]["depth_scale"]) * LAM
    pp = (mb.plate_panels(p["plate"]["z_top"] / LAM) + np.array([p["plate"]["dx"] / LAM, 0, 0])) * LAM
    tc.write_stl(fp, CACHE / "float50.stl", shift=-np.asarray(p["float"]["cg"]), name="float")
    tc.write_stl(pp, CACHE / "plate50.stl", shift=-np.asarray(p["plate"]["cg"]), name="plate")
    if h5.exists():
        return h5
    bodies = [BodySpec(mesh=tc.to_mesh(fp, "float"), name="float", cg=p["float"]["cg"], mass=p["float"]["mass"],
                       inertia=np.diag(p["float"]["inertia"]), symmetry=None, lid=True),
              BodySpec(mesh=tc.to_mesh(pp, "plate"), name="plate", cg=p["plate"]["cg"], mass=p["plate"]["mass"],
                       inertia=np.diag(p["plate"]["inertia"]), symmetry=None, lid=False)]
    ds = run_bem(bodies, omega=np.linspace(0.5, 19.0, nw), wave_directions=[180.0], water_depth=DEPTH50,
                 infinite_frequency=True)
    nc = save_wecsim_nc(ds, CACHE / "triton50.nc")
    hydro = bemio.read_capytaine(str(nc))
    hydro = bemio.radiation_irf(hydro, 10.0)
    hydro = bemio.radiation_irf_ss(hydro)
    hydro = bemio.excitation_irf(hydro, 10.0)
    return bemio.write_bemio_h5(hydro, h5)


class LinearMooring(tc.ForcePlugin):
    """Soft horizontal spring on the float (surge, sway, yaw) about the initial pose."""

    def __init__(self, k=(5.0, 5.0, 0.5)):
        self.k = np.asarray(k, float)

    def setup(self, model):
        self.x0 = np.asarray(model.bodies[0].centerGravity, float).ravel()

    def forces(self, model, ctx):
        d = ctx.kin.r[0] - self.x0
        F = np.zeros(6)
        F[0], F[1] = -self.k[0] * d[0], -self.k[1] * d[1]
        R = ctx.kin.R[0]
        F[5] = -self.k[2] * np.arctan2(R[1, 0], R[0, 0])
        return [(0, "ext", F)]


def simulate50(p, h5, H, T, cset, n_per=40, dt=None):
    import model20 as M
    from wecsim import bodyClass, constraintClass, simulationClass, waveClass, wecSim
    dt = dt or min(0.005, T / 200)
    simu = simulationClass()
    simu.startTime, simu.endTime, simu.dt, simu.rampTime = 0.0, n_per * T, dt, 8 * T
    simu.cicEndTime = 10.0
    simu.stateSpace = 1
    simu.addedMassMethod = "implicit"
    simu.verbose = 0
    simu.b2b = 1                       # float-plate cross-body radiation (coupled BEM)
    waves = waveClass("regular")
    waves.height, waves.period, waves.waterDepth, waves.direction = H, T, DEPTH50, 180.0
    bf = bodyClass(str(h5))
    bf.geometryFile = str(CACHE / "float50.stl")
    bf.mass, bf.inertia = p["float"]["mass"], list(p["float"]["inertia"])
    pf = dict(float=dict(cg=(np.asarray(p["float"]["cg"]) / LAM).tolist(), Awp=p["float"]["Awp"] / LAM ** 2))
    mf = M.morison_float(pf)                     # built at 1:20, then scaled
    mf["area"] = mf["area"] * LAM ** 2
    mf["rgME"] = mf["rgME"] * LAM
    bf.morisonElement = mf
    bp = bodyClass(str(h5))
    bp.geometryFile = str(CACHE / "plate50.stl")
    bp.mass, bp.inertia = p["plate"]["mass"], list(p["plate"]["inertia"])
    pp = dict(plate=dict(cg=(np.asarray(p["plate"]["cg"]) / LAM).tolist(), z_top=p["plate"]["z_top"] / LAM,
                         dx=p["plate"]["dx"] / LAM))
    mp = M.morison_plate(pp)
    mp["area"] = mp["area"] * LAM ** 2
    mp["rgME"] = mp["rgME"] * LAM
    bp.morisonElement = mp
    c1 = constraintClass("c1", "Floating (6DOF)", base="world", follower=1)
    c1.location = list(p["float"]["cg"])
    c2 = constraintClass("c2", "Floating (6DOF)", base="world", follower=2)
    c2.location = list(p["plate"]["cg"])
    t, pto = p["tendons"], p["pto"]
    tendon = tc.TendonPTOPlugin(t["fairlead"], t["padeye"], pto["F0"], pto["k"], t["k_t"],
                                [tc.damper_pair("linear", c=c) for c in pto[cset]], endstop_k=pto["endstop"]["k"],
                                endstop_x0=pto["endstop"]["x0"])
    moor = LinearMooring()
    bal = tc.StaticBalancePlugin(tendon)
    out = wecSim(simu, waves, [bf, bp], [c1, c2], [], plugins=[tendon, moor, bal])
    b0 = out.bodies[0]
    tt = np.asarray(b0.time).ravel()
    win = (tt[-1] - 15 * T, tt[-1])
    f0 = 1 / T
    pos = np.asarray(b0.position)
    sd, Fd = np.asarray(b0.ptoVelocity), np.asarray(b0.damperForce)
    res = dict(surge=abs(harmonic(tt, pos[:, 0], f0, win)[0]), heave=abs(harmonic(tt, pos[:, 2], f0, win)[0]),
               pitch=abs(harmonic(tt, np.rad2deg(pos[:, 4]), f0, win)[0]))
    m = (tt >= win[0]) & (tt < win[1])
    for j in range(3):
        res[f"vel{j + 1}"] = abs(harmonic(tt, sd[:, j], f0, win)[0])
        res[f"force{j + 1}"] = abs(harmonic(tt, Fd[:, j], f0, win)[0])
        res[f"power{j + 1}"] = float(np.mean(Fd[m, j] * sd[m, j]))
    res["power"] = sum(res[f"power{j + 1}"] for j in range(3))
    return res


def _sim_job(args):
    return simulate50(*args)


def figure(meas, sim, team, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 4, figsize=(17, 7.5))
    panels = [("heave", "heave / a [-]", 1.0), ("pitch", "pitch / a [deg/m]", 1.0), ("vel1", "bow PTO velocity / a [1/s]", 1.0),
              ("vel2", "port PTO velocity / a [1/s]", 1.0), ("force1", "bow damper force / a [N/m]", 1.0),
              ("force2", "port damper force / a [N/m]", 1.0), ("power", "total power / a^2 [W/m^2]", 2.0)]
    for i, (k, lab, pw) in enumerate(panels):
        a = ax.flat[i]
        for cases, mk, nm in ((CASES40, "o", "s40"), (CASES80, "s", "s80")):
            if k in ("heave", "pitch") and nm == "s80":
                continue
            T = [meas[c]["T"] for c in cases]
            a.plot(T, [meas[c][k] / meas[c]["a"] ** pw for c in cases], "k" + mk, mfc="none", label=f"measured {nm}")
            a.plot(T, [sim[c][k] / meas[c]["a"] ** pw for c in cases], "C3" + mk, label=f"pywecsim (1:20 x 0.4) {nm}")
            if k == "power":
                Tm = [meas[c]["T"] for c in cases if c in team]
                a.plot(Tm, [team[c]["modeled_fs"] / 50 ** 3.5 / meas[c]["a"] ** 2 for c in cases if c in team], "C0" + mk,
                       label=f"team model (SSTF) {nm}")
        a.set(xlabel="T [s] (1:50)", ylabel=lab)
        a.grid(alpha=0.3)
    ax.flat[0].legend(fontsize=7)
    ax.flat[6].legend(fontsize=7)
    ax.flat[7].axis("off")
    fig.tight_layout()
    fig.savefig(Path(out) / "wep50_rao.png", dpi=100)


def main():
    from concurrent.futures import ProcessPoolExecutor
    ap = argparse.ArgumentParser(description="Triton 1:50 regular-wave check")
    ap.add_argument("--data", default=str(d5.DEFAULT_DATA))
    ap.add_argument("--out", default=str(REPO / "docs/assets/triton_wep"))
    ap.add_argument("--jobs", type=int, default=8)
    a = ap.parse_args()
    meas = {}
    for c in CASES40 + CASES80:
        meas[c], _ = measured(c, a.data)
    defect = motion_defect(a.data)
    pto50 = identify_pto(a.data)
    team = team_model(a.data)
    p = params50(pto50)
    h5 = bem50(p)
    cases = CASES40 + CASES80
    with ProcessPoolExecutor(max_workers=a.jobs) as ex:
        sims = list(ex.map(_sim_job, [(p, h5, 2 * meas[c]["a"], meas[c]["T"], "c40" if "s 40" in c else "c80")
                                     for c in cases]))
    sim = dict(zip(cases, sims))
    figure(meas, sim, team, a.out)
    payload = dict(params=p, pto_identified=pto50, motion_defect=defect, measured=meas, sim=sim,
                   team_model_fullscale=team, power_scale=50 ** 3.5)
    Path(a.out, "wep50.json").write_text(json.dumps(payload, indent=1))
    print("defect", defect, "\npto", {k: v for k, v in pto50.items() if k != "per_case"}, "\nscaled from 1:20: k",
          p["pto"]["k_scaled_from_20"], "c", p["pto"]["c_scaled_from_20"])
    for c in cases:
        m, s = meas[c], sim[c]
        tm = team.get(c, {})
        print(f"{c}: T {m['T']:.3f} a {m['a'] * 1e3:.1f} mm | heave {m['heave'] / m['a']:.2f}/{s['heave'] / m['a']:.2f} "
              f"pitch {m['pitch'] / m['a']:.1f}/{s['pitch'] / m['a']:.1f} vel1 {m['vel1'] / m['a']:.2f}/{s['vel1'] / m['a']:.2f} "
              f"vel2 {m['vel2'] / m['a']:.2f}/{s['vel2'] / m['a']:.2f} P {m['power']:.4f}/{s['power']:.4f} "
              f"team {tm.get('modeled_fs', np.nan) / 50 ** 3.5:.4f}")


if __name__ == "__main__":
    main()
