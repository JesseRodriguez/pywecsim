"""Linear potential-flow "truth" for the Zou et al. (2024) 2x3 RM3 array.

Full hydrodynamic interaction (Capytaine multibody, direct BEM) of six WEC-Sim RM3 devices at Zou's
layout, the disturbance coefficient map Kd = Hs(x,y)/Hs_incident for the four PacWave sea states
(PM spectrum, D(theta) = (2/pi) cos^2(theta - theta_m)), per-device power and q-factor, the per-(f,theta)
energy transfer |eta/A|^2 behind the middle front WEC (to compare with the SWAN 2-D spectrum ratio,
Zou Fig. 7: 20 / 120 / 240 m lee), and the far-field energy-balance check.

Zou et al. use PacWave (water depth not stated for RM3, "different for each WEC"); we use a
uniform finite depth of 65 m (``--depth``). The PTO is linear relative-heave damping,
1.2e6 N s/m by default (WEC-Sim RM3; Zou: 9.87755e6 -> ``--pto-damping 9.87755e6``), heave-only
bodies, no mooring/viscous damping (set them on the DeviceSpec if wanted).

Run (about 6 min on an M-series Mac with the defaults: BEM 5.5 min, field 30 s; cached afterwards):
    python examples/arrays/linear_array_rm3.py [--pto-damping 9.87755e6] [--grid-step 10]
Outputs in examples/arrays/linear_rm3_out/: BEM caches (netCDF), results .npz, Kd map PNG.
"""
from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

import numpy as np

from wecsim.array import linear as L

HERE = Path(__file__).resolve().parent
GEOM = HERE.parents[2] / "ref" / "WEC-Sim" / "examples" / "RM3" / "geometry"
POSITIONS = np.array([(200, 1000), (200, 724), (200, 1276), (440, 1000), (440, 724), (440, 1276)], float)
SEA_STATES = {"ss1": (1.65, 8.81), "ss2": (4.33, 13.97), "ss3": (1.96, 16.42), "ss4": (2.19, 11.92)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pto-damping", type=float, default=1.2e6)
    ap.add_argument("--depth", type=float, default=65.0)
    ap.add_argument("--wmin", type=float, default=0.25)
    ap.add_argument("--wmax", type=float, default=1.45)
    ap.add_argument("--nw", type=int, default=25)
    ap.add_argument("--dir-step", type=float, default=22.5, help="deg; directions span +-(90 - step/2)")
    ap.add_argument("--grid-step", type=float, default=10.0)
    ap.add_argument("--out", type=Path, default=HERE / "linear_rm3_out")
    ap.add_argument("--n-jobs", type=int, default=1)
    ap.add_argument("-v", action="store_true")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO if a.v else logging.WARNING)
    a.out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    omega = np.linspace(a.wmin, a.wmax, a.nw)
    half = 90 - a.dir_step / 2
    dirs = np.arange(-half, half + 1e-9, a.dir_step)
    dev = L.rm3_device(GEOM, pto_damping=a.pto_damping)
    arr = L.ArrayBEM(dev, POSITIONS, omega, dirs, water_depth=a.depth)
    iso = arr.isolated()
    tag = f"h{a.depth:g}_w{a.wmin:g}-{a.wmax:g}x{a.nw}_d{a.dir_step:g}"
    print(f"RM3 array: {arr.n_devices} devices, {arr.body.mesh_including_lid.nb_faces} panels (incl. lid), "
          f"{len(omega)} frequencies x {len(dirs)} directions, depth {a.depth:g} m")
    t = time.perf_counter()
    iso.solve(cache=a.out / f"iso_{tag}.nc", n_jobs=a.n_jobs, check_wavelength=False)
    arr.solve(cache=a.out / f"array_{tag}.nc", n_jobs=a.n_jobs, check_wavelength=False)
    t_bem = time.perf_counter() - t
    print(f"BEM (array + isolated): {t_bem:.0f} s")

    resp = L.solve_response(arr)
    resp_iso = L.solve_response(iso)
    eb = L.energy_balance(arr, resp)
    rel = np.abs(eb.rel_error.values)
    print(f"energy balance |P_far - P_abs|/P_abs: median {np.median(rel):.2%}, max {rel.max():.2%} "
          f"(max over omega < 1.3 rad/s: {rel[omega < 1.3].max():.2%})")

    # ---- wave field on Zou's plotting window (first 1000 m, y in [500, 1500])
    t = time.perf_counter()
    xs = np.arange(0.0, 1000.0 + 1e-9, a.grid_step)
    ys = np.arange(500.0, 1500.0 + 1e-9, a.grid_step)
    X, Y = np.meshgrid(xs, ys)
    lee = np.array([[200 + d, 1000.0] for d in (20.0, 120.0, 240.0 - 25.0)])  # last: just before row 2 hull
    pts = np.vstack([np.column_stack([X.ravel(), Y.ravel()]), lee])
    fs = arr.free_surface_transfer(pts)
    field = L.wave_field(resp, fs)
    t_field = time.perf_counter() - t
    print(f"free-surface field at {len(pts)} points: {t_field:.0f} s")

    results = {"omega": omega, "dirs_deg": dirs, "positions": POSITIONS, "x": xs, "y": ys,
               "pto_damping": a.pto_damping, "depth": a.depth,
               "eta_power_transfer_lee": L.eta_power_transfer(field).values[..., -3:],
               "lee_points": lee, "capture_width_iso": resp_iso.capture_width.values[..., 0]}
    print(f"\n{'sea state':10s} {'Hs':>5s} {'Tp':>6s} {'m0/m0*':>7s} {'P_iso kW':>9s} {'P_dev kW (6)':>40s} "
          f"{'q':>6s} {'min Kd':>7s} {'Kd lee 20/120/215 m':>22s}")
    for name, (Hs, Tp) in SEA_STATES.items():
        spec = L.directional_spectrum(omega, arr.wave_directions, Hs=Hs, Tp=Tp, spreading=2)
        q, Pd, Pi = L.q_factor(resp, resp_iso, spec)
        kd = L.disturbance_coefficient(field, spec).values
        kd_map = kd[:-3].reshape(X.shape)
        results[f"{name}_Kd"] = kd_map
        results[f"{name}_q"] = q
        results[f"{name}_P_devices"] = Pd.values
        results[f"{name}_P_isolated"] = Pi
        print(f"{name:10s} {Hs:5.2f} {Tp:6.2f} {spec.attrs['m0'] / spec.attrs['m0_target']:7.3f} {Pi / 1e3:9.1f} "
              f"{' '.join(f'{p / 1e3:6.1f}' for p in Pd.values):>40s} {q:6.3f} {np.nanmin(kd_map):7.3f} "
              f"{' '.join(f'{v:6.3f}' for v in kd[-3:]):>22s}")
    np.savez_compressed(a.out / f"results_{tag}_pto{a.pto_damping:.3g}.npz", **results)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axs = plt.subplots(1, 4, figsize=(18, 4.6), constrained_layout=True)
        for ax, name in zip(axs, SEA_STATES):
            red = 100 * (1 - results[f"{name}_Kd"])
            im = ax.pcolormesh(xs, ys, red, cmap="RdBu_r", vmin=-15, vmax=15, shading="auto")
            ax.plot(POSITIONS[:, 0], POSITIONS[:, 1], "k.", ms=4)
            Hs, Tp = SEA_STATES[name]
            ax.set_title(f"{name}: Hs={Hs} m, Tp={Tp} s, q={results[f'{name}_q']:.3f}")
            ax.set_aspect("equal")
            ax.set_xlabel("x (m)")
        axs[0].set_ylabel("y (m)")
        fig.colorbar(im, ax=axs, label="wave height reduction 100(1 - Kd) (%)")
        png = a.out / f"kd_map_{tag}_pto{a.pto_damping:.3g}.png"
        fig.savefig(png, dpi=120)
        print(f"\nKd maps: {png}")
    except ImportError:
        pass
    print(f"total runtime {time.perf_counter() - t0:.0f} s")


if __name__ == "__main__":
    main()
