"""WEC-Sim_Applications/Variable_Hydro/Passive_Yaw -- variable hydrodynamics mimicking passive yaw.

OSWEC.slx user blocks: From ``disp1`` -> Selector(6) (= Rz) -> MATLAB Function ``calcIndex(Rz,
waves.direction, bemDirections, previousIndex=0)`` -> Goto ``body1_hydroForceIndex`` (the Memory
block feeding previousIndex is commented out, previousIndex is the Constant 0). Ported as
``body(1).variableHydro['hydroForceIndexFunction']``, evaluated at every solver stage like the
continuous MATLAB Function block. ``runCases.m`` / ``plotCases.m`` are reproduced and compared
with the stored WEC-Sim passive-yaw results ``reg_passiveYaw.mat`` (``irr_passiveYaw.mat``).
"""
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "applications")))
from _common import app_dir, cli, load_case, run_case, savefig  # noqa: E402

APP = "Variable_Hydro/Passive_Yaw"
DTHETAS = [2, 1, 0.5, 0.25, 0.1, 0.05]


def calcIndex(Rz, waveDirection, bemDirections, previousIndex=0):
    """calcIndex.m (closest BEM direction to the relative wave angle); 1-based."""
    rel = waveDirection - Rz * 180 / np.pi
    return int(np.argmin(np.abs(bemDirections - rel))) + 1


def run_one(waveFlag="regular", dTheta=None, end_time=None):
    """One wecSim call of runCases.m (``bemDirections = -40:dTheta:40``) or the default input."""
    var = {"waveFlag": waveFlag}
    if dTheta is not None:
        var["bemDirections"] = np.unique(np.round(np.arange(-40, 40 + 1e-9, dTheta), 10))
    case = load_case(APP, variables=var)
    bd = np.asarray(case["namespace"]["bemDirections"], float).ravel()
    wd = float(np.ravel(case["waves"].direction)[0])
    case["body"][0].variableHydro["hydroForceIndexFunction"] = \
        lambda t, disp, vel, prev: calcIndex(disp[5], wd, bd, 0)
    t0 = time.process_time()
    out = run_case(case, end_time=end_time, response=False)
    cpu = time.process_time() - t0
    b = out["bodies"][0]
    idx = np.asarray(b["hydroForceIndex"]).ravel().astype(int)
    return dict(dTheta=dTheta, time=b["time"], position=b["position"][:, 5], forceExcitation=b["forceExcitation"][:, 5],
                forceTotal=b["forceTotal"][:, 5], hydroForceIndex=idx, instantDirection=bd[idx - 1], compTime=cpu)


def load_yaw(waveFlag):
    from scipy.io import loadmat
    f = app_dir(APP) / f"{'reg' if waveFlag == 'regular' else 'irr'}_passiveYaw.mat"
    y = loadmat(f, squeeze_me=True, struct_as_record=False)["yaw"]
    return {k: np.asarray(getattr(y, k), float) for k in ("time", "position", "forceExcitation", "instantDirection", "compTime")}


def _rel(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)) / np.sqrt(np.mean(b ** 2)))


def main(short=False, outdir=None, show=False):
    import matplotlib.pyplot as plt

    yaw = load_yaw("regular")
    if short:
        runs = [run_one("regular", None, end_time=100.0)]
        labels = ["0.25 (input file)"]
    else:
        with ProcessPoolExecutor(max_workers=len(DTHETAS)) as ex:
            runs = list(ex.map(run_one, ["regular"] * len(DTHETAS), DTHETAS))
        labels = [str(d) for d in DTHETAS]
    res = {}
    for r, lab in zip(runs, labels):
        n = len(r["time"])
        assert np.allclose(r["time"], yaw["time"][:n])
        ep = _rel(r["position"], yaw["position"][:n])
        ef = _rel(r["forceExcitation"], yaw["forceExcitation"][:n])
        print(f"dTheta {lab}: yaw position rel. rms diff vs WEC-Sim passive yaw {ep:.2%}, "
              f"yaw excitation {ef:.2%}, max yaw {np.degrees(np.abs(r['position']).max()):.2f} deg, cpu {r['compTime']:.1f} s")
        res[f"relrms_position_{lab}"] = ep
        res[f"relrms_forceExcitation_{lab}"] = ef
    # finest resolution must match passive yaw closely
    assert res[f"relrms_position_{labels[-1]}"] < (0.05 if short else 0.03)
    assert res[f"relrms_forceExcitation_{labels[-1]}"] < 0.05

    # plotCases.m
    r = runs[-1]
    fig, ax = plt.subplots()
    ax.plot(yaw["time"], 10 - np.degrees(yaw["position"]), label="Relative position")
    ax.plot(yaw["time"], yaw["instantDirection"], "--", label="Instantaneous BEM direction used")
    ax.set_xlabel("Time (s)"); ax.set_ylabel("Yaw angle (deg)"); ax.legend()
    ax.set_title("Comparison of relative yaw angle vs BEM data used (WEC-Sim passive yaw)")
    savefig(fig, __file__, "passive_yaw_relative_angle", outdir, show)
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.5))
    axs[0].plot(yaw["time"], np.degrees(yaw["position"]), "k", label="Passive Yaw (WEC-Sim)")
    axs[1].plot(yaw["time"], yaw["forceExcitation"], "k", label="Passive Yaw (WEC-Sim)")
    for rr, lab in zip(runs, labels):
        axs[0].plot(rr["time"], np.degrees(rr["position"]), "--", label=lab)
        axs[1].plot(rr["time"], rr["forceExcitation"], "--", label=lab)
    axs[0].set_ylabel("Yaw position (deg)"); axs[1].set_ylabel("Excitation Force in Yaw (N)")
    for a in axs:
        a.grid(True); a.legend(fontsize=7); a.set_xlabel("Time (s)")
    fig.suptitle("Passive Yaw vs Variable Hydro Comparison")
    savefig(fig, __file__, "passive_yaw_vs_variable_hydro", outdir, show)
    fig, ax = plt.subplots()
    ax.bar(range(len(runs)), [rr["compTime"] for rr in runs])
    ax.set_xticks(range(len(runs)), labels)
    ax.set_xlabel("BEM resolution dTheta (deg)"); ax.set_ylabel("CPU time (s)")
    ax.set_title("Computational time (pywecsim, excl. loading)")
    savefig(fig, __file__, "computational_time", outdir, show)
    fig, ax = plt.subplots()
    ax.plot(r["time"], 10 - np.degrees(r["position"]), label="Relative position")
    ax.plot(r["time"], r["instantDirection"], "--", label="BEM direction used")
    ax.set_xlabel("Time (s)"); ax.set_ylabel("Yaw angle (degrees)")
    ax2 = ax.twinx(); ax2.plot(r["time"], r["forceExcitation"], "C2", lw=0.8, label="yaw excitation force")
    ax2.set_ylabel("Yaw force (N)")
    ax.set_title("Indexing logic vs yaw position"); ax.legend(loc="upper left")
    savefig(fig, __file__, "indexing_logic", outdir, show)
    return res


if __name__ == "__main__":
    cli(main)
