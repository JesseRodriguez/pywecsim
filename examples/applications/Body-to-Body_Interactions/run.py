"""WEC-Sim_Applications/Body-to-Body_Interactions -- RM3 with B2B on/off, Regular/RegularCIC/SS.

One ``run.py`` for the six sub-cases (mirrors runB2B.m + plotB2B.m):

====  ==========  =====  ===========
case  waves       b2b    radiation
====  ==========  =====  ===========
1     regular     off    constant coefficients
2     regular     on     constant coefficients
3     regularCIC  off    convolution integral
4     regularCIC  on     convolution integral
5     regularCIC  off    state space
6     regularCIC  on     state space
====  ==========  =====  ===========

Validation: the B2B-off cases 1/3/5 are the RM3 regression cases of WEC-Sim (regular /
regularCIC / regularSS, ``WEC-Sim/tests/RegressionTests/RegularWaves/*_org.mat``) except for the
Floating (3DOF) constraint instead of a heave-only one, so the heave displacements are compared
with the stored WEC-Sim outputs (t <= 200 s). B2B must change the spar radiation force
substantially (the float's motion radiates onto the spar) while barely changing the float's.

``B2B_Case2/wecSimInputFile_simulinkCustomParameters.m`` is not a case: it is the file WEC-Sim's
"write input file from Simulink custom parameters" button generated from the block-mask defaults
(``bodyClass('hydroData/*.h5')``, mass 0, inertia 0; git-ignored by WEC-Sim). WEC-Sim cannot run
it either (no such .h5), so it is not run here.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "applications")))
from _common import APPS, cli, load_case, run_case, savefig  # noqa: E402

APP = "Body-to-Body_Interactions"
REG = APPS.parent / "WEC-Sim" / "tests" / "RegressionTests" / "RegularWaves"
LABELS = ["Regular", "Regular B2B", "RegularCIC", "RegularCIC B2B", "RegularCIC SS", "RegularCIC B2B SS"]


def harmonic(t, y, w, sel):
    """Amplitude of the first harmonic of y(t) on the samples ``sel`` (least squares)."""
    M = np.c_[np.cos(w * t[sel]), np.sin(w * t[sel]), np.ones(sel.sum())]
    c = np.linalg.lstsq(M, y[sel], rcond=None)[0]
    return float(np.hypot(c[0], c[1]))


def main(short=False, outdir=None, show=False):
    import matplotlib.pyplot as plt
    import scipy.io as sio

    end = 120.0 if short else None
    outs, res = [], {}
    for i in range(1, 7):
        case = load_case(f"{APP}/B2B_Case{i}")
        assert case["simu"].b2b == (1 if i % 2 == 0 else 0)
        out = run_case(case, end_time=end)
        for b in out.bodies:
            assert np.all(np.isfinite(b.position)) and np.all(np.isfinite(b.forceRadiationDamping))
        outs.append(out)
    w = 2 * np.pi / 8.0
    t = outs[0].bodies[0].time
    sel = t >= (t[-1] - 100.0 if not short else 100.0)
    amp = np.array([[harmonic(o.bodies[k].time, o.bodies[k].forceRadiationDamping[:, 2], w, sel) for k in range(2)]
                    for o in outs])
    heave = np.array([[harmonic(o.bodies[k].time, o.bodies[k].position[:, 2], w, sel) for k in range(2)]
                      for o in outs])
    power = np.array([-o.ptos[0].powerInternalMechanics[sel, 2].mean() for o in outs])
    for i in range(6):
        print(f"Case{i+1} {LABELS[i]:<18s} |F_rad,z| float {amp[i,0]:9.4g} N  spar {amp[i,1]:9.4g} N   "
              f"heave amp float {heave[i,0]:.4f} m spar {heave[i,1]:.4f} m   PTO power {power[i]:.4g} W")
        res[f"case{i+1}_Frad3_amp_body1"] = amp[i, 0]
        res[f"case{i+1}_Frad3_amp_body2"] = amp[i, 1]
        res[f"case{i+1}_heave_amp_body1"] = heave[i, 0]
        res[f"case{i+1}_ptoPower"] = float(power[i])
    # B2B: the spar radiation force grows by an order of magnitude (float->spar coupling terms)
    for off, on in ((0, 1), (2, 3), (4, 5)):
        assert amp[on, 1] > 5 * amp[off, 1], (off, amp[:, 1])
        assert abs(amp[on, 0] / amp[off, 0] - 1) < 0.1
        assert abs(heave[on, 0] / heave[off, 0] - 1) < 0.1
    # the three radiation formulations give the same steady response within a few %
    assert np.ptp(heave[0::2, 0]) / heave[0, 0] < 0.05 and np.ptp(heave[1::2, 0]) / heave[1, 0] < 0.05
    assert np.all(np.abs(amp) < 6e5)                        # plotB2B.m y-limits

    # ------------------------------------------------- B2B-off cases vs WEC-Sim RM3 regression
    for i, name in ((0, "regular"), (2, "regularCIC"), (4, "regularSS")):
        ref = sio.loadmat(REG / name / f"{name}_org.mat", squeeze_me=True, struct_as_record=False)["output"]
        for k in range(2):
            rt, rp = ref.bodies[k].time, ref.bodies[k].position[:, 2]
            b = outs[i].bodies[k]
            n = min(len(rt), len(b.time))
            assert np.allclose(rt[:n], b.time[:n])
            mine, theirs = b.position[:n, 2] - b.position[0, 2], rp[:n] - rp[0]
            rel = float(np.sqrt(np.mean((mine - theirs) ** 2)) / np.sqrt(np.mean(theirs ** 2)))
            res[f"case{i+1}_body{k+1}_heave_relrms_vs_{name}_org"] = rel
            print(f"Case{i+1} body{k+1} heave vs WEC-Sim {name}_org.mat (heave-only RM3): rel rms diff {rel:.2e}")
            # float within 1 %; the spar's heave is slightly affected by its surge/pitch freedom
            assert rel < (0.01 if k == 0 else 0.04), rel

    # --------------------------------------------------------------------------- plotB2B.m
    lin = ["-", "--", "-", "--", "-", "--"]
    col = ["b", "b", "k", "k", (0, 0.678, 0.816), (0, 0.678, 0.816)]
    fig, ax = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    for i, o in enumerate(outs):
        for k in range(2):
            ax[k].plot(o.bodies[k].time, o.bodies[k].forceRadiationDamping[:, 2], linestyle=lin[i], color=col[i],
                       label=LABELS[i])
    ax[0].set_title("Heave Radiation Damping Force")
    ax[0].set_ylabel("Body 1 (N)"); ax[1].set_ylabel("Body 2 (N)"); ax[1].set_xlabel("Time (s)")
    for a in ax:
        a.set_ylim(-6e5, 6e5)
    ax[1].legend(loc="upper left", fontsize=8, ncol=3)
    savefig(fig, __file__, "plotB2B", outdir, show)
    return res


if __name__ == "__main__":
    cli(main)
