"""MoorDyn coupling tests (WEC-Sim_Applications/Mooring/MoorDyn case + synthetic 2-body file)."""
import shutil

import numpy as np
import pytest

moordyn = pytest.importorskip("moordyn")

from wecsim.mooring import (MoorDynModel, make_mooring_model, make_mooring_models,
                            moordyn_linear_stiffness, read_moordyn_output)
from wecsim.objects.mooring import mooringClass
from wecsim.objects.simulation import simulationClass

pytestmark = pytest.mark.slow


def _rm3_lines(ref, tmp_path, dynamic_ic=False):
    src = ref / "WEC-Sim_Applications" / "Mooring" / "MoorDyn" / "Mooring" / "lines.txt"
    if not src.exists():
        pytest.skip("MoorDyn example not available")
    d = tmp_path / "Mooring"
    d.mkdir()
    txt = src.read_text(encoding="latin-1")
    if dynamic_ic:
        txt = txt.replace("disableOutTime", "disableOutTime\n1        ICgenDynamic", 1)
    (d / "lines.txt").write_text(txt, encoding="latin-1")
    return d / "lines.txt"


def _setup(tmp_path, files, dt=0.01, locations=None):
    simu = simulationClass()
    simu.dt = dt
    simu.caseDir = str(tmp_path)
    moorings = []
    for i, f in enumerate(files):
        m = mooringClass(f"mooring{i + 1}")
        m.moorDyn = 1
        m.moorDynInputFile = "Mooring/" + f
        if locations is not None:
            m.location = np.asarray(locations[i], float)
        moorings.append(m)
    return simu, moorings


def test_moordyn_rm3_static_timing_and_outputs(ref, tmp_path):
    path = _rm3_lines(ref, tmp_path)
    simu, (m,) = _setup(tmp_path, ["lines.txt"])
    m.moorDynLines = 6
    mm = make_mooring_model(m, simu)
    assert isinstance(mm, MoorDynModel)
    mm.initialize(0.0, np.zeros(6))
    z = np.zeros(6)
    n = int(round(20.0 / simu.dt))
    F = []
    for k in range(n + 1):
        t = k * simu.dt
        mm.major_update(t, z, z)
        f = mm.force(t, z, z)
        # zero-order hold: minor-step evaluations do not depend on the pose
        assert np.array_equal(f, mm.force(t + 0.5 * simu.dt, z + 1.0, z + 1.0))
        F.append(f)
    mm.finalize()
    F = np.array(F)
    assert np.all(F[0] == 0.0)            # triggered subsystem: no call at t0, initial output 0
    assert F[1, 2] < 0                    # first MoorDynStep at t0 + dt
    Fe = F[-200:].mean(axis=0)
    assert Fe[2] < -5e4                   # lines pull the body down
    assert abs(Fe[1]) < 1.0 and abs(Fe[3]) < 10.0 and abs(Fe[5]) < 10.0  # xz-plane symmetry
    assert abs(Fe[0]) < 0.01 * abs(Fe[2])
    out = read_moordyn_output(str(path), nLines=6)
    assert {"FairTen4", "FairTen5", "FairTen6"} <= set(out["Lines"])
    ten = np.array([out["Lines"][f"FairTen{i}"][-1] for i in (4, 5, 6)])
    assert np.all((ten > 1e5) & (ten < 1e6))
    assert ten[1] == pytest.approx(ten[2], rel=1e-6)
    assert out["Lines"]["Time"][-1] == pytest.approx(20.0, abs=1e-6)
    assert (path.parent / "lines_Line1.out").exists()


def test_moordyn_sinusoidal_surge_vs_linearization(ref, tmp_path):
    path = _rm3_lines(ref, tmp_path, dynamic_ic=True)
    K, F0 = moordyn_linear_stiffness(str(path), np.zeros(6))
    assert K[0, 0] > 1e4 and K[1, 1] == pytest.approx(K[0, 0], rel=0.05) and K[2, 2] > 0
    assert K[4, 4] > 0 and K[5, 5] > 0
    assert K[0, 4] == pytest.approx(-K[1, 3], rel=0.05)   # axisymmetric layout
    assert F0[2] < 0

    simu, (m,) = _setup(tmp_path, ["lines.txt"], dt=0.05)
    mm = make_mooring_model(m, simu)
    mm.initialize(0.0, np.zeros(6))
    A, T = 1.0, 100.0  # slow motion: the buoyed lines' dynamics make shorter periods softer
    w = 2 * np.pi / T
    ts, xs, vs, fx = [], [], [], []
    for k in range(int(round(1.5 * T / simu.dt)) + 1):
        t = k * simu.dt
        pose = np.array([A * np.sin(w * t), 0, 0, 0, 0, 0])
        vel = np.array([A * w * np.cos(w * t), 0, 0, 0, 0, 0])
        mm.major_update(t, pose, vel)
        ts.append(t); xs.append(pose[0]); vs.append(vel[0]); fx.append(mm.force(t, pose, vel)[0])
    mm.finalize()
    ts, xs, vs, fx = map(np.array, (ts, xs, vs, fx))
    sel = ts > T / 2  # skip start-up transient
    # Fx ~ F0 - K11 x - c v  (one-sample lag from the zero-order hold is negligible here)
    coef, *_ = np.linalg.lstsq(np.c_[np.ones(sel.sum()), xs[sel], vs[sel]], fx[sel], rcond=None)
    assert -coef[1] == pytest.approx(K[0, 0], rel=0.2)


_TWO_BODY = """MoorDyn input file: two coupled bodies, one line each
---------------------- LINE TYPES -----------------------------------------------------
LineType  Diam      Mass/m        EA          BA/-zeta   EI         Cd     Ca    CdAx     CaAx
(-)       (m)       (kg/m)        (N)          (N-s/-)  (N-m^2)    (-)     (-)    (-)     (-)
Chain      0.144      126.0     583.376E6       -0.8      0        1.6     1.0    0.05    0.0
---------------------------- BODIES -----------------------------------------------------
ID   Attachment  X0     Y0    Z0     r0      p0     y0     Mass  CG*   I*      Volume   CdA*   Ca
(#)     (-)      (m)    (m)   (m)   (deg)   (deg)  (deg)   (kg)  (m)  (kg-m^2)  (m^3)   (m^2)  (-)
1       Coupled   0      0     0     0        0      0      0.0   0    0         0       0      0
2       Coupled   50     0     0     0        0      0      0.0   0    0         0       0      0
---------------------- POINTS  -----------------------------------------------------
ID      Attachment    X      Y     Z            Mass   Volume     CdA     CA
(#)     (word/ID)    (m)    (m)   (m)           (kg)   (m^3)      (m^2)   (-)
1         Body1      -3.0     0      -10.00       0        0         0      0
2         Fixed     -200.0    0      -70.00       0        0         0      0
3         Body2      3.0      0      -10.00       0        0         0      0
4         Fixed      250.0    0      -70.00       0        0         0      0
---------------------- LINES -----------------------------------------------------
ID     LineType  AttachA  AttachB  UnstrLen     NumSegs   LineOutputs
(#)      (-)       (#)      (#)       (m)         (-)       (-)
1        Chain     2         1        210.0        10        tp
2        Chain     4         3        210.0        10        tp
---------------------- SOLVER OPTIONS-----------------------------------------
0.0005   dtM          - time step to use in mooring integration
0        WaveKin      - wave kinematics flag
3.0e6    kBot         - bottom stiffness
3.0e5    cBot         - bottom damping
70       WtrDpth      - water depth
1        ICgenDynamic - dynamic relaxation ICs
5.0      CdScaleIC    - factor by which to scale drag coefficients during dynamic relaxation IC gen
0.001    threshIC     - threshold for IC con
100.0    TmaxIC       - max time for ic gen (s)
1        disableOutTime - 1: do not write timesteps to command window
-------------------------- OUTPUTS --------------------------------
FairTen1
FairTen2
--------------------- need this line ------------------
"""


def test_moordyn_two_moorings_share_one_instance(tmp_path):
    d = tmp_path / "Mooring"
    d.mkdir()
    (d / "two.txt").write_text(_TWO_BODY)
    simu, moorings = _setup(tmp_path, ["two.txt", "two.txt"], locations=[[0, 0, 0], [50, 0, 0]])
    models = make_mooring_models(moorings, simu)
    assert models[0].coupler is models[1].coupler
    for mdl in models:
        mdl.initialize(0.0, None)
    c = models[0].coupler
    assert np.allclose(c.x0(), [0, 0, 0, 0, 0, 0, 50, 0, 0, 0, 0, 0])  # orientationTotal
    z = np.zeros(6)
    poses = [np.r_[0, 0, 0, z[:3]], np.r_[50, 0, 0, z[:3]]]
    nsteps = 0
    for k in range(301):
        t = k * simu.dt
        models[0].major_update(t, poses[0], z)
        if k == 5:  # step only happens once *all* moorings reported
            assert len(c.history_t) == 5
        models[1].major_update(t, poses[1], z)
    assert len(c.history_t) == 301
    F1 = models[0].force(3.0, poses[0], z)
    F2 = models[1].force(3.0, poses[1], z)
    assert F1[0] < 0 and F2[0] > 0                         # mirrored lines
    assert F1[0] == pytest.approx(-F2[0], rel=1e-3)
    assert F1[2] == pytest.approx(F2[2], rel=1e-3)
    for mdl in models:
        mdl.finalize()


def test_moordyn_dof_mismatch_raises(tmp_path):
    d = tmp_path / "Mooring"
    d.mkdir()
    (d / "two.txt").write_text(_TWO_BODY)
    simu, (m,) = _setup(tmp_path, ["two.txt"])
    mm = make_mooring_model(m, simu)
    with pytest.raises(ValueError, match="coupled DOFs"):
        mm.initialize(0.0, np.zeros(6))
