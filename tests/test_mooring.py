"""Unit tests for wecsim.mooring (MooringMatrix, lookup table, nonlinear static, helpers)."""
import numpy as np
import pytest

from wecsim.mooring import (MooringLookupTableModel, MooringMatrixModel, MoorDynModel,
                            NonlinearStaticMooringModel, fminsearch, linearize_mooring_model,
                            make_mooring_model, mooring_point_motion, nonLinearStaticMooring,
                            transfer_force_to_point)
from wecsim.mooring.nlstatic import calculateHV, fminsearch_scipy
from wecsim.objects.mooring import mooringClass
from wecsim.objects.simulation import simulationClass


class _Waves:
    def __init__(self, depth):
        self.waterDepth = depth


def _simu():
    s = simulationClass()
    s.dt = 0.01
    return s


# ---------------------------------------------------------------------------------------------
# MooringMatrix
# ---------------------------------------------------------------------------------------------

def test_mooring_matrix_force_and_reference():
    rng = np.random.default_rng(0)
    m = mooringClass("m")
    m.location = np.array([1.0, -2.0, -21.29])
    m.initial["displacement"] = np.array([0.1, 0.0, -0.2])
    K = rng.normal(size=(6, 6)); C = rng.normal(size=(6, 6)); T = rng.normal(size=6)
    m.matrix = {"stiffness": K, "damping": C, "preTension": T}
    mm = make_mooring_model(m, _simu())
    assert isinstance(mm, MooringMatrixModel)
    assert np.allclose(m.orientation, [1.1, -2.0, -21.49, 0, 0, 0])  # setLoc
    pose = np.array([1.5, -1.0, -21.0, 0.01, -0.02, 0.03])
    vel = rng.normal(size=6)
    ref = np.array([1.0, -2.0, -21.29, 0, 0, 0])  # [mooring.location 0 0 0]
    assert np.allclose(mm.force(0.0, pose, vel), -K @ (pose - ref) - C @ vel + T)
    # at the initial pose the block sees initial.displacement (not zero)
    F0 = mm.force(0.0, m.orientation, np.zeros(6))
    assert np.allclose(F0, -K @ np.r_[m.initial["displacement"], 0, 0, 0] + T)
    mm.major_update(0.0, pose, vel)
    out = mm.outputs()
    assert np.allclose(out["position"], pose) and np.allclose(out["forceMooring"], mm.force(0, pose, vel))


def test_mooring_matrix_rm3_example_sign():
    # RM3 MooringMatrix example: K11 = 1e5 -> surge restoring
    m = mooringClass("mooring")
    m.matrix["stiffness"][0, 0] = 1e5
    mm = make_mooring_model(m, _simu())
    assert mm.force(0, np.r_[0.5, 0, 0, 0, 0, 0], np.zeros(6))[0] == pytest.approx(-5e4)
    K, F0 = linearize_mooring_model(mm, np.zeros(6))
    assert np.allclose(K, m.matrix["stiffness"], atol=1e-6)


# ---------------------------------------------------------------------------------------------
# Lookup table
# ---------------------------------------------------------------------------------------------

def _linear_lut(A, b, singleton_rz=False):
    X = np.linspace(-2, 2, 5); Y = np.linspace(-1, 1, 3); Z = np.linspace(-1, 1.5, 4)
    RX = np.deg2rad([-5, 0, 5]); RY = np.deg2rad([-5, 0, 10]); RZ = np.array([0.0]) if singleton_rz else np.deg2rad([-10, 10])
    G = np.meshgrid(X, Y, Z, RX, RY, RZ, indexing="ij")
    pts = np.stack([g.ravel() for g in G], axis=1)
    F = pts @ A.T + b
    tbl = dict(X=X, Y=Y, Z=Z, RX=RX, RY=RY, RZ=RZ)
    for i, k in enumerate(["FX", "FY", "FZ", "MX", "MY", "MZ"]):
        tbl[k] = F[:, i].reshape(G[0].shape)
    return tbl


def test_lookup_table_linear_interp_and_extrap():
    rng = np.random.default_rng(1)
    A = rng.normal(size=(6, 6)) * 1e3
    b = rng.normal(size=6) * 1e3
    m = mooringClass("lut")
    m.lookupTableFlag = 1
    m.location = np.array([3.0, 0.0, -1.0])
    m.lookupTable = _linear_lut(A, b)
    mm = make_mooring_model(m, _simu())
    assert isinstance(mm, MooringLookupTableModel)
    ref = np.r_[m.location, 0, 0, 0]
    for x in [np.array([0.3, -0.2, 0.7, 0.01, -0.03, 0.05]),       # inside
              np.array([2.7, 1.4, -1.3, 0.12, 0.2, -0.3])]:          # outside -> linear extrapolation
        assert np.allclose(mm.force(0, ref + x, np.zeros(6)), A @ x + b, rtol=1e-9, atol=1e-6)


def test_lookup_table_loadmat_with_singleton_dim(tmp_path):
    from scipy.io import savemat
    A = np.diag([1.0, 2, 3, 4, 5, 6]) * -1e4
    tbl = _linear_lut(A, np.zeros(6), singleton_rz=True)
    fn = tmp_path / "moorLUT.mat"
    savemat(fn, {"moor_LUT": tbl})
    m = mooringClass("lut")
    m.lookupTableFlag = 1
    m.lookupTableFile = str(fn)
    mm = make_mooring_model(m, _simu())
    x = np.array([0.5, 0.2, -0.3, 0.02, 0.01, 0.4])  # RZ ignored (single breakpoint)
    expected = A @ np.r_[x[:5], 0.0]
    assert np.allclose(mm.force(0, x, np.zeros(6)), expected)


# ---------------------------------------------------------------------------------------------
# fminsearch port
# ---------------------------------------------------------------------------------------------

def test_fminsearch_matches_matlab_documentation():
    # MATLAB doc example: fminsearch(@(x)100*(x(2)-x(1)^2)^2+(1-x(1))^2, [-1.2 1])
    # -> x = [1.0000 1.0000], fval = 8.1777e-10, iterations 85, funcCount 159
    ros = lambda x: 100 * (x[1] - x[0] ** 2) ** 2 + (1 - x[0]) ** 2
    for fn in (fminsearch, fminsearch_scipy):
        x, f, it, nf = fn(ros, [-1.2, 1.0])
        assert np.allclose(x, 1.0, atol=1e-4)
        assert f == pytest.approx(8.1777e-10, rel=1e-4)
        assert (it, nf) == (85, 159)


# ---------------------------------------------------------------------------------------------
# Nonlinear static (MOST VolturnUS example data)
# ---------------------------------------------------------------------------------------------

def _most_mooring(location=(0.0, 0.0, 0.0)):
    m = mooringClass("mooring1")
    m.location = np.array(location, float)
    m.nonlinearStaticData = dict(
        flag=1, d=0.333, L=850, linearMassAir=685, nLines=3,
        nodes=np.array([[-58, 0, -14], [-837, 0, -np.inf]], float).T,
        EA=3.27e9, CB=1, MaxIter=150, TolFun=1e-5, TolX=1e-5,
        HV0_try=np.array([[1e6, 2e6]] * 3))
    s = _simu()
    s.rho, s.gravity = 1025.0, 9.80665
    return m, s


def test_nlstatic_setup_and_equilibrium():
    m, s = _most_mooring()
    mm = make_mooring_model(m, s, _Waves(200.0))
    assert isinstance(mm, NonlinearStaticMooringModel)
    d = mm.data
    assert d["w"] == pytest.approx((685 - np.pi * 0.333 ** 2 / 4 * 1025) * 9.80665)
    assert d["nodes"].shape == (3, 6)
    assert np.allclose(d["nodes"][:, 1], [-837, 0, -200])                     # -inf -> -depth
    c, sn = np.cos(np.deg2rad(120)), np.sin(np.deg2rad(120))
    assert np.allclose(d["nodes"][:, 2], [-58 * c, -58 * sn, -14])            # line 2 rotated 120 deg
    HV0 = d["HV0"]
    assert np.allclose(HV0, HV0[0], rtol=1e-6)                                # symmetric lines
    # catenary closure satisfied at the solution
    fair = d["nodes"][:, 0]; anc = d["nodes"][:, 1]; DX = anc - fair
    assert calculateHV(HV0[0], abs(DX[2]), np.hypot(*DX[:2]), d) < 1e-2
    F = mm.force(0.0, np.zeros(6), np.zeros(6))
    assert abs(F[0]) < 1.0 and abs(F[1]) < 1.0 and abs(F[3]) < 10 and abs(F[4]) < 10 and abs(F[5]) < 10
    assert F[2] == pytest.approx(-3 * HV0[0, 1], rel=1e-6)                    # lines pull down


def test_nlstatic_restoring_signs_and_memory():
    m, s = _most_mooring(location=(10.0, 5.0, 0.0))
    mm = make_mooring_model(m, s, _Waves(200.0))
    mm.initialize(0.0, m.orientation)
    ref = np.array([10.0, 5.0, 0, 0, 0, 0])
    Fx = mm.force(0, ref + [5, 0, 0, 0, 0, 0], np.zeros(6))
    Fy = mm.force(0, ref + [0, -5, 0, 0, 0, 0], np.zeros(6))
    Fyaw = mm.force(0, ref + [0, 0, 0, 0, 0, 0.05], np.zeros(6))
    assert Fx[0] < -1e5 and Fy[1] > 1e5 and Fyaw[5] < 0
    # force() is pure: repeated call identical, memory only changes in major_update
    HV_before = mm.HV_mem.copy()
    assert np.array_equal(Fx, mm.force(0, ref + [5, 0, 0, 0, 0, 0], np.zeros(6)))
    assert np.array_equal(HV_before, mm.HV_mem)
    mm.major_update(0.01, ref + [5, 0, 0, 0, 0, 0], np.zeros(6))
    assert not np.allclose(HV_before, mm.HV_mem)
    assert np.allclose(mm.outputs()["forceMooring"], Fx, rtol=1e-4)
    # direct function == model
    F2, HV2 = nonLinearStaticMooring(np.array([5.0, 0, 0, 0, 0, 0]), HV_before, mm.data)
    assert np.allclose(F2, Fx)


def test_nlstatic_scipy_matches_matlab_port():
    m, s = _most_mooring()
    a = make_mooring_model(m, s, _Waves(200.0))
    b = NonlinearStaticMooringModel(m, s, _Waves(200.0), optimizer="scipy")
    p = np.array([3.0, -2.0, 1.0, 0.02, -0.03, 0.04])
    assert np.allclose(a.force(0, p, np.zeros(6)), b.force(0, p, np.zeros(6)), rtol=1e-6, atol=1.0)


def test_nlstatic_linearization_symmetry():
    m, s = _most_mooring()
    mm = make_mooring_model(m, s, _Waves(200.0))
    K, F0 = linearize_mooring_model(mm, np.zeros(6), h=[0.5] * 3 + [0.01] * 3)
    assert K[0, 0] > 0 and K[1, 1] > 0 and K[2, 2] > 0 and K[5, 5] > 0
    assert K[0, 0] == pytest.approx(K[1, 1], rel=1e-2)       # 3 equispaced lines: isotropic surge/sway
    assert K[3, 3] == pytest.approx(K[4, 4], rel=1e-2)


# ---------------------------------------------------------------------------------------------
# helpers / dispatch
# ---------------------------------------------------------------------------------------------

def test_dispatch():
    s = _simu()
    m = mooringClass("a"); assert isinstance(make_mooring_model(m, s), MooringMatrixModel)
    m = mooringClass("b"); m.moorDyn = 1
    mm = make_mooring_model(m, s)
    assert isinstance(mm, MoorDynModel)  # not initialized -> no MoorDyn instance created


def test_kinematic_helpers():
    from wecsim.core.rotations import euler_xyz_to_rotmat
    R = euler_xyz_to_rotmat(0.1, -0.2, 0.3)
    p0, cg0 = np.array([0.0, 0, -21.29]), np.array([0.0, 0, -0.72])
    r_cg = np.array([1.0, 2.0, -0.5]); v = np.array([0.1, 0.2, 0.3]); w = np.array([0.01, 0.02, -0.03])
    pose, vel = mooring_point_motion(p0, cg0, r_cg, R, v, w)
    assert np.allclose(pose[:3], r_cg + R @ (p0 - cg0))
    assert np.allclose(pose[3:], [0.1, -0.2, 0.3])
    assert np.allclose(vel[:3], v + np.cross(w, R @ (p0 - cg0)))
    F = np.array([1.0, 2, 3, 4, 5, 6])
    G = transfer_force_to_point(F, pose[:3], r_cg)
    assert np.allclose(G[:3], F[:3]) and np.allclose(G[3:], F[3:] + np.cross(pose[:3] - r_cg, F[:3]))
