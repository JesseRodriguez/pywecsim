"""Re / KC / seabed-gap coefficient laws for Morison elements and panel drag (core.coefficients)."""
from types import SimpleNamespace

import numpy as np
import pytest

from wecsim import bodyClass, simulationClass, waveClass
from wecsim.core import coefficients as cf
from wecsim.core.advanced import MorisonCoefficients, PanelDragPlugin, morison_force

RHO, G = 1025.0, 9.81
NOCUR = (0.0, 0.0, 0.0, 3)


# ------------------------------------------------------------------------------ tables / laws
def test_reference_tables_integrity():
    cyl, pl = cf.KC1958_CYLINDERS, cf.KC1958_PLATES
    assert cyl.shape == (57, 5) and pl.shape == (36, 5)             # runs 1-41 + 78-93 ; 42-77
    assert sorted(cyl[:, 0].astype(int)) == list(range(1, 42)) + list(range(78, 94))
    assert sorted(pl[:, 0].astype(int)) == list(range(42, 78))
    # statements of the paper's text: Cm ~ 2.5 at KC = 120, cylinder Cd peak near KC = 15
    k, cm, cd = cf.kc1958_curve(cyl)
    assert cm[-1] == pytest.approx(2.5, abs=0.1)
    assert 10 < k[np.argmax(cd)] < 17 and k[np.argmin(cm)] == pytest.approx(15, rel=0.25)


def test_factor_table_linear_and_clamped():
    law = cf.resolve_law([[10, 1.0], [0, 2.0]], "cd", "re")                # unordered, like ProteusDS
    assert law["mode"] == "factor"
    assert np.allclose(cf.eval_law(law, [-5, 0, 5, 10, 50, np.inf]), [2, 2, 1.5, 1, 1, 1])
    assert np.allclose(cf.combine([0.8, 1.2], [law], [np.array([5.0, 10.0])]), [1.2, 1.2])


def test_log_interp_cm_and_absolute():
    law = cf.resolve_law({"table": [[1, 2.0], [100, 1.0]], "mode": "absolute", "interp": "log",
                          "quantity": "cm"}, "ca", "kc")
    assert cf.eval_law(law, [10.0])[0] == pytest.approx(0.5)               # Cm = 1.5 -> Ca = 0.5
    fac = cf.resolve_law([[0, 1.0], [1, 3.0]], "ca", "seabed")
    out = cf.combine(np.array([7.0]), [law, fac], [np.array([10.0]), np.array([0.5])])
    assert out[0] == pytest.approx(0.5 * 2.0)                              # absolute replaces, factor multiplies
    with pytest.raises(ValueError):
        cf.combine([1.0], [law, law], [np.array([1.0]), np.array([1.0])])
    with pytest.raises(ValueError):
        cf.resolve_law({"table": [[1, 1]], "quantity": "cm"}, "cd", "kc")


def test_builtin_laws():
    cd = cf.resolve_law("kc1958_cylinder", "cd", "kc")
    ca = cf.resolve_law("kc1958_cylinder", "ca", "kc")
    k, cm, cdd = cf.kc1958_curve(cf.KC1958_CYLINDERS)
    assert np.allclose(cf.eval_law(cd, k), cdd) and np.allclose(cf.eval_law(ca, k), cm - 1)
    re = cf.resolve_law("proteusds_cylinder_re", "cd", "re")
    assert np.allclose(cf.eval_law(re, cf.PROTEUSDS_CDRE[:, 0]), cf.PROTEUSDS_CDRE[:, 1])
    with pytest.raises(ValueError):
        cf.resolve_law("proteusds_cylinder_re", "cd", "kc")
    with pytest.raises(ValueError):
        cf.resolve_law("nope", "cd", "kc")


# ------------------------------------------------------------------------------ KC estimation
def test_running_kc_estimator_sinusoid():
    U, T, D = 0.4, 2.0, 0.05
    est = cf.KCEstimator(D, "running", window=3 * T)
    w = 2 * np.pi / T
    for t in np.arange(0, 40 * T, T / 200):
        est.update(t, np.array([[U * np.cos(w * t), 0.0, 0.0]]))
    assert est.kc(1)[0] == pytest.approx(U * T / D, rel=0.02)


def test_kc_from_moments_limits():
    assert np.isinf(cf.kc_from_moments(1.0, 0.0, 1.0))
    assert cf.kc_from_moments(0.0, 0.0, 1.0) == 0.0


def test_sea_state_moments_regular_vertical_cylinder():
    A, T = 1.0, 8.0
    w = 2 * np.pi / T
    k = w * w / G
    wave = dict(A=A, w=w, k=k, h=np.inf, dir=np.array([20.0]))
    pos = np.array([[0.0, 0.0, -6.0]])
    P = np.diag([1.0, 1.0, 0.0])[None]                                   # normal plane of a vertical axis
    su2, sa2 = cf.sea_state_moments(pos, P, "regular", wave, NOCUR, G)
    Uh = A * w * np.exp(k * pos[0, 2])
    assert cf.kc_from_moments(su2, sa2, 1.0)[0] == pytest.approx(Uh * T, rel=1e-10)


# ------------------------------------------------------------------------------ Morison elements
def elem(cd=(1.0, 1.0, 0.0), ca=(1.0, 1.0, 0.0), area=(10.0, 10.0, 0.0), vol=4.0, r=(0, 0, 0)):
    return dict(rgME=np.array([r], float), z=np.array([[0.0, 0.0, 1.0]]), cd=np.array([cd], float),
                ca=np.array([ca], float), area=np.array([area], float), VME=np.array([vol], float))


def test_morison_fixed_kc_matches_hand_formula():
    A, T = 0.5, 6.0
    w = 2 * np.pi / T
    k = w * w / G
    wave = dict(A=A, w=w, k=k, h=np.inf, dir=np.array([0.0]))
    me = elem()
    disp = np.array([0, 0, -4.0, 0, 0, 0])
    KC = 12.0
    mc = MorisonCoefficients({"D": 1.0, "cd": {"kc": "kc1958_cylinder"}, "ca": {"kc": "kc1958_cylinder"},
                              "kc": {"method": "fixed", "value": KC}, "axes": [1, 1, 0]},
                             1, me, "regular", wave, NOCUR, G, 0.0, disp, None, T)
    lcd, lca = cf.resolve_law("kc1958_cylinder", "cd", "kc"), cf.resolve_law("kc1958_cylinder", "ca", "kc")
    cdk, cak = cf.eval_law(lcd, [KC])[0], cf.eval_law(lca, [KC])[0]
    t = 1.1
    F = morison_force(1, "regular", t, disp, np.zeros(6), np.zeros(6), me, wave, NOCUR, RHO, G, 0.0, coef=mc)
    e = np.exp(k * disp[2])
    u = A * w * e * np.cos(w * t)
    a = -A * w * w * e * np.sin(w * t)
    assert F[0] == pytest.approx(0.5 * RHO * cdk * 10 * abs(u) * u + RHO * 4 * (1 + cak) * a, rel=1e-12)
    # vertical component untouched (axes mask, base coefficients 0) -> pure Froude-Krylov
    az = -A * w * w * e * np.cos(w * t)
    assert F[2] == pytest.approx(RHO * 4 * az, rel=1e-12)
    assert cak < 0                      # Cm < 1 near KC = 12: the sign is kept (WEC-Sim takes |Ca|)
    F0 = morison_force(1, "regular", t, disp, np.zeros(6), np.zeros(6), me, wave, NOCUR, RHO, G, 0.0)
    assert not np.allclose(F, F0)


def test_morison_reynolds_law_current():
    me = elem(ca=(0, 0, 0))
    cur = (1.5, 0.0, 0.0, 0)
    disp = np.array([0, 0, -5.0, 0, 0, 0])
    D, nu = 0.2, 1e-6
    tab = [[1e4, 1.0], [1e6, 0.5]]
    mc = MorisonCoefficients({"D": D, "nu": nu, "cd": {"re": {"table": tab, "interp": "log"}}},
                             1, me, "noWave", {}, cur, G, 0.0, disp, None, None)
    vel = np.array([0.5, 0, 0, 0, 0, 0])
    F = morison_force(1, "noWave", 10.0, disp, vel, np.zeros(6), me, {}, cur, RHO, G, 0.0, coef=mc)
    Re = 1.0 * D / nu                                                   # |u - v| = 1 m/s
    fac = np.interp(np.log10(Re), [4, 6], [1.0, 0.5])
    assert F[0] == pytest.approx(0.5 * RHO * 1.0 * fac * 10 * 1.0, rel=1e-12)


def test_morison_seabed_gap_option2():
    me = dict(rgME=np.zeros((1, 3)), z=np.array([[0.0, 1.0, 0.0]]),           # horizontal pipe along y
              cd=np.array([[1.0, 0.0, 0.0]]), ca=np.array([[1.0, 0.0, 0.0]]),
              area=np.array([[2.0, 0.0, 0.0]]), VME=np.array([0.5]))
    D, h = 0.8, 20.0
    disp = np.array([0, 0, -h + 0.5 * D + 0.4, 0, 0, 0])                    # gap = 0.4 m -> 0.5 D
    mc = MorisonCoefficients({"D": D, "ca": {"seabed": [[0.0, 2.0], [1.0, 1.0]]},
                              "cd": {"seabed": [[0.0, 0.5], [1.0, 1.0]]}},
                             2, me, "noWave", {}, NOCUR, G, 0.0, disp, h, None)
    cd, ca = mc(0.0, disp, np.zeros(6))
    assert ca[0, 0] == pytest.approx(1.5) and cd[0, 0] == pytest.approx(0.75)
    assert ca[0, 1] == 0 and cd[0, 1] == 0                                    # tangential untouched
    nums = mc.numbers(0.0, disp, np.zeros(6))
    assert nums["seabed"][0] == pytest.approx(0.5)


def test_coefficients_config_errors():
    me = elem()
    disp = np.zeros(6)
    args = (1, me, "noWave", {}, NOCUR, G, 0.0, disp, None, None)
    with pytest.raises(ValueError, match="'D'"):
        MorisonCoefficients({"cd": {"re": [[0, 1]]}}, *args)
    with pytest.raises(ValueError, match="waterDepth"):
        MorisonCoefficients({"D": 1, "cd": {"seabed": [[0, 1]]}}, *args)
    with pytest.raises(ValueError, match="unknown"):
        MorisonCoefficients({"D": 1, "foo": 1}, *args)
    with pytest.raises(ValueError):
        MorisonCoefficients({"D": 1, "ca": {"re": [[0, 1]]}}, *args)


# ------------------------------------------------------------------------------ panel drag
def _box(L=(4.0, 3.0, 2.0), n=4):
    C, N, A = [], [], []
    for ax in range(3):
        o1, o2 = [k for k in range(3) if k != ax]
        s1 = (np.arange(n) + 0.5) / n * L[o1] - L[o1] / 2
        s2 = (np.arange(n) + 0.5) / n * L[o2] - L[o2] / 2
        g1, g2 = np.meshgrid(s1, s2, indexing="ij")
        for sgn in (-1.0, 1.0):
            c = np.zeros((n * n, 3)); c[:, ax] = sgn * L[ax] / 2
            c[:, o1], c[:, o2] = g1.ravel(), g2.ravel()
            nv = np.zeros((n * n, 3)); nv[:, ax] = sgn
            C.append(c); N.append(nv); A.append(np.full(n * n, L[o1] * L[o2] / n ** 2))
    return np.vstack(C), np.vstack(N), np.concatenate(A)


def _plugin(cfg):
    simu = simulationClass(); simu.endTime = 10.0; simu.setup()
    wv = waveClass("noWave"); wv.bem["range"] = [0.1, 5.0]; wv.waterDepth = 50.0
    wv.setup(None, None, 0.0, 0.1, simu.maxIt, simu.time, G, RHO)
    b = bodyClass()
    b.geometry.center, b.geometry.norm, b.geometry.area = _box()
    b.panelDrag = cfg
    model = SimpleNamespace(bodies=[b], waves_list=[wv], simu=SimpleNamespace(rho=RHO, gravity=G, rampTime=0.0))
    p = PanelDragPlugin(0)
    p.setup(model)
    return p, model


def _drag(p, model, v):
    kin = SimpleNamespace(r=[np.zeros(3)], R=[np.eye(3)], v=[np.asarray(v, float)], w=[np.zeros(3)])
    ctx = SimpleNamespace(t=0.0, kin=kin, major=True, extra={})
    p.major_update(model, ctx)
    return -p.forces(model, ctx)[0][2]


def test_panel_drag_reynolds_factor():
    base = {"cd": [1.0, 1.0, 1.0], "wetted": "mean", "side": "upstream"}
    p0, m0 = _plugin(base)
    F0 = _drag(p0, m0, (2.0, 0, 0))
    D = 3.0
    p1, m1 = _plugin(dict(base, coefficients={"D": D, "nu": 1e-6, "cd": {"re": [[0, 1.0], [1e7, 0.5]]}}))
    F1 = _drag(p1, m1, (2.0, 0, 0))
    fac = np.interp(2.0 * D / 1e-6, [0, 1e7], [1.0, 0.5])
    assert np.allclose(F1, fac * F0, rtol=1e-12)


def test_panel_drag_seabed_and_axes_mask():
    base = {"cd": [1.0, 1.0, 1.0], "wetted": "mean", "side": "upstream"}
    p0, m0 = _plugin(base)
    # seabed at z = -50 ; panels at z ~ +-1 -> gap/D ~ 49 -> factor 1 above 10 ; only x axis scaled
    p1, m1 = _plugin(dict(base, coefficients={"D": 1.0, "axes": [1, 0, 0],
                                              "cd": {"seabed": [[0, 3.0], [10, 1.0], [100, 2.0]]}}))
    v = (1.0, 0.0, -1.0)
    F0, F1 = _drag(p0, m0, v), _drag(p1, m1, v)
    fac = np.interp(50.0, [10, 100], [1.0, 2.0])
    assert F1[0] == pytest.approx(fac * F0[0], rel=0.03)
    assert F1[2] == pytest.approx(F0[2], rel=1e-12)


def test_panel_drag_ca_law_rejected():
    with pytest.raises(ValueError, match="panel drag"):
        _plugin({"cd": 1.0, "coefficients": {"D": 1.0, "ca": {"kc": [[0, 1]]}}})
