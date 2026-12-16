"""Heave-plate coefficient datasets (wecsim.core.heave_plate), instantaneous KC, coefficient groups."""
import numpy as np
import pytest

from wecsim.core import coefficients as cf
from wecsim.core import heave_plate as hp
from wecsim.core.advanced import MorisonCoefficientGroups, MorisonCoefficients, morison_force

RHO, G = 1000.0, 9.81
NOCUR = (0.0, 0.0, 0.0, 0)


def test_published_points_reproduced():
    """The built-in laws return the digitised published values at the published KC."""
    # Li et al. 2013, Fig. 7, Plate 1 (vector-extracted): Cd 8.95 at KC 0.2, 5.97 at KC 0.6
    law = cf.resolve_law("heave_plate:li2013_plate1", "cd", "kc")
    assert cf.eval_law(law, [0.2, 0.6]) == pytest.approx([8.95, 5.97], rel=1e-9)
    ca = cf.resolve_law("heave_plate:li2013_plate1", "ca", "kc")
    assert cf.eval_law(ca, [1.0]) == pytest.approx([0.667], rel=1e-9)
    # Brown et al. 2018, Table IV (miniWEC, flat open): Cd 4.0, CM 0.44
    d = hp.HEAVE_PLATE_DATA["brown2018_miniwec"]
    assert d["cd"][1] == 4.0 and d["ca"][1] == 0.44
    # D5 Fig. 6: Cd falls from ~5.5 at KC 0.52 to 1.5 at KC 6.3; CFD pentagram 1.65 at KC 4.2
    law = cf.resolve_law("heave_plate:triton_d5_heave", "cd", "kc")
    assert cf.eval_law(law, [0.52, 6.28]) == pytest.approx([5.5, 1.5])
    lo = cf.resolve_law("heave_plate:triton_d5_heave_lower", "cd", "kc")
    assert cf.eval_law(lo, [0.52])[0] == pytest.approx(3.0)
    # Tao & Thiagarajan 2003b Fig. 3: thin disk peaks near 6 at KC ~ 0.25
    t = hp.heave_plate_table("tao2003_t0104")
    assert t[:, 1].max() == pytest.approx(5.97)
    # Graham (1980) closed form 11.8 KC^-1/3
    g = cf.resolve_law("heave_plate:graham1980", "cd", "kc")
    assert cf.eval_law(g, [1.0])[0] == pytest.approx(11.8, rel=1e-3)


def test_tables_monotone_kc_and_extrapolation():
    for name in hp.HEAVE_PLATE_DATA:
        tab = hp.heave_plate_table(name)
        assert np.all(np.diff(tab[:, 0]) > 0)
        assert tab[0, 0] == pytest.approx(max(hp.KC_MIN, hp.HEAVE_PLATE_DATA[name]["kc"].min() / hp.EXTRAP_FACTOR))
        assert np.all(tab[:, 1] > 0)
    # D5: power-law extrapolation below KC 0.52 with the slope of the first two points
    tab = hp.heave_plate_table("triton_d5_heave")
    n = np.log(4.0 / 5.5) / np.log(1.05 / 0.52)
    law = hp.heave_plate_law("triton_d5_heave")
    assert cf.eval_law(law, [0.2])[0] == pytest.approx(5.5 * (0.2 / 0.52) ** n, rel=2e-3)
    assert cf.eval_law(law, [0.01])[0] == pytest.approx(tab[0, 1])           # held below KC_MIN
    assert cf.eval_law(law, [50.0])[0] == pytest.approx(1.5)                  # held above the data
    with pytest.raises(ValueError):
        hp.heave_plate_table("nope")
    with pytest.raises(ValueError):
        hp.heave_plate_table("tao2003_t1", "ca")


def test_instantaneous_kc_sinusoid():
    """For a sinusoidal relative flow the instantaneous KC equals U T / D at every phase."""
    U, T, D = 0.3, 2.0, 1.2
    w = 2 * np.pi / T
    est = cf.KCEstimator(D, "instantaneous", window=20.0)
    vals = []
    for t in np.arange(0, 100, 0.01):
        est.update(t, np.array([[0.0, 0.0, U * np.cos(w * t)]]))
        if t > 90:
            vals.append(est.kc(1)[0])
    assert np.allclose(vals, U * T / D, rtol=0.04)
    assert np.mean(vals) == pytest.approx(U * T / D, rel=0.015)
    assert cf.kc_instantaneous(1.0, 0.0, 1.0, 0.0, 1.0) == np.inf      # steady flow: fallback (KC = inf)


def test_heave_plate_coefficients_and_groups():
    A, T = 0.05, 2.0
    w = 2 * np.pi / T
    k = w * w / G
    wave = dict(A=A, w=w, k=k, h=np.inf, dir=np.array([0.0]))
    n = 4
    me = dict(rgME=np.zeros((n, 3)), z=np.tile([0.0, 0.0, 1.0], (n, 1)), cd=np.tile([5.0, 5.0, 3.0], (n, 1)),
              ca=np.zeros((n, 3)), area=np.tile([0.1, 0.1, 0.2], (n, 1)), VME=np.zeros(n))
    disp = np.array([0, 0, -2.0, 0, 0, 0])
    heave = hp.heave_plate_coefficients(1.2, "triton_d5_heave", elements=[0, 1])
    heave["kc"] = {"method": "fixed", "value": 1.05}
    surge = dict(hp.heave_plate_coefficients(1.2, "triton_d5_surge", axes=(1, 0, 0), elements=[2]))
    surge["kc"] = {"method": "fixed", "value": 1.58}
    grp = MorisonCoefficientGroups([heave, surge], 1, me, "regular", wave, NOCUR, G, 0.0, disp, None, T)
    cd, ca = grp(0.0, disp, np.zeros(6))
    assert cd[0] == pytest.approx([5.0, 5.0, 4.0]) and cd[1] == pytest.approx([5.0, 5.0, 4.0])
    assert cd[2] == pytest.approx([7.8, 5.0, 3.0])
    assert cd[3] == pytest.approx([5.0, 5.0, 3.0])            # not in any group: constant
    nums = grp.numbers(0.0, disp, np.zeros(6))
    assert nums["kc"][0] == pytest.approx(1.05) and np.isnan(nums["kc"][3])
    with pytest.raises(ValueError):
        MorisonCoefficientGroups([dict(heave), dict(heave)], 1, me, "regular", wave, NOCUR, G, 0.0, disp, None, T)
    # single config without groups behaves as before
    single = MorisonCoefficients({"D": 1.2, "cd": {"kc": "heave_plate:triton_d5_heave"}, "axes": [0, 0, 1],
                                  "kc": {"method": "fixed", "value": 1.05}}, 1, me, "regular", wave, NOCUR, G,
                                 0.0, disp, None, T)
    assert single(0.0, disp, np.zeros(6))[0][:, 2] == pytest.approx(np.full(n, 4.0))


def test_morison_froude_krylov_flag():
    A, T = 0.5, 6.0
    w = 2 * np.pi / T
    k = w * w / G
    wave = dict(A=A, w=w, k=k, h=np.inf, dir=np.array([0.0]))
    me = dict(rgME=np.zeros((1, 3)), z=np.array([[0.0, 0.0, 1.0]]), cd=np.zeros((1, 3)), ca=np.array([[0.0, 0.0, 0.5]]),
              area=np.zeros((1, 3)), VME=np.array([2.0]))
    disp = np.array([0, 0, -4.0, 0, 0, 0])
    F1 = morison_force(1, "regular", 1.1, disp, np.zeros(6), np.zeros(6), me, wave, NOCUR, RHO, G, 0.0)
    me["froudeKrylov"] = False
    F0 = morison_force(1, "regular", 1.1, disp, np.zeros(6), np.zeros(6), me, wave, NOCUR, RHO, G, 0.0)
    az = -A * w * w * np.exp(k * disp[2]) * np.cos(w * 1.1)
    assert F1[2] == pytest.approx(RHO * 2.0 * 1.5 * az)
    assert F0[2] == pytest.approx(RHO * 2.0 * 0.5 * az)
