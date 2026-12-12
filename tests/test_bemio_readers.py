"""BEMIO readers (WAMIT, NEMOH v2/v3, Capytaine, AQWA), combine/clean, and the checks of
WEC-Sim's own tests/bemioTest.m."""
from __future__ import annotations

import glob
import warnings

import h5py
import numpy as np
import pytest

from wecsim import bemio
from wecsim.bemio._util import matlab_linspace, matlab_trapz, interp1_linear, wrap_to_pi, textscan_floats
from wecsim.bemio.clean import matlab_filtfilt, matlab_findpeaks


@pytest.fixture(scope="module")
def ex(ref):
    d = ref / "WEC-Sim" / "examples" / "BEMIO"
    if not d.exists():
        pytest.skip("BEMIO examples missing")
    return d


@pytest.fixture(scope="module")
def wamit_rm3(ref):
    return bemio.read_wamit(ref / "WEC-Sim" / "examples" / "RM3" / "hydroData" / "rm3.out")


def _check_consistent(h: bemio.HydroData):
    nd = int(np.sum(h.dof))
    assert h.Nb == len(h.body) == len(h.dof)
    assert h.w.shape == (h.Nf,) and h.T.shape == (h.Nf,) and h.theta.shape == (h.Nh,)
    assert h.A.shape == (nd, nd, h.Nf) and h.B.shape == (nd, nd, h.Nf)
    assert h.Ainf.shape[0] >= nd
    for p in ("ex", "sc", "fk"):
        for k in ("re", "im", "ma", "ph"):
            assert getattr(h, f"{p}_{k}").shape == (nd, h.Nh, h.Nf), (p, k)
    assert h.Khs.shape == (6, 6, h.Nb) and h.cg.shape == (3, h.Nb) and h.cb.shape == (3, h.Nb)
    assert np.ravel(h.Vo).shape == (h.Nb,)
    assert np.all(np.diff(h.w) >= 0)
    np.testing.assert_allclose(h.ex_ma * np.cos(h.ex_ph), h.ex_re, atol=1e-12 * np.nanmax(np.abs(h.ex_ma)))
    assert list(h.plotBodies) == list(range(1, h.Nb + 1))


# ---------------------------------------------------------------------------------- WAMIT
@pytest.mark.parametrize("case", ["Coer_Comp", "Cubes", "Cylinder", "Ellipsoid", "OSWEC", "RM3", "Sphere", "WEC3"])
def test_read_wamit_examples(ex, case):
    out = glob.glob(str(ex / "WAMIT" / case / "*.out"))[0]
    h = bemio.read_wamit(out, [])
    _check_consistent(h)
    assert h.code == "WAMIT"
    # .3sc/.3fk present -> scattering + FK ~ total excitation (diffraction)
    zex = h.ex_re + 1j * h.ex_im
    zsum = (h.sc_re + h.fk_re) + 1j * (h.sc_im + h.fk_im)
    scale = np.nanmax(np.abs(zex), axis=(1, 2), keepdims=True)  # per dof
    assert np.nanmax(np.abs(zsum - zex) / scale) < 2e-2  # 6-digit numeric output files


def test_read_wamit_rm3_details(wamit_rm3):
    h = wamit_rm3
    assert h.body == ["float", "spar"] and h.Nb == 2 and h.Nf == 260 and h.Nh == 1
    assert np.isinf(h.h) and h.g == 9.81 and h.rho == 1000
    np.testing.assert_allclose(h.cg[:, 1], [0, 0, -21.29])
    assert h.Khs[2, 2, 0] == 285.52 and h.Khs[3, 3, 0] == 7347.0
    assert np.all(np.isnan(h.sc_re))  # no .3sc in examples/RM3/hydroData
    assert h.md_mc is None and h.gbm is None and h.QTFs is None


def test_read_wamit_haskind_and_rao(ref):
    p = ref / "WEC-Sim_Applications" / "Load_Mitigating_Controls" / "hydroData" / "waveBotBuoy.out"
    if not p.exists():
        pytest.skip()
    d = bemio.read_wamit(p, "diffraction")
    hk = bemio.read_wamit(p, "haskind")
    rao = bemio.read_wamit(p, "rao")
    z1 = d.ex_re + 1j * d.ex_im
    z2 = hk.ex_re + 1j * hk.ex_im
    assert np.max(np.abs(z1[2] - z2[2])) / np.max(np.abs(z1[2])) < 0.01  # heave
    assert not np.allclose(rao.ex_ma, d.ex_ma)
    assert abs(rao.ex_ma[2, 0, 0] - 1) < 0.01  # heave RAO -> 1 at long waves


def test_read_wamit_mean_drift(ref):
    """Mean_Drift application: momentum-conservation and control-surface surge drift agree."""
    p = ref / "WEC-Sim_Applications" / "Mean_Drift" / "hydroData" / "sphere.out"
    if not p.exists():
        pytest.skip()
    h = bemio.read_wamit(p)
    for k in ("md_mc", "md_cs", "md_pi"):
        assert getattr(h, k).shape == (6, h.Nh, h.Nf)
    kr = h.w**2 / h.g  # sphere radius 1 m
    sel = (kr > 0.5) & (kr < 3)
    assert np.max(np.abs(h.md_mc[0, 0, sel] - h.md_cs[0, 0, sel])) < 0.02
    assert np.all(h.md_mc[2:5] == 0)  # only surge, sway, yaw in the momentum-conservation block


def test_mean_drift_h5_round_trip(ref, tmp_path):
    p = ref / "WEC-Sim_Applications" / "Mean_Drift" / "hydroData" / "sphere.out"
    if not p.exists():
        pytest.skip()
    h = bemio.read_wamit(p)
    h = bemio.radiation_irf(h, 10, 101, 101, None, None)
    h = bemio.excitation_irf(h, 10, 101, 101, None, None)
    f = bemio.write_bemio_h5(h, tmp_path / "sphere.h5")
    for flag, key in ((1, "md_cs"), (2, "md_mc"), (3, "md_pi")):
        hd = bemio.read_bemio_h5(f, 1, flag)
        np.testing.assert_array_equal(hd.hydro_coeffs.mean_drift, getattr(h, key)[:6])
        np.testing.assert_array_equal(bemio.rebuild_hydro_struct(h, 1, flag).hydro_coeffs.mean_drift,
                                      hd.hydro_coeffs.mean_drift)


def test_read_wamit_gbm(ref):
    p = ref / "WEC-Sim_Applications" / "Generalized_Body_Modes" / "hydroData" / "WAMIT" / "barge.out"
    if not p.exists():
        pytest.skip()
    h = bemio.read_wamit(p)
    assert list(h.dof) == [10]  # NEWMDS=4
    assert h.A.shape == (10, 10, h.Nf) and h.gbm.shape == (10, 10, 4)
    # hydrostatic stiffness of the rigid modes in gbm(:,:,4) duplicates Khs
    np.testing.assert_allclose(h.gbm[2, 2, 3], h.Khs[2, 2, 0], rtol=1e-4)
    h = bemio.radiation_irf(h, 10, 101, 101, None, 20)
    hd = bemio.rebuild_hydro_struct(h, 1, 0)
    assert hd.gbm.mass.shape == (4, 4)


def test_bemio_h5_gbm_round_trip(ref, tmp_path):
    p = ref / "WEC-Sim_Applications" / "Generalized_Body_Modes" / "hydroData" / "WAMIT" / "barge.out"
    if not p.exists():
        pytest.skip()
    h = bemio.read_wamit(p)
    h = bemio.radiation_irf(h, 10, 101, 101, None, 20)
    h = bemio.excitation_irf(h, 10, 101, 101, None, 30)
    f = bemio.write_bemio_h5(h, tmp_path / "barge.h5")
    with h5py.File(f) as fh:
        assert fh["body1/properties/mass"].shape == (10, 10, 1)
        assert fh["body1/hydro_coeffs/linear_restoring_stiffness"].shape == (10, 10, 1)
    hd = bemio.read_bemio_h5(f, 1, 0)
    np.testing.assert_array_equal(hd.gbm.mass, h.gbm[6:10, 6:10, 0])
    np.testing.assert_array_equal(hd.gbm.stiffness, h.gbm[6:10, 6:10, 2])
    np.testing.assert_array_equal(hd.hydro_coeffs.linear_restoring_stiffness, h.gbm[:, :, 3])
    assert "state_space" not in hd.hydro_coeffs.radiation_damping


def test_read_wamit_mean_drift_and_clean(ref):
    p = ref / "WEC-Sim_Applications" / "OWC" / "OrificeModel" / "hydroData" / "test17a.out"
    if not p.exists():
        pytest.skip()
    h = bemio.read_wamit(p)
    assert list(h.dof) == [7]
    c = bemio.clean_bem(h)
    assert c.file == "test17a_clean" and c.A.shape == h.A.shape
    assert np.all(np.isfinite(c.A)) and np.all(np.isfinite(c.B))
    assert h.file == "test17a"  # input untouched


# ---------------------------------------------------------------------------------- NEMOH
NEMOH = [(v, c) for v in ("NEMOH_v2.3", "NEMOH_v3.0.2")
         for c in ("Coer_Comp", "Cubes", "Cylinder", "Ellipsoid", "OSWEC", "RM3", "Sphere")]


@pytest.mark.parametrize("ver,case", NEMOH)
def test_read_nemoh_examples(ex, ver, case):
    h = bemio.read_nemoh(ex / "NEMOH" / ver / case)
    _check_consistent(h)
    assert h.code == "NEMOH" and h.file == case
    assert np.all(np.isfinite(h.fk_re)) and np.all(np.isfinite(h.sc_re))


def test_read_nemoh_qtf(ex):
    h = bemio.read_nemoh(ex / "NEMOH" / "NEMOH_v3.0.2" / "OC3-Hywind_FOWT")
    assert h.QTFs is not None and len(h.QTFs) == 1
    q = h.QTFs[0]
    assert len(q.Sum) == 6 and len(q.Diff) == 6
    n = q.Sum[0].PER_i.size
    assert q.Sum[0].Re_F_ij.shape == (n * n,) and q.Diff[0].Im_F_ij.shape == (n * n,)
    # difference-frequency QTF matrix is Hermitian, sum-frequency QTF symmetric
    D = (q.Diff[0].Re_F_ij + 1j * q.Diff[0].Im_F_ij).reshape(n, n, order="F")
    S = (q.Sum[0].Re_F_ij + 1j * q.Sum[0].Im_F_ij).reshape(n, n, order="F")
    off = ~np.eye(n, dtype=bool)
    np.testing.assert_allclose(D[off], D.conj().T[off])
    np.testing.assert_allclose(S, S.T)


def test_nemoh_vs_wamit_rm3(ex, wamit_rm3):
    """Different BEM codes on the same geometry agree on the dominant float coefficients."""
    w = wamit_rm3
    for ver in ("NEMOH_v2.3", "NEMOH_v3.0.2"):
        n = bemio.read_nemoh(ex / "NEMOH" / ver / "RM3")
        np.testing.assert_allclose(n.w, w.w, atol=1e-5)
        sel = (w.w > 0.2) & (w.w < 1.5)
        assert np.max(np.abs(n.A[2, 2, sel] / w.A[2, 2, sel] - 1)) < 0.05
        assert np.max(np.abs(n.ex_ma[2, 0, sel] / w.ex_ma[2, 0, sel] - 1)) < 0.05
        assert np.max(np.abs(n.ex_ph[2, 0, sel] - w.ex_ph[2, 0, sel])) < 0.05


# ---------------------------------------------------------------------------------- Capytaine
@pytest.mark.parametrize("case", ["coer_comp", "cubes", "cylinder", "ellipsoid", "oswec", "rm3", "sphere"])
def test_read_capytaine_examples(ex, case):
    pytest.importorskip("netCDF4")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # low-frequency NaN removal warnings
        h = bemio.read_capytaine(ex / "CAPYTAINE" / case / "outputs" / f"{case}_hydrodynamics.nc")
    _check_consistent(h)
    assert h.code == "CAPYTAINE"
    assert np.all(np.isfinite(h.A)) and np.all(np.isfinite(h.ex_re))
    np.testing.assert_allclose(h.Ainf, h.A[:, :, -1])  # normalizeBEM placeholder until radiationIRF


def test_capytaine_vs_wamit_rm3(ex, wamit_rm3):
    pytest.importorskip("netCDF4")
    w = wamit_rm3
    c = bemio.read_capytaine(ex / "CAPYTAINE" / "rm3" / "outputs" / "rm3_hydrodynamics.nc")
    assert c.body == ["rm3_float", "rm3_spar"] and list(c.dof) == [6, 6]
    np.testing.assert_allclose(c.Khs[2, 2, 0], w.Khs[2, 2, 0], rtol=1e-3)
    np.testing.assert_allclose(c.cg, w.cg, atol=1e-6)
    sel = (w.w > 0.2) & (w.w < 1.5)
    assert np.max(np.abs(c.A[2, 2, sel] / w.A[2, 2, sel] - 1)) < 0.05
    assert np.max(np.abs(c.ex_ma[2, 0, sel] / w.ex_ma[2, 0, sel] - 1)) < 0.05
    # e^{-iwt} (Capytaine) -> e^{+iwt} (WAMIT) sign convention of the imaginary part
    assert np.max(np.abs(c.ex_ph[2, 0, sel] - w.ex_ph[2, 0, sel])) < 0.05


def test_capytaine_scipy_fallback_matches_netcdf4(ex, monkeypatch):
    """Without netCDF4 the NetCDF-3 files are read with scipy.io.netcdf_file."""
    pytest.importorskip("netCDF4")
    import builtins
    import importlib

    rc = importlib.import_module("wecsim.bemio.read_capytaine")

    f = ex / "CAPYTAINE" / "rm3" / "outputs" / "rm3_hydrodynamics.nc"
    a = rc.read_capytaine(f)
    real_import = builtins.__import__

    def fake(name, *args, **kw):
        if name == "netCDF4":
            raise ImportError
        return real_import(name, *args, **kw)

    monkeypatch.setattr(builtins, "__import__", fake)
    b = rc.read_capytaine(f)
    for k in ("A", "B", "ex_re", "ex_im", "fk_re", "sc_im", "w", "theta", "Khs"):
        np.testing.assert_array_equal(getattr(a, k), getattr(b, k), err_msg=k)
    assert a.body == b.body


# ---------------------------------------------------------------------------------- AQWA
@pytest.mark.parametrize("case", ["Coer_Comp", "Cubes", "Cylinder", "Ellipsoid", "OSWEC", "RM3", "Sphere", "WEC3"])
def test_read_aqwa_examples(ex, case):
    d = ex / "AQWA" / case
    h = bemio.read_aqwa(glob.glob(str(d / "*.AH1"))[0], glob.glob(str(d / "*.LIS"))[0])
    _check_consistent(h)
    assert h.code == "AQWA" and h.Nh == 3
    np.testing.assert_array_equal(h.theta, [-180, 0, 180])
    assert np.all(np.abs(h.ex_ph) <= np.pi)


def test_aqwa_vs_wamit_rm3(ex, wamit_rm3):
    w = wamit_rm3
    a = bemio.read_aqwa(ex / "AQWA" / "RM3" / "RM3.AH1", ex / "AQWA" / "RM3" / "RM3.LIS")
    assert a.Nb == 2 and a.rho == 1000 and a.h == 49.5
    for f in range(2, 35):  # below the first irregular frequency (~1.9 rad/s)
        fw = np.argmin(np.abs(w.w - a.w[f]))
        assert abs(a.A[2, 2, f] / w.A[2, 2, fw] - 1) < 0.1  # different meshes / water depth
        assert abs(a.ex_ma[2, 1, f] / w.ex_ma[2, 0, fw] - 1) < 0.05
        assert abs(a.ex_ph[2, 1, f] - w.ex_ph[2, 0, fw]) < 0.1


# ---------------------------------------------------------------------------------- bemioTest.m
def test_bemioTest_sequence(ex, tmp_path, monkeypatch):
    """Port of WEC-Sim tests/bemioTest.m (readers, combineBEM, IRFs, writeBEMIOH5, plots)."""
    monkeypatch.chdir(tmp_path)
    wam = bemio.read_wamit(ex / "WAMIT" / "Sphere" / "sphere.out", [])
    nem = bemio.read_nemoh(ex / "NEMOH" / "NEMOH_v3.0.2" / "Sphere")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            bemio.read_capytaine(ex / "CAPYTAINE" / "sphere" / "outputs" / "sphere_hydrodynamics.nc", [])
        except ImportError:
            pass
    bemio.read_aqwa(ex / "AQWA" / "Sphere" / "sphere.AH1", ex / "AQWA" / "Sphere" / "sphere.LIS")
    combo = bemio.combine_bem([wam, nem])
    assert combo.Nb == 2 and combo.code == "WAMITNEMOH" and combo.g == 9.807
    assert combo.A.shape == (12, 12, combo.Nf)
    np.testing.assert_array_equal(combo.A[:6, :6], wam.A)
    assert np.all(combo.A[:6, 6:] == 0)

    wam = bemio.radiation_irf(wam, 5, [], [], [], [])
    wam = bemio.radiation_irf_ss(wam, [], [])
    wam = bemio.excitation_irf(wam, 5, [], [], [], [])
    combo = bemio.radiation_irf(combo, 5, [], [], [], [])
    combo = bemio.excitation_irf(combo, 5, [], [], [], [])
    # combined code != 'WAMIT' -> Ainf recomputed from the IRF for all bodies
    assert np.all(np.isfinite(combo.Ainf))
    bemio.write_bemio_h5(wam)
    bemio.write_bemio_h5(combo)
    assert (tmp_path / "sphere.h5").exists() and (tmp_path / "sphereSphere.h5").exists()
    hd = bemio.read_bemio_h5(tmp_path / "sphereSphere.h5", 2, 0)
    assert hd.properties.dofStart == 7 and hd.hydro_coeffs.added_mass.all.shape == (6, 12, combo.Nf)

    import matplotlib
    matplotlib.use("Agg")
    figs = bemio.plot_bemio(wam, combo)
    assert len(figs) == 6
    import matplotlib.pyplot as plt
    plt.close("all")


def test_combine_bem_inconsistent(ex):
    a = bemio.read_wamit(ex / "WAMIT" / "Sphere" / "sphere.out")
    b = bemio.read_wamit(ex / "WAMIT" / "RM3" / "rm3.out")
    with pytest.raises(ValueError):
        bemio.combine_bem([a, b])


def test_ainf_from_irf_close_to_wamit(wamit_rm3):
    """For non-WAMIT codes Ainf is estimated from the IRF; check the estimator on WAMIT data."""
    h = wamit_rm3.copy()
    ainf_wamit = h.Ainf.copy()
    h.code = "OTHER"
    h = bemio.radiation_irf(h, 60, None, None, None, None)
    assert abs(h.Ainf[2, 2] / ainf_wamit[2, 2] - 1) < 0.02


# ---------------------------------------------------------------------------------- utilities
def test_matlab_linspace_and_trapz():
    np.testing.assert_array_equal(matlab_linspace(0, 1, 5), [0, 0.25, 0.5, 0.75, 1])
    y = matlab_linspace(-157, 157, 1001)
    assert np.array_equal(y, -y[::-1]) and y[500] == 0
    x = np.linspace(0, np.pi, 2001)
    assert abs(matlab_trapz(x, np.sin(x)) - 2) < 1e-6
    np.testing.assert_allclose(matlab_trapz(x, np.vstack([np.sin(x), np.cos(x)]), axis=1), [2, 0], atol=1e-6)


def test_interp1_and_wrap():
    out = interp1_linear([0, 1, 2], [0, 10, 20], [-1, 0, 0.5, 2, 3])
    assert np.isnan(out[0]) and np.isnan(out[-1])
    np.testing.assert_array_equal(out[1:4], [0, 5, 20])
    np.testing.assert_allclose(wrap_to_pi([np.pi, -np.pi, 3 * np.pi, 4.0]), [np.pi, -np.pi, np.pi, 4 - 2 * np.pi])
    np.testing.assert_array_equal(textscan_floats("  1 -2.5E+01 3.0-4 abc 5"), [1, -25, 3, -4])


def test_matlab_findpeaks_and_filtfilt():
    y = np.array([0, 1, 3, 3, 2, 5, 1, 0, 4, 4, 4, 1, 2, 0.0])
    p, l = matlab_findpeaks(y)
    np.testing.assert_array_equal(l, [2, 5, 8, 12])
    assert list(matlab_findpeaks(y, MinPeakDistance=3)[1]) == [5, 12]
    assert list(matlab_findpeaks(y, Threshold=1.5)[1]) == [5]
    assert list(matlab_findpeaks(y, MinPeakProminence=2.5)[1]) == [5, 8]
    d = bemio.clean.default_despike()
    x = np.sin(np.linspace(0, 10, 200))
    yf = matlab_filtfilt(d.Filter.b, d.Filter.a, x)
    assert yf.shape == x.shape and np.max(np.abs(yf - x)) < 0.05


def test_struct_and_hydrodata_helpers(wamit_rm3):
    s = bemio.Struct.from_dict({"a": 1, "b": {"c": 2}})
    assert s.b.c == 2 and s["a"] == 1 and "b" in s and s.to_dict() == {"a": 1, "b": {"c": 2}}
    h = wamit_rm3
    assert h.isfield("A") and not h.isfield("md_mc") and "A" in h and h.ndof == 12
    assert h["Nb"] == 2
