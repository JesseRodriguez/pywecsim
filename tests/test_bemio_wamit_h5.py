"""Validate the BEMIO pipeline against the MATLAB-generated RM3 / OSWEC .h5 files.

Reproduces ``examples/{RM3,OSWEC}/hydroData/bemio.m`` (readWAMIT -> radiationIRF ->
radiationIRFSS -> excitationIRF -> writeBEMIOH5) and compares every dataset of the written file
with the stored MATLAB output.
"""
from __future__ import annotations

import h5py
import numpy as np
import pytest

from wecsim import bemio

CASES = {
    # name: (folder, out file, radiationIRF tEnd, excitationIRF tEnd)
    "rm3": ("RM3", "rm3.out", 60, 157),
    "oswec": ("OSWEC", "oswec.out", 30, 30),
}


@pytest.fixture(scope="module", params=sorted(CASES))
def case(request, ref, tmp_path_factory):
    folder, out, t_rad, t_ex = CASES[request.param]
    d = ref / "WEC-Sim" / "examples" / folder / "hydroData"
    if not (d / out).exists():
        pytest.skip("example data missing")
    hydro = bemio.read_wamit(d / out, None)
    hydro = bemio.radiation_irf(hydro, t_rad, None, None, None, None)
    hydro = bemio.radiation_irf_ss(hydro, None, None)
    hydro = bemio.excitation_irf(hydro, t_ex, None, None, None, None)
    written = bemio.write_bemio_h5(hydro, tmp_path_factory.mktemp(request.param) / f"{request.param}.h5")
    return dict(name=request.param, hydro=hydro, ref_h5=d / f"{request.param}.h5", written=written)


def _rel(a, b):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    assert a.shape == b.shape
    m = ~np.isnan(b)
    assert np.array_equal(np.isnan(a), np.isnan(b))
    if not m.any():
        return 0.0
    scale = np.max(np.abs(b[m]))
    return float(np.max(np.abs(a[m] - b[m])) / scale) if scale > 0 else float(np.max(np.abs(a[m])))


# tolerance (max |diff| / max |ref|) for each dataset (path relative to bodyN/ or file root)
TOL = {
    "hydro_coeffs/added_mass/all": 0.0,
    "hydro_coeffs/added_mass/inf_freq": 0.0,
    "hydro_coeffs/radiation_damping/all": 0.0,
    "hydro_coeffs/linear_restoring_stiffness": 0.0,
    "hydro_coeffs/excitation/mag": 0.0,
    "hydro_coeffs/excitation/phase": 0.0,
    "hydro_coeffs/excitation/re": 1e-15,  # libm cos/sin last-bit differences
    "hydro_coeffs/excitation/im": 1e-15,
    "hydro_coeffs/radiation_damping/impulse_response_fun/K": 1e-14,
    "hydro_coeffs/radiation_damping/impulse_response_fun/t": 0.0,
    "hydro_coeffs/radiation_damping/impulse_response_fun/w": 0.0,
    "hydro_coeffs/excitation/impulse_response_fun/f": 1e-14,
    "hydro_coeffs/excitation/impulse_response_fun/t": 0.0,
    "hydro_coeffs/excitation/impulse_response_fun/w": 0.0,
    "hydro_coeffs/radiation_damping/state_space/K/all": 1e-11,
    "hydro_coeffs/radiation_damping/state_space/D/all": 1e-12,
    "hydro_coeffs/radiation_damping/state_space/it": 0.0,
    "hydro_coeffs/radiation_damping/state_space/conv": 0.0,
    "hydro_coeffs/radiation_damping/state_space/r2t": 1e-11,
}
SIGN_AMBIGUOUS = ("state_space/A/all", "state_space/B/all", "state_space/C/all")


def _datasets(f):
    out = []
    f.visit(lambda n: out.append(n) if isinstance(f[n], h5py.Dataset) else None)
    return out


def test_h5_structure_identical(case):
    """Same groups/datasets, shapes, dtypes, string types and attributes as MATLAB's file."""
    with h5py.File(case["ref_h5"], "r") as a, h5py.File(case["written"], "r") as b:
        na, nb = _datasets(a), _datasets(b)
        assert set(na) == set(nb)
        for n in na:
            x, y = a[n], b[n]
            assert x.shape == y.shape, n
            assert x.dtype == y.dtype, n
            tx, ty = x.id.get_type(), y.id.get_type()
            if tx.get_class() == h5py.h5t.STRING:
                assert (tx.get_size(), tx.get_strpad(), tx.get_cset()) == (ty.get_size(), ty.get_strpad(), ty.get_cset())
                assert x[()] == y[()], n
            assert set(x.attrs) == set(y.attrs), n
            for k in x.attrs:
                ka, kb = h5py.h5a.open(x.id, k.encode()), h5py.h5a.open(y.id, k.encode())
                assert ka.get_space().get_simple_extent_type() == kb.get_space().get_simple_extent_type(), (n, k)
                assert ka.get_type().is_variable_str() == kb.get_type().is_variable_str(), (n, k)
                assert str(x.attrs[k]) == str(y.attrs[k]), (n, k)


def test_h5_values_match_matlab(case):
    with h5py.File(case["ref_h5"], "r") as a, h5py.File(case["written"], "r") as b:
        for n in _datasets(a):
            if a[n].dtype.kind != "f" or n.endswith(SIGN_AMBIGUOUS):
                continue
            key = n.split("/", 1)[1] if n.startswith("body") else n
            tol = TOL.get(key, 0.0)
            err = _rel(b[n][()], a[n][()])
            assert err <= tol, f"{case['name']}:{n} rel err {err:.3e} > {tol:.0e}"


def test_state_space_matrices_match_up_to_state_sign(case):
    """ss_A/B/C equal MATLAB's up to a +-1 similarity per state (SVD sign convention).

    LAPACK implementations may flip the sign of individual singular vectors; ``S A S, S B, C S``
    realises the identical IRF (``ss_K``/``D``/``R2``/order match to ~1e-12 above).
    """
    nflip = npair = 0
    with h5py.File(case["ref_h5"], "r") as a, h5py.File(case["written"], "r") as b:
        bodies = [k for k in a if k.startswith("body")]
        for body in bodies:
            g = f"{body}/hydro_coeffs/radiation_damping/state_space"
            Am, Bm, Cm = a[f"{g}/A/all"][()], a[f"{g}/B/all"][()][..., 0], a[f"{g}/C/all"][()][:, :, 0, :]
            Ap, Bp, Cp = b[f"{g}/A/all"][()], b[f"{g}/B/all"][()][..., 0], b[f"{g}/C/all"][()][:, :, 0, :]
            it = a[f"{g}/it"][()].astype(int)
            for i, j in np.ndindex(it.shape):
                O = it[i, j]
                if O == 0:
                    continue
                S = np.sign(Bp[i, j, :O] * Bm[i, j, :O])
                S[S == 0] = 1
                nflip += int(np.any(S < 0))
                npair += 1
                assert _rel(Ap[i, j, :O, :O], S[:, None] * Am[i, j, :O, :O] * S[None, :]) < 1e-8
                assert _rel(Bp[i, j, :O], S * Bm[i, j, :O]) < 1e-8
                assert _rel(Cp[i, j, :O], S * Cm[i, j, :O]) < 1e-8
                assert np.all(Ap[i, j, O:, :] == 0) and np.all(Ap[i, j, :, O:] == 0)
    # with gesdd only a few realisations differ in some state's sign (rm3: 5/120, oswec: 11/~100)
    assert nflip <= 0.15 * npair


def test_hydro_struct_fields(case):
    h = case["hydro"]
    nd = int(np.sum(h.dof))
    assert h.A.shape == (nd, nd, h.Nf) and h.B.shape == (nd, nd, h.Nf)
    assert h.ex_re.shape == (nd, h.Nh, h.Nf)
    assert h.ra_K.shape == (nd, nd, 1001) and h.ss_A.shape == (nd, nd, 10, 10)
    assert h.ss_B.shape == (nd, nd, 10, 1) and h.ss_C.shape == (nd, nd, 1, 10)
    assert h.ex_K.shape == (nd, h.Nh, 1001)
    assert np.all(np.diff(h.w) > 0)
    np.testing.assert_allclose(h.T, 2 * np.pi / h.w, rtol=1e-15)


@pytest.mark.parametrize("meanDrift", [0])
def test_read_bemio_h5_matlab_file(case, meanDrift):
    """read_bemio_h5 on the MATLAB file reproduces readBEMIOH5.m's hydroData for every body."""
    with h5py.File(case["ref_h5"], "r") as f:
        nb = len([k for k in f if k.startswith("body")])
        for i in range(1, nb + 1):
            hd = bemio.read_bemio_h5(case["ref_h5"], i, meanDrift)
            b = f[f"body{i}"]
            pr = hd.properties
            assert pr.name == b["properties/name"][()].decode()
            assert pr.number == i and pr.dof == 6
            assert pr.dofStart == 6 * (i - 1) + 1 and pr.dofEnd == 6 * i
            np.testing.assert_array_equal(pr.centerGravity, b["properties/cg"][:, 0])
            np.testing.assert_array_equal(pr.centerBuoyancy, b["properties/cb"][:, 0])
            assert pr.volume == b["properties/disp_vol"][0, 0]
            sp = hd.simulation_parameters
            np.testing.assert_array_equal(sp.w, f["simulation_parameters/w"][:, 0])
            np.testing.assert_array_equal(sp.T, f["simulation_parameters/T"][:, 0])
            np.testing.assert_array_equal(sp.direction, f["simulation_parameters/wave_dir"][:, 0])
            wd = f["simulation_parameters/water_depth"]
            assert sp.waterDepth == (wd[()].decode() if wd.dtype.kind == "S" else wd[0, 0])
            assert sp.scaled == 0
            hc = hd.hydro_coeffs
            np.testing.assert_array_equal(hc.linear_restoring_stiffness, b["hydro_coeffs/linear_restoring_stiffness"][()])
            np.testing.assert_array_equal(hc.added_mass.all, b["hydro_coeffs/added_mass/all"][()])
            np.testing.assert_array_equal(hc.added_mass.inf_freq, b["hydro_coeffs/added_mass/inf_freq"][()])
            np.testing.assert_array_equal(hc.radiation_damping.all, b["hydro_coeffs/radiation_damping/all"][()])
            np.testing.assert_array_equal(hc.excitation.re, b["hydro_coeffs/excitation/re"][()])
            np.testing.assert_array_equal(hc.excitation.im, b["hydro_coeffs/excitation/im"][()])
            np.testing.assert_array_equal(hc.excitation.impulse_response_fun.f,
                                          b["hydro_coeffs/excitation/impulse_response_fun/f"][()])
            assert hc.excitation.impulse_response_fun.t.shape == (1001,)
            irf = hc.radiation_damping.impulse_response_fun
            np.testing.assert_array_equal(irf.K, b["hydro_coeffs/radiation_damping/impulse_response_fun/K"][()])
            np.testing.assert_array_equal(irf.t, b["hydro_coeffs/radiation_damping/impulse_response_fun/t"][:, 0])
            ss = hc.radiation_damping.state_space
            assert ss.A.all.shape == (6, 6 * nb, 10, 10)
            assert ss.B.all.shape == (6, 6 * nb, 10)  # MATLAB drops the trailing singleton
            assert ss.C.all.shape == (6, 6 * nb, 1, 10)
            assert ss.D.all.shape == (6, 6 * nb)
            np.testing.assert_array_equal(ss.it, b["hydro_coeffs/radiation_damping/state_space/it"][()])
            assert np.all(hc.mean_drift == 0) and hc.mean_drift.shape == hc.excitation.re.shape
            assert "gbm" not in hd and "QTFs" not in hc.excitation


def test_read_bemio_h5_mean_drift_flags(case):
    with pytest.raises(ValueError):
        bemio.read_bemio_h5(case["ref_h5"], 1, 4)
    with pytest.raises(KeyError):  # no mean drift in these files: MATLAB h5read errors too
        bemio.read_bemio_h5(case["ref_h5"], 1, 1)


def test_rebuild_hydro_struct_matches_h5_round_trip(case):
    h = case["hydro"]
    for i in range(1, h.Nb + 1):
        a = bemio.rebuild_hydro_struct(h, i, 0)
        b = bemio.read_bemio_h5(case["written"], i, 0)
        for path in ("hydro_coeffs.added_mass.all", "hydro_coeffs.added_mass.inf_freq",
                     "hydro_coeffs.radiation_damping.all", "hydro_coeffs.excitation.re",
                     "hydro_coeffs.excitation.im", "hydro_coeffs.linear_restoring_stiffness",
                     "hydro_coeffs.radiation_damping.impulse_response_fun.K",
                     "hydro_coeffs.radiation_damping.state_space.A.all",
                     "hydro_coeffs.radiation_damping.state_space.B.all",
                     "hydro_coeffs.radiation_damping.state_space.C.all",
                     "hydro_coeffs.radiation_damping.state_space.D.all",
                     "hydro_coeffs.radiation_damping.state_space.it", "hydro_coeffs.mean_drift",
                     "properties.centerGravity", "simulation_parameters.w"):
            x, y = a, b
            for p in path.split("."):
                x, y = x[p], y[p]
            np.testing.assert_array_equal(x, y, err_msg=path)
        assert a.properties.dofStart == b.properties.dofStart
        assert a.simulation_parameters.waterDepth == b.simulation_parameters.waterDepth


def test_read_h5_to_struct_round_trip(case, tmp_path):
    """readH5ToStruct(MATLAB file) -> writeBEMIOH5 reproduces the MATLAB file exactly."""
    h = bemio.read_h5_to_struct(case["ref_h5"])
    assert h.Nb == case["hydro"].Nb and h.code == "WAMIT"
    p = bemio.write_bemio_h5(h, tmp_path / "rt.h5")
    with h5py.File(case["ref_h5"], "r") as a, h5py.File(p, "r") as b:
        assert set(_datasets(a)) == set(_datasets(b))
        for n in _datasets(a):
            assert a[n].shape == b[n].shape, n
            if a[n].dtype.kind == "f":
                np.testing.assert_array_equal(a[n][()], b[n][()], err_msg=n)
