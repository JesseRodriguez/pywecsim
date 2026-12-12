"""Tests for wecsim.io.bemio_compat / run_matlab_script / generate_hydro_data."""
import h5py
import numpy as np
import pytest

from wecsim.io.bemio_compat import readWAMIT
from wecsim.io.hydro_gen import find_bemio_scripts, generate_hydro_data
from wecsim.io.matlab_input import translate
from wecsim.io.mlab import MStruct, mindex, mcopy


def test_mindex_matlab_dims():
    a = np.arange(24.0).reshape(2, 3, 4)
    assert mindex(a, ":", 2, ":").shape == (2, 1, 4)
    assert mindex(a, 1, 1, ":").shape == (1, 1, 4)
    assert mindex(a, 2, 3, 4) == a[1, 2, 3]
    m = np.arange(9.0).reshape(3, 3)
    np.testing.assert_allclose(mindex(m, np.array([4, 7, 8])), m.ravel(order="F")[[3, 6, 7]])


def test_value_semantics_and_hoisting():
    tr = translate("""
s.a = [1 2 3];
for k = 1:3
    t = s;
    t.a(k) = 0;
    out(k) = t;
    v(k) = k^2;
end
""")
    assert not tr.issues
    ns = {}
    exec(compile(tr.code, "<t>", "exec"), ns)
    np.testing.assert_allclose(ns["s"].a, [1, 2, 3])          # not aliased
    np.testing.assert_allclose(ns["out"][3].a, [1, 2, 0])
    np.testing.assert_allclose(ns["v"], [1, 4, 9])           # initialised once, not per iteration


def test_bemio_scripts_translate_cleanly(ref):
    scripts = sorted((ref / "WEC-Sim_Applications").rglob("bemio*.m")) + \
        sorted((ref / "WEC-Sim/examples").rglob("bemio*.m"))
    assert len(scripts) > 50
    bad = [(s, tr.issues) for s in scripts if (tr := translate(s)).issues]
    assert not bad, bad


def test_read_appends_struct_array(ref):
    out = ref / "WEC-Sim/examples/RM3/hydroData/rm3.out"
    h = readWAMIT(MStruct(), str(out), np.zeros(0))
    assert h.Nb == 2 and h.file == "rm3"
    hh = readWAMIT(h, str(out), None)
    assert isinstance(hh, list) and len(hh) == 2


def test_find_scripts_for_case(ref):
    found = find_bemio_scripts(ref / "WEC-Sim_Applications/Mooring/MooringMatrix")
    assert any("_Common_Input_Files/RM3/hydroData/bemio.m" in str(s) for s in found)


def test_regenerate_rm3_matches_shipped_h5(ref, tmp_path):
    case = ref / "WEC-Sim/examples/RM3/hydroData"
    runs = generate_hydro_data(case / "bemio.m", h5_dir=tmp_path)
    assert runs[0].status == "ran", runs[0].error
    a, b = h5py.File(case / "rm3.h5"), h5py.File(tmp_path / "rm3.h5")
    for k in ("body1/hydro_coeffs/added_mass/all", "body1/hydro_coeffs/radiation_damping/all",
              "body2/hydro_coeffs/excitation/re",
              "body1/hydro_coeffs/radiation_damping/impulse_response_fun/K",
              "body1/hydro_coeffs/excitation/impulse_response_fun/f",
              "body1/hydro_coeffs/radiation_damping/state_space/K/all"):
        x, y = a[k][()], b[k][()]
        assert x.shape == y.shape
        np.testing.assert_allclose(y, x, rtol=0, atol=1e-10 * np.abs(x).max(), err_msg=k)
    _ = mcopy  # noqa
