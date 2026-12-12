"""Tests for wecsim.io.response (responseClass)."""
import numpy as np
import pytest
import scipy.io as sio

from wecsim.io.response import BODY_SIGNALS, PTO_SIGNALS, responseClass


def _fake_output(nt=21, nb=2):
    t = np.linspace(0, 2, nt)
    bodies = []
    for b in range(nb):
        d = {"name": f"body_{b + 1}", "time": t, "centerGravity": [0, 0, -b]}
        for k, s in enumerate(BODY_SIGNALS):
            d[s] = np.outer(np.sin(t), np.arange(1, 7)) * (k + 1) + b
        bodies.append(d)
    pto = {"name": "PTO1", "time": t,
           "signals": {"values": np.tile(np.arange(len(PTO_SIGNALS) * 6, dtype=float), (nt, 1))}}
    con = {"name": "Constraint1", "time": t, "position": np.zeros((nt, 6)),
           "velocity": np.zeros((nt, 6)), "acceleration": np.zeros((nt, 6)),
           "forceConstraint": np.ones((nt, 6))}
    wave = {"type": "regular", "time": t, "elevation": np.cos(t)}
    return responseClass(bodies, [pto], [con], None, None, None, wave), t


def test_construct_and_split():
    out, t = _fake_output()
    assert len(out.bodies) == 2 and out.bodies[0].name == "body_1"
    assert out.bodies[1].position.shape == (21, 6)
    np.testing.assert_allclose(out.ptos[0].forceActuation[0], np.arange(24, 30))
    np.testing.assert_allclose(out.wave.elevation, np.cos(t))
    assert out.bodies[0].cellPressures_hydrostatic.size == 0


def test_save_mat_layout_matches_regression(tmp_path, ref):
    out, t = _fake_output()
    f = tmp_path / "out.mat"
    out.save_mat(f)
    d = sio.loadmat(f)
    o = d["output"][0, 0]
    assert o["bodies"].shape == (1, 2)
    assert o["bodies"][0, 1]["position"].shape == (21, 6)
    assert o["bodies"][0, 0]["time"].shape == (21, 1)
    assert str(o["bodies"][0, 0]["name"][0]) == "body_1"
    assert o["ptos"][0, 0]["forceTotal"].shape == (21, 6)
    # minimal file with exactly the regression-file layout
    f2 = tmp_path / "org.mat"
    out.save_mat(f2, fields=["time", "position"], groups=["bodies"])
    d2 = sio.loadmat(f2)["output"]
    org = sio.loadmat(ref / "WEC-Sim/tests/RegressionTests/RegularWaves/regular/regular_org.mat")["output"]
    assert d2.dtype.names == org.dtype.names
    assert d2[0, 0]["bodies"].dtype.names == org[0, 0]["bodies"].dtype.names
    assert d2[0, 0]["bodies"].shape == org[0, 0]["bodies"].shape


def test_load_regression_org(ref):
    out = responseClass.load_mat(ref / "WEC-Sim/tests/RegressionTests/RegularWaves/regular/regular_org.mat")
    assert len(out.bodies) == 2 and out.bodies[0].position.shape[1] == 6


def test_save_h5(tmp_path):
    import h5py
    out, _ = _fake_output()
    f = tmp_path / "out.h5"
    out.save_h5(f)
    with h5py.File(f) as h:
        assert h["output/bodies/body2/position"].shape == (21, 6)
        assert h["output/bodies/body1"].attrs["name"] == "body_1"
        assert h["output/wave/elevation"].shape == (21,)


def test_write_text(tmp_path):
    out, t = _fake_output()
    out.writeText(tmp_path)
    names = sorted(p.name for p in tmp_path.iterdir())
    assert names == ["body1_body_1.txt", "body2_body_2.txt", "constraint1_Constraint1.txt",
                     "pto1_PTO1.txt", "wave.txt"]
    lines = (tmp_path / "body1_body_1.txt").read_text().splitlines()
    assert lines[0].split()[:3] == ["time", "position_1", "position_2"]
    assert len(lines[0].split()) == 61 and len(lines) == 22
    # header '%24s ' (len('forceMorisonAndViscous') + 2) and data '%10.5f '
    assert lines[0].startswith(" " * 20 + "time ")
    assert lines[1].startswith("   0.00000 ")
    data = np.loadtxt(tmp_path / "body1_body_1.txt", skiprows=1)
    np.testing.assert_allclose(data[:, 0], t, atol=1e-5)
    wl = (tmp_path / "wave.txt").read_text().splitlines()
    assert wl[0] == "       time   elevation "


def test_plots():
    import matplotlib
    matplotlib.use("Agg")
    out, _ = _fake_output()
    fig = out.plotResponse(2, 3)
    assert "Body2 (body-2) - Heave Response" == fig.axes[0].get_title()
    fig2 = out.plotForces(1, 5)
    assert len(fig2.axes[0].lines) == 7
    with pytest.raises(ValueError):
        out.plotResponse(1, 7)


def test_load_moordyn(tmp_path):
    root = tmp_path / "Mooring" / "lines"
    root.parent.mkdir()
    (tmp_path / "Mooring" / "lines.out").write_text(
        "Time FairTen1 FairTen2\n(s) (N) (N)\n0.0 1.0 2.0\n0.1 1.5 2.5\n")
    (tmp_path / "Mooring" / "lines_Line1.out").write_text(
        "Time Node0px Node0py\n0.0 10 20\n0.1 11 21\n")
    out, _ = _fake_output()
    out.loadMoorDyn(2, str(tmp_path / "Mooring" / "lines.txt"), 1, 0)
    md = out.moorDyn[0]
    np.testing.assert_allclose(md.Lines.FairTen2, [2.0, 2.5])
    np.testing.assert_allclose(md.Line1.Node0py, [20, 21])
    assert md.Line2 == {}
