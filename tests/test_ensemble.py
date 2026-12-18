"""Uncertainty-ensemble toolkit (wecsim.ensemble)."""
import json

import numpy as np
import pytest

from wecsim.ensemble import Ensemble, Param, band, coverage, latin_hypercube, save


def _model(s):
    return {"y": 2.0 * s["a"] + s["b"], "z": s["a"] * s["b"]}


def _bad(s):
    if s["a"] > 0.5:
        raise RuntimeError("boom")
    return {"y": s["a"]}


def test_latin_hypercube_strata():
    u = latin_hypercube(20, 3, seed=4)
    assert u.shape == (20, 3)
    for j in range(3):
        assert sorted(np.floor(u[:, j] * 20).astype(int)) == list(range(20))   # one point per stratum
    assert np.array_equal(u, latin_hypercube(20, 3, seed=4))


def test_param_transforms():
    assert Param("x", 1.0, 3.0).transform(0.5) == pytest.approx(2.0)
    assert Param("x", 0.5, 2.0, "loguniform").transform(0.5) == pytest.approx(1.0)
    assert Param("c", dist="choice", values=("p", "q")).transform(np.array([0.1, 0.9])).tolist() == ["p", "q"]
    with pytest.raises(ValueError):
        Param("x", -1.0, 2.0, "loguniform").transform(0.5)


def test_ensemble_run_band_coverage(tmp_path):
    ens = Ensemble([Param("a", 0.0, 1.0), Param("b", 0.5, 2.0, "loguniform")], n=40, seed=1,
                   nominal={"a": 0.5, "b": 1.0})
    assert len(ens.samples) == 41 and ens.samples[0] == {"a": 0.5, "b": 1.0}
    res = ens.run(_model, jobs=1)
    ys = [r["y"] for r in res]
    b = band(ys, (5, 95))
    assert b["lo"] < b["median"] < b["hi"] and b["n"] == 41
    cov = coverage({"y": b["median"], "z": 100.0}, res)
    assert cov["y"]["inside"] and cov["y"]["excess"] == 0.0
    assert not cov["z"]["inside"] and cov["z"]["excess"] > 0
    p = save(tmp_path / "ens.json", ens, extra={"note": "x"})
    d = json.loads(p.read_text())
    assert d["n"] == 40 and len(d["results"]) == 41 and d["note"] == "x"


def test_failed_members_are_skipped():
    ens = Ensemble([Param("a", 0.0, 1.0)], n=10, seed=0)
    res = ens.run(_bad, jobs=1)
    assert sum(r is None for r in res) == 5
    assert band([r["y"] if r else None for r in res])["n"] == 5
    assert any(e and "boom" in e for e in ens.errors)


def test_parallel_matches_serial():
    ens = Ensemble([Param("a", 0.0, 1.0), Param("b", 1.0, 2.0)], n=6, seed=3)
    assert ens.run(_model, jobs=2) == [_model(s) for s in ens.samples]


def test_diverged_member_is_dropped_from_every_band():
    good = [dict(a=1.0 + 0.1 * i, b=10.0 + i) for i in range(9)]
    bad = dict(a=float("nan"), b=2e39)                 # a blown-up run: NaN in one key, huge in another
    cov = coverage(dict(a=1.4, b=14.0), good + [bad])
    assert cov["a"]["n"] == 9 and cov["b"]["n"] == 9
    assert cov["b"]["hi"] < 20.0 and cov["b"]["inside"]
