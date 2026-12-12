"""Tests for wecsim.io.slx (Simulink topology reader)."""
from pathlib import Path

import pytest

from wecsim.io.slx import LIBRARY_PORTS, library_port_table, read_slx, slx_connections


def _all_models(ref):
    return sorted(p for p in ref.rglob("*.slx") if "/source/lib/" not in str(p))


def test_rm3_topology(ref):
    conns = {c["object"]: c for c in slx_connections(ref / "WEC-Sim/examples/RM3/RM3.slx")}
    assert conns["constraint(1)"]["type"] == "Floating (3DOF)"
    assert (conns["constraint(1)"]["base"], conns["constraint(1)"]["follower"]) == ("world", "body(2)")
    # Translational PTO: base = plate body(2), follower = float body(1)
    assert conns["pto(1)"]["type"] == "Translational PTO"
    assert (conns["pto(1)"]["base"], conns["pto(1)"]["follower"]) == ("body(2)", "body(1)")


def test_oswec_topology(ref):
    m = read_slx(ref / "WEC-Sim/examples/OSWEC/OSWEC.slx")
    c = m.find("constraint(1)")
    assert c.type == "Fixed" and c.base == "world" and c.follower == "body(2)"
    p = m.find("pto(1)")
    assert p.type == "Rotational PTO" and p.base == "body(2)" and p.follower == "body(1)"
    assert not m.warnings
    assert sorted(b.object for b in m.bodies) == ["body(1)", "body(2)"]


def test_old_format_regression_model(ref):
    # pre-R2019 layout (everything in blockdiagram.xml), library paths 'WECSim_Lib/PTOs/...'
    m = read_slx(ref / "WEC-Sim/tests/RegressionTests/RegularWaves/regular/RM3.slx")
    assert m.find("constraint(1)").type == "Translational"
    assert (m.find("pto(1)").base, m.find("pto(1)").follower) == ("body(2)", "body(1)")


def test_branched_lines_and_chained_joints(ref):
    m = read_slx(ref / "WEC-Sim_Applications/Cable/MBARI_cable.slx")
    cab = m.find("cable(1)")
    assert (cab.base, cab.follower) == ("constraint(2)", "constraint(3)")
    assert m.find("constraint(4)").base == "body(3)"
    m = read_slx(ref / "WEC-Sim_Applications/Mooring/MoorDyn/RM3MoorDyn.slx")
    moor = m.find("mooring(1)")
    assert moor.type == "MoorDynConnection" and moor.base == "world" and moor.follower == "body(2)"


def test_user_blocks_reported(ref):
    m = read_slx(ref / "WEC-Sim_Applications/Controls/Latching/latchTime.slx")
    assert m.find("pto(1)").type == "Translational PTO Actuation Force"
    assert any("Latching Controller" in w and "pto(1)" in w for w in m.warnings)
    assert [u.name for u in m.user_blocks] == ["Latching Controller"]


def test_commented_blocks_ignored(ref):
    m = read_slx(ref / "WEC-Sim_Applications/Passive_Yaw/PassiveYawON/OSWEC.slx")
    assert m.find("constraint(2)") is None
    assert any("commented out" in w for w in m.warnings)


def test_library_port_table_matches_reference(ref):
    lib = ref / "WEC-Sim/source/lib/WEC-Sim"
    table = library_port_table(lib)
    assert table, "no library blocks found"
    for name, (_params, ports) in table.items():
        if not ports or name not in LIBRARY_PORTS:
            continue
        assert LIBRARY_PORTS[name][2] == ports, name
    # the quirk the whole thing hinges on
    assert table["Translational PTO"][1] == {("lconn", 1): "F", ("rconn", 1): "B"}


def test_all_reference_models_parse(ref):
    models = _all_models(ref)
    assert len(models) > 60
    failures = []
    for p in models:
        try:
            m = read_slx(p)
        except Exception as e:  # pragma: no cover - reported on failure
            failures.append((p, e))
            continue
        for c in m.connections:
            if c.object is not None:  # every WEC-Sim connector resolves both ends
                assert c.base is not None and c.follower is not None, (p, c)
    assert not failures, failures
