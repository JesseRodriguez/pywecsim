"""MoorDyn passthrough (moordyn_input): seabed kBot/cBot/friction, SeafloorFile and line EI take effect."""
import numpy as np
import pytest

from wecsim.core.seabed import GridSeabed
from wecsim.mooring import MoorDynInput, apply_moordyn_patch, build_moordyn_input
from wecsim.mooring.analytic import cantilever_elastica, grounded_catenary, solve_grounded_catenary

RHO, G = 1025.0, 9.81


# ------------------------------------------------------------------------------ file editing
def _chain_file(**opts):
    o = {"writeLog": 0, "WtrDpth": 50.0, "dtM": 1e-4, "kBot": 3e6, "cBot": 3e5, "disableOutTime": 1}
    o.update(opts)
    return build_moordyn_input(
        line_types=[dict(name="chain", diam=0.1, mass=100.0, EA=2e6, BA=-1.0, Cd=1.0, Ca=1.0, CdAx=0.0)],
        points=[dict(id=1, attachment="Fixed", x=0, y=0, z=-50.0), dict(id=2, attachment="Coupled", x=101.0, z=0.0)],
        lines=[dict(id=1, type="chain", a=1, b=2, length=150.0, nseg=15)], options=o)


def test_moordyn_input_edit_roundtrip(tmp_path):
    md = _chain_file()
    p = md.write(tmp_path / "a.txt")
    md = MoorDynInput.read(p)
    assert md.line_types()["chain"]["EI"] == "0"
    md.set_line_type("chain", EI=2.5e4, cd=1.3)
    md.set_seabed(kbot=1e5, mu=0.7, fric_damp=1e6, stat_dyn_fric_scale=1.2,
                  seafloor=GridSeabed([0, 200], [-10, 10], [[-50, -50], [-40, -40]]))
    md.set_option("dtM", 2e-4)
    md.set_option("cBot", None)
    md.write(p)
    m2 = MoorDynInput.read(p)
    lt = m2.line_types()["chain"]
    assert float(lt["EI"]) == 2.5e4 and float(lt["Cd"]) == 1.3 and float(lt["EA"]) == 2e6
    o = m2.options()
    assert float(o["kBot"]) == 1e5 and float(o["FrictionCoefficient"]) == 0.7 and float(o["FricDamp"]) == 1e6
    assert float(o["StatDynFricScale"]) == 1.2 and float(o["dtM"]) == 2e-4 and "cBot" not in o
    assert list(o).count("dtM") == 1
    sf = GridSeabed.from_moordyn(o["SeafloorFile"])
    assert sf.z[1, 0] == -40
    with pytest.raises(KeyError):
        m2.set_line_type("rope", EI=1.0)


def test_patch_real_wecsim_file(ref, tmp_path):
    src = ref / "WEC-Sim_Applications" / "Mooring" / "MoorDyn" / "Mooring" / "lines.txt"
    if not src.exists():
        pytest.skip("MoorDyn example not available")
    dst = tmp_path / "lines.txt"
    dst.write_text(src.read_text(encoding="latin-1"), encoding="latin-1")
    out = apply_moordyn_patch(dst, {"EI": 1e3, "seabed": {"mu": 0.4, "kbot": 1e6}, "options": {"FricDamp": 1e5}})
    assert out.endswith("lines_pywecsim.txt")
    m = MoorDynInput.read(out)
    assert m.line_types()["Chain"]["EI"] == "1000"
    o = m.options()
    assert o["kBot"] == "1000000" and o["FrictionCoefficient"] == "0.4" and o["FricDamp"] == "100000"
    assert o["cBot"] == "3.0e5"                                  # untouched entries preserved verbatim
    assert m.text().count("\n") == src.read_text(encoding="latin-1").count("\n") + 2 + 1
    with pytest.raises(KeyError):
        apply_moordyn_patch(dst, {"bogus": 1})


# ------------------------------------------------------------------------------ MoorDyn runs
moordyn = pytest.importorskip("moordyn")


def _open(path, x=None):
    s = moordyn.Create(str(path))
    moordyn.SetVerbosity(s, moordyn.LEVEL_ERR)
    moordyn.Init(s, list(x) if x is not None else [], [0.0] * (len(x) if x is not None else 0))
    return s


def test_seafloor_file_takes_effect(tmp_path):
    x = np.array([-50.0, 0.0, 60.0]); y = np.array([-20.0, 20.0])
    z = np.array([[-40.0, -42.0], [-50.0, -51.0], [-30.0, -33.0]])
    gr = GridSeabed(x, y, z)
    md = _chain_file()
    md.set_option("dtM", 2e-4)
    md.path = str(tmp_path / "sf.txt")
    md.set_seabed(seafloor=gr)
    s = _open(md.write(tmp_path / "sf.txt"), [101.0, 0, 0])
    sf = moordyn.GetSeafloor(s)
    q = np.array([[-30.0, 5.0], [10.0, -7.0], [55.0, 19.0], [0.0, 0.0]])
    zm = [moordyn.GetDepthAt(sf, *p) for p in q]
    moordyn.Close(s)
    assert np.allclose(zm, gr.query(q[:, 0], q[:, 1])[0], atol=1e-5)


def _cantilever(tmp_path, alpha, nseg, EI_file, EI_patch=None):
    L, EI, D = 10.0, 1e5, 0.1
    P = alpha * EI / L ** 2
    md = build_moordyn_input(
        line_types=[dict(name="beam", diam=D, mass=RHO * np.pi * D ** 2 / 4, EA=1e7, EI=EI_file, Cd=1.2, Ca=0.0,
                         CdAx=0.0)],
        rod_types=[dict(name="clamp", diam=0.2, mass=10.0)],
        rods=[dict(id=1, type="clamp", attachment="Fixed", xa=-1.0, ya=0, za=-20.0, xb=0.0, yb=0, zb=-20.0, nseg=1)],
        points=[dict(id=1, attachment="Free", x=L, z=-20.0, mass=P / G, CdA=0.1)],
        lines=[dict(id=1, type="beam", a="R1B", b=1, length=L, nseg=nseg)],
        options={"writeLog": 0, "g": G, "WtrDnsty": RHO, "WtrDpth": 100.0, "dtM": 1.5e-4, "TmaxIC": 400.0,
                 "threshIC": 1e-7, "dtIC": 2.0, "CdScaleIC": 5.0, "ICgenDynamic": 1, "disableOutTime": 1})
    p = md.write(tmp_path / f"cant_{EI_file:g}.txt")
    if EI_patch is not None:
        p = apply_moordyn_patch(p, {"lineTypes": {"beam": {"EI": EI_patch}}})
    s = _open(p)
    ln = moordyn.GetLine(s, 1)
    tip = np.array(moordyn.GetLineNodePos(ln, moordyn.GetLineNumberNodes(ln) - 1))
    moordyn.Close(s)
    return tip[0] / L, -(tip[2] + 20.0) / L


def test_bending_stiffness_patch_takes_effect(tmp_path):
    """Cantilever with tip load alpha = PL^2/EI = 1 (10 segments): EI = 0 in the file -> the line
    hangs; EI patched from Python -> exact elastica within 0.6 %."""
    ex = cantilever_elastica(1.0)
    x_patched, y_patched = _cantilever(tmp_path, 1.0, 10, 0.0, EI_patch=1e5)
    assert y_patched == pytest.approx(ex["y_tip"], rel=6e-3)
    assert x_patched == pytest.approx(ex["x_tip"], rel=1e-3)


@pytest.mark.slow
def test_elastica_large_deflection_converged(tmp_path):
    ex = cantilever_elastica(5.0)
    x, y = _cantilever(tmp_path, 5.0, 20, 1e5)
    assert y == pytest.approx(ex["y_tip"], rel=3e-3) and x == pytest.approx(ex["x_tip"], rel=1e-3)
    x0, y0 = _cantilever(tmp_path, 5.0, 10, 0.0)     # no bending stiffness: the tip mass hangs
    assert y0 > 0.95


def _pull(tmp_path, mu, fric_damp, nseg=15, x1=115.0, v=0.1, dtM=1e-4):
    md = _chain_file(dtM=dtM, g=G, WtrDnsty=RHO)
    md.set_seabed(mu=mu, fric_damp=fric_damp)
    if nseg != 15:
        i = [k for k, ln in enumerate(md.lines) if ln.split()[:2] == ["1", "chain"]][0]
        e = md.lines[i].split(); e[5] = str(nseg); md.lines[i] = "  ".join(e)
    s = _open(md.write(tmp_path / f"pull_{mu:g}_{fric_damp:g}_{nseg}.txt"), [101.0, 0, 0])
    ln = moordyn.GetLine(s, 1)
    t, dt = 0.0, 0.05
    F = None
    while t < (x1 - 101.0) / v - 1e-9:
        F = moordyn.Step(s, [101.0 + v * (t + dt), 0, 0], [v, 0, 0], t, dt)
        t += dt
    ten = np.array([np.linalg.norm(moordyn.GetLineNodeTen(ln, i)) for i in range(nseg + 1)])
    moordyn.Close(s)
    return ten, np.asarray(F)


def test_seabed_friction_takes_effect(tmp_path):
    """Pulling a slack grounded chain: with FrictionCoefficient = 0.2 (and FricDamp large enough to
    saturate) the grounded tension drops towards the anchor with slope mu w (Jonkman 2007)."""
    w = (100.0 - RHO * np.pi * 0.01 / 4) * G
    ten0, F0 = _pull(tmp_path, 0.0, 2e7, x1=120.0)
    ten1, F1 = _pull(tmp_path, 0.2, 2e7, x1=120.0)
    s = np.arange(16) * 10.0
    H, V, r = solve_grounded_catenary(120.0, 50.0, 150.0, w, 2e6, 0.2)
    g = (s < r["LB"] - 15.0) & (r["tension"](s) > 0.05 * H)
    assert g.sum() >= 3
    assert np.polyfit(s[g], ten1[g], 1)[0] == pytest.approx(0.2 * w, rel=0.03)
    assert np.ptp(ten0[s < r["LB"] - 20.0]) < 0.01 * ten0[0]           # frictionless: uniform
    assert ten1[0] < 0.25 * ten0[0]                                      # anchor unloaded by friction
    assert ten1[0] == pytest.approx(r["H_A"], abs=0.02 * H)
    assert np.linalg.norm(F1) == pytest.approx(np.hypot(H, V), rel=1e-2)   # 15 segments, 0.1 m/s pull


@pytest.mark.slow
def test_seabed_friction_profile_matches_jonkman(tmp_path):
    w = (100.0 - RHO * np.pi * 0.01 / 4) * G
    ten, F = _pull(tmp_path, 0.5, 2e7, nseg=30, x1=125.0, v=0.05, dtM=5e-5)
    H, V, r = solve_grounded_catenary(125.0, 50.0, 150.0, w, 2e6, 0.5)
    s = np.arange(31) * 5.0
    g = (s < r["LB"] - 10.0) & (r["tension"](s) > 0.1 * H)
    assert np.sqrt(np.mean((ten[g] - r["tension"](s[g])) ** 2)) < 0.006 * H
    assert np.linalg.norm(F) == pytest.approx(np.hypot(H, V), rel=2e-3)
    assert grounded_catenary(H, V, 150.0, w, 2e6, 0.5)["H_A"] == 0.0


def test_coupler_applies_moordyn_patch(tmp_path):
    from wecsim.mooring import MoorDynCoupler, MoorDynModel
    from wecsim.objects.mooring import mooringClass
    from wecsim.objects.simulation import simulationClass
    txt = """--------------------- MoorDyn Input File ------------------------------------
patch test
---------------------- LINE TYPES -----------------------------------------------------
TypeName  Diam  Mass/m  EA  BA/-zeta  EI  Cd  Ca  CdAx  CaAx
(-) (m) (kg/m) (N) (N-s/-) (N-m^2) (-) (-) (-) (-)
chain  0.1  100.0  1e8  -1.0  0  1.0  1.0  0.0  0.0
---------------------------- BODIES -----------------------------------------------------
ID   Attachment  X0  Y0  Z0  r0  p0  y0  Mass  CG*  I*  Volume  CdA*  Ca
(#) (-) (m) (m) (m) (deg) (deg) (deg) (kg) (m) (kg-m^2) (m^3) (m^2) (-)
1  Coupled  0  0  0  0  0  0  0.0  0  0  0  0  0
---------------------- POINTS  -----------------------------------------------------
ID  Attachment  X  Y  Z  Mass  Volume  CdA  CA
(#) (-) (m) (m) (m) (kg) (m^3) (m^2) (-)
1  Body1  0  0  0  0  0  0  0
2  Fixed  -100.0  0  -50.0  0  0  0  0
---------------------- LINES -----------------------------------------------------
ID  LineType  AttachA  AttachB  UnstrLen  NumSegs  LineOutputs
(#) (-) (#) (#) (m) (-) (-)
1  chain  2  1  120.0  6  -
---------------------- OPTIONS -----------------------------------------
0.001    dtM
50       WtrDpth
1        disableOutTime
0        writeLog
--------------------- need this line ------------------
"""
    (tmp_path / "Mooring").mkdir()
    (tmp_path / "Mooring" / "lines.txt").write_text(txt)
    simu = simulationClass(); simu.dt = 0.1; simu.caseDir = str(tmp_path)
    m = mooringClass("mooring1"); m.moorDyn = 1; m.moorDynInputFile = "Mooring/lines.txt"
    m.moorDynPatch = {"seabed": {"mu": 0.3, "kbot": 1e6}, "EI": 50.0}
    mm = MoorDynModel(m, simu, coupler=MoorDynCoupler(simu))
    mm.initialize(0.0, np.zeros(6))
    try:
        path = mm.coupler.path
        assert path.endswith("lines_pywecsim.txt")
        md = MoorDynInput.read(path)
        assert md.options()["FrictionCoefficient"] == "0.3" and md.line_types()["chain"]["EI"] == "50"
        assert "FrictionCoefficient" not in MoorDynInput.read(tmp_path / "Mooring" / "lines.txt").options()
    finally:
        mm.finalize()
