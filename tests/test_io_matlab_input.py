"""Tests for wecsim.io.matlab_input (wecSimInputFile.m -> Python) and wecsim.io.mlab."""
import warnings

import numpy as np
import pytest

from wecsim.io.matlab_input import (MatlabTranslationError, load_wecsim_case, translate,
                                    translate_input_file)
from wecsim.io.mlab import MList, MStruct, UnsupportedMatlab, colon, mat, msetindex


def run(code_m: str, **pre):
    tr = translate(code_m, predefined=pre.keys())
    ns = dict(pre)
    exec(compile(tr.code, "<test>", "exec"), ns)
    return ns, tr


# ---------------------------------------------------------------------------------------------
def test_mlist_one_based():
    b = MList()
    b[1] = "a"
    b[3] = "c"
    assert b[1] == "a" and b[2] is None and len(b) == 3
    with pytest.raises(IndexError):
        b[0]
    s = MList(factory=MStruct)
    s[2].x = 1
    assert len(s) == 2 and s[2].x == 1


def test_mat_and_colon():
    assert mat([1, 2, 3]).shape == (3,)
    assert mat([[1, 2], [3, 4]]).shape == (2, 2)
    assert mat([[1], [2], [3]]).shape == (3,)
    assert mat(["ab", "cd"]) == "abcd"
    np.testing.assert_allclose(colon(1.5, 1, 3.5), [1.5, 2.5, 3.5])
    assert list(colon(1, 3)) == [1, 2, 3]
    x = msetindex(None, (4,), 2.0)
    np.testing.assert_allclose(x, [0, 0, 0, 2])
    y = msetindex(None, (2, ":"), np.array([1.0, 2.0, 3.0]))
    assert y.shape == (2, 3) and y[1, 2] == 3


def test_expressions_and_matrices():
    ns, tr = run("""
a = [1 -2 3];            % spaces separate elements, -2 is an element
b = [1 - 2, 3];          % binary minus
c = [1 2; 3 4]';
d = 2^-1 + 1e3*.5;
e = a(end) + a(end-1);
f = c(2, :);
g = 1:2:7;
h = 'it''s';
k = [a 'x'];
k2 = {'waves.height', 'waves.period'};
m = zeros(3); m(2,3) = 5;
n = sum(a .* a) / numel(a);
p = ~isempty(a) && true;
q = @(x) x.^2 + 1;
r = q(3);
""")
    assert not tr.issues, tr.issues
    np.testing.assert_allclose(ns["a"], [1, -2, 3])
    np.testing.assert_allclose(ns["b"], [-1, 3])
    np.testing.assert_allclose(ns["c"], [[1, 3], [2, 4]])
    assert ns["d"] == 500.5
    assert ns["e"] == 1
    np.testing.assert_allclose(ns["f"], [2, 4])
    np.testing.assert_allclose(ns["g"], [1, 3, 5, 7])
    assert ns["h"] == "it's"
    assert ns["k2"] == ["waves.height", "waves.period"]
    assert ns["m"][1, 2] == 5
    assert ns["n"] == pytest.approx(14 / 3)
    assert ns["p"] is True
    assert ns["r"] == 10


def test_control_flow_and_structs():
    ns, tr = run("""
total = 0;
for i = 1:4
    if mod(i, 2) == 0
        total = total + i;
    elseif i == 3
        total = total + 100;
    else
        continue
    end
end
s.a = 1; s.b.c = [1 2 3];
turb(1).Dr = 0.75; turb(1).dref = 0.5;
turb(1).I = 3 * (turb(1).Dr/turb(1).dref)^5;
switch 'b'
    case {'a', 'b'}
        sw = 1;
    otherwise
        sw = 2;
end
k = 0;
while k < 3
  k = k + 1;
end
""")
    assert not tr.issues, tr.issues
    assert ns["total"] == 106
    assert ns["s"].b.c[2] == 3
    assert ns["turb"][1].I == pytest.approx(3 * 1.5 ** 5)
    assert ns["sw"] == 1 and ns["k"] == 3


def test_wecsim_objects_and_dict_fields():
    ns, tr = run("""
simu = simulationClass(); simu.dt = 0.1;
body(1) = bodyClass('hydroData/rm3.h5');
body(1).mass = 'equilibrium';
body(1).quadDrag.cd = [1 2 3 4 5 6];
body(1).linearDamping(5,5) = 1*10^7;
mooring(1) = mooringClass('m');
mooring(1).matrix.stiffness(1,1) = 24000;
mooring(1).moorDynNodes(4:6) = 6;
pto(1) = ptoClass('PTO1'); pto(1).damping = 1200000;
""")
    assert not tr.issues, tr.issues
    assert "body[1].quadDrag['cd']" in tr.code
    assert "body[1].linearDamping[4, 4]" in tr.code
    b = ns["body"][1]
    assert b.mass == "equilibrium" and b.quadDrag["cd"][5] == 6 and b.linearDamping[4, 4] == 1e7
    assert ns["mooring"][1].matrix["stiffness"][0, 0] == 24000
    np.testing.assert_allclose(ns["mooring"][1].moorDynNodes, [0, 0, 0, 6, 6, 6])
    assert ns["pto"][1].damping == 1200000 and ns["simu"].dt == 0.1


def test_unsupported_never_silent():
    tr = translate("x = tf(1, [1 2]);\ny = 2;\n")
    assert len(tr.issues) == 1 and "tf" in tr.issues[0].reason
    assert "TODO" in tr.code and "unsupported(" in tr.code
    with pytest.raises(UnsupportedMatlab):
        exec(compile(tr.code, "<t>", "exec"), {})
    from wecsim.io import mlab
    mlab.STRICT["value"] = False
    try:
        ns = {}
        with pytest.warns(UserWarning):
            exec(compile(tr.code, "<t>", "exec"), ns)
        assert ns["y"] == 2
    finally:
        mlab.STRICT["value"] = True


def test_translate_strict_raises(tmp_path):
    f = tmp_path / "wecSimInputFile.m"
    f.write_text("a = unknownFunctionXYZ(3);\n")
    with pytest.raises(MatlabTranslationError):
        translate_input_file(f, strict=True)
    assert "unsupported(" in translate_input_file(f)


# ---------------------------------------------------------------------------------------------
def test_rm3_example_case(ref):
    case = load_wecsim_case(ref / "WEC-Sim/examples/RM3")
    simu, waves, body = case["simu"], case["waves"], case["body"]
    assert simu.dt == 0.1 and simu.endTime == 400 and simu.simMechanicsFile.endswith("RM3.slx")
    assert waves.height == 2.5 and waves.period == 8
    assert len(body) == 2 and body[0].h5File[0].endswith("examples/RM3/hydroData/rm3.h5")
    np.testing.assert_allclose(body[1].inertia, [94419614.57, 94407091.24, 28542224.82])
    c, p = case["constraint"][0], case["pto"][0]
    assert (c.type, c.base, c.follower) == ("Floating (3DOF)", "world", 2)
    assert (p.type, p.base, p.follower) == ("Translational PTO", 2, 1)
    assert p.damping == 1200000
    assert not case["warnings"]


def test_oswec_regression_case(ref):
    case = load_wecsim_case(ref / "WEC-Sim/tests/RegressionTests/IrregularWaves/irregularSpread_OSWEC")
    p = case["pto"][0]
    assert p.type == "Rotational PTO" and (p.base, p.follower) == (2, 1)


def test_driver_variables(ref):
    d = ref / "WEC-Sim_Applications/Radiation_Force_Options"
    case = load_wecsim_case(d, variables=dict(enable_convolution=0, enable_FIR=0, enable_ss=1))
    assert case["simu"].stateSpace == 1


INPUT_FILES = None


def _input_files(ref):
    return sorted(p for p in ref.rglob("wecSimInputFile*.m"))


def test_translate_all_reference_inputs(ref):
    files = _input_files(ref)
    assert len(files) > 60
    clean = 0
    for f in files:
        tr = translate(f)
        compile(tr.code, str(f), "exec")  # always valid Python
        clean += not tr.issues
    assert clean >= len(files) - 3, clean


# known failures: template placeholders, missing data files in the reference checkout,
# Control-System toolbox (tf), variables defined by a driver script
EXPECTED_EXEC_FAILURES = {"tutorials/RM3", "tutorials/OSWEC", "MOST",
                          "OWC/OrificeModel", "Radiation_Force_Options"}


def test_load_all_reference_cases(ref):
    ok, bad = 0, []
    for f in _input_files(ref):
        key = str(f.parent.relative_to(ref)).split("/", 1)[1]
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                case = load_wecsim_case(f.parent, f.name, strict=False)
            ok += 1
            assert case["simu"] is not None
            for k in ("constraint", "pto"):
                for o in case[k]:
                    if o is not None and case["slx"] is not None and case["slx"].find(f"{k}({case[k].index(o) + 1})"):
                        assert o.type is not None
        except Exception as e:
            if key not in EXPECTED_EXEC_FAILURES:
                bad.append((key, repr(e)[:200]))
    assert not bad, bad
    assert ok >= 60
