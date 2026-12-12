"""Short runs of every ported WEC-Sim_Applications example (examples/applications/**/run.py).

Each ``run.py`` exposes ``main(short=True, outdir=...)`` performing its own sanity checks;
``SLOW = True`` in the module marks the test ``slow``.
"""
import importlib.util
import re
import sys
from pathlib import Path

import pytest

APPS = Path(__file__).resolve().parents[1] / "examples" / "applications"
REF_APPS = Path(__file__).resolve().parents[2] / "ref" / "WEC-Sim_Applications"
RUNS = sorted(APPS.glob("**/run.py"))


def _load(path: Path):
    sys.path.insert(0, str(APPS))
    try:
        name = "app_" + re.sub(r"\W", "_", str(path.relative_to(APPS).parent))
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    finally:
        sys.path.remove(str(APPS))


def _params():
    out = []
    for p in RUNS:
        slow = "SLOW = True" in p.read_text()
        marks = [pytest.mark.slow] if slow else []
        out.append(pytest.param(p, id=str(p.relative_to(APPS).parent), marks=marks))
    return out


@pytest.mark.skipif(not REF_APPS.exists(), reason="WEC-Sim_Applications not available")
@pytest.mark.parametrize("path", _params())
def test_application(path, tmp_path):
    mod = _load(path)
    res = mod.main(short=True, outdir=tmp_path)
    assert isinstance(res, dict)
    assert list((tmp_path / "figures").glob("*.png")), "no figure written"
