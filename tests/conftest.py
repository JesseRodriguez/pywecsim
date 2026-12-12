import os
from pathlib import Path

import pytest

REF = Path(os.environ.get("PYWECSIM_REF", Path(__file__).resolve().parents[2] / "ref"))


@pytest.fixture(scope="session")
def ref():
    if not REF.exists():
        pytest.skip("reference repos not available")
    return REF


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: long-running tests (e.g. MoorDyn coupling)")
