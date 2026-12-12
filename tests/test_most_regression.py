"""MOST application vs the stored WEC-Sim run (``MOST/tests/turbulent/turbulent_org.mat``).

Same case as ``runLoadTurbulent.m`` (unmodified ``wecSimInputFile.m``: VolturnUS + IEA 15 MW,
TurbSim 8 m/s, JONSWAP Hs = 4 m, Baseline control, BEM aero, MooringNLStatic), 300 s of the
1000 s run. The initial rotor speed is taken from the stored run (MATLAB's fmincon rated point
is not reproducible to all digits, see examples/applications/MOST/README.md).
Full 1000 s: relative RMS differences ~1e-4 (platform motions, rotor speed, power, tower loads).
"""
from __future__ import annotations

import math
import warnings

import numpy as np
import pytest

from .test_most import most_dir, org  # noqa: F401  (fixtures)


@pytest.mark.slow
def test_most_turbulent_regression(most_dir, org):  # noqa: F811
    from wecsim.most import run_most_case
    ow = org["windTurbine"]

    def ov(c):
        c["simu"].endTime = 300.0
        c["windTurbine"][0].omega0 = ow["rotorSpeed"][0] * math.pi / 30

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = run_most_case(most_dir, overrides=ov)
    W = out.windTurbine[0]
    n = len(W.time)
    assert n == 3001
    pos, opos = out.bodies[0].position, org["bodies"]["position"][:n]

    def rel(a, b):
        return np.sqrt(np.mean((a - b) ** 2)) / np.std(b)

    checks = {
        "surge": (pos[:, 0], opos[:, 0]), "heave": (pos[:, 2], opos[:, 2]), "pitch": (pos[:, 4], opos[:, 4]),
        "rotorSpeed": (W.rotorSpeed, ow["rotorSpeed"][:n]), "turbinePower": (W.turbinePower, ow["turbinePower"][:n]),
        "genTorque": (W.genTorque, ow["genTorque"][:n]),
        "towerBaseFx": (W.towerBaseLoad[:, 0], ow["towerBaseLoad"][:n, 0]),
        "towerBaseMy": (W.towerBaseLoad[:, 4], ow["towerBaseLoad"][:n, 4]),
        "towerTopMy": (W.towerTopLoad[:, 4], ow["towerTopLoad"][:n, 4]),
    }
    for k, (a, b) in checks.items():
        r = rel(np.asarray(a, float), np.asarray(b, float))
        assert r < 2e-3, f"{k}: rel rms diff {r:.2e}"
    np.testing.assert_allclose(W.windSpeed, ow["windSpeed"][:n], atol=1e-12)
    np.testing.assert_allclose(W.bladePitch, ow["bladePitch"][:n], atol=1e-6)
