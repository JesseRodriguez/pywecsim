"""wecsim.array.swan: SWAN input/output, and the physics of WEC obstacles in SWAN.

The SWAN-dependent tests run only when a SWAN executable is found (``$PYWECSIM_SWAN``, PATH or
``../SWAN-*/bin/swan.exe``)."""
import numpy as np
import pytest

from wecsim.array import spectral as sp
from wecsim.array.framework import DirectionalSpectrum
from wecsim.array.swan import (SwanBoundary, SwanCase, SwanGrid, SwanObstacle, SwanSpectralGrid,
                               effective_width, find_swan, obstacle_line, on_grid_line,
                               read_spec2d, snap_obstacle, width_corrected_kt)

try:
    find_swan()
    HAVE_SWAN = True
except FileNotFoundError:
    HAVE_SWAN = False
needs_swan = pytest.mark.skipif(not HAVE_SWAN, reason="SWAN executable not available")

SPEC_FILE = """SWAN   1                                Swan standard spectral file, version
$   Data produced by SWAN version 41.51
LOCATIONS                               locations in x-y-space
     2                                  number of locations
    10.00    20.00
    30.00    40.00
AFREQ                                   absolute frequencies in Hz
     3                                  number of frequencies
    0.0500
    0.1000
    0.2000
CDIR                                    spectral Cartesian directions in degr
     2                                  number of directions
   45.0000
  135.0000
QUANT
     1                                  number of quantities in table
VaDens                                  variance densities in m2/Hz/degr
m2/Hz/degr                              unit
   -0.9900E+02                          exception value
FACTOR
    0.100000E-01
     1     2
     3     4
     5     6
ZERO
"""


def test_read_spec2d(tmp_path):
    p = tmp_path / "s.sp2"
    p.write_text(SPEC_FILE)
    d = read_spec2d(p)
    assert d["convention"] == "CDIR"
    assert np.allclose(d["locations"], [[10, 20], [30, 40]])
    assert np.allclose(d["frequencies"], [0.05, 0.1, 0.2])
    assert np.allclose(d["directions"], [45, 135])
    assert np.allclose(d["E"][0], 0.01 * np.arange(1, 7).reshape(3, 2))
    assert np.all(d["E"][1] == 0)


def test_input_text_obstacles_and_wrapping():
    g = SwanGrid(0, 0, 1000, 500, 50, 25)
    spg = SwanSpectralGrid(0.04, 0.4, 24, 36)
    kt2 = np.full((25, 36), 0.8)
    c = SwanCase(g, spg, obstacles=[SwanObstacle(obstacle_line(500, 250, 50), 0.5),
                                    SwanObstacle(obstacle_line(600, 250, 50), np.full(25, 0.9)),
                                    SwanObstacle(obstacle_line(700, 250, 50), kt2)])
    txt = c.input_text()
    assert "OBSTACLE TRANSM 0.500000 LINE" in txt
    assert "OBSTACLE TRANS1D &" in txt and "OBSTACLE TRANS2D &" in txt
    assert max(len(ln) for ln in txt.splitlines()) < 120          # SWAN truncates long lines
    block = txt.split("OBSTACLE TRANS2D &")[1].split("LINE")[0]
    assert len(block.replace("&", " ").split()) == 25 * 36
    with pytest.raises(ValueError):
        SwanCase(g, spg, obstacles=[SwanObstacle(obstacle_line(1, 1, 5), np.ones(7))]).input_text()
    assert np.allclose(spg.directions[:2], [5, 15]) and spg.directions[-1] == 355


def test_effective_width_and_correction():
    g = SwanGrid(0, 0, 1000, 1000, 100, 100)                  # dx = dy = 10
    line = obstacle_line(505, 500, 100)                         # y from 450 to 550: rows 460..540
    assert effective_width(g, line) == pytest.approx(90.0)
    line = obstacle_line(505, 505, 100)                         # 455..555: rows 460..550
    assert effective_width(g, line) == pytest.approx(100.0)
    assert on_grid_line(g, obstacle_line(500, 500, 100)) and not on_grid_line(g, line)
    kt = np.array([0.0, 0.5, 1.0])
    k2 = width_corrected_kt(kt, 100.0, 125.0)
    assert np.allclose((1 - k2 ** 2) * 125, (1 - kt ** 2) * 100)


@needs_swan
def test_free_field_and_long_obstacle_transmission():
    g = SwanGrid(0, 0, 2000, 2000, 100, 100)
    spg = SwanSpectralGrid(0.04, 0.4, 24, 36)
    pts = {"p": [[1200, 1000], [1010 + 20, 1000]]}
    free = SwanCase(g, spg, depth=300.0, boundary=SwanBoundary(hs=2, period=9, direction=0),
                    points=pts, diffraction=False).run()
    assert free.tables["p"][:, 2] == pytest.approx([2.0, 2.0], abs=0.02)
    f, th, S = free.spectrum("p", 0)
    hs = 4 * np.sqrt(np.sum(S * np.gradient(f)[:, None] * np.deg2rad(np.gradient(th))[None, :]))
    assert hs == pytest.approx(2.0, rel=0.02)
    assert abs(((th[np.argmax(S.sum(0))] + 180) % 360) - 180) <= 10
    for kt in (0.9, 0.5):
        r = SwanCase(g, spg, depth=300.0, boundary=SwanBoundary(hs=2, period=9, direction=0),
                     obstacles=[SwanObstacle(np.array([[1010.0, 100.0], [1010.0, 1900.0]]), kt)],
                     points=pts, diffraction=False).run()
        assert r.tables["p"][1, 2] / 2.0 == pytest.approx(kt, abs=0.01)


@needs_swan
def test_trans2d_direction_ordering():
    g = SwanGrid(0, 0, 2000, 2000, 100, 100)
    spg = SwanSpectralGrid(0.04, 0.4, 24, 36)
    th = spg.directions

    def lee_hs(block):
        kt = np.ones((25, 36))
        kt[:, (th > block[0]) & (th < block[1])] = 0.0
        c = SwanCase(g, spg, depth=50.0,
                     boundary=SwanBoundary(hs=2, period=10, direction=30, spread_power=40, sides=("W", "S")),
                     obstacles=[SwanObstacle(obstacle_line(1005, 1005, 600, 30), kt)],
                     points={"P": [[1005 + 300 * np.cos(np.pi / 6), 1005 + 300 * np.sin(np.pi / 6)]]},
                     diffraction=False)
        return c.run().tables["P"][0, 2]

    assert lee_hs((20, 40)) < 1.2          # blocking the propagation direction removes energy
    assert lee_hs((200, 220)) > 1.95       # blocking the opposite direction does nothing


@needs_swan
@pytest.mark.parametrize("dx", [20.0, 10.0])
def test_swan_removes_exactly_the_intercepted_power(dx):
    """Energy-conserving coupling: with Kt normalised by the flux crossing the obstacle and
    corrected for SWAN's discretised obstacle width, the flux deficit downstream of a WEC
    obstacle equals the prescribed intercepted power."""
    L, depth, hs, tp, w = 2000.0, 300.0, 2.0, 9.0, 60.0
    n = int(L / dx)
    g = SwanGrid(0, 0, L, L, n, n)
    spg = SwanSpectralGrid(0.04, 0.4, 30, 72)
    fc, th = spg.frequencies, spg.directions
    line = snap_obstacle(g, obstacle_line(605.0, 1003.0, w))
    assert not on_grid_line(g, line)
    bnd = SwanBoundary(hs=hs, period=tp, direction=0)
    # incident spectrum *as SWAN carries it* at the obstacle (no obstacle present)
    free0 = SwanCase(g, spg, depth=depth, boundary=bnd, points={"c": [line.mean(axis=0)]},
                     diffraction=False, breaking=False).run()
    inc = DirectionalSpectrum.from_swan(free0, "c")
    J = inc.flux(fc, depth)
    Jn = (J * np.clip(np.cos(np.deg2rad(inc.theta)), 0, None)[None, :]).sum(axis=1)
    P = 0.5 * Jn * w * np.exp(-((fc - 1 / tp) / 0.04) ** 2)        # intercepted power [W]
    kt = sp.transmission_2d(P, J, w, inc.theta, normal_deg=0.0)
    kt_swan = width_corrected_kt(kt, w, effective_width(g, line))
    res = {}
    for lab, obs in (("free", []), ("obs", [SwanObstacle(line, kt_swan)])):
        res[lab] = SwanCase(g, spg, depth=depth, boundary=bnd, obstacles=obs, diffraction=False, breaking=False,
                            block_quantities=("HSIGN", "TRANSP")).run()
    tx = {k: r.fields["Transp_x"] * 1025 * 9.81 for k, r in res.items()}
    ix = int(round(800 / dx))
    jy = slice(int(100 / dx), int(1900 / dx) + 1)
    deficit = np.trapezoid(tx["free"][jy, ix] - tx["obs"][jy, ix], g.y[jy])
    # SWAN removes ~2.5-3.5 % less than prescribed (sub-grid leakage around the obstacle ends,
    # independent of Kt); without the corrections the error is O(10-100 %)
    assert deficit == pytest.approx(P.sum(), rel=0.05)
    assert deficit < P.sum()
