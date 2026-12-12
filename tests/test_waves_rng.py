"""Tests for wecsim.matlab_rng (MATLAB-compatible random phases for waveClass)."""
from __future__ import annotations

import warnings

import numpy as np
import pytest

from wecsim import matlab_rng as mr

# Random123 tests/kat_vectors (DEShawResearch/random123): name rounds ctr[4] key[4] expected[4]
KAT = """
threefry4x64 13 0000000000000000 0000000000000000 0000000000000000 0000000000000000 0000000000000000 0000000000000000 0000000000000000 0000000000000000 4071fabee1dc8e05 02ed3113695c9c62 397311b5b89f9d49 e21292c3258024bc
threefry4x64 13 ffffffffffffffff ffffffffffffffff ffffffffffffffff ffffffffffffffff ffffffffffffffff ffffffffffffffff ffffffffffffffff ffffffffffffffff 7eaed935479722b5 90994358c429f31c 496381083e07a75b 627ed0d746821121
threefry4x64 13 243f6a8885a308d3 13198a2e03707344 a4093822299f31d0 082efa98ec4e6c89 452821e638d01377 be5466cf34e90c6c c0ac29b7c97c50dd 3f84d5b5b5470917 4361288ef9c1900c 8717291521782833 0d19db18c20cf47e a0b41d63ac8581e5
threefry4x64 20 0000000000000000 0000000000000000 0000000000000000 0000000000000000 0000000000000000 0000000000000000 0000000000000000 0000000000000000 09218ebde6c85537 55941f5266d86105 4bd25e16282434dc ee29ec846bd2e40b
threefry4x64 20 ffffffffffffffff ffffffffffffffff ffffffffffffffff ffffffffffffffff ffffffffffffffff ffffffffffffffff ffffffffffffffff ffffffffffffffff 29c24097942bba1b 0371bbfb0f6f4e11 3c231ffa33f83a1c cd29113fde32d168
threefry4x64 20 243f6a8885a308d3 13198a2e03707344 a4093822299f31d0 082efa98ec4e6c89 452821e638d01377 be5466cf34e90c6c be5466cf34e90c6c c0ac29b7c97c50dd a7e8fde591651bd9 baafd0c30138319b 84a5c1a729e685b9 901d406ccebc1ba4
threefry4x64 72 0000000000000000 0000000000000000 0000000000000000 0000000000000000 0000000000000000 0000000000000000 0000000000000000 0000000000000000 94eeea8b1f2ada84 adf103313eae6670 952419a1f4b16d53 d83f13e63c9f6b11
threefry4x64 72 ffffffffffffffff ffffffffffffffff ffffffffffffffff ffffffffffffffff ffffffffffffffff ffffffffffffffff ffffffffffffffff ffffffffffffffff 11518c034bc1ff4c 193f10b8bcdcc9f7 d024229cb58f20d8 563ed6e48e05183f
threefry4x64 72 243f6a8885a308d3 13198a2e03707344 a4093822299f31d0 082efa98ec4e6c89 452821e638d01377 be5466cf34e90c6c be5466cf34e90c6c c0ac29b7c97c50dd acf412ccaa3b2270 c9e99bd53f2e9173 43dad469dc825948 fbb19d06c8a2b4dc
"""


@pytest.mark.parametrize("line", [ln for ln in KAT.strip().splitlines()])
def test_threefry4x64_kat(line):
    p = line.split()
    rounds = int(p[1])
    v = [np.uint64(int(x, 16)) for x in p[2:]]
    out = mr.threefry4x64(v[0:4], v[4:8], rounds)
    assert [int(o) for o in out] == [int(e) for e in v[8:12]]


def test_threefry_vectorised_matches_scalar():
    ctr = [np.arange(5, dtype=np.uint64), np.zeros(5, np.uint64), np.full(5, 7, np.uint64), np.zeros(5, np.uint64)]
    key = [np.uint64(3), np.uint64(1), np.uint64(4), np.uint64(1)]
    vec = mr.threefry4x64(ctr, key)
    for i in range(5):
        sc = mr.threefry4x64([c[i] for c in ctr], key)
        assert [int(x) for x in sc] == [int(x) for x in vec[:, i]]


def test_threefry_seed1_documented_values():
    # MathWorks "Control Random Number Generation Across GPU and CPU":
    # rng(1,"threefry"); rand(1,4) -> 0.1404 0.8197 0.1073 0.4131
    s = mr.MatlabThreefryStream(seed=1, substream=1)
    assert s.is_exact(500) and not s.is_exact(501)
    np.testing.assert_allclose(s.rand(1, 4), [[0.1404, 0.8197, 0.1073, 0.4131]], atol=5e-5)
    assert s.position == 4


def test_threefry_recorded_table_properties():
    u = mr.recorded_threefry_seed1()
    assert u.size == mr.N_RECORDED == 500
    assert np.all((u > 0) & (u < 1))
    # Uniformity sanity (KS distance well inside 99.9 % band ~ 1.95/sqrt(n))
    us = np.sort(u)
    ks = np.max(np.abs(us - np.arange(1, 501) / 500))
    assert ks < 1.95 / np.sqrt(500)


def test_threefry_column_major_and_continuation():
    a = mr.MatlabThreefryStream(1, 1).rand(3, 4)
    u = mr.recorded_threefry_seed1()
    assert np.array_equal(a, u[:12].reshape(3, 4, order="F"))
    s = mr.MatlabThreefryStream(1, 1)
    s.rand(1, 5)
    assert np.array_equal(s.rand(1, 3).ravel(), u[5:8])


def test_threefry_fallback_warns_and_is_deterministic():
    with pytest.warns(mr.MatlabRNGWarning):
        a = mr.MatlabThreefryStream(1, 7).rand(2, 3)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        b = mr.MatlabThreefryStream(1, 7).rand(2, 3)
        c = mr.MatlabThreefryStream(1, 8).rand(2, 3)
        # beyond the table: draws 1..500 exact, the rest fallback
        s = mr.MatlabThreefryStream(1, 1)
        d = s.rand(1, 600).ravel()
    assert np.array_equal(a, b) and not np.array_equal(a, c)
    assert np.array_equal(d[:500], mr.recorded_threefry_seed1())
    assert np.all((d > 0) & (d < 1))


def test_twister_matches_documented_matlab():
    # rng default (seed 0) -> MATLAB doc: 0.8147 0.9058 0.1270 0.9134
    np.testing.assert_allclose(mr.MatlabTwisterStream(0).rand(1, 4), [[0.8147, 0.9058, 0.1270, 0.9134]], atol=5e-5)
    # rng(1); rand(1,3) -> 0.417022004702574 0.720324493442158 0.000114374817345
    np.testing.assert_allclose(
        mr.MatlabTwisterStream(1).rand(1, 3), [[0.417022004702574, 0.720324493442158, 1.14374817344887e-04]], rtol=1e-12
    )
    # rand(2,2) is column-major
    r = mr.MatlabTwisterStream(1).rand(2, 2)
    assert r[1, 0] == pytest.approx(0.720324493442158)


def test_make_stream():
    assert isinstance(mr.make_stream("matlab-threefry", 3), mr.MatlabThreefryStream)
    assert mr.make_stream("matlab-threefry", 3).substream == 3
    assert isinstance(mr.make_stream("matlab-twister", 3), mr.MatlabTwisterStream)
    assert isinstance(mr.make_stream("numpy", 3), mr.NumpyStream)
    assert isinstance(mr.make_stream("matlab-threefry", 0), mr.NumpyStream)  # rng('shuffle')
    with pytest.raises(ValueError):
        mr.make_stream("foo", 1)
    a = mr.make_stream("numpy", 5).rand(1, 3)
    b = mr.make_stream("numpy", 5).rand(1, 3)
    assert np.array_equal(a, b)
