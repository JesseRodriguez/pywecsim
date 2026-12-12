"""Second-order QTF excitation (bodyClass.qtfExcitation + secondOrderExt.m)."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from wecsim.core.qtf import qtf_excitation
from wecsim.objects.body import bodyClass


def _body(D0, S0, qtfs, n=12):
    per = np.linspace(20.0, 3.0, n)                    # periods (omega increasing)
    mk = lambda v: [NS(PER_i=per, BETA_i=np.zeros(1), Re_F_ij=np.full((n, n), v), Im_F_ij=np.zeros((n, n)))
                    for _ in range(6)]
    b = bodyClass("x.h5")
    b.QTFs = qtfs
    b.dof = 6
    b.hydroData = [NS(hydro_coeffs=NS(excitation=NS(QTFs=NS(Sum=mk(S0), Diff=mk(D0)))))]
    return b


def _regular(A=1.5, ncyc=40, N=4000, dt=0.1):
    t = np.arange(N) * dt
    w = 2 * np.pi * ncyc / (N * dt)
    return NS(waveAmpTime=np.c_[t, A * np.cos(w * t)]), A, w


@pytest.mark.parametrize("qtfs", [1, 2])
def test_mean_drift_regular_wave(qtfs):
    wv, A, w = _regular()
    D0 = 2.0e4
    b = _body(D0, 0.0, qtfs)
    q = qtf_excitation(b, [wv], 1)
    assert q.time[1] - q.time[0] == pytest.approx(0.1)
    slow = q.fSlowVaryingForces[:, 2]
    # constant difference-frequency QTF and a single component -> constant drift A^2 D0
    assert np.mean(slow) == pytest.approx(A ** 2 * D0, rel=2e-2)
    assert np.std(slow) < 2e-2 * A ** 2 * D0


def test_sum_frequency_component_at_double_frequency():
    wv, A, w = _regular()
    S0 = 1.0e4
    b = _body(0.0, S0, 1)
    q = qtf_excitation(b, [wv], 1)
    f = q.fFastVaryingForces[:, 0]
    t = q.time
    M = np.c_[np.cos(2 * w * t), np.sin(2 * w * t)]
    c = np.linalg.lstsq(M, f, rcond=None)[0]
    assert np.hypot(*c) == pytest.approx(A ** 2 * S0 / 2, rel=3e-2)
    assert np.sqrt(np.mean((M @ c - f) ** 2)) < 0.05 * np.hypot(*c)


def test_secondorderext_nearest_sample_and_rotation():
    from wecsim.core.advanced import QTFPlugin
    p = QTFPlugin(0)
    p.time = np.arange(0, 10, 0.1)
    p.fast = np.zeros((100, 6)); p.slow = np.zeros((100, 6))
    p.slow[:, 0] = np.arange(100)                      # surge force = sample index
    F = p.force_at(1.26, np.zeros(6))
    assert F[0] == 13                                  # nearest sample (t=1.3), no interpolation
    F = p.force_at(1.26, np.array([0, 0, 0, 0, 0, np.pi / 2]))
    assert np.allclose(F[:3], [0, 13, 0])              # rotated by eulXYZ2RotMat(0,0,pi/2)
