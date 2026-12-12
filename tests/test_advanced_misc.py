"""largeXYDisplacement (calcDispPhase), mean drift, yaw transforms."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from wecsim.core.hydro import Excitation
from wecsim.core.solver import WecSimModel, _eul_xyz_rotmat


def _body(fExt, largeXY=1, meanDrift=0):
    hf = NS(fExt=fExt)
    return NS(_hf=lambda iH: hf, dof=6, meanDrift=meanDrift, largeXYDisplacement={"option": largeXY},
              centerGravity=np.array([0.0, 0.0, -1.0]))


def _regular(T=8.0, H=2.0, beta=30.0):
    w = 2 * np.pi / T
    return NS(type="regular", amplitude=H / 2, omega=w, wavenumber=w ** 2 / 9.81, direction=np.array([beta]))


def test_disp_phase_regular_wavelength_shift():
    wv = _regular()
    fe = NS(re=np.arange(1.0, 7.0), im=np.arange(6.0, 0.0, -1.0), md=np.zeros(6))
    ex = Excitation(_body(fe), [wv], NS(rampTime=0.0))
    lam = 2 * np.pi / wv.wavenumber
    b = np.deg2rad(30.0)
    d0 = np.array([0, 0, -1.0, 0, 0, 0])
    d1 = d0 + np.r_[lam * np.cos(b), lam * np.sin(b), 0, 0, 0, 0]
    d2 = d0 + np.r_[0.5 * lam * np.cos(b), 0.5 * lam * np.sin(b), 0, 0, 0, 0]
    for t in (0.3, 4.1):
        assert np.allclose(ex(t, d1), ex(t, d0))
        assert np.allclose(ex(t, d2), -ex(t, d0))
        # displacement along the crest: no phase change
        d3 = d0 + np.r_[-np.sin(b) * 7.0, np.cos(b) * 7.0, 0, 0, 0, 0]
        assert np.allclose(ex(t, d3), ex(t, d0))
    # option off -> no dependence on position
    ex0 = Excitation(_body(fe, largeXY=0), [wv], NS(rampTime=0.0))
    assert np.allclose(ex0(1.0, d2), ex0(1.0, d0))


def test_disp_phase_matches_calcDispPhase_irregular():
    w = np.array([0.5, 0.8, 1.1])
    k = w ** 2 / 9.81
    wv = NS(type="irregular", amplitude=np.array([0.2, 0.5, 0.1]), omega=w, dOmega=np.full(3, 0.3), wavenumber=k,
            phase=np.array([[0.1], [2.0], [4.0]]), spread=np.array([1.0]), direction=np.array([10.0]))
    rng = np.random.default_rng(0)
    fe = NS(re=rng.normal(size=(1, 3, 6)), im=rng.normal(size=(1, 3, 6)), md=np.zeros((1, 3, 6)))
    ex = Excitation(_body(fe), [wv], NS(rampTime=0.0))
    disp = np.array([3.0, -2.0, -1.0, 0, 0, 0])
    # equivalent: phase + calcDispPhase with x = disp - cg
    dp = -k * (3.0 * np.cos(np.deg2rad(10)) - 2.0 * np.sin(np.deg2rad(10)))
    wv2 = NS(**{**vars(wv), "phase": wv.phase + dp[:, None]})
    ex2 = Excitation(_body(fe, largeXY=0), [wv2], NS(rampTime=0.0))
    assert np.allclose(ex(2.5, disp), ex2(2.5, disp))


def test_mean_drift_regular():
    wv = _regular()
    fe = NS(re=np.zeros(6), im=np.zeros(6), md=np.array([5.0, 0, 0, 0, 0, 0]))
    assert np.allclose(Excitation(_body(fe, 0, 1), [wv], NS(rampTime=0.0))(3.0), [5.0 * 1.0, 0, 0, 0, 0, 0])
    assert np.allclose(Excitation(_body(fe, 0, 0), [wv], NS(rampTime=0.0))(3.0), 0)


def test_yaw_transforms():
    m = NS(bm=[NS(yaw=True)])
    disp = np.array([[1.0, 2.0, -3.0, 0.02, -0.03, 0.7]])
    yl = WecSimModel.yaw_disp_local.__get__(NS(bm=m.bm, yaw_rot=WecSimModel.yaw_rot))
    loc = yl(0, disp)
    Rz = WecSimModel.yaw_rot(0.7)
    assert np.allclose(loc[:3], Rz.T @ disp[0, :3])
    # local rotation = Rz^T eulXYZ2RotMat ; its eulXYZ angles reproduce it
    assert np.allclose(_eul_xyz_rotmat(*loc[3:]), Rz.T @ _eul_xyz_rotmat(*disp[0, 3:]))
    yg = WecSimModel.yaw_global.__get__(NS(bm=m.bm, yaw_rot=WecSimModel.yaw_rot))
    ylv = WecSimModel.yaw_local.__get__(NS(bm=m.bm, yaw_rot=WecSimModel.yaw_rot))
    F = np.arange(6.0)
    assert np.allclose(ylv(0, disp, yg(0, disp, F)), F)


def test_elevation_import_double_ramp():
    tv = np.arange(0, 50.01, 0.1)
    fe = NS(re=np.zeros(6), im=np.zeros(6), md=np.zeros(6))
    hf = NS(fExt=fe, userDefinedFe=np.tile(np.ones_like(tv)[:, None], (1, 6)))
    body = NS(_hf=lambda iH: hf, dof=6, meanDrift=0, largeXYDisplacement={"option": 0}, centerGravity=np.zeros(3))
    wv = NS(type="elevationImport", waveAmpTime=np.c_[tv, np.zeros_like(tv)])
    ex = Excitation(body, [wv], NS(rampTime=20.0))
    r = 0.5 * (1 - np.cos(np.pi * 5.0 / 20.0))
    assert np.allclose(ex(5.0), r)          # From Workspace value (1) times the excitation ramp
    assert np.allclose(ex(30.0), 1.0)


def test_fulldir_interp_and_force():
    from wecsim.core.advanced import FullDirExcitationPlugin
    rng = np.random.default_rng(3)
    p = FullDirExcitationPlugin(0)
    p.dirGRD = np.arange(-180.0, 181.0, 30.0)
    nd, nw, nb = p.dirGRD.size, 4, 3
    p.RE, p.IM, p.MD = (rng.normal(size=(6, nd, nw)) for _ in range(3))
    p.dirs = np.array([-30.0, 0.0, 15.0])
    (MD, RE, IM), _ = p.interp(p.dirs)
    assert np.allclose(RE[0], p.RE[:, 5, :].T) and np.allclose(RE[1], p.RE[:, 6, :].T)
    assert np.allclose(RE[2], 0.5 * (p.RE[:, 6, :] + p.RE[:, 7, :]).T)
    p.A = rng.uniform(0.1, 1, size=(nw, nb)); p.w = np.linspace(0.5, 1.5, nw); p.dw = np.full(nw, 0.1)
    p.k = p.w ** 2 / 9.81; p.phase = rng.uniform(0, 6, size=(nw, nb))
    p.C0 = p.A * p.dw[:, None]; p.C1 = np.sqrt(p.C0)
    p.passiveYaw, p.largeXY, p.thr, p.rampTime = False, False, 1.0, 0.0
    p.cg = np.zeros(3)
    z = np.zeros((nb, nw, 6)); p.mem = p.mem_old = (np.zeros(nb), z, z, z)
    model = NS(yaw_global=lambda i, d, F: F)
    ctx = NS(disp=np.zeros((1, 6)), t=2.0, major=True)
    F = p.forces(model, ctx)[0][2]
    arg = p.w[:, None] * 2.0 + p.phase
    ref = sum(MD[b, w] * p.C0[w, b] + p.C1[w, b] * (RE[b, w] * np.cos(arg[w, b]) - IM[b, w] * np.sin(arg[w, b]))
              for b in range(nb) for w in range(nw))
    assert np.allclose(F, ref)
