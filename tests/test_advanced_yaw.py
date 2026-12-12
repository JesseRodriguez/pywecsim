"""Passive yaw: regression against WEC-Sim_Applications/Passive_Yaw/PassiveYawRegression/IrrYaw_org.mat.

The .mat stores the full MATLAB objects (MCOS) incl. both bodies' hydroData and the complete
``output``; we rebuild the OSWEC (flap on a fixed base, Rotational PTO about the vertical axis)
from the stored hydroData and compare with the stored output. The stored run used a WEC-Sim library
whose convolution-integral output is held over RK stages (``simu.cicExtrapolation = 'zoh'``).
"""
import io
from types import SimpleNamespace as NS

import numpy as np
import pytest

from wecsim.io.mcos import opaque_metadata

from wecsim.core import plugins as PL
from wecsim.core.postprocess import build_output
from wecsim.core.solver import WecSimModel
from wecsim.objects.body import bodyClass
from wecsim.objects.connections import constraintClass, ptoClass
from wecsim.objects.simulation import simulationClass
from wecsim.waves import waveClass

IRRYAW = "WEC-Sim_Applications/Passive_Yaw/PassiveYawRegression/IrrYaw_org.mat"


def _mcos_cells(path):
    import scipy.io as sio
    from scipy.io.matlab._mio5 import MatFile5Reader
    raw = sio.loadmat(str(path))["__function_workspace__"].tobytes()
    hdr = b"MATLAB 5.0 MAT-file".ljust(116, b" ") + b"\x00" * 8 + b"\x00\x01IM"
    r = MatFile5Reader(io.BytesIO(hdr + raw[8:]), struct_as_record=False, squeeze_me=False)
    r.mat_stream.seek(128)
    r.initialize_read()
    h, _ = r.read_var_header()
    return opaque_metadata(r.read_var_array(h, process=True)[0, 0].MCOS).ravel()


def _conv(v):
    if hasattr(v, "_fieldnames"):
        return NS(**{f: _conv(getattr(v, f)) for f in v._fieldnames})
    if isinstance(v, np.ndarray) and v.dtype == object:
        return _conv(v.ravel()[0]) if v.size == 1 else [_conv(e) for e in v.ravel()]
    if isinstance(v, np.ndarray) and v.dtype.kind in "fiu":
        return np.squeeze(v).astype(float) if v.ndim == 2 and 1 in v.shape else v.astype(float)
    if isinstance(v, np.ndarray) and v.dtype.kind == "U":
        return str(v.ravel()[0]) if v.size else ""
    return v


def _hydro(cell):
    hd = _conv(cell)
    sp = hd.simulation_parameters
    d = np.atleast_1d(sp.direction)
    if d[0] == -180 and d[1] == 0:          # stored after makeSpanNeg180To180 -> undo
        sp.direction = d[1:]
        ex = hd.hydro_coeffs.excitation
        ex.re, ex.im = ex.re[:, 1:], ex.im[:, 1:]
        hd.hydro_coeffs.mean_drift = hd.hydro_coeffs.mean_drift[:, 1:]
    sp.waterDepth = float(sp.waterDepth)
    return hd


@pytest.fixture(scope="module")
def cells(ref):
    p = ref / IRRYAW
    if not p.exists():
        pytest.skip("IrrYaw_org.mat not available")
    c = _mcos_cells(p)
    assert c[42].ravel()[0].name.ravel()[0] == "flap"
    return c


@pytest.mark.slow
def test_passive_yaw_irregular_matches_wecsim(cells):
    end = 55.0                               # yaw crosses the 1 deg threshold at t ~ 50.4 s
    simu = simulationClass()
    simu.rampTime, simu.endTime, simu.dt, simu.cicEndTime = 100, end, 0.01, 40
    simu.cicExtrapolation = "zoh"
    waves = waveClass("irregular")
    waves.height, waves.period, waves.direction, waves.spread = 2.5, 8, 10, 1
    waves.spectrumType, waves.phaseSeed = "PM", 1
    waves.checkInputs()
    body = [bodyClass("x.h5"), bodyClass("x.h5")]
    body[0].mass, body[0].inertia = 12700, [1.85e6] * 3
    body[1].mass, body[1].inertia = 999, [999] * 3
    for i, b in enumerate(body):
        b.yaw = {"option": 1, "threshold": 1}
        b.setNumber(i + 1); b.setDOF(2, 0); b.loadHydroData(_hydro(cells[14 if i == 0 else 32]), 1)
    simu.setup()
    sp = body[0]._hd(1).simulation_parameters
    waves.setup(sp.w, sp.waterDepth, simu.rampTime, simu.dt, simu.maxIt, simu.time, simu.gravity, simu.rho)
    for b in body:
        b.hydroForcePre(waves, simu, 1)
    hf_ref = cells[16].ravel()[0].hf1.ravel()[0]
    fe_ref = hf_ref.fExt.ravel()[0]
    assert np.allclose(body[0]._hf(1).fExt.fEHRE, fe_ref.fEHRE, rtol=1e-12, atol=1e-6)
    c = constraintClass("Constraint1", "Fixed", base="world", follower=2); c.location = [0, 0, -10]
    p = ptoClass("PTO1", "Rotational PTO", base=2, follower=1); p.location = [0, 0, -8.9]
    p.stiffness, p.damping = 0, 120000
    p.orientation["z"], p.orientation["y"] = [0, 1, 0], [0, 0, 1]
    m = WecSimModel(simu, [waves], body, [c], [p], [], plugins=PL.auto_plugins(simu, [waves], body))
    out = build_output(m, m.run())
    mine = out["bodies"][0]
    ref = cells[42].ravel()[0]
    n = len(mine["time"])
    assert np.degrees(np.abs(ref.position[:n, 5]).max()) > 1.0     # threshold logic exercised
    for key in ("position", "forceExcitation", "forceRadiationDamping", "forceAddedMass", "forceTotal"):
        r = getattr(ref, key)[:n, 5]
        err = np.sqrt(np.mean((mine[key][:, 5] - r) ** 2)) / np.sqrt(np.mean(r ** 2))
        assert err < 1e-6, (key, err)
    assert np.allclose(mine["positionLocal"][:, 5], 0, atol=1e-12)
