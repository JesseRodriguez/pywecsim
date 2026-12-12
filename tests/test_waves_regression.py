"""Regression against a stored MATLAB WEC-Sim ``waves`` object.

``WEC-Sim_Applications/Passive_Yaw/PassiveYawRegression/IrrYaw_org.mat`` stores the full
``waveClass`` object (MATLAB classdef, MCOS) from an ``irregular`` / PM / EqualEnergy /
``phaseSeed = 1`` run (Hs 2.5 m, Tp 8 s, direction 10 deg, water depth 10.9 m,
rampTime 100 s, dt 0.01 s, endTime 250 s).  scipy cannot decode classdef objects, but the
property values live as plain arrays in the ``__function_workspace__`` MCOS FileWrapper
cell array, which we read with scipy's MAT5 reader.
"""
from __future__ import annotations

import io

import numpy as np
import pytest

from wecsim.io.mcos import opaque_metadata

from wecsim.waves import matlab_colon, waveClass

IRRYAW = "WEC-Sim_Applications/Passive_Yaw/PassiveYawRegression/IrrYaw_org.mat"

# cell indices of the waveClass property values inside the MCOS FileWrapper__ cell array
_IDX = dict(bem=73, direction=74, height=75, period=76, phaseSeed=77, spectrumType=78, waterDepth=79,
            amplitude=80, deepWater=81, dOmega=82, omega=83, phase=84, power=85, spectrum=86,
            typeNum=88, waveAmpTime=89, wavenumber=90)


def _mcos_cells(path):
    import scipy.io as sio
    from scipy.io.matlab._mio5 import MatFile5Reader

    raw = sio.loadmat(str(path))["__function_workspace__"].tobytes()
    hdr = b"MATLAB 5.0 MAT-file".ljust(116, b" ") + b"\x00" * 8 + b"\x00\x01IM"
    r = MatFile5Reader(io.BytesIO(hdr + raw[8:]), struct_as_record=False, squeeze_me=False)
    r.mat_stream.seek(128)
    r.initialize_read()
    h, _ = r.read_var_header()
    v = r.read_var_array(h, process=True)
    return opaque_metadata(v[0, 0].MCOS).ravel()


@pytest.fixture(scope="module")
def stored(ref):
    p = ref / IRRYAW
    if not p.exists():
        pytest.skip("IrrYaw_org.mat not available")
    cells = _mcos_cells(p)
    d = {k: cells[i] for k, i in _IDX.items()}
    out = {k: (v.ravel()[0] if k == "bem" else np.asarray(v).squeeze()) for k, v in d.items()}
    # sanity: make sure the indices point at the waves object we expect
    assert float(out["typeNum"]) == 20 and float(out["phaseSeed"]) == 1 and str(out["spectrumType"]) == "PM"
    assert float(out["height"]) == 2.5 and float(out["period"]) == 8 and float(out["direction"]) == 10
    assert out["omega"].shape == (500,) and out["waveAmpTime"].shape == (25001, 2)
    return out


@pytest.fixture(scope="module")
def mine(stored):
    w = waveClass("irregular")
    w.height, w.period, w.direction, w.spread = 2.5, 8, 10, 1
    w.spectrumType, w.phaseSeed = "PM", 1
    bemfreq = np.asarray(stored["bem"].frequency, float).ravel()
    w.setup(bemfreq, float(stored["waterDepth"]), 100, 0.01, 25000, matlab_colon(0, 0.01, 250), 9.81, 1000)
    return w


def test_phases_bit_identical(stored, mine):
    """Threefry phases (phaseSeed=1) reproduce MATLAB bit-for-bit."""
    assert mine.phaseMatlabExact is True
    assert np.array_equal(mine.phase[:, 0], stored["phase"])


def test_equal_energy_frequencies_bit_identical(stored, mine):
    assert np.array_equal(mine.omega, stored["omega"])
    assert np.array_equal(mine.dOmega, stored["dOmega"])


def test_spectrum_power_wavenumber(stored, mine):
    np.testing.assert_allclose(mine.spectrum, stored["spectrum"], rtol=1e-14, atol=1e-15)
    np.testing.assert_allclose(mine.amplitude, stored["amplitude"], rtol=1e-14, atol=1e-15)
    np.testing.assert_allclose(mine.wavenumber, stored["wavenumber"], rtol=1e-14)
    assert mine.power == pytest.approx(float(stored["power"]), rel=1e-13)
    assert mine.deepWater == stored["deepWater"] == 0


def test_wave_elevation_time_history(stored, mine):
    ref_wat = stored["waveAmpTime"]
    assert np.array_equal(mine.waveAmpTime[:, 0], ref_wat[:, 0])
    np.testing.assert_allclose(mine.waveAmpTime[:, 1], ref_wat[:, 1], rtol=0, atol=1e-13)


@pytest.mark.filterwarnings("ignore::wecsim.matlab_rng.MatlabRNGWarning")
def test_irregular_spread_oswec_equal_energy(ref):
    """tests/RegressionTests/IrregularWaves/irregularSpread_OSWEC stores waves.w / waves.S."""
    import scipy.io as sio

    org = ref / "WEC-Sim/tests/RegressionTests/IrregularWaves/irregularSpread_OSWEC/irregularSpread_OSWEC_org.mat"
    h5 = ref / "WEC-Sim/examples/OSWEC/hydroData/oswec.h5"
    if not (org.exists() and h5.exists()):
        pytest.skip("OSWEC regression data not available")
    import h5py

    with h5py.File(h5, "r") as f:
        bemfreq = np.asarray(f["simulation_parameters/w"]).ravel()
        depth = np.asarray(f["simulation_parameters/water_depth"])
    s = sio.loadmat(str(org), squeeze_me=True, struct_as_record=False)["waves"]
    w = waveClass("irregular")
    w.height, w.period, w.spectrumType, w.phaseSeed = 2.5, 8, "PM", 1
    w.direction, w.spread = [0, 30, 90], [0.1, 0.2, 0.7]
    w.setup(bemfreq, depth, 100, 0.1, 2000, matlab_colon(0, 0.1, 200), 9.81, 1000)
    assert np.array_equal(w.omega, s.w)
    np.testing.assert_allclose(w.spectrum, s.S, rtol=1e-14, atol=1e-15)
    assert w.phase.shape == (500, 3)
    assert w.phaseMatlabExact is False  # 1500 draws > 500 recorded
