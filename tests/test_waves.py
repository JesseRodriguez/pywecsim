"""Tests for wecsim.waves.waveClass (port of WEC-Sim source/objects/waveClass.m)."""
from __future__ import annotations

import warnings

import numpy as np
import pytest

from wecsim.waves import importdata, matlab_colon, waveClass, waveType, _cumtrapz, _trapz
from wecsim.bemio.wavenumber import calc_wave_number

G, RHO = 9.81, 1000.0
BEMFREQ = np.linspace(0.02, 5.2, 260)  # RM3-like BEM frequency vector [rad/s]


def _time(dt=0.1, end=200.0):
    t = matlab_colon(0, dt, end)
    return t, len(t) - 1


def _loop_elevation(w, rampTime, t):
    """Literal (slow) transcription of MATLAB waveElevIrreg's per-time-step loop."""
    out = np.zeros(len(t))
    ramp = (1 + np.cos(np.pi + np.pi * t / rampTime)) / 2
    ramp[t >= rampTime] = 1
    amp = w.amplitude.reshape(-1, 1)
    df = np.asarray(w.dOmega).reshape(-1, 1)
    tmp = np.sqrt((amp * df) @ w.spread.reshape(1, -1))
    for i, ti in enumerate(t):
        tmp1 = tmp * np.real(np.exp(1j * (w.omega.reshape(-1, 1) * ti + w.phase)))
        out[i] = ramp[i] * tmp1.sum()
    return out


# --------------------------------------------------------------------- construction
@pytest.mark.parametrize(
    "typ,num",
    [("noWave", 0), ("noWaveCIC", 1), ("regular", 10), ("regularCIC", 11), ("irregular", 20),
     ("spectrumImport", 21), ("spectrumImportFullDir", 35), ("elevationImport", 40)],
)
def test_type_num(typ, num):
    w = waveClass(typ)
    assert w.type == typ and w.typeNum == num
    assert waveClass(waveType(typ)).typeNum == num


def test_defaults_and_bad_type():
    w = waveClass("regular")
    assert w.bem.option == "EqualEnergy" and w.bem.count is None
    assert w.current.option == 3 and w.marker.size == 10 and w.viz.numPointsX == 50
    assert w.phaseSeed == 0 and w.spectrumType == "NOT DEFINED" and w.elevationFile == "NOT DEFINED"
    assert np.array_equal(w.direction, [0]) and np.array_equal(w.spread, [1])
    assert w.rngMode == "matlab-threefry"
    assert w.bem["option"] == "EqualEnergy"
    with pytest.raises(ValueError):
        waveClass("bogus")


def test_check_inputs():
    w = waveClass("regular")
    with pytest.raises(ValueError):
        w.checkInputs()  # period/height missing
    w.height, w.period = 2, 8
    w.checkInputs()
    w = waveClass("irregular")
    w.height, w.period = 2, 8
    with pytest.raises(ValueError):
        w.checkInputs()  # spectrumType missing
    w.spectrumType = "PM"
    w.checkInputs()
    w.spread = [0.5, 0.6]
    w.direction = [0, 10]
    with pytest.warns(UserWarning):
        w.checkInputs()
    w = waveClass("noWave")
    with pytest.raises(ValueError):
        w.checkInputs()
    w = waveClass("elevationImport")
    with pytest.raises(ValueError):
        w.checkInputs()
    w = waveClass("regular")
    w.height, w.period = 2, 8
    w.bem.option = "Bad"
    with pytest.raises(ValueError):
        w.checkInputs()


# --------------------------------------------------------------------- helpers
def test_matlab_colon_and_trapz():
    c = matlab_colon(0, 0.1, 1)
    # first half a+k*d, second half end-(n-k)*d, middle (a+end)/2 (MathWorks colonop)
    assert len(c) == 11 and c[3] == 3 * 0.1 and c[8] == 1 - 2 * 0.1 and c[5] == 0.5
    assert matlab_colon(0, 0.1, 1)[-1] == 1.0
    assert len(matlab_colon(0, 0.01, 250)) == 25001
    assert len(matlab_colon(0.04, (20.0 - 0.04) / 500000, 20.0)) == 500001
    assert len(matlab_colon(1, 1, 0)) == 0
    x = np.linspace(0, 1, 11)
    assert _trapz(x, x**2) == pytest.approx(np.trapezoid(x**2, x))
    assert _cumtrapz(x, x)[-1] == pytest.approx(0.5)


# --------------------------------------------------------------------- noWave / regular
def test_nowave():
    w = waveClass("noWave")
    w.period = 8
    t, n = _time()
    w.setup(BEMFREQ, "infinite", 100, 0.1, n, t, G, RHO)
    assert w.height == 0 and w.amplitude == 0
    assert w.omega == pytest.approx(2 * np.pi / 8)
    assert np.all(w.waveAmpTime[:, 1] == 0) and np.array_equal(w.waveAmpTime[:, 0], t)
    w = waveClass("noWaveCIC")
    w.setup(BEMFREQ, 50.0, 100, 0.1, n, t, G, RHO)
    assert w.omega == BEMFREQ.min() and w.period == pytest.approx(2 * np.pi / BEMFREQ.min())


def test_regular_elevation_ramp_and_markers():
    w = waveClass("regular")
    w.height, w.period = 2.5, 8
    w.marker.location = [[0, 0], [10, 5]]
    w.direction = 30
    t, n = _time()
    w.setup(BEMFREQ, "infinite", 100, 0.1, n, t, G, RHO)
    assert w.deepWater == 1 and w.waterDepth == 200
    A, om = 1.25, 2 * np.pi / 8
    ramp = np.where(t >= 100, 1.0, (1 + np.cos(np.pi + np.pi * t / 100)) / 2)
    assert np.allclose(w.waveAmpTime[:, 1], ramp * A * np.cos(om * t), atol=1e-14)
    assert w.waveAmpTime[0, 1] == 0.0
    assert np.allclose(w.waveAmpTime[t >= 100, 1], A * np.cos(om * t[t >= 100]))
    # marker at origin equals origin elevation; second marker is phase shifted
    assert np.allclose(w.waveAmpTimeViz[:, 1], w.waveAmpTime[:, 1])
    k = om**2 / G
    x = 10 * np.cos(np.pi / 6) + 5 * np.sin(np.pi / 6)
    assert np.allclose(w.waveAmpTimeViz[:, 2], ramp * A * np.cos(om * t - k * x))
    # deep-water power
    assert w.power == pytest.approx(1 / (8 * np.pi) * RHO * G**2 * A**2 * 8)


def test_regular_power_finite_depth():
    w = waveClass("regularCIC")
    w.height, w.period = 2.0, 10.0
    t, n = _time(end=20)
    w.setup(BEMFREQ, 30.0, 10, 0.1, n, t, G, RHO)
    k = calc_wave_number(2 * np.pi / 10, 30.0, G, 0)
    assert w.wavenumber == pytest.approx(k)
    cg = 0.5 * np.sqrt(G / k * np.tanh(k * 30)) * (1 + 2 * k * 30 / np.sinh(2 * k * 30))
    assert w.power == pytest.approx(0.5 * RHO * G * 1.0**2 * cg)  # P = E*cg, E = rho g A^2 / 2


# --------------------------------------------------------------------- spectra
@pytest.mark.parametrize("stype", ["PM", "JS"])
@pytest.mark.parametrize("option", ["Traditional", "EqualEnergy"])
def test_irregular_spectrum_hs(stype, option):
    w = waveClass("irregular")
    w.height, w.period, w.spectrumType, w.phaseSeed = 2.5, 8, stype, 1
    w.bem.option = option
    t, n = _time(end=50)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        w.setup(np.linspace(0.02, 6.0, 300), "infinite", 20, 0.1, n, t, G, RHO)
    if option == "Traditional":
        assert w.bem.count == 1000 and len(w.omega) == 1000
        m0 = np.trapezoid(w.spectrum, w.omega)
        assert 4 * np.sqrt(m0) == pytest.approx(2.5, rel=2e-3)
        # peak at fp = 1/Tp
        assert w.omega[np.argmax(w.spectrum)] == pytest.approx(2 * np.pi / 8, abs=0.01)
        assert w.phase.shape == (1000, 1)
    else:
        assert w.bem.count == 500 and len(w.omega) == 500 and w.phase.shape == (500, 1)
        assert np.all(np.diff(w.omega) > 0) and np.all(w.dOmega > 0)
        # equal energy: sum S dOmega approximates m0 and bins have ~equal energy
        m0 = np.sum(w.spectrum * w.dOmega)
        assert 4 * np.sqrt(m0) == pytest.approx(2.5, rel=0.02)
        e = w.spectrum * w.dOmega
        assert np.median(np.abs(e / e.mean() - 1)) < 0.05
    assert np.allclose(w.amplitude, 2 * w.spectrum)
    if stype == "JS":
        assert w.gamma == 1  # Tp/sqrt(Hs) = 5.06 > 5


def test_js_auto_gamma_branches():
    t, n = _time(end=5)
    for Hs, Tp, gam in [(4.0, 6.0, 5), (1.0, 8.0, 1), (4.0, 9.0, np.exp(5.75 - 1.15 * 4.5))]:
        w = waveClass("irregular")
        w.height, w.period, w.spectrumType, w.phaseSeed = Hs, Tp, "JS", 1
        w.bem.option = "Traditional"
        w.bem.count = 200
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            w.setup(np.linspace(0.02, 6.0, 300), "infinite", 2, 0.1, n, t, G, RHO)
        assert w.gamma == pytest.approx(gam)
    # user gamma kept; JS with gamma=1 equals PM
    ws = []
    for st in ("PM", "JS"):
        w = waveClass("irregular")
        w.height, w.period, w.spectrumType, w.phaseSeed = 2.0, 8.0, st, 1
        w.gamma = 1.0
        w.bem.option, w.bem.count = "Traditional", 100
        w.setup(np.linspace(0.02, 6.0, 300), "infinite", 2, 0.1, n, t, G, RHO)
        ws.append(w)
    assert np.allclose(ws[0].spectrum, ws[1].spectrum)


@pytest.mark.filterwarnings("ignore::wecsim.matlab_rng.MatlabRNGWarning")
def test_irregular_power_deep_vs_finite():
    t, n = _time(end=5)
    out = {}
    for depth in ("infinite", 5000.0):
        w = waveClass("irregular")
        w.height, w.period, w.spectrumType, w.phaseSeed = 2.0, 8.0, "PM", 1
        w.bem.option, w.bem.count = "Traditional", 2000
        w.setup(np.linspace(0.1, 6.0, 300), depth, 2, 0.1, n, t, G, RHO)
        out[depth] = w.power
    # deep-water limit of the full formula
    assert out[5000.0] == pytest.approx(out["infinite"], rel=1e-6)
    # P = rho g^2 /(4 pi) * m_{-1} with m_{-1} in frequency (Hz) ~ rho g^2 Hs^2 Te / (64 pi)
    w_ = np.linspace(0.1, 6.0, 2000)
    f = w_ / 2 / np.pi
    Tp = 8.0
    S = 1.25 / Tp**4 * (1.0) ** 2 * f**-5 * np.exp(-1.25 / Tp**4 * f**-4)
    P = np.sum(0.5 * RHO * G**2 * S / (2 * np.pi) * (w_[1] - w_[0]) / w_)
    assert out["infinite"] == pytest.approx(P, rel=1e-6)


def test_equal_energy_bins_quirk():
    """_equalEnergyBins reproduces the literal MATLAB while loop."""

    def literal(frequency, S, count):
        m0 = _trapz(frequency, np.abs(S))
        numBins = count + 1
        a_targ = m0 / numBins
        SfInt = _cumtrapz(frequency, S)
        wn = [1]
        for kk in range(1, numBins + 1):
            jj = 1
            tmpa = [0.0]
            while tmpa[jj - 1] - kk * a_targ < 0:
                tmpa.append(SfInt[wn[kk - 1] + jj - 1])
                jj += 1
                if wn[kk - 1] + jj >= len(S):
                    break
            wna = int(np.argmin(np.abs(np.array(tmpa) - kk * a_targ))) + 1
            wn.append(wna + wn[kk - 1])
        return wn

    f = matlab_colon(0.05, (1.0 - 0.05) / 20000, 1.0)
    Tp, Hs = 8.0, 2.0
    S = 1.25 / Tp**4 * (Hs / 2) ** 2 * f**-5 * np.exp(-1.25 / Tp**4 * f**-4)
    for count in (10, 57, 200):
        assert waveClass._equalEnergyBins(f, S, count) == literal(f, S, count)


def test_vectorized_matches_loop_multidir_and_markers():
    w = waveClass("irregular")
    w.height, w.period, w.spectrumType, w.phaseSeed = 2.0, 8.0, "PM", 3
    w.direction, w.spread = [0, 30, 90], [0.1, 0.2, 0.7]
    w.rngMode = "numpy"
    w.bem.count = 60
    w.marker.location = [[0, 0], [5, -3]]
    t, n = _time(dt=0.5, end=60)
    w.setup(np.linspace(0.1, 4.0, 100), 40.0, 20, 0.5, n, t, G, RHO)
    assert w.phase.shape == (60, 3)
    ref = _loop_elevation(w, 20, t)
    assert np.allclose(w.waveAmpTime[:, 1], ref, atol=1e-12)
    assert np.allclose(w.waveAmpTimeViz[:, 1], ref, atol=1e-12)
    # marker 2 literal
    ramp = np.where(t >= 20, 1.0, (1 + np.cos(np.pi + np.pi * t / 20)) / 2)
    tmp = np.sqrt((w.amplitude * w.dOmega)[:, None] * w.spread[None, :])
    d = np.deg2rad(w.direction)
    kx = w.wavenumber[:, None] * (5 * np.cos(d) - 3 * np.sin(d))[None, :]
    m2 = [ramp[i] * np.sum(tmp * np.cos(w.omega[:, None] * ti - kx + w.phase)) for i, ti in enumerate(t)]
    assert np.allclose(w.waveAmpTimeViz[:, 2], m2, atol=1e-12)
    # calculateElevation on another time vector
    t2 = np.linspace(0, 30, 7)
    w.calculateElevation(20, t2)
    assert np.allclose(w.waveAmpTime[:, 1], _loop_elevation(w, 20, t2), atol=1e-12)
    # grid elevation at origin equals elevation after ramp
    Z = w.waveElevationGrid(40.0, np.zeros((2, 2)), np.zeros((2, 2)), 2, G)
    w.calculateElevation(20, [40.0])
    assert np.allclose(Z, w.waveAmpTime[0, 1])


def test_phase_override():
    w = waveClass("irregular")
    w.height, w.period, w.spectrumType = 2.0, 8.0, "PM"
    w.bem.option, w.bem.count = "Traditional", 50
    w.phase = np.zeros(50)
    t, n = _time(end=10)
    w.setup(np.linspace(0.1, 4.0, 100), "infinite", 0, 0.1, n, t, G, RHO)
    assert np.all(w.phase == 0)
    assert w.waveAmpTime[0, 1] == pytest.approx(np.sum(np.sqrt(w.amplitude * w.dOmega)))
    w2 = waveClass("irregular")
    w2.height, w2.period, w2.spectrumType = 2.0, 8.0, "PM"
    w2.bem.option, w2.bem.count = "Traditional", 50
    w2.phase = np.zeros(49)
    with pytest.raises(ValueError):
        w2.setup(np.linspace(0.1, 4.0, 100), "infinite", 0, 0.1, n, t, G, RHO)


def test_rng_modes_reproducible():
    t, n = _time(end=5)
    res = {}
    for mode in ("matlab-twister", "numpy", "matlab-threefry"):
        w = waveClass("irregular")
        w.height, w.period, w.spectrumType, w.phaseSeed = 2.0, 8.0, "PM", 1
        w.rngMode = mode
        w.setup(np.linspace(0.1, 4.0, 100), "infinite", 2, 0.1, n, t, G, RHO)
        res[mode] = w.phase.ravel()
    assert np.allclose(res["matlab-twister"][:3] / (2 * np.pi), [0.417022004702574, 0.720324493442158, 1.14374817344887e-04])
    assert np.allclose(res["matlab-threefry"][:4] / (2 * np.pi), [0.1404, 0.8197, 0.1073, 0.4131], atol=5e-5)


# --------------------------------------------------------------------- imports
def test_spectrum_import_rm3(ref):
    f = ref / "WEC-Sim/examples/RM3/spectrumData.mat"
    if not f.exists():
        pytest.skip("spectrumData.mat missing")
    data = importdata(f)
    assert data.shape == (1001, 3)
    w = waveClass("spectrumImport")
    w.spectrumFile = str(f)
    w.phaseSeed = 1
    bemfreq = np.linspace(0.02, 5.2, 260)
    t, n = _time(dt=0.1, end=100)
    w.checkInputs()
    w.setup(bemfreq, "infinite", 50, 0.1, n, t, G, RHO)
    assert w.bem.option == "Imported" and w.spectrumType == "spectrumImport"
    assert w.height == 0 and w.period == 0
    loc = (data[:, 0] >= 0.02 / 2 / np.pi) & (data[:, 0] <= 5.2 / 2 / np.pi)
    assert w.bem.count == loc.sum()
    assert np.allclose(w.omega, 2 * np.pi * data[loc, 0])
    assert np.allclose(w.spectrum, data[loc, 1] / (2 * np.pi))
    assert np.array_equal(w.phase[:, 0], data[loc, 2])  # phases from 3rd column
    assert w.phaseMatlabExact is True
    dO = np.gradient(w.omega)  # central differences, one-sided at the ends
    assert np.allclose(w.dOmega, dO)
    ref_eta = _loop_elevation(w, 50, t)
    assert np.allclose(w.waveAmpTime[:, 1], ref_eta, atol=1e-12)
    # Hs of the imported spectrum
    assert 4 * np.sqrt(np.sum(w.spectrum * w.dOmega)) > 0


def test_elevation_import_rm3(ref):
    f = ref / "WEC-Sim/examples/RM3/elevationData.mat"
    if not f.exists():
        pytest.skip("elevationData.mat missing")
    data = importdata(f)
    w = waveClass("elevationImport")
    w.elevationFile = str(f)
    w.marker.location = [[1, 1]]
    t, n = _time(dt=0.025, end=100)
    with pytest.warns(UserWarning, match="Cannot use wave gauges"):
        w.setup(np.linspace(0.02, 5.2, 260), "infinite", 20, 0.025, n, t, G, RHO)
    ramp = np.where(t >= 20, 1.0, (1 + np.cos(np.pi + np.pi * t / 20)) / 2)
    assert np.allclose(w.waveAmpTime[:, 1], ramp * np.interp(t, data[:, 0], data[:, 1]))
    assert w.marker.location is None
    # grid elevation (FFT based) runs and is finite
    Z = w.waveElevationGrid(10.0, np.zeros((3, 3)), np.zeros((3, 3)), 2, G)
    assert Z.shape == (3, 3) and np.isfinite(Z).all()


def test_full_directional(ref):
    f = ref / "WEC-Sim_Applications/Full_Directional_Waves/fullDirSpectrum.mat"
    if not f.exists():
        pytest.skip("fullDirSpectrum.mat missing")
    w = waveClass("spectrumImportFullDir")
    w.spectrumFile = str(f)
    w.phaseSeed = 2
    w.rngMode = "numpy"
    w.marker.location = [[0, 0]]
    t, n = _time(dt=0.5, end=40)
    w.setup(np.linspace(0.02, 5.2, 260), "infinite", 10, 0.5, n, t, G, RHO)
    nd = len(w.fullDirectionalSpectrum.directions)
    nw = len(w.omega)
    assert w.amplitude.shape == (nw, nd) and w.phase.shape == (nw, nd)
    assert w.dTheta.shape == (nd,) and np.allclose(w.dTheta, np.deg2rad(2))
    assert np.shape(w.power) == (nd,)
    ramp = np.where(t >= 10, 1.0, (1 + np.cos(np.pi + np.pi * t / 10)) / 2)
    tmp = np.sqrt(w.amplitude * w.dOmega[:, None] * w.dTheta[None, :])
    ref_eta = [ramp[i] * np.sum(tmp * np.cos(w.omega[:, None] * ti + w.phase)) for i, ti in enumerate(t)]
    assert np.allclose(w.waveAmpTime[:, 1], ref_eta, atol=1e-12)
    assert np.allclose(w.waveAmpTimeViz[:, 1], ref_eta, atol=1e-12)
    Z = w.waveElevationGrid(20.0, np.zeros((1, 1)), np.zeros((1, 1)), 2, G)
    w2t = w.waveAmpTime.copy()
    w.calculateElevation(10, [20.0])
    assert np.allclose(Z, w.waveAmpTime[0, 1])
    w.waveAmpTime = w2t


# --------------------------------------------------------------------- misc
def test_water_depth_handling():
    t, n = _time(end=5)
    w = waveClass("regular")
    w.height, w.period = 1, 8
    with pytest.raises(ValueError):
        w.setup(BEMFREQ, None, 2, 0.1, n, t, G, RHO)
    w = waveClass("regular")
    w.height, w.period, w.waterDepth = 1, 8, 50
    with pytest.warns(UserWarning, match="water depth"):
        w.setup(BEMFREQ, 30.0, 2, 0.1, n, t, G, RHO)
    assert w.waterDepth == 50 and w.deepWater == 0
    w = waveClass("regular")
    w.height, w.period, w.waterDepth = 1, 8, np.inf
    w.setup(BEMFREQ, None, 2, 0.1, n, t, G, RHO)
    assert w.waterDepth == 200 and w.deepWater == 1
    for bemDepth in (np.bytes_(b"infinite"), np.array([[np.inf]])):
        w = waveClass("regular")
        w.height, w.period = 1, 8
        w.setup(BEMFREQ, bemDepth, 2, 0.1, n, t, G, RHO)
        assert w.waterDepth == 200 and w.deepWater == 1
    w = waveClass("regular")
    w.height, w.period = 1, 8
    w.setup(BEMFREQ, np.array([[10.9]]), 2, 0.1, n, t, G, RHO)
    assert w.waterDepth == 10.9 and w.deepWater == 0
    w = waveClass("regular")
    w.height, w.period = 1, 8
    with pytest.raises(ValueError):
        w.setup(None, 30.0, 2, 0.1, n, t, G, RHO)  # no bem freq and no range


def test_bem_range_clipping():
    t, n = _time(end=5)
    w = waveClass("irregular")
    w.height, w.period, w.spectrumType, w.phaseSeed = 1, 8, "PM", 1
    w.bem.range = [0.0, 10.0]
    w.bem.option, w.bem.count = "Traditional", 50
    with pytest.warns(UserWarning):
        w.setup(BEMFREQ, "infinite", 2, 0.1, n, t, G, RHO)
    assert w.bem.range[0] == BEMFREQ.min() and w.bem.range[1] == BEMFREQ.max()
    assert w.omega[0] == BEMFREQ.min() and w.omega[-1] == BEMFREQ.max()


def test_plots_and_listinfo(capsys):
    import matplotlib

    matplotlib.use("Agg")
    w = waveClass("irregular")
    w.height, w.period, w.spectrumType, w.phaseSeed = 2.0, 8.0, "JS", 1
    t, n = _time(end=20)
    w.setup(np.linspace(0.1, 4.0, 100), "infinite", 5, 0.1, n, t, G, RHO)
    assert w.plotElevation(5) is not None
    assert w.plotSpectrum() is not None
    w.listInfo()
    out = capsys.readouterr().out
    assert "JONSWAP" in out and "Predefined Random Phase" in out
