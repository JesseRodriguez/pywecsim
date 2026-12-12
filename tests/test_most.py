"""MOST (floating wind turbine) port: fast unit tests.

Reference data: ``ref/WEC-Sim_Applications/MOST`` (TurbSim box, blade/airfoil tables, the stored
WEC-Sim run ``tests/turbulent/turbulent_org.mat``). The ``mostIO`` pre-processing output is
generated on demand (like ``TestMOST.m`` does).
"""
from __future__ import annotations

import math
import warnings

import numpy as np
import pytest

MOST = "WEC-Sim_Applications/MOST"


@pytest.fixture(scope="module")
def most_dir(ref):
    d = ref / MOST
    if not (d / "mostData").is_dir():
        pytest.skip("MOST application not available")
    md = d / "mostData"
    need = [md / "turbSim" / "WIND_8mps.mat",
            md / "windTurbine" / "control" / "Control_IEA15MW.mat",
            md / "windTurbine" / "aeroloads" / "Aeroloads_IEA15MW.mat"]
    if not all(p.exists() for p in need):
        from wecsim.most.preprocess import mostIO
        mostIO(md)
    return d


@pytest.fixture(scope="module")
def org(most_dir):
    from wecsim.io.mcos import load_response_mat
    p = most_dir / "tests" / "turbulent" / "turbulent_org.mat"
    if not p.exists():
        pytest.skip("turbulent_org.mat missing")
    return load_response_mat(p)


# ------------------------------------------------------------------------------------------------
def test_mcos_reader(org):
    assert set(org) >= {"bodies", "windTurbine", "mooring", "wave"}
    w = org["windTurbine"]
    assert w["name"] == "IEA15MW"
    assert w["towerBaseLoad"].shape == (10001, 6)
    assert org["bodies"]["position"][0, 2] == pytest.approx(-14.4)


def test_readfile_bts_and_wind_table(most_dir):
    from wecsim.most.wind import WindField, load_wind_struct, readfile_BTS
    d = readfile_BTS(most_dir / "mostData" / "turbSim" / "WIND_8mps.bts")
    assert d["velocity"].shape == (20750, 3, 12, 12)
    assert d["zHub"] == 150 and d["dt"] == pytest.approx(0.05)
    assert abs(d["velocity"][:, 0].mean() - 8.0) < 1.0
    W = load_wind_struct(most_dir / "mostData" / "turbSim" / "WIND_8mps.mat")
    f = WindField.from_struct(W)
    # frozen turbulence: Wind.SpatialDiscrUVW(i,:,ix,:,:) = velocity(round(i+disc-X/V/dt),:,:,:)
    disc = math.ceil(d["y"][-1] / 8 / d["dt"])
    i, ix = 100, 0
    k = int(np.floor((i + 1 + disc) - f.X[ix] / 8 / d["dt"] + 0.5)) - 1
    np.testing.assert_array_equal(f.sample(i)[ix], d["velocity"][k].transpose(1, 2, 0))
    # linear interpolation in time between samples
    a = f.at(0.5 * (f.time[3] + f.time[4]))
    np.testing.assert_allclose(a, 0.5 * (f.sample(3) + f.sample(4)))


def test_constant_wind():
    from wecsim.most import windClass
    from wecsim.objects.simulation import simulationClass
    simu = simulationClass(); simu.dt = 0.1; simu.endTime = 10
    w = windClass(); w.constantWindFlag = 1
    w.timeBreakpoints = [0, 10]; w.modules = [5, 15]; w.directions = [[1, 0, 0], [0, 1, 0]]
    w.computeWindInput(simu)
    v = w.field.at(5.0)
    assert v.shape == (2, 2, 2, 3)
    np.testing.assert_allclose(v[0, 0, 0], 10 * np.array([0.5, 0.5, 0]) / np.linalg.norm([0.5, 0.5, 0]))


def test_bem_simulink_vs_steady(most_dir):
    """Rigid rotor at rest in uniform wind: the Simulink BEM block (per-blade root loads) summed in
    the hub frame equals the pre-processing BEM's rotor force (same induction model)."""
    from wecsim.most.bem import bem_blade_loads, bem_rotor_steady, make_bem_data
    from wecsim.most.preprocess import load_struct
    bd = load_struct(most_dir / "mostData/windTurbine/turbine_properties/Bladedata_IEA15MW.mat")
    d = make_bem_data(bd, 4.0, 6.0)
    X = np.array([-100.0, 100]); Y = np.array([-200.0, 200]); Z = np.array([0.0, 400])
    U = 9.0
    W = np.zeros((2, 2, 2, 3)); W[..., 0] = U
    omega, pitch, az = 0.65, 0.02, 0.0
    q = np.zeros(14); q[2] = 150.0; q[12] = az; q[13] = omega
    Fb = bem_blade_loads(W, X, Y, Z, q, pitch, d)
    Fs = bem_rotor_steady(U, omega, pitch, d)
    Rt = d["Ry_tilt"]; Rp = d["Ry_precone"]
    tot = np.zeros(3)
    for k in range(3):
        c, s = math.cos(az + 2 * math.pi / 3 * k), math.sin(az + 2 * math.pi / 3 * k)
        Rr = np.array([[1, 0, 0], [0, c, -s], [0, s, c]]) @ Rp
        tot += Rr @ Fb[:3, k]
    # steady BEM ignores the azimuth (rotor-averaged) but forces in the hub frame are axisymmetric
    np.testing.assert_allclose(tot, Fs[:3], rtol=1e-12, atol=1e-6 * abs(Fs[0]))
    assert np.isfinite(Fb).all() and Fb[0].min() > 0


def test_steady_states_and_baseline_torque_law(most_dir, org):
    """Baseline torque law from the ported Steady_States/Controller reproduces the stored initial
    generator torque at the stored initial rotor speed (MATLAB fmincon vs SciPy: 1e-6)."""
    from wecsim.most.preprocess import load_struct
    C = load_struct(most_dir / "mostData/windTurbine/control/Control_IEA15MW.mat")
    B = C["Baseline"]
    w0 = org["windTurbine"]["rotorSpeed"][0] * math.pi / 30
    T0 = np.interp(w0, B["omega_gen"], B["Cgen"])
    assert T0 == pytest.approx(org["windTurbine"]["genTorque"][0], rel=1e-6)
    SS = load_struct(most_dir / "mostData/windTurbine/control/SteadyStates_IEA15MW.mat")
    for k in ("ROSCO", "Baseline"):
        s = SS[k]["SS"]
        assert s["POWER"][-1] == pytest.approx(15e6, rel=1e-6)
        assert np.all(np.diff(s["WINDSPEED"]) > 0)


def test_fast_mooring_matches_python():
    from wecsim.most.mooring_fast import nl_static_mooring
    from wecsim.mooring.nlstatic import nonLinearStaticMooring, nonlinearStaticSetup
    d = dict(flag=1, d=0.333, L=850, linearMassAir=685, nLines=3,
             nodes=np.array([[-58, 0, -14], [-837, 0, -np.inf]]).T, EA=3.27e9, CB=1, MaxIter=150,
             TolFun=1e-5, TolX=1e-5, HV0_try=[[1e6, 2e6]] * 3)
    D = nonlinearStaticSetup(d, 1025, 9.80665, 200)
    rng = np.random.default_rng(1)
    for _ in range(20):
        disp = rng.normal(size=6) * np.array([5, 5, 1, 0.03, 0.03, 0.05])
        F1, H1 = nonLinearStaticMooring(disp, D["HV0"], D)
        F2, H2 = nl_static_mooring(disp, D["HV0"], D["nodes"], D["L"], D["w"], D["EA"], D["CB"], 150, 1e-5, 1e-5)
        np.testing.assert_array_equal(F1, F2)
        np.testing.assert_array_equal(H1, H2)


def _run(most_dir, T, **mods):
    from wecsim.most import run_most_case

    def ov(c):
        c["simu"].endTime = T
        wt = c["windTurbine"][0]
        for k, v in mods.items():
            if k == "wind_const":
                w = c["wind"]; w.constantWindFlag = 1; w.modules = [v, v]
            else:
                setattr(wt, k, v)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return run_most_case(most_dir, overrides=ov)


def test_most_case_initial_step_matches_wecsim(most_dir, org):
    """1 s of the MOST application: t = 0 turbine signals (hub wind, BEM blade loads, joint loads,
    nacelle acceleration) and the 1 s state match the stored WEC-Sim run."""
    ow = org["windTurbine"]
    out = _run(most_dir, 1.0, omega0=ow["rotorSpeed"][0] * math.pi / 30)
    W = out.windTurbine[0]
    assert len(W.time) == 11
    for k, tol in (("windSpeed", 1e-10), ("blade1AeroLoad", 1e-7), ("blade2AeroLoad", 1e-7),
                   ("blade3AeroLoad", 1e-7), ("rotorSpeed", 1e-12), ("genTorque", 1e-6),
                   ("turbinePower", 1e-6), ("nacelleAcceleration", 1e-3), ("towerBaseLoad", 3e-4),
                   ("towerTopLoad", 3e-4), ("blade1RootLoad", 3e-4)):
        a, b = np.atleast_1d(W[k][0]), np.atleast_1d(ow[k][0])
        assert np.max(np.abs(a - b)) <= tol * np.max(np.abs(b)), k
    for k in ("rotorSpeed", "genTorque", "azimuth"):
        a, b = np.asarray(W[k]), np.asarray(ow[k][:11])
        np.testing.assert_allclose(a, b, rtol=2e-5, atol=1e-6, err_msg=k)
    p, q = out.bodies[0].position, org["bodies"]["position"][:11]
    np.testing.assert_allclose(p[:, :3], q[:, :3], atol=2e-5)
    np.testing.assert_allclose(p[:, 3:5], q[:, 3:5], atol=1e-7)


@pytest.mark.parametrize("control,aero", [(1, 1), (0, 0)])
def test_rosco_and_lut_variants_run(most_dir, control, aero):
    out = _run(most_dir, 2.0, control=control, aeroLoadsType=aero, wind_const=11.0)
    W = out.windTurbine[0]
    for k in ("rotorSpeed", "turbinePower", "genTorque", "towerBaseLoad", "blade1AeroLoad"):
        assert np.isfinite(np.asarray(W[k])).all(), k
    assert np.all(np.asarray(W.turbinePower) > 0)
    assert np.all(np.asarray(W.windSpeed)[:, 0] == pytest.approx(11.0))


def test_yaw_control_prescribed_nacelle_yaw(most_dir, monkeypatch):
    """YawControlFlag = 1: the yaw joint follows the 2nd-order filtered DeltaYaw command exactly
    (prescribed-motion constraint) and the yaw torque is reported."""
    import wecsim.most.model as M
    refs = []
    orig = M.WindTurbinePlugin._yaw_outputs

    def wrap(self, xy, hubw, hub_yaw):
        d, r = orig(self, xy, hubw, hub_yaw)
        xy2 = xy.copy()
        # drive a visible command: replace the (slow) yaw integrator by a 2 deg step
        cmd = math.radians(2.0)
        tau = self._yaw_tau_ps
        r = (xy2[4], xy2[5], (cmd - xy2[4] - tau * xy2[5]) / (tau * tau / 2))
        d = d.copy(); d[3] = 0.0; d[4] = xy2[5]; d[5] = r[2]
        refs.append(r[0])
        return d, r
    monkeypatch.setattr(M.WindTurbinePlugin, "_yaw_outputs", wrap)
    out = _run(most_dir, 2.0, YawControlFlag=1, wind_const=10.0)
    W = out.windTurbine[0]
    dy = np.asarray(W.DeltaYaw)
    assert dy[-1] == pytest.approx(math.radians(2.0), rel=0.02)       # filter settled (tau = 0.1 s)
    assert np.all(np.isfinite(W.towerTopLoad))
    # Baumgarte-stabilised prescribed motion: joint angle == filtered command at the logged step
    assert dy[-1] == pytest.approx(refs[-1], abs=1e-6)
