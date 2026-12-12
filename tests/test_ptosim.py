"""PTO-Sim library (wecsim.ptosim): block equations and physics checks (fast, no hydrodynamics).

The blocks are driven with a prescribed PTO motion through :func:`wecsim.ptosim.run_prescribed`
(same major/minor-step semantics as the solver). Coupled runs of the applications are in
tests/test_applications.py (examples/applications/PTO-Sim/**, Desalination, ReactiveWithPTO).
"""
import numpy as np
import pytest
from scipy.integrate import trapezoid

from wecsim.ptosim import (CheckValve, CompressibleFluidPiston, DirectDriveLinearGenerator,
                           ElectricGeneratorEC, GasChargedAccumulator, HydraulicMotor, PTOSimDiagram,
                           RectifyingCheckValve, RotaryToLinearAdjustableRod, RotaryToLinearCrank,
                           SimpleDirectDrivePTO, TYPE_NUMBERS, inv_park, park, ptoSimClass, run_prescribed,
                           setup_ptosim, valve_flow)
from wecsim.ptosim.chains import direct_drive_diagram, hydraulic_diagram
from wecsim.ptosim.signals import Constant, Gain, Sum, UnitDelay


class _PTO:
    """Stand-in for the pto object (only used as a key)."""


def _ps(type_, **fields):
    p = ptoSimClass(type_)
    prop = {"ddLinearGen": "directLinearGenerator", "electricGen": "electricGeneratorEC",
            "simpleDDPTO": "simpleDirectDrivePTO", "hydraulicCyl": "hydPistonCompressible",
            "hydraulicAcc": "gasHydAccumulator", "rectCheckValve": "rectifyingCheckValve",
            "checkValve": "checkValve", "hydraulicMotor": "hydraulicMotor", "linCrank": "linearCrank",
            "adjustableRod": "adjustableRod"}[type_]
    getattr(p, prop).update(fields)
    return p


def _valve_fields():
    f = dict(Cd=0.61, Amax=0.002, Amin=1e-8, pMax=1.5e6, pMin=0.0, rho=850.0, k1=200.0)
    f["k2"] = (np.arctanh((f["Amin"] - (f["Amax"] - f["Amin"]) / 2) * 2 / (f["Amax"] - f["Amin"]))
               / (f["pMin"] - (f["pMax"] + f["pMin"]) / 2))
    return f


def _rm3_dd():
    return _ps("ddLinearGen", Rs=4.58, Bfric=-100, tau_p=0.072, lambda_fd=8, Ls=0.285, theta_d_0=0,
               lambda_sq_0=0, lambda_sd_0=8, Rload=-117.6471)


def _hydraulic_set():
    """RM3_cHydraulic_PTO ptoSim(1..6)."""
    ps = [_ps("hydraulicCyl", xi_piston=35, Ap_A=0.0378, Ap_B=0.0378, bulkModulus=1.86e9, pistonStroke=70,
              pAi=2.1333e7, pBi=2.1333e7),
          _ps("rectCheckValve", **_valve_fields()),
          _ps("hydraulicAcc", vI0=8.5, pIprecharge=2784.7 * 6894.75),
          _ps("hydraulicAcc", vI0=8.5, pIprecharge=1392.4 * 6894.75),
          _ps("hydraulicMotor", effModel=2, displacement=120, effTableShaftSpeed=np.linspace(0, 2500, 20),
              effTableDeltaP=np.linspace(0, 200e5, 20), effTableVolEff=np.ones((20, 20)) * 0.9,
              effTableMechEff=np.ones((20, 20)) * 0.85),
          _ps("electricGen", Ra=0.8, La=0.8, Ke=0.8, Jem=0.8, bShaft=0.8)]
    return setup_ptosim(ps)


# ---------------------------------------------------------------------------------- class
def test_ptosim_class_defaults_and_types():
    p = ptoSimClass("hydraulicAcc")
    assert p.typeNum == 3 and p.number is None
    assert p.gasHydAccumulator.vI0 == 0.1 and p.electricGeneratorEC.bShaft == 0.1
    assert p.hydraulicMotor.displacement == "NOT DEFINED"
    with pytest.raises(ValueError):
        p.param("hydraulicMotor", "displacement")
    assert set(TYPE_NUMBERS.values()) == set(range(1, 12))
    p.gasHydAccumulator.vI0 = [1, 2]
    with pytest.raises(ValueError):
        p.checkInputs()


def test_ptosim_class_from_input_file(ref):
    from wecsim.io.classes import ptoSimClass as cls
    from wecsim.io.matlab_input import load_wecsim_case
    assert cls is ptoSimClass
    d = ref / "WEC-Sim_Applications/PTO-Sim/OSWEC/OSWEC_Hydraulic_PTO"
    if not d.exists():
        pytest.skip("application not available")
    case = load_wecsim_case(d)
    ps = setup_ptosim(case["ptoSim"])
    assert [p.typeNum for p in ps] == [7, 2, 4, 3, 3, 5, 1]
    assert ps[2].rectifyingCheckValve.k2 == pytest.approx(_valve_fields()["k2"])
    assert ps[6].number == 7 and ps[6].electricGeneratorEC.bShaft == 0.1


# ---------------------------------------------------------------------------------- electric
def test_park_transform_orthonormal():
    rng = np.random.default_rng(0)
    for th in rng.uniform(-7, 7, 5):
        dq = rng.normal(size=2)
        abc = inv_park(th, dq)
        assert np.allclose(park(th, abc), dq)
        assert np.isclose(np.sum(abc ** 2), np.sum(dq ** 2))
        assert abs(abc.sum()) < 1e-12              # balanced three-phase


def test_dd_linear_generator_energy_and_damper_limit():
    p = setup_ptosim([_rm3_dd()])[0]
    net = direct_drive_diagram(_PTO(), p)
    A, w = 0.4, 2 * np.pi / 8
    r = run_prescribed(net, lambda t: A * np.sin(w * t), lambda t: A * w * np.cos(w * t), 12.0, 5e-4)
    o = net.ptosim_outputs()[0]
    assert o["typeNum"] == 9 and o["signals"]["values"].shape == (r["time"].size, 11)
    absP, force, fric, Ia, Ib, Ic, Va, Vb, Vc, vel, elec = o["signals"]["values"].T
    t = o["time"]
    g = p.directLinearGenerator
    i2 = Ia ** 2 + Ib ** 2 + Ic ** 2
    assert np.allclose(np.c_[Va, Vb, Vc], g.Rload * np.c_[Ia, Ib, Ic])
    assert np.allclose(elec, -g.Rload * i2)
    gen = net.blocks["gen"]
    W = np.array([gen.magnetic_energy(x) for x in r["states"]])
    assert np.allclose(W, 0.5 * g.Ls * i2)
    # mechanical in = electrical + winding + friction + stored magnetic energy
    E_in = trapezoid(absP, t)
    resid = E_in - trapezoid(elec, t) - trapezoid(g.Rs * i2, t) - trapezoid(-g.Bfric * vel ** 2, t) - (W[-1] - W[0])
    assert abs(resid) < 1e-5 * E_in
    # linear-damper limit (k v Ls << R): F = -(k^2 lambda_fd^2/(Rs - Rload) - Bfric) v
    k = np.pi / g.tau_p
    c_eq = k ** 2 * g.lambda_fd ** 2 / (g.Rs - g.Rload) - g.Bfric
    m = t > 6
    c_fit = -np.sum(force[m] * vel[m]) / np.sum(vel[m] ** 2)
    assert c_fit == pytest.approx(c_eq, rel=2e-3)


def test_electric_generator_ec_steady_state():
    p = setup_ptosim([_ps("electricGen", Ra=1.0, La=0.1, Ke=1.0, Jem=2.0, bShaft=0.1)])[0]
    net = PTOSimDiagram(_PTO())
    net.add("gen", ElectricGeneratorEC(p))
    net.connect(-200.0, "gen.Tload")        # driving torque 200 N m (Tload = -motor torque)
    net.connect(3.0, "gen.Rload")
    net.add("zero", Constant(0.0))
    net.connect("zero.y", "pto.force")
    run_prescribed(net, lambda t: 0.0, lambda t: 0.0, 120.0, 0.01)
    torqueEM, n, I, V = net.ptosim_outputs()[0]["signals"]["values"][-1]
    w = 200.0 / (1.0 ** 2 / (1.0 + 3.0) + 0.1)          # Ke I - b w - Tload = 0, I = -Ke w/(Ra+Rload)
    assert n == pytest.approx(w * 60 / (2 * np.pi), rel=1e-6)
    assert I == pytest.approx(-w / 4.0, rel=1e-6) and V == pytest.approx(3.0 * I) and torqueEM == pytest.approx(I)


def test_simple_direct_drive_pto():
    p = setup_ptosim([_ps("simpleDDPTO", torqueConstant=7.186, gearRatio=100, drivetrainInertia=2,
                          drivetrainFriction=1, windingResistance=0.483, windingInductance=5.223e-3)])[0]
    net = PTOSimDiagram(_PTO())
    dd = net.add("dd", SimpleDirectDrivePTO(p))
    net.connect(-1e5, "dd.Control Force")
    a = 0.3
    from wecsim.ptosim.signals import BusSelector
    net.add("sel", BusSelector("velocity", 3))
    net.connect("pto.response", "sel.bus")
    net.connect("sel.y", "dd.Velocity")
    net.connect("dd.Force", "pto.force")
    r = run_prescribed(net, lambda t: 0.5 * a * t ** 2, lambda t: a * t, 0.2, 1e-3)
    o = dict(zip(["velocity", "absPower", "force", "inertiaForce", "fricForce", "genForce", "current",
                  "voltage", "I2RLosses", "elecPower"], net.ptosim_outputs()[0]["signals"]["values"].T))
    t = r["time"]
    tau = 5.223e-3 / 0.483
    assert np.allclose(o["genForce"], -1e3 * (1 - np.exp(-t / tau)), rtol=0, atol=1e-3 * 1e3)
    assert np.allclose(o["inertiaForce"][1:], -2 * 100 * a, rtol=1e-9)        # -J d(N v)/dt
    assert np.allclose(o["absPower"], o["velocity"] * (o["inertiaForce"] + o["fricForce"] + o["genForce"]))
    assert np.allclose(o["elecPower"], o["genForce"] * o["velocity"] + 0.483 * o["current"] ** 2)
    assert np.allclose(r["force"], 100 * o["force"])
    assert dd.tau == pytest.approx(tau)


# ---------------------------------------------------------------------------------- hydraulic
def test_check_valve_law_and_rectification():
    f = _valve_fields()
    p = setup_ptosim([_ps("checkValve", **f)])[0]
    cv = CheckValve(p)
    assert cv.output(0, None, None, {"DeltaP": 0.0})["Qcv"] == 0.0
    q_fwd = cv.output(0, None, None, {"DeltaP": 2e6})["Qcv"]
    assert q_fwd == pytest.approx(f["Cd"] * f["Amax"] * np.sqrt(2 * 2e6 / f["rho"]), rel=1e-3)
    # reverse pressure closes the valve to ~Amin (the PTO-Sim law never produces reverse flow)
    q_rev = cv.output(0, None, None, {"DeltaP": -2e6})["Qcv"]
    assert 0 <= q_rev < 1e-4 * q_fwd
    # area at pMin ~ 2 Amin by construction of k2
    assert valve_flow(f["pMin"] + 1e-9, **f) >= 0
    rcv = RectifyingCheckValve(_ps("rectCheckValve", **f))
    rng = np.random.default_rng(1)
    for _ in range(50):
        pa, pb, pc, pd = rng.uniform(0, 3e7, 4)
        y = rcv.output(0, None, None, dict(PA=pa, PB=pb, PC=pc, PD=pd))
        assert y["QA"] + y["QB"] + y["QC"] + y["QD"] == pytest.approx(0, abs=1e-12)
        assert y["QC"] >= 0 and y["QD"] <= 0             # HP side only receives, LP side only supplies
    # compressed chamber A (pA > pC > pD) discharges to C, chamber B (pB < pD) is refilled from D
    y = rcv.output(0, None, None, dict(PA=2.5e7, PB=0.5e7, PC=2.0e7, PD=1.0e7))
    assert y["QA"] < 0 and y["QB"] > 0 and y["QC"] == pytest.approx(-y["QA"], rel=1e-3)


def test_accumulator_isentropic_law_and_hold():
    p = setup_ptosim([_ps("hydraulicAcc", vI0=8.5, pIprecharge=1.9e7)])[0]
    net = PTOSimDiagram(_PTO())
    acc = net.add("acc", GasChargedAccumulator(p))
    net.add("q", Constant(0.0))
    from wecsim.ptosim.signals import Fcn
    net.add("flow", Fcn(lambda x: 0.05 if x < 20.0 else 0.0))   # 1 m^3 in, then hold
    net.add("time", Fcn(lambda b: b["position"][2]))
    net.connect("pto.response", "time.u1")
    net.connect("time.y", "flow.u1")
    net.connect("flow.y", "acc.FlowRate")
    net.connect("q.y", "pto.force")
    run_prescribed(net, lambda t: t, lambda t: 1.0, 40.0, 0.01)
    pr, q = net.ptosim_outputs()[0]["signals"]["values"].T
    V = 0.05 * 20.0
    assert pr[-1] == pytest.approx(1.9e7 * (8.5 / (8.5 - V)) ** 1.4, rel=1e-9)   # forward Euler, exact here
    assert np.ptp(pr[-1000:]) == 0                                               # steady state when Q = 0
    assert acc.gas_energy(V) == pytest.approx(trapezoid(acc.pressure(np.linspace(0, V, 20001)),
                                                        np.linspace(0, V, 20001)), rel=1e-6)


def test_piston_closed_chambers_isothermal_bulk_law():
    p = setup_ptosim([_ps("hydraulicCyl", xi_piston=35, Ap_A=0.0378, Ap_B=0.03, bulkModulus=1.86e9,
                          pistonStroke=70, pAi=1e7, pBi=1e7)])[0]
    net = PTOSimDiagram(_PTO())
    net.add("pis", CompressibleFluidPiston(p))
    net.connect(0.0, "pis.QA")
    net.connect(0.0, "pis.QB")
    net.connect("pto.response", "pis.Response")
    net.connect("pis.ForcePTO", "pto.force")
    X = 0.05
    r = run_prescribed(net, lambda t: X * np.sin(t), lambda t: X * np.cos(t), np.pi / 2, 1e-4)
    pA, F, pB = net.ptosim_outputs()[0]["signals"]["values"][-1]
    # dp/dt = beta Ap v / V  ->  p = p0 + beta ln(V0/V)
    assert pA == pytest.approx(1e7 + 1.86e9 * np.log(35 / (35 - X)), rel=1e-4)
    assert pB == pytest.approx(1e7 + 1.86e9 * np.log(35 / (35 + X)), rel=1e-4)
    assert F == pytest.approx(pB * 0.03 - pA * 0.0378)
    assert r["force"][-2] == pytest.approx(net.ptosim_outputs()[0]["signals"]["values"][-2, 1])


def test_hydraulic_motor_models():
    tab = HydraulicMotor(_hydraulic_set()[4])
    y = tab.output(0, None, None, dict(Displ=1.0, DeltaP=1e7, ShaftSpeed=1000.0))
    D = 120 / (1e6 * 2 * np.pi)
    assert y["Torque"] == pytest.approx(D * 1e7 * 0.85)
    assert y["FlowRate"] == pytest.approx(D * 1000 * 2 * np.pi / 60 / 0.9)
    ana = HydraulicMotor(_ps("hydraulicMotor", effModel=1, displacement=120, wNominal=1500, deltaPNominal=1e7,
                             visNominal=3e-5, densityNominal=850, effVolNom=0.95, torqueNoLoad=5,
                             torqueVsPressure=1e-6, rho=850, viscosity=3e-5))
    y = ana.output(0, None, None, dict(Displ=1.0, DeltaP=1e7, ShaftSpeed=1500.0))
    q_ideal = 120 * 1500 / (1e6 * 60)
    # at nominal conditions the leakage is (1/eta_v - 1) * the ideal flow
    assert y["FlowRate"] == pytest.approx(q_ideal / 0.95, rel=1e-12)
    assert y["Torque"] == pytest.approx(D * 1e7 - (5 + 1e-6 * 1e7) * np.tanh(4 / 0.01), rel=1e-12)


def test_hydraulic_chain_energy_bookkeeping():
    """RM3_cHydraulic_PTO chain with a prescribed piston stroke: energy in = losses + storage."""
    ps = _hydraulic_set()
    net = hydraulic_diagram(_PTO(), *ps, shaft_speed_ref=1000.0, P=0.001, I=0.001)
    A, w, dt = 0.6, 2 * np.pi / 8, 0.005
    r = run_prescribed(net, lambda t: A * np.sin(w * t), lambda t: A * w * np.cos(w * t), 80.0, dt)
    out = {o["name"]: o["signals"]["values"] for o in net.ptosim_outputs()}
    t = r["time"]
    x = A * np.sin(w * t)
    pA, F, pB = out["piston"].T
    pC, qhp = out["accHP"].T
    pD, qlp = out["accLP"].T
    n, Tm, dP, Qm = out["motor"].T
    Te, ng, I, V = out["gen"].T
    lsum = lambda y: float(np.sum(y[:-1]) * dt)  # noqa: E731
    W = -float(np.sum(F[:-1] * np.diff(x)))
    vf = {k: ps[1].param("rectifyingCheckValve", k) for k in ("Cd", "Amax", "Amin", "pMax", "pMin", "rho", "k1", "k2")}
    dps = np.array([pA - pC, pB - pC, pD - pB, pD - pA])
    E_valves = lsum(np.sum(valve_flow(dps, **vf) * dps, axis=0))
    hp, lp = net.blocks["accHP"], net.blocks["accLP"]
    Vh, Vl = lsum(qhp), lsum(qlp)
    VA, VB = 0.0378 * (35 - x), 0.0378 * (x + 35)
    Ech = (VA * pA ** 2 + VB * pB ** 2) / (2 * 1.86e9)
    E_store = hp.gas_energy(Vh) + lp.gas_energy(Vl) + Ech[-1] - Ech[0]
    E_motor = lsum(Qm * dP)
    assert W > 0
    assert abs(W - E_valves - E_store - E_motor) < 0.03 * W
    # generator: shaft power = d(KE) + friction + d(L I^2/2) + Ra I^2 + V I
    wg = ng * 2 * np.pi / 60
    E_shaft = lsum(Tm * n * 2 * np.pi / 60)
    rhs = 0.4 * (wg[-1] ** 2 - wg[0] ** 2) + lsum(0.8 * wg ** 2) + 0.4 * (I[-1] ** 2 - I[0] ** 2) \
        + lsum(0.8 * I ** 2) + lsum(V * I)
    assert abs(E_shaft - rhs) < 2e-3 * abs(E_shaft)
    # PID holds the shaft at 1000 rpm, the HP accumulator is charged above the LP one
    assert np.mean(ng[t > 60]) == pytest.approx(1000.0, rel=0.02)
    assert pC[-1] > pD[-1]
    # rectification: HP accumulator only fed (QC >= 0), the motor flows HP -> LP
    assert np.all(out["rcv"][:, 2] >= 0) and np.all(out["rcv"][:, 3] <= 0) and np.all(Qm[t > 5] > 0)


# ---------------------------------------------------------------------------------- motion
@pytest.mark.parametrize("cls,typ,fields,sign", [
    (RotaryToLinearAdjustableRod, "adjustableRod", dict(crank=3, offset=1.3, rodInit=5), +1),
    (RotaryToLinearCrank, "linCrank", dict(crank=3, offset=1.3, rodLength=5), -1),
])
def test_rotary_to_linear_kinematics(cls, typ, fields, sign):
    blk = cls(_ps(typ, **fields))
    x0, _, _ = blk.kinematics(0.0, 0.0)
    assert x0 == pytest.approx(0.0, abs=1e-12)                 # zero stroke at q = 0
    for th in np.linspace(-0.5, 0.5, 7):
        x, v, T_F = blk.kinematics(th, 0.7)
        h = 1e-6
        dxdth = (blk.kinematics(th + h, 0)[0] - blk.kinematics(th - h, 0)[0]) / (2 * h)
        assert v == pytest.approx(0.7 * dxdth, rel=1e-6)
        # adjustable rod: T = F dl/dq (power conserving); crank (library as is): T = -F dx/dq
        assert T_F == pytest.approx(sign * dxdth, rel=1e-6)


# ---------------------------------------------------------------------------------- diagram
def test_diagram_wiring_errors_and_delay_timing():
    net = PTOSimDiagram(_PTO())
    net.add("a", Sum("+-"))
    net.add("b", Gain(2.0))
    net.connect("a.y", "b.u")
    net.connect("b.y", "a.u1")
    net.connect(1.0, "a.u2")
    net.connect("b.y", "pto.force")
    with pytest.raises(ValueError, match="algebraic loop"):
        net._schedule()
    with pytest.raises(ValueError):
        net.connect("b.nope", "a.u1")
    # a Delay breaks the loop; y(k) = u(k-1) with discrete Simulink timing
    net = PTOSimDiagram(_PTO())
    from wecsim.ptosim.signals import BusSelector
    net.add("sel", BusSelector("position", 3))
    net.add("d", UnitDelay(-1.0))
    net.connect("pto.response", "sel.bus")
    net.connect("sel.y", "d.u")
    net.connect("d.y", "pto.force")
    r = run_prescribed(net, lambda t: t, lambda t: 1.0, 1.0, 0.1)
    assert r["force"][0] == -1.0
    assert np.allclose(r["force"][1:], r["time"][:-1])
    net2 = PTOSimDiagram(_PTO())
    net2.add("g", Gain(1.0))
    net2.connect("g.y", "pto.force")
    with pytest.raises(ValueError, match="not connected"):
        net2._schedule()
