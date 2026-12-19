"""Tendon PTO plugin (wecsim.pto.tendon): laws, friction/inertia identification, plugin kinematics."""
from types import SimpleNamespace

import numpy as np
import pytest

from wecsim.pto import (TableInverse, TendonPTOPlugin, carreau, damper_pair, endstop_force, friction_force,
                        identify_friction_inertia, power_law)


class _Ctx:
    """Minimal solver context: two bodies, kinematics and plugin states."""

    def __init__(self, r, v=None, w=None, R=None, s=None, t=0.0):
        n = len(r)
        self.kin = SimpleNamespace(r=[np.asarray(x, float) for x in r],
                                   v=[np.zeros(3) for _ in range(n)] if v is None else [np.asarray(x, float) for x in v],
                                   w=[np.zeros(3) for _ in range(n)] if w is None else [np.asarray(x, float) for x in w],
                                   R=[np.eye(3) for _ in range(n)] if R is None else R)
        self._s = s
        self.t = t

    def plugin_states(self, plugin):
        return np.zeros(plugin.n) if self._s is None else np.asarray(self._s, float)


def _model(cg_top=(0, 0, 0), cg_bot=(0, 0, -2.0), dt=0.01):
    bodies = [SimpleNamespace(centerGravity=np.array(cg_top, float)), SimpleNamespace(centerGravity=np.array(cg_bot, float))]
    return SimpleNamespace(bodies=bodies, simu=SimpleNamespace(dt=dt))


def _plugin(**kw):
    fair = [[0.3, 0, -0.1]]
    pad = [[0.3, 0, -1.8]]
    args = dict(F0=[100.0], k=[1000.0], k_t=4e4, dampers=[damper_pair("linear", c=500.0)])
    args.update(kw)
    return TendonPTOPlugin(fair, pad, **args)


def test_laws_and_inverse():
    v = np.linspace(-0.3, 0.3, 61)
    for law in (lambda x: carreau(x, 1200, 0.03, 0.5), lambda x: power_law(x, 360, 0.7)):
        inv = TableInverse(law)
        assert np.allclose(inv(law(v)), v, atol=2e-5)
    F, inv = damper_pair("power", C=360.0, n=0.7)
    assert np.allclose(inv(F(v)), v, atol=1e-12)
    # damper + regularised Coulomb + viscous friction is still invertible
    law = lambda x: carreau(x, 1200, 0.03, 0.5) + friction_force(x, Fc=4.0, c_v=10.0, v_eps=0.002)  # noqa: E731
    inv = TableInverse(law, vsmall=0.05)
    assert np.allclose(inv(law(v)), v, atol=5e-5)
    assert endstop_force(0.06, 2e4, 0.05) == pytest.approx(200.0)
    assert endstop_force(-0.06, 2e4, 0.05) == pytest.approx(-200.0)
    assert endstop_force(0.01, 2e4, 0.05) == 0.0


def test_identify_friction_inertia_recovers_synthetic_parameters():
    rng = np.random.default_rng(0)
    t = np.arange(0, 400, 0.01)
    v = 0.05 * np.sin(2 * np.pi * 0.6 * t) + 0.02 * np.sin(2 * np.pi * 1.1 * t + 1.0)
    a = np.gradient(v, t)
    res = -3.0 + 1.5 * a + 20.0 * v + 4.0 * np.tanh(v / 0.005) + rng.normal(0, 0.5, t.size)
    fit = identify_friction_inertia(res, v, a)
    assert fit["v_eps"] == 0.005
    assert fit["offset"] == pytest.approx(-3.0, abs=0.05)
    assert fit["m"] == pytest.approx(1.5, rel=0.05)
    assert fit["c_v"] == pytest.approx(20.0, rel=0.05)
    assert fit["Fc"] == pytest.approx(4.0, rel=0.03)
    assert fit["rms"] == pytest.approx(0.5, rel=0.05)
    assert fit["explained"] > 0.9


def test_plugin_static_equilibrium_and_outputs():
    p = _plugin()
    m = _model()
    p.setup(m)
    ctx = _Ctx([[0, 0, 0], [0, 0, -2.0]])
    W, T, s, sdot, d = p._eval(m, ctx)
    assert T[0] == pytest.approx(100.0)
    assert sdot[0] == pytest.approx(0.0, abs=1e-12)
    # still-water wrench: the tendon pulls the top body down and the bottom body up
    assert W[0, 2] == pytest.approx(-100.0) and W[1, 2] == pytest.approx(100.0)
    assert np.allclose(W[0], p.static_tendon_wrench[0]) and np.allclose(W[1], p.static_tendon_wrench[1])
    out = p.outputs(m, ctx)
    assert set(out) >= {"body1_tendonTension", "body1_ptoPayout", "body1_frictionForce", "body1_inertiaForce"}


def test_plugin_payout_rate_with_and_without_friction():
    m = _model()
    ctx = _Ctx([[0, 0, 0.002], [0, 0, -2.0]])        # top body lifted 2 mm: tendon +80 N
    base = _plugin()
    base.setup(m)
    sd0 = base._eval(m, ctx)[3][0]
    assert sd0 == pytest.approx(80.0 / 500.0)
    fr = _plugin(friction=dict(Fc=10.0, c_v=0.0, v_eps=1e-4))
    fr.setup(m)
    sd1 = fr._eval(m, ctx)[3][0]
    assert sd1 == pytest.approx(70.0 / 500.0, rel=1e-3)   # Coulomb force subtracts
    # below the Coulomb level the sheave barely moves
    ctx_small = _Ctx([[0, 0, 0.0002], [0, 0, -2.0]])     # +8 N < Fc
    assert abs(fr._eval(m, ctx_small)[3][0]) < 0.01 * 8.0 / 500.0


def test_plugin_inertia_uses_lagged_acceleration():
    m = _model()
    p = _plugin(inertia=0.5)
    p.setup(m)
    p.major_update(m, _Ctx([[0, 0, 0.0], [0, 0, -2.0]], t=0.0))
    p.major_update(m, _Ctx([[0, 0, 0.001], [0, 0, -2.0]], t=0.01))
    acc = (40.0 / 500.0 - 0.0) / 0.01
    assert p._acc[0] == pytest.approx(acc)
    sd = p._eval(m, _Ctx([[0, 0, 0.001], [0, 0, -2.0]]))[3][0]
    assert sd == pytest.approx((40.0 - 0.5 * acc) / 500.0)


def test_plugin_validation():
    with pytest.raises(ValueError):
        _plugin(friction=dict(Fc=-1.0))
    with pytest.raises(ValueError):
        _plugin(inertia=-1.0)
    with pytest.raises(ValueError):
        TendonPTOPlugin([[0, 0, 0]], [[0, 0, -1]], [1.0], [1.0], 1e4, [])


def test_inertia_warning_for_large_time_step():
    p = _plugin(inertia=50.0)
    with pytest.warns(UserWarning, match="inertia"):
        p.setup(_model(dt=0.05))


def _relax(p, m, n=400, dt=0.01, z=0.01):
    """March the payout state with forward Euler, a major update before every step; the top
    body is held 10 mm above its still-water position, so s relaxes to T = F0 + k s."""
    s = np.zeros(1)
    hist = []
    for i in range(n):
        ctx = _Ctx([[0, 0, z], [0, 0, -2.0]], s=s, t=i * dt)
        p.major_update(m, ctx)
        s = s + dt * p._eval(m, _Ctx([[0, 0, z], [0, 0, -2.0]], s=s, t=i * dt + 1e-9))[3]
        hist.append(s[0])
    return np.array(hist)


def test_implicit_inertia_is_stable_where_explicit_diverges():
    m = _model(dt=0.01)
    s_eq = 0.01 * 4e4 / (4e4 + 1000.0)              # k_t (z - s) = k s
    with pytest.warns(UserWarning, match="inertia"):
        ex = _plugin(inertia=30.0)                  # m / (c dt) = 6
        ex.setup(m)
    assert not np.all(np.abs(_relax(ex, m)) < 1.0)  # explicit lagged acceleration blows up
    im = _plugin(inertia=30.0, inertia_scheme="implicit")
    im.setup(m)
    h = _relax(im, m)
    assert np.all(np.isfinite(h)) and h[-1] == pytest.approx(s_eq, rel=1e-3)


def test_implicit_and_explicit_inertia_agree_for_small_mass():
    m = _model(dt=0.001)
    a = _plugin(inertia=0.05); a.setup(m)
    b = _plugin(inertia=0.05, inertia_scheme="implicit"); b.setup(m)
    ha, hb = _relax(a, m, n=300, dt=0.001), _relax(b, m, n=300, dt=0.001)
    assert np.max(np.abs(ha - hb)) < 1e-2 * np.max(np.abs(ha))     # both first order in dt
    with pytest.raises(ValueError):
        _plugin(inertia_scheme="rk4")


def _relax_rk4(p, m, dt, n=600, z=0.01):
    """Classical RK4 on the payout state with the body held (as the solver does), a major update
    at the start of every step."""
    s = np.zeros(1)
    f = lambda t, x: p._eval(m, _Ctx([[0, 0, z], [0, 0, -2.0]], s=x, t=t))[3]  # noqa: E731
    hist = []
    for i in range(n):
        t = i * dt
        p.major_update(m, _Ctx([[0, 0, z], [0, 0, -2.0]], s=s, t=t))
        k1 = f(t, s); k2 = f(t + dt / 2, s + dt / 2 * k1); k3 = f(t + dt / 2, s + dt / 2 * k2); k4 = f(t + dt, s + dt * k3)
        s = s + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        hist.append(s[0])
    return np.array(hist)


@pytest.mark.parametrize("c, mass, dt, stable", [
    (10.0, 10.0, 0.01, True),     # dt K/(c + m/dt) = 0.41
    (100.0, 1.0, 0.01, True),     # 2.05
    (10.0, 1.0, 0.01, False),     # 3.73 > 2.78: the explicit stiffness limit (a spurious step-frequency
                                  # oscillation that never decays), not an inertia problem
    # bracket the limit dt K/(c + m/dt) = 2.785 tightly (c chosen for x = 2.7 and x = 2.9, m = 1)
    (4.1e4 * 0.01 / 2.7 - 100.0, 1.0, 0.01, True),
    (4.1e4 * 0.01 / 2.9 - 100.0, 1.0, 0.01, False),
])
def test_implicit_inertia_stiffness_limit(c, mass, dt, stable):
    m = _model(dt=dt)
    p = _plugin(dampers=[damper_pair("linear", c=c)], inertia=mass, inertia_scheme="implicit")
    p.setup(m)
    h = _relax_rk4(p, m, dt, n=3000)
    s_eq = 0.01 * 4e4 / (4e4 + 1000.0)
    if stable:
        assert np.all(np.isfinite(h)) and h[-1] == pytest.approx(s_eq, rel=1e-3)
    else:
        assert not (np.all(np.isfinite(h)) and abs(h[-1] - s_eq) < 1e-3 * s_eq)


def test_implicit_inertia_single_update_per_step():
    m = _model(dt=0.01)
    p = _plugin(inertia=2.0, inertia_scheme="implicit")
    p.setup(m)
    ctx = _Ctx([[0, 0, 0.002], [0, 0, -2.0]], s=np.zeros(1), t=0.0)
    p.major_update(m, ctx)
    v0 = p._vcur.copy()
    # the first RK stage at the start of the step sees the same state and returns the same rate
    assert p._eval(m, _Ctx([[0, 0, 0.002], [0, 0, -2.0]], s=np.zeros(1), t=0.0 + 1e-12))[3] == pytest.approx(v0)
