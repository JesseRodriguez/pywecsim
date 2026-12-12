"""A small Simulink-like signal-flow engine that turns PTO-Sim blocks into a solver plugin.

WEC-Sim's PTO-Sim models are Simulink diagrams: library blocks (``WECSim_Lib_PTOSim.slx``) wired
together inside a user subsystem whose input is the ``Response`` bus of an *Actuation Force*
(translational) or *Actuation Torque* (rotational) PTO block and whose output is fed back into
that PTO as the actuation force/torque. :class:`PTOSimDiagram` reproduces this::

    net = PTOSimDiagram(pto)                       # the 'Translational PTO Actuation Force' pto
    gen = net.add("gen", DirectDriveLinearGenerator(ptoSim[0]))
    net.connect("pto.response", "gen.Response")
    net.connect("gen.Force", "pto.force")
    output = wecSim(simu, waves, body, constraint, [pto], plugins=[net])
    output.ptoSim[0].elecPower

Blocks (:class:`Block`) declare named input/output ports, which inputs have *direct
feedthrough*, and their states:

* continuous states (Simulink ``Integrator``/``Transfer Fcn``) are allocated in the solver's
  state vector (``ForcePlugin.n_states``) and integrated with the multibody states;
* discrete states (``Discrete-Time Integrator`` (Forward Euler), discrete PID, ``Delay``,
  ``Discrete Derivative``) run at the fundamental step ``simu.dt`` -- the inherited sample time
  (-1) of those library blocks resolves to the base rate in WEC-Sim's fixed-step models. Simulink
  semantics are kept: at a major step ``t_k`` the outputs use ``x_d(k)``, then
  ``x_d(k+1) = f(x_d(k), u(k))`` is computed; the outputs stay based on ``x_d(k)`` during the
  minor (RK stage) evaluations of ``[t_k, t_k+1)``.

Every block whose ``ptosim`` attribute is a :class:`~wecsim.ptosim.ptoSimClass` logs its
``ptoSim<i>_out`` signals (``io.response.PTOSIM_SIGNALS[typeNum]``) at every major step;
:meth:`PTOSimDiagram.ptosim_outputs` returns them in WEC-Sim's raw ``ptosimOutput`` layout and
``wecsim.run.wecSim`` puts them into ``output.ptoSim`` (sorted by ``ptoSim.number``).

Response bus: ``{'position', 'velocity', 'acceleration'}`` 6-vectors with the joint coordinate in
index 3 (translational, 0-based 2) or 5 (rotational, 0-based 4) -- exactly what the WEC-Sim PTO
actuation blocks output (the Simscape joint coordinate ``q`` without sign change). The
acceleration entry is not available inside a force evaluation and is set to 0 (no PTO-Sim block
uses it).
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np

from ..core.solver import ForcePlugin

__all__ = ["Block", "PTOSimDiagram", "response_bus", "run_prescribed"]


class Block:
    """Base class of a signal-flow block.

    Subclasses set ``inputs``/``outputs`` (port names), ``feedthrough`` (input ports the outputs
    depend on directly; ``None`` = all), ``n_cont``/``n_disc`` and implement :meth:`output`
    (+ :meth:`deriv` / :meth:`update` / :meth:`log` as needed). ``u``/``y`` are dicts by port.
    """

    inputs: tuple = ()
    outputs: tuple = ()
    feedthrough: tuple | None = None
    n_cont: int = 0
    n_disc: int = 0
    ptosim = None          # ptoSimClass instance -> logged as output.ptoSim(number)

    def init_cont(self):
        return np.zeros(self.n_cont)

    def init_disc(self):
        return np.zeros(self.n_disc)

    def output(self, t, xc, xd, u) -> dict:
        return {}

    def deriv(self, t, xc, xd, u, y):
        return np.zeros(self.n_cont)

    def update(self, t, xc, xd, u, y, dt):
        """Discrete-state update ``x_d(k+1)`` at a major step (default: unchanged)."""
        return xd

    def major_hook(self, t, xc, xd, u, y):
        """Immediate bookkeeping at a major step (e.g. the continuous ``Derivative`` memory)."""

    def log(self, t, xc, xd, u, y):
        """Logged ``ptoSim<i>_out`` row (PTOSIM_SIGNALS order) or None."""
        return None

    def reset(self, dt: float):
        """Called by the diagram before a run (``dt`` = fundamental/discrete sample time)."""
        self.dt = dt

    def ft_ports(self):
        return self.inputs if self.feedthrough is None else self.feedthrough


def response_bus(q: float, qd: float, rotational: bool, qdd: float = 0.0) -> dict:
    """WEC-Sim PTO ``Response`` bus with the joint coordinate in index 3 (or 5 if rotational)."""
    k = 4 if rotational else 2
    pos, vel, acc = np.zeros(6), np.zeros(6), np.zeros(6)
    pos[k], vel[k], acc[k] = q, qd, qdd
    return {"position": pos, "velocity": vel, "acceleration": acc}


class PTOSimDiagram(ForcePlugin):
    """Signal-flow diagram of PTO-Sim blocks driving the actuation input of one PTO.

    Special node ``'pto'``: output port ``response`` (Response bus of the PTO) and input port
    ``force`` (actuation force [N] / torque [N m] on the PTO joint). Ports are addressed as
    ``"block.port"``; :meth:`connect` also accepts a number (constant input).
    """

    def __init__(self, pto, name: str = "PTO-Sim"):
        self.pto = pto
        self.name = name
        self.blocks: dict[str, Block] = {}
        self.links: dict[tuple, object] = {}     # (blk, inport) -> (blk, outport) | constant
        self.log_time: list = []
        self.logs: dict[str, list] = defaultdict(list)
        self.signals: dict[str, list] = defaultdict(list)   # extra probes (see probe())
        self._probes: dict[str, tuple] = {}
        self._order = None

    # ---------------------------------------------------------------- construction
    def add(self, name: str, block: Block) -> Block:
        if name in self.blocks or name == "pto":
            raise ValueError(f"duplicate block name {name!r}")
        self.blocks[name] = block
        self._order = None
        return block

    @staticmethod
    def _split(ref):
        b, _, p = ref.partition(".")
        if not p:
            raise ValueError(f"port reference must be 'block.port', got {ref!r}")
        return b, p

    def connect(self, src, dst: str):
        """Wire ``src`` ('blk.port' or a constant) to the input ``dst`` ('blk.port')."""
        db, dp = self._split(dst)
        if db != "pto" and dp not in self.blocks[db].inputs:
            raise ValueError(f"{db} has no input {dp!r} (inputs: {self.blocks[db].inputs})")
        if isinstance(src, str):
            sb, sp = self._split(src)
            if sb != "pto" and sp not in self.blocks[sb].outputs:
                raise ValueError(f"{sb} has no output {sp!r} (outputs: {self.blocks[sb].outputs})")
            self.links[(db, dp)] = (sb, sp)
        else:
            self.links[(db, dp)] = ("#const", src)
        self._order = None
        return self

    def probe(self, label: str, src: str):
        """Log an internal signal ``src`` ('blk.port') at every major step in ``self.signals``."""
        self._probes[label] = self._split(src)

    # ---------------------------------------------------------------- scheduling
    def _schedule(self):
        for (db, dp), src in self.links.items():
            if src[0] not in ("pto", "#const") and src[0] not in self.blocks:
                raise ValueError(f"unknown block {src[0]!r}")
        for name, b in self.blocks.items():
            for p in b.inputs:
                if (name, p) not in self.links:
                    raise ValueError(f"input {name}.{p} is not connected")
        if ("pto", "force") not in self.links:
            raise ValueError("nothing is connected to pto.force")
        deps = {n: set() for n in self.blocks}
        for n, b in self.blocks.items():
            for p in b.ft_ports():
                s = self.links[(n, p)][0]
                if s in self.blocks:
                    deps[n].add(s)
        order, done, active = [], set(), set()

        def visit(n):
            if n in done:
                return
            if n in active:
                raise ValueError(f"algebraic loop through block {n!r}")
            active.add(n)
            for d in sorted(deps[n]):
                visit(d)
            active.discard(n)
            done.add(n)
            order.append(n)

        for n in self.blocks:
            visit(n)
        self._order = order

    # ---------------------------------------------------------------- solver plugin API
    def setup(self, model):
        if self._order is None:
            self._schedule()
        self.dt = float(model.simu.dt)
        self.dtOut = float(getattr(model.simu, "dtOut", None) or model.simu.dt)
        self.startTime = float(model.simu.startTime)
        self._tree = None
        for j, (_, o) in enumerate(model.joint_owner):
            if o is self.pto:
                self._tree = j
        if self._tree is None:
            raise NotImplementedError("PTO-Sim: the PTO must be a tree joint (not loop-closing)")
        jt = model.mbs.joints[self._tree]
        if jt.nu != 1:
            raise ValueError("PTO-Sim needs a 1-DOF translational/rotational PTO")
        self._joint = jt
        self._rot = model.joint_kind[self._tree] in ("rotational", "revolute")
        # continuous-state slices
        self._cslice, n = {}, 0
        for name in self._order:
            nc = self.blocks[name].n_cont
            self._cslice[name] = slice(n, n + nc)
            n += nc
        self.n_states = n
        for b in self.blocks.values():
            b.reset(self.dt)
        self._xd = {name: np.array(self.blocks[name].init_disc(), float) for name in self._order}
        self._pending = None
        self._cache = (None, None)
        self.log_time.clear()
        self.logs.clear()
        self.signals.clear()
        # number the ptoSim objects like initializeWecSim (ptoSim(ii).number = ii) if unset
        for b in self.blocks.values():
            if b.ptosim is not None and getattr(b.ptosim, "number", None) is None:
                raise ValueError("ptoSim.number is not set (use wecsim.ptosim.setup_ptosim(ptoSim))")

    # the solver reads n_states *before* setup(); make it available on construction as well
    @property
    def n_states(self):
        if self._order is None:
            self._schedule()
        return sum(self.blocks[n].n_cont for n in self._order)

    @n_states.setter
    def n_states(self, v):
        pass

    def initial_states(self, model):
        if self._order is None:
            self._schedule()
        parts = [np.asarray(self.blocks[n].init_cont(), float) for n in self._order]
        return np.concatenate(parts) if parts else np.zeros(0)

    def _response(self, model, ctx):
        q, u = model._split(ctx.x)
        return response_bus(float(q[self._joint.q_slice][0]), float(u[self._joint.u_slice][0]), self._rot)

    def _value(self, src, Y, resp):
        b, p = src
        if b == "#const":
            return p
        if b == "pto":
            if p != "response":
                raise ValueError(f"pto has no output {p!r}")
            return resp
        return Y[b][p]

    def evaluate(self, t, xc_all, resp):
        """All block outputs and inputs at time ``t`` (discrete states held)."""
        Y, U = {}, {}
        for name in self._order:
            b = self.blocks[name]
            u = {p: self._value(self.links[(name, p)], Y, resp) for p in b.ft_ports()}
            Y[name] = b.output(t, xc_all[self._cslice[name]], self._xd[name], u)
        for name in self._order:
            b = self.blocks[name]
            U[name] = {p: self._value(self.links[(name, p)], Y, resp) for p in b.inputs}
        force = self._value(self.links[("pto", "force")], Y, resp)
        return Y, U, float(np.asarray(force, float).ravel()[0])

    def _eval_ctx(self, model, ctx):
        if self._cache[0] is ctx:
            return self._cache[1]
        res = self.evaluate(ctx.t, ctx.plugin_states(self), self._response(model, ctx))
        self._cache = (ctx, res)
        return res

    def forces(self, model, ctx):
        _, _, f = self._eval_ctx(model, ctx)
        yield (self.pto, "joint", np.array([f]))

    def state_derivative(self, model, ctx, xs):
        Y, U, _ = self._eval_ctx(model, ctx)
        out = np.zeros(xs.size)
        for name in self._order:
            sl = self._cslice[name]
            if sl.stop > sl.start:
                out[sl] = self.blocks[name].deriv(ctx.t, xs[sl], self._xd[name], U[name], Y[name])
        return out

    def major_update(self, model, ctx):
        if self._pending is not None:           # x_d(k) computed at the previous major step
            self._xd = self._pending
        xc = ctx.plugin_states(self)
        Y, U, f = self.evaluate(ctx.t, xc, self._response(model, ctx))
        self._cache = (None, None)
        self.log_time.append(ctx.t)
        for name in self._order:
            b = self.blocks[name]
            row = b.log(ctx.t, xc[self._cslice[name]], self._xd[name], U[name], Y[name])
            if row is not None:
                self.logs[name].append(np.asarray(row, float))
        for label, (b, p) in self._probes.items():
            self.signals[label].append(np.asarray(self._value((b, p), Y, None), float)
                                       if b != "pto" else f)
        self.signals["force"].append(f)
        pending = {}
        for name in self._order:
            b = self.blocks[name]
            sl = self._cslice[name]
            pending[name] = np.array(b.update(ctx.t, xc[sl], self._xd[name], U[name], Y[name], self.dt), float)
            b.major_hook(ctx.t, xc[sl], self._xd[name], U[name], Y[name])
        self._pending = pending

    # ---------------------------------------------------------------- outputs
    def _decimation(self):
        return max(1, int(round(self.dtOut / self.dt)))

    def ptosim_outputs(self) -> list[dict]:
        """``ptoSim<i>_out`` structs (raw Simulink layout) of every logged block, at ``dtOut``."""
        dec = self._decimation()
        t = np.asarray(self.log_time)[::dec]
        out = []
        for name in self._order:
            b = self.blocks[name]
            if b.ptosim is None or name not in self.logs:
                continue
            vals = np.vstack(self.logs[name])[::dec]
            out.append({"name": name, "number": b.ptosim.number, "typeNum": b.ptosim.typeNum,
                        "time": t, "signals": {"values": vals}})
        return out

    def signal(self, label):
        """Probe / force history at every major step (``self.log_time``)."""
        return np.asarray(self.signals[label])


def run_prescribed(net: PTOSimDiagram, q, qd, t_end: float, dt: float, rotational: bool = False,
                   t0: float = 0.0, dtOut: float | None = None):
    """Run a diagram stand-alone with a prescribed PTO motion ``q(t)``, ``qd(t)`` (no hydrodynamics).

    Same major/minor step semantics as the solver (``major_update`` then classic RK4 for the
    continuous states). Returns ``dict(time, force, states)`` at every major step; the block logs
    are in ``net.logs`` / ``net.ptosim_outputs()``. Used for validation and unit tests.
    """
    class _Simu:
        pass

    simu = _Simu()
    simu.dt, simu.dtOut, simu.startTime = dt, dtOut or dt, t0
    net._schedule()
    net.dt, net.dtOut, net.startTime = dt, simu.dtOut, t0
    net._rot = rotational
    net._cslice, n = {}, 0
    for name in net._order:
        nc = net.blocks[name].n_cont
        net._cslice[name] = slice(n, n + nc)
        n += nc
    for b in net.blocks.values():
        b.reset(dt)
    net._xd = {name: np.array(net.blocks[name].init_disc(), float) for name in net._order}
    net._pending = None
    net._cache = (None, None)
    net.log_time.clear()
    net.logs.clear()
    net.signals.clear()
    x = np.concatenate([np.asarray(net.blocks[nm].init_cont(), float) for nm in net._order] or [np.zeros(0)])
    nsteps = int(round((t_end - t0) / dt))
    T, F, X = [], [], []

    class _Ctx:
        def __init__(self, t, xs):
            self.t, self.xs = t, xs

        def plugin_states(self, _):
            return self.xs

    def resp(t):
        return response_bus(float(q(t)), float(qd(t)), rotational)

    def f(t, xs):
        Y, U, _ = net.evaluate(t, xs, resp(t))
        out = np.zeros(xs.size)
        for name in net._order:
            sl = net._cslice[name]
            if sl.stop > sl.start:
                out[sl] = net.blocks[name].deriv(t, xs[sl], net._xd[name], U[name], Y[name])
        return out

    # replace the solver-facing response with the prescribed one during major updates
    orig = net._response
    net._response = lambda model, ctx: resp(ctx.t)
    try:
        for i in range(nsteps + 1):
            t = t0 + i * dt
            net.major_update(None, _Ctx(t, x))
            T.append(t)
            F.append(net.signals["force"][-1])
            X.append(x.copy())
            if i == nsteps:
                break
            k1 = f(t, x)
            k2 = f(t + dt / 2, x + dt / 2 * k1)
            k3 = f(t + dt / 2, x + dt / 2 * k2)
            k4 = f(t + dt, x + dt * k3)
            x = x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    finally:
        net._response = orig
    return {"time": np.asarray(T), "force": np.asarray(F), "states": np.asarray(X)}
