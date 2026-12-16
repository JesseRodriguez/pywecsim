"""MoorDyn coupling (``MoorDynConnection`` + ``MoorDynCaller`` blocks) via the ``moordyn`` package.

What WEC-Sim does (mooringClass.callMoorDynLib / MoorDyn_matlab_FCN.m / WECSim_Lib_Moorings.slx):

* ONE MoorDyn instance for all moorings with ``moorDyn == 1`` (in mooring-number order), created from
  ``mooring(1).moorDynInputFile`` and initialised (``MoorDynInit``, incl. dynamic-relaxation ICs)
  with ``x = [mooring(i).orientation ...]`` (6 DOF per mooring) and ``xd = 0``.
* Each ``MoorDynConnection`` sends ``X = mooring.orientation + disp`` (disp measured relative to a
  frame fixed at the initial mooring location, i.e. X = absolute world position of the mooring
  reference point and its XYZ Euler angles) and ``XD = vel`` (world-frame) to the caller, which
  muxes them in mooring order.
* ``MoorDynCaller/MoorDyn/MoorDyn``: a *triggered subsystem* fired on either edge of a pulse
  generator (period ``2*simu.dt``, 50 % duty) i.e. every ``simu.dt`` starting at ``t0 + dt``
  (no trigger at t0). It calls ``MoorDynStep(X, XD, f, Time - dt, dt)`` — MoorDyn integrates
  [t-dt, t] extrapolating the coupled body from the *current* (end-of-interval) kinematics — and
  the output (initial value 0) is held between triggers: zero-order hold, ``F = 0`` on [t0, t0+dt).
* Forces are applied at the mooring reference point, world axes; outputs (``<root>.out``,
  ``<root>_Line<n>.out``) are written by MoorDyn next to the input file.

Python-only: with ``mooring.moorDynCurrent = True`` (any MoorDyn mooring) the simulation current
(``waves.currentProfile`` or ``waves.current``) is passed to MoorDyn's line drag: the input file is
copied to ``<input dir>/<moorDynCurrentDir>/`` together with a MoorDyn ``current_profile*.txt``
and the ``Currents`` option set (see :func:`wecsim.currents.write_moordyn_current`); MoorDyn's
outputs are then written into that folder. WEC-Sim never passes its current to MoorDyn.
"""
from __future__ import annotations

import os
import shutil
import tempfile

import numpy as np

from ..core.rotations import axis_angle_to_rotmat, euler_xyz_to_rotmat, rotmat_xyz_to_euler
from .base import MooringModel


def _import_moordyn():
    try:
        import moordyn  # noqa: F401
    except ImportError as e:  # pragma: no cover
        raise ImportError("MoorDyn coupling requires the 'moordyn' python package (pip install moordyn)") from e
    return moordyn


def _resolve_input(path, simu=None):
    if os.path.isabs(path) or simu is None:
        return os.path.abspath(path)
    base = getattr(simu, "caseDir", None) or os.getcwd()
    p = os.path.join(base, path)
    return os.path.abspath(p if os.path.exists(p) else path)


class MoorDynCoupler:
    """Owns the single MoorDyn instance shared by all MoorDyn moorings of a simulation."""

    def __init__(self, simu, input_file=None, zero_initial_force=True, verbosity="ERR"):
        self.simu = simu
        self.input_file = input_file
        self.moorings: list = []
        self.views: list = []
        self.zero_initial_force = zero_initial_force
        self.verbosity = verbosity
        self.instance = None
        self.n = 0
        self.dt = float(simu.dt)
        self.F = None
        self._pending: dict = {}
        self.t_last = None
        self.next_trigger = None
        self.finalized = False
        self.history_t: list = []
        self.history_F: list = []

    # ---- registration --------------------------------------------------------------------
    def register(self, mooring, view):
        self.moorings.append(mooring)
        self.views.append(view)
        return len(self.moorings) - 1

    # ---- lifecycle ------------------------------------------------------------------------
    def x0(self):
        return np.concatenate([np.asarray(m.orientation, float).ravel() for m in self.moorings])

    def init(self, t0):
        if self.instance is not None:
            return
        md = _import_moordyn()
        path = self.input_file or self.moorings[0].moorDynInputFile
        path = _resolve_input(path, self.simu)
        if not os.path.isfile(path):
            raise FileNotFoundError(f'The file "{path}" does not exist')
        patch = getattr(self.moorings[0], "moorDynPatch", None) if self.moorings else None
        if patch:  # pywecsim: seabed/friction/bathymetry/EI set from Python (moordyn_input.py)
            from .moordyn_input import apply_moordyn_patch
            path = apply_moordyn_patch(path, patch)
        path = self._apply_current(path, t0)
        self.path = path
        x = self.x0()
        self.n = x.size
        self.instance = md.Create(path)
        if self.verbosity is not None:
            try:
                lvl = getattr(md, "LEVEL_" + self.verbosity) if isinstance(self.verbosity, str) else self.verbosity
                md.SetVerbosity(self.instance, lvl)
            except Exception:  # pragma: no cover
                pass
        ndof = md.NCoupledDOF(self.instance)
        if ndof != self.n:
            md.Close(self.instance)
            self.instance = None
            raise ValueError(f"MoorDyn input file has {ndof} coupled DOFs but {len(self.moorings)} "
                             f"MoorDyn mooring(s) supply {self.n}")
        err = md.Init(self.instance, list(x), [0.0] * self.n)
        if err:
            raise RuntimeError(f"MoorDyn Init failed (error {err})")
        if self.zero_initial_force:
            self.F = np.zeros(self.n)  # triggered-subsystem output initial value
        else:  # non-WEC-Sim option: MoorDyn's post-Init coupled forces (dt=0 query; may be
            # stale after the stationary IC solver — prefer ICgenDynamic=1 with this option)
            self.F = np.asarray(md.Step(self.instance, list(x), [0.0] * self.n, t0, 0.0), float)
        self.t_last = t0
        self.next_trigger = t0 + self.dt
        self.history_t = [t0]
        self.history_F = [self.F.copy()]

    def _apply_current(self, path, t0):
        """If requested by a mooring (``moorDynCurrent``), write the current for MoorDyn and
        return the path of the modified input-file copy; otherwise return ``path``."""
        want = [m for m in self.moorings if getattr(m, "moorDynCurrent", False)]
        if not want:
            return path
        waves = next((v.waves for v in self.views if v.waves is not None), None)
        if waves is None:
            raise ValueError("mooring.moorDynCurrent needs the waves object (make_mooring_model(..., waves))")
        wl = waves if not isinstance(waves, (list, tuple)) else waves[0]
        from ..currents import CurrentProfile, active_current, write_moordyn_current
        cur = active_current(wl)
        prof = cur if isinstance(cur, CurrentProfile) else CurrentProfile.from_wecsim(cur)
        if prof.is_none:
            return path
        h = wl.waterDepth
        h = float(h) if h is not None and not isinstance(h, str) and np.isfinite(float(h)) else None
        if h is None:
            raise ValueError("passing a current to MoorDyn needs a finite waves.waterDepth")
        sub = getattr(want[0], "moorDynCurrentDir", None) or "pywecsim_current"
        out_dir = os.path.join(os.path.dirname(path), sub)
        t_end = float(getattr(self.simu, "endTime", 0.0) or 0.0)
        return write_moordyn_current(prof, path, out_dir, h, t_end=max(t_end, t0 + self.dt),
                                     rampTime=float(getattr(self.simu, "rampTime", 0.0) or 0.0), t0=t0)

    def update(self, idx, t, X, XD):
        """Collect per-mooring kinematics; when all moorings reported for time t, fire the
        trigger if a coupling instant (multiple of simu.dt) is reached."""
        self._pending[idx] = (t, np.asarray(X, float), np.asarray(XD, float))
        if len(self._pending) < len(self.moorings):
            return
        ts = [v[0] for v in self._pending.values()]
        if max(ts) - min(ts) > 1e-9 * max(1.0, abs(t)):
            return
        if t >= self.next_trigger - 1e-9 * self.dt:
            x = np.concatenate([self._pending[i][1] for i in range(len(self.moorings))])
            xd = np.concatenate([self._pending[i][2] for i in range(len(self.moorings))])
            dtc = t - self.t_last  # == simu.dt for fixed-step runs (CoupTime)
            md = _import_moordyn()
            self.F = np.asarray(md.Step(self.instance, list(x), list(xd), self.t_last, dtc), float)
            self.t_last = t
            self.next_trigger = t + self.dt
            self.history_t.append(t)
            self.history_F.append(self.F.copy())
        self._pending.clear()

    def force(self, idx):
        return self.F[6 * idx:6 * idx + 6]

    def close(self):
        if self.instance is not None and not self.finalized:
            md = _import_moordyn()
            md.Close(self.instance)
            self.finalized = True
            self.instance = None


class MoorDynModel(MooringModel):
    """Per-mooring view on a shared :class:`MoorDynCoupler`."""

    blockName = "MoorDynConnection"

    def __init__(self, mooring, simu, waves=None, coupler: MoorDynCoupler | None = None,
                 zero_initial_force=True):
        super().__init__(mooring, simu, waves)
        if coupler is None:
            coupler = MoorDynCoupler(simu, zero_initial_force=zero_initial_force)
        self.coupler = coupler
        self.idx = coupler.register(mooring, self)
        ang = float(mooring.initial.get("angle", 0.0))
        self._R0T = axis_angle_to_rotmat(mooring.initial["axis"], ang).T if ang != 0.0 else None

    def _X(self, pose):
        """``mooring.orientation + disp`` (sensor relative to the initial mooring frame)."""
        X = np.asarray(pose, float).copy()
        if self._R0T is not None:
            X[3:] = rotmat_xyz_to_euler(self._R0T @ euler_xyz_to_rotmat(*pose[3:]))
        return X

    def initialize(self, t0, pose0):
        self.coupler.init(t0)

    def force(self, t, pose, vel):
        return self.coupler.force(self.idx).copy()

    def major_update(self, t, pose, vel):
        self.coupler.update(self.idx, t, self._X(pose), vel)
        self._record(t, self._X(pose), vel, self.coupler.force(self.idx))

    def outputs(self):
        out = super().outputs()
        out["inputFile"] = getattr(self.coupler, "path", None)
        return out

    def finalize(self):
        self.coupler.close()


def read_moordyn_output(input_file, nLines=0, lineOffset=0):
    """``responseClass.loadMoorDyn``: read ``<root>.out`` and ``<root>_Line<n>.out``.
    Returns ``{'Lines': {col: array}, 'Line1': {...}, ...}``."""
    root = os.path.splitext(input_file)[0]

    def _read(fn):
        with open(fn) as f:
            header = f.readline().split()
            lines = [ln for ln in f if ln.strip()]
        # MoorDyn may write a units line ("(s) (N) ...") when WriteUnits=1
        if lines and lines[0].lstrip().startswith("("):
            lines = lines[1:]
        data = np.loadtxt(lines, ndmin=2) if lines else np.zeros((0, len(header)))
        return {h: data[:, i] for i, h in enumerate(header)}

    out = {"Lines": _read(root + ".out")}
    for il in range(1, nLines + 1):
        fn = f"{root}_Line{il + lineOffset}.out"
        if os.path.isfile(fn):
            out[f"Line{il}"] = _read(fn)
    return out


def moordyn_linear_stiffness(input_file, x0, h=None, workdir=None, settle_time=0.0, step_dt=1e-3):
    """Linearised 6N x 6N mooring stiffness from MoorDyn by central finite differences of the
    *static equilibrium* coupled forces: each perturbed state is a fresh MoorDyn instance
    initialised (dynamic relaxation) at ``x0 ± h e_j``. ``K = -dF/dx``. Returns ``(K, F0)``.
    After ``Init`` the coupled forces are refreshed by stepping ``step_dt`` (plus optional
    ``settle_time``) with the body held still — MoorDyn's stationary IC solver does not update
    the cached line tensions, so a ``dt = 0`` query right after ``Init`` is stale.
    Tip: add ``1 ICgenDynamic`` to the solver options for a converged dynamic-relaxation
    equilibrium (the default stationary IC solve can stop early with free buoys/clumps).
    Runs in a scratch copy of the input file so user outputs are not overwritten.
    """
    md = _import_moordyn()
    x0 = np.asarray(x0, float).ravel()
    n = x0.size
    if h is None:
        h = np.tile([0.1, 0.1, 0.1, 0.005, 0.005, 0.005], n // 6)
    h = np.broadcast_to(np.asarray(h, float), (n,))
    tmp = workdir or tempfile.mkdtemp(prefix="moordyn_lin_")
    os.makedirs(tmp, exist_ok=True)
    src = os.path.abspath(input_file)
    path = os.path.join(tmp, os.path.basename(src))
    shutil.copyfile(src, path)

    def eq_force(x):
        inst = md.Create(path)
        md.SetVerbosity(inst, md.LEVEL_ERR)
        if md.NCoupledDOF(inst) != n:
            md.Close(inst)
            raise ValueError("x0 size does not match MoorDyn coupled DOFs")
        md.Init(inst, list(x), [0.0] * n)
        t, f = 0.0, None
        for dt in ([settle_time] if settle_time > 0 else []) + [step_dt]:
            f = np.asarray(md.Step(inst, list(x), [0.0] * n, t, dt), float)
            t += dt
        md.Close(inst)
        return f

    F0 = eq_force(x0)
    K = np.zeros((n, n))
    for j in range(n):
        dp = np.zeros(n)
        dp[j] = h[j]
        K[:, j] = -(eq_force(x0 + dp) - eq_force(x0 - dp)) / (2 * h[j])
    if workdir is None:
        shutil.rmtree(tmp, ignore_errors=True)
    return K, F0
