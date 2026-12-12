"""Mooring force-model interface used by the time-domain solver.

Every WEC-Sim mooring block (``source/lib/WEC-Sim/WECSim_Lib_Moorings.slx``) is represented by a
:class:`MooringModel`. The solver contract:

* ``initialize(t0, pose0)`` once before the first step.
* ``major_update(t, pose, vel)`` once at every major time step *before* the RK stages of the next
  interval are evaluated (also at ``t0``) — this is where discrete/held state changes
  (Simulink Memory blocks, triggered subsystems).
* ``force(t, pose, vel)`` at every (minor) RK stage; a pure function of its inputs and of the state
  frozen by the last ``major_update``.
* ``finalize()`` at the end.

``pose`` / ``vel`` are what the block's *Motion Sensor* measures (``WECSim_Lib_Body_Elements/
.../Motion Sensor``: Simscape Transform Sensor, measurement frame = World):

* ``pose[0:3]``: world position of the mooring reference frame. That frame is rigidly attached to
  the follower body and is located at ``mooring.location + mooring.initial.displacement`` when the
  body is at its initial position (Rigid Transforms "Setup Ref Loc" + "Setup Initial Disp").
* ``pose[3:6]``: XYZ Euler angles (``quaternion2EulXYZ``; R = Rz(c) Ry(b) Rx(a)) of that frame.
* ``vel``: linear velocity of the reference point and angular velocity, both in world axes.

The returned 6-vector is the force and moment applied to the follower body *at the mooring
reference point*, resolved in the world frame (Simscape "External Force and Torque" with
Force/Torque resolution frame = World). To apply it at the body CG use
:func:`transfer_force_to_point`.
"""
from __future__ import annotations

import numpy as np

from ..core.rotations import axis_angle_to_rotmat, euler_xyz_to_rotmat, rotmat_xyz_to_euler


class MooringModel:
    """Base class. Subclasses mirror one Simulink mooring block."""

    blockName = "base"

    def __init__(self, mooring, simu, waves=None):
        self.mooring = mooring
        self.simu = simu
        self.waves = waves
        if getattr(mooring, "orientation", None) is None:
            mooring.setLoc()  # initializeWecSim: mooring(ii).setLoc()
        self._last = {"time": None, "position": np.zeros(6), "velocity": np.zeros(6),
                      "forceMooring": np.zeros(6)}

    # ---- solver interface -------------------------------------------------------------------
    def initialize(self, t0: float, pose0: np.ndarray) -> None:
        pass

    def force(self, t: float, pose: np.ndarray, vel: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def major_update(self, t: float, pose: np.ndarray, vel: np.ndarray) -> None:
        self._record(t, pose, vel)

    def outputs(self) -> dict:
        """Values at the last major step (``mooringN_out`` = [disp vel F] in WEC-Sim)."""
        return {k: (np.copy(v) if isinstance(v, np.ndarray) else v) for k, v in self._last.items()}

    def finalize(self) -> None:
        pass

    # ---- helpers ----------------------------------------------------------------------------
    def _record(self, t, pose, vel, F=None):
        pose = np.asarray(pose, float)
        vel = np.asarray(vel, float)
        self._last["time"] = t
        self._last["position"] = pose.copy()
        self._last["velocity"] = vel.copy()
        self._last["forceMooring"] = np.asarray(self.force(t, pose, vel) if F is None else F, float).copy()

    def reference_offset(self) -> np.ndarray:
        """``[mooring.location 0 0 0]`` subtracted from the sensor output by the Matrix,
        Lookup-Table and Nonlinear-Static blocks."""
        return np.concatenate([np.asarray(self.mooring.location, float).ravel(), np.zeros(3)])


# ------------------------------------------------------------------------------------------------
# kinematic helpers for the solver
# ------------------------------------------------------------------------------------------------

def mooring_point_motion(p0, cg0, r_cg, R_rel, v_cg, omega, mooring=None):
    """Pose / velocity of a mooring reference point rigidly attached to a body.

    Parameters
    ----------
    p0 : world position of the mooring reference point at t0 (normally
        ``mooring.location + mooring.initial.displacement``, i.e. ``mooring.orientation[:3]``).
    cg0 : body CG at t0. r_cg : current CG. R_rel : body rotation since t0 (3x3).
    v_cg, omega : CG velocity and angular velocity (world axes).
    mooring : optional; if given and ``mooring.initial.angle != 0`` the frame's own initial
        rotation is included in the reported angles (Rigid Transform "Setup Initial Disp").
    Returns ``(pose, vel)`` 6-vectors as expected by :meth:`MooringModel.force`.
    """
    p0, cg0, r_cg = (np.asarray(a, float) for a in (p0, cg0, r_cg))
    R_rel = np.asarray(R_rel, float)
    arm = R_rel @ (p0 - cg0)
    p = r_cg + arm
    v = np.asarray(v_cg, float) + np.cross(omega, arm)
    R = R_rel
    if mooring is not None and float(mooring.initial.get("angle", 0.0)) != 0.0:
        R = R_rel @ axis_angle_to_rotmat(mooring.initial["axis"], mooring.initial["angle"])
    pose = np.concatenate([p, rotmat_xyz_to_euler(R)])
    return pose, np.concatenate([v, np.asarray(omega, float)])


def transfer_force_to_point(F, p_from, p_to):
    """Move a world-frame wrench applied at ``p_from`` to ``p_to`` (M_to = M + (p_from-p_to) x F)."""
    F = np.asarray(F, float)
    out = F.copy()
    out[3:] = F[3:] + np.cross(np.asarray(p_from, float) - np.asarray(p_to, float), F[:3])
    return out


def pose_to_rotmat(pose):
    return euler_xyz_to_rotmat(pose[3], pose[4], pose[5])


def linearize_mooring_model(model: MooringModel, pose0, h=None, vel0=None):
    """Central finite-difference 6x6 stiffness ``K = -dF/dx`` of a *static* mooring model
    (MooringMatrix, lookup table, nonlinear static) about ``pose0``. Returns ``(K, F0)``."""
    pose0 = np.asarray(pose0, float)
    vel0 = np.zeros(6) if vel0 is None else np.asarray(vel0, float)
    h = np.array([1e-3] * 3 + [1e-4] * 3) if h is None else np.broadcast_to(np.asarray(h, float), (6,))
    F0 = np.asarray(model.force(0.0, pose0, vel0), float)
    K = np.zeros((6, 6))
    for j in range(6):
        dp = np.zeros(6)
        dp[j] = h[j]
        Fp = np.asarray(model.force(0.0, pose0 + dp, vel0), float)
        Fm = np.asarray(model.force(0.0, pose0 - dp, vel0), float)
        K[:, j] = -(Fp - Fm) / (2 * h[j])
    return K, F0
