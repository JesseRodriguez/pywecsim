"""Convert solver logs into WEC-Sim's ``output`` structure (postProcessWecSim.m, spec §6)."""
from __future__ import annotations

import numpy as np

from .rotations import quat_to_rotmat, rotmat_xyz_to_euler


def _intrinsic_xyz(R):
    """Angles (a,b,c) with R = Rx(a) Ry(b) Rz(c) (Simscape bushing / eulXYZ2RotMat convention)."""
    b = np.arcsin(np.clip(R[0, 2], -1, 1))
    a = np.arctan2(-R[1, 2], R[2, 2])
    c = np.arctan2(-R[0, 1], R[0, 0])
    return np.array([a, b, c])


def _joint_motion(model, j, out):
    """6-vector position/velocity/acceleration of joint j in WEC-Sim's logged layout."""
    jt = model.mbs.joints[j]
    jk = model.joint_kind[j]
    q, u, ud = out["q"][jt.q_slice], out["u"][jt.u_slice], out["udot"][jt.u_slice]
    P = np.zeros(6); V = np.zeros(6); A = np.zeros(6)
    if jk in ("translational", "prismatic"):
        P[2], V[2], A[2] = q[0], u[0], ud[0]
    elif jk in ("rotational", "revolute"):
        P[4], V[4], A[4] = q[0], u[0], ud[0]
    elif jk in ("floating3dof", "floatingsurgeheavepitch"):
        P[[0, 2, 4]] = q; V[[0, 2, 4]] = u; A[[0, 2, 4]] = ud
    elif jk == "universal":
        P[[3, 4]] = q; V[[3, 4]] = u; A[[3, 4]] = ud
    elif jk in ("floating6dof", "floating"):
        P[:3], V[:3], A[:3] = q[:3], u[:3], ud[:3]
        R = quat_to_rotmat(q[3:7])
        P[3:] = _intrinsic_xyz(R)
        V[3:], A[3:] = u[3:], ud[3:]
    elif jt.rot_kind == "S":
        nl = len(jt.lin_axes)
        P[3:] = rotmat_xyz_to_euler(quat_to_rotmat(q[nl:nl + 4]))
        V[3:], A[3:] = u[nl:], ud[nl:]
    return P, V, A


def _gen_to_6(model, j, f):
    """Map generalized joint force vector onto the 6-component logged layout."""
    jt = model.mbs.joints[j]
    jk = model.joint_kind[j]
    F = np.zeros(6)
    if jk in ("translational", "prismatic"):
        F[2] = f[0]
    elif jk in ("rotational", "revolute"):
        F[4] = f[0]
    elif jk in ("floating3dof", "floatingsurgeheavepitch"):
        F[[0, 2, 4]] = f
    elif jk == "universal":
        F[[3, 4]] = f
    elif jk in ("floating6dof", "floating"):
        F[:] = f
    elif jt.rot_kind == "S":
        F[3:] = f[len(jt.lin_axes):]
    return F


def build_output(model, logs, decimate=1):
    """Return a dict mirroring WEC-Sim's ``output`` (bodies, ptos, constraints, mooring, wave)."""
    logs = logs[::decimate]
    t = np.array([o["t"] for o in logs])
    nb = model.nb
    bodies = []
    for i, b in enumerate(model.bodies):
        d = dict(name=b.name, time=t,
                 position=np.array([o["disp"][i] for o in logs]),
                 velocity=np.array([o["vel"][i] for o in logs]),
                 acceleration=np.array([o["acc"][i] for o in logs]),
                 forceExcitation=np.array([o["comp"]["exc"][i] for o in logs]),
                 forceRadiationDamping=np.array([o["comp"]["rad"][i] for o in logs]),
                 forceAddedMass=np.array([o["comp"]["am"][i] for o in logs]),
                 forceRestoring=np.array([o["comp"]["rest"][i] for o in logs]),
                 forceMorisonAndViscous=np.array([o["comp"]["mv"][i] for o in logs]),
                 forceLinearDamping=np.array([o["comp"]["ld"][i] for o in logs]),
                 forceTotal=np.array([o["Ftot"][i] for o in logs]),
                 centerGravity=np.asarray(b.centerGravity, float).ravel(),
                 yaw=b.yaw["option"], variableHydroOption=b.variableHydro["option"],
                 hydroForceIndex=np.ones(len(t)))
        if i in model.hydro_idx and model.am_mode == "wecsim":
            # postProcessWecSim: forceTotal += F_am ; F_am += acc*dMass ; forceTotal -= F_am
            # dMass(1:3,1:3) = hf.mass - body.mass = 0 in WEC-Sim v7.1 (translational part NOT restored)
            k = model.hydro_idx.index(i)
            adj, rot = model.dM_lumped[k]
            dMass = np.zeros((6, 6))
            if getattr(model.simu, "restoreTranslationalAddedMass", False):
                dMass[:3, :3] = adj * np.eye(3)
            dMass[3:, 3:] = rot
            d["forceTotal"] = d["forceTotal"] + d["forceAddedMass"]
            d["forceAddedMass"] = d["forceAddedMass"] + d["acceleration"] @ dMass
            d["forceTotal"] = d["forceTotal"] - d["forceAddedMass"]
        for key in set().union(*[o.keys() for o in logs]):
            if key.startswith(f"body{i+1}_"):
                d[key[len(f'body{i+1}_'):]] = np.array([o[key] for o in logs])
        bodies.append(d)

    ptos, constraints, cables = [], [], []
    for j, (kind, o) in enumerate(model.joint_owner):
        if kind == "plugin":            # plugin joints (e.g. MOST turbine) report their own outputs
            continue
        P = np.zeros((len(logs), 6)); V = np.zeros_like(P); A = np.zeros_like(P)
        Ftot = np.zeros_like(P); Fint = np.zeros_like(P); Fact = np.zeros_like(P)
        for n, out in enumerate(logs):
            P[n], V[n], A[n] = _joint_motion(model, j, out)
            Rb = out["kin"].joint_R[j] if model.mbs.joints[j].parent >= 0 else model.mbs.joints[j].R_joint
            # base frame: joint frame attached to the base (parent) body
            jt = model.mbs.joints[j]
            if jt.parent >= 0:
                Rb = out["kin"].R[jt.parent] @ model.mbs._att_R[j]
            else:
                Rb = jt.R_joint
            w = out["reac"][j]
            Ftot[n, :3] = Rb.T @ w[:3]
            Ftot[n, 3:] = Rb.T @ w[3:]
            internal, act = out["jinfo"][j]
            Fint[n] = _gen_to_6(model, j, internal)
            Fact[n] = _gen_to_6(model, j, act)
        Fcon = Ftot - Fint - Fact
        if kind == "pto":
            ptos.append(dict(name=o.name, time=t, position=P, velocity=V, acceleration=A,
                             forceTotal=Ftot, forceActuation=Fact, forceConstraint=Fcon,
                             forceInternalMechanics=Fint, powerInternalMechanics=Fint * V))
        elif kind == "cable":
            # cable<i>_out = [position, velocity, acceleration, forceTotal, forceActuation, forceConstraint]
            cables.append(dict(name=o.name, time=t, position=P, velocity=V, acceleration=A,
                               forceTotal=Ftot, forceActuation=Fact, forceConstraint=Fcon))
        else:
            constraints.append(dict(name=o.name, time=t, position=P, velocity=V, acceleration=A,
                                    forceConstraint=Ftot))
    # loop-closing (cut) joints: kinematics from the relative frame motion, forces from multipliers
    for k, (kind, o) in enumerate(getattr(model, "cut_owner", [])):
        jt = model.mbs.cut_joints[k]
        jk = o.jointType()
        idx = 2 if jk in ("translational", "prismatic") else 4
        P = np.zeros((len(logs), 6)); V = np.zeros_like(P)
        Ftot = np.zeros_like(P); Fint = np.zeros_like(P); Fact = np.zeros_like(P)
        for n, out in enumerate(logs):
            qv, qd, fi, fa = out["cut"][k]
            P[n, idx], V[n, idx] = qv, qd
            Fint[n, idx], Fact[n, idx] = fi, fa
            rel = model.mbs.cut_relative(out["kin"], k)
            w = out["cut_wrench"][k]
            Ftot[n, :3] = rel["RA"].T @ w[:3]
            Ftot[n, 3:] = rel["RA"].T @ w[3:]
            Ftot[n, idx] += fi + fa
        A = np.gradient(V, t, axis=0) if len(t) > 1 else np.zeros_like(V)
        Fcon = Ftot - Fint - Fact
        if kind == "pto":
            ptos.append(dict(name=o.name, time=t, position=P, velocity=V, acceleration=A,
                             forceTotal=Ftot, forceActuation=Fact, forceConstraint=Fcon,
                             forceInternalMechanics=Fint, powerInternalMechanics=Fint * V))
        else:
            constraints.append(dict(name=o.name, time=t, position=P, velocity=V, acceleration=A,
                                    forceConstraint=Ftot))
    order = {o.name: i for i, o in enumerate(model.ptos)}
    ptos.sort(key=lambda d: order.get(d["name"], 1 << 30))
    order = {o.name: i for i, o in enumerate(model.constraints)}
    constraints.sort(key=lambda d: order.get(d["name"], 1 << 30))
    moorings = []
    for k, (bi, off, mm) in enumerate(model.mooring_models):
        moorings.append(dict(name=model.moorings[k].name, time=t,
                             position=np.array([o["moor"][k][0] for o in logs]),
                             velocity=np.array([o["moor"][k][1] for o in logs]),
                             forceMooring=np.array([o["moor"][k][2] for o in logs])))
        extra = mm.outputs() if hasattr(mm, "outputs") else {}
        if extra:
            # mm.outputs() holds last-step values of the logged signals: keep the time series
            moorings[-1].update({kk: v for kk, v in extra.items() if kk not in moorings[-1]})
    wv = model.waves_list[0]
    wave = dict(type=wv.type, time=t)
    try:
        wat = np.asarray(wv.waveAmpTime, float)
        elev = np.zeros(len(t))
        for w_ in model.waves_list:
            w_at = np.asarray(w_.waveAmpTime, float)
            elev += np.interp(t, w_at[:, 0], w_at[:, 1])
        wave["elevation"] = elev
        wave["waveAmpTime"] = wat
    except Exception:
        wave["elevation"] = np.zeros(len(t))
    return dict(bodies=bodies, ptos=ptos, constraints=constraints, mooring=moorings, cables=cables, wave=wave)
