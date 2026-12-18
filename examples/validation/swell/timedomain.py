"""pywecsim time-domain model of a SWELL layout (layer e).

* Hydrodynamics: one rigid body per float (6 dofs, all body-to-body interactions) from
  :func:`wecsim.bem.run_bem` at h = 0.9 m -> BEMIO ``.h5`` (radiation IRF, excitation IRF).
* Each float is hinged to the world at its point A by a ``Rotational PTO`` joint whose axis is
  chosen so that a positive joint angle lifts the float.  Mass = displaced mass, centre of gravity
  on the float axis 0.307 m below A, inertia such that the moment of inertia about A equals
  Table 1 (1.06 kg m^2) + the identified correction: this reproduces the hinge stiffness and
  inertia of the 1-dof model (checked by :func:`hinge_projection`).
* PTO torque from a :class:`wecsim.core.solver.ForcePlugin`: Test-4 control law
  ``tau = -(phi dtheta + psi theta)`` (Table 5; sign fixed by pto.py) plus the identified
  ``-(B_v dtheta + dK theta)``; optional linear-motor tracking lag (pto.py).
* Waves: ``elevationImport`` of the Test-1 elevation at WP15 (the D1 centre = global origin), so
  the BEM excitation IRF carries the propagation to every float.  ISS2_1 is the exception: its
  stored Test-1 record is the ISS2_2 wave (inventory.py sync check), so the same run's control
  probe WP14 (on the device row, X = 0, 3.5 m to the side) is used instead.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "applications" / "WECCCOMP"))
import bem  # noqa: E402
import swell_common as sc  # noqa: E402

ZG_BELOW_A = 0.307          # gives the Table-1 gravity stiffness (5.157 kg x 0.206 m) with m = rho V
OMEGA_TD = np.linspace(0.25, 20.0, 80)
BAD_TEST1 = {"ISS2_1"}      # Test-1 record of these files is a different wave realisation


def h5_path(devices):
    return sc.CACHE / f"td_{'D' + ''.join(map(str, devices))}.h5"


def float_spec(dev, n_theta=32, n_z=10):
    from wecsim.bem import BodySpec
    hs = bem.hydrostatics()
    m = hs["displaced_mass_kg"]
    p = json.loads((sc.ASSETS / "model_params.json").read_text())["identified"]
    r2 = sc.HINGE_DX ** 2 + ZG_BELOW_A ** 2
    Iyy = hs["I_A_kg_m2"] + p["dI"] - m * r2
    x, y = sc.DEVICE_XY[dev]
    return BodySpec(mesh=bem.float_mesh(n_theta, n_z), name=f"float{dev}", mesh_origin="global",
                    translation=(x, y, 0.0), cg=(x, y, sc.HINGE_DZ - ZG_BELOW_A), mass=m,
                    inertia=np.diag([Iyy, Iyy, Iyy]), symmetry=False, lid=True)


def build_h5(devices, n_jobs=-1, force=False):
    from wecsim import bemio
    from wecsim.bem import run_bem, save_wecsim_nc
    out = h5_path(devices)
    if out.exists() and not force:
        return out
    sc.CACHE.mkdir(parents=True, exist_ok=True)
    ds = run_bem([float_spec(d) for d in devices], omega=OMEGA_TD, wave_directions=[0.0], water_depth=sc.DEPTH,
                 rho=sc.RHO, g=sc.G, infinite_frequency=True, n_jobs=n_jobs)
    nc = save_wecsim_nc(ds, out.with_suffix(".nc"))
    hydro = bemio.read_capytaine(str(nc))
    hydro = bemio.radiation_irf(hydro, 6.0)
    hydro = bemio.excitation_irf(hydro, 6.0)
    bemio.write_bemio_h5(hydro, out)
    return out


def hinge_vector(dev):
    """Unit rotation axis ``a`` (positive = float up) and hinge point A (global) of a device."""
    head = sc.DEVICE_HEADING[dev]
    x, y = sc.DEVICE_XY[dev]
    A = np.array([x, y, 0.0]) + bem.hinge_point(head)
    a = np.array([-np.sin(np.radians(head)), np.cos(np.radians(head)), 0.0])   # +y rotated by heading
    return a, A


def hinge_projection(devices):
    """Project the 6-dof BEM onto the hinge rotations: ``T = [a x (cg - A); a]`` per float.
    Returns hinge-space K (hydrostatic incl. gravity), M, and A/B/F on the BEM grid."""
    import xarray as xr
    from capytaine.io.xarray import merge_complex_values
    ds = merge_complex_values(xr.open_dataset(h5_path(devices).with_suffix(".nc")))
    n = len(devices)
    T = np.zeros((6 * n, n))
    for j, d in enumerate(devices):
        a, A = hinge_vector(d)
        x, y = sc.DEVICE_XY[d]
        cg = np.array([x, y, sc.HINGE_DZ - ZG_BELOW_A])
        T[6 * j:6 * j + 3, j] = np.cross(a, cg - A)
        T[6 * j + 3:6 * j + 6, j] = a
    out = {"omega": ds.omega.values}
    Am = ds.added_mass.transpose("omega", "influenced_dof", "radiating_dof").values
    Bm = ds.radiation_damping.transpose("omega", "influenced_dof", "radiating_dof").values
    F = ds.excitation_force.transpose("omega", "wave_direction", "influenced_dof").values[:, 0]
    out["A"] = np.einsum("ia,wij,jb->wab", T, Am, T)
    out["B"] = np.einsum("ia,wij,jb->wab", T, Bm, T)
    out["F"] = F @ T
    K = ds.hydrostatic_stiffness.transpose("influenced_dof", "radiating_dof").values
    out["K"] = T.T @ K @ T
    M = np.zeros((6 * n, 6 * n))
    for j, d in enumerate(devices):
        spec = float_spec(d)
        M[6 * j:6 * j + 3, 6 * j:6 * j + 3] = spec.mass * np.eye(3)
        M[6 * j + 3:6 * j + 6, 6 * j + 3:6 * j + 6] = spec.inertia
    out["M"] = T.T @ M @ T          # rotation about the hinge of a body whose dofs are about its cg
    return out


class HingePTO:
    """ForcePlugin: per-float hinge torque ``-(c dtheta + k theta)`` (+ optional first-order lag
    ``T_lag`` on the controller part, the linear-motor tracking dynamics of pto.py)."""

    def __new__(cls, *a, **kw):
        from wecsim.core.solver import ForcePlugin

        class _P(ForcePlugin):
            def __init__(self, ptos, c_ctrl, k_ctrl, c_extra, k_extra, T_lag=0.0):
                self.ptos = ptos
                self.c_ctrl, self.k_ctrl = np.asarray(c_ctrl, float), np.asarray(k_ctrl, float)
                self.c_extra, self.k_extra = np.asarray(c_extra, float), np.asarray(k_extra, float)
                self.T_lag = float(T_lag)
                self.log = {"time": [], "theta": [], "dtheta": [], "tau_ctrl": []}

            def setup(self, model):
                self.dt = float(model.simu.dt)
                self.state = np.zeros(len(self.ptos))
                self.tau_ctrl = np.zeros(len(self.ptos))
                self.tau_extra = np.zeros(len(self.ptos))

            def major_update(self, model, ctx):
                from _wavestar import joint_state
                th = np.zeros(len(self.ptos))
                om = np.zeros(len(self.ptos))
                for j, p in enumerate(self.ptos):
                    th[j], om[j] = joint_state(model, ctx.kin, ctx.x, p)
                ref = -(self.c_ctrl * om + self.k_ctrl * th)
                if self.T_lag > 0:
                    self.state += self.dt / self.T_lag * (ref - self.state)
                    self.tau_ctrl = self.state.copy()
                else:
                    self.tau_ctrl = ref
                self.tau_extra = -(self.c_extra * om + self.k_extra * th)
                self.log["time"].append(ctx.t)
                self.log["theta"].append(th)
                self.log["dtheta"].append(om)
                self.log["tau_ctrl"].append(self.tau_ctrl.copy())

            def forces(self, model, ctx):
                for j, p in enumerate(self.ptos):
                    yield (p, "joint", np.array([self.tau_ctrl[j] + self.tau_extra[j]]))

            def signals(self):
                return {k: np.asarray(v) for k, v in self.log.items()}
        return _P(*a, **kw)


def simulate(layout, sea, mode="UM", dt=0.01, t_end=None, T_lag=0.0, kind="identified", elev_probe=15,
             incident="uniform"):
    """Run pywecsim for one SWELL record.  ``mode``: ``UM`` (Test 3, zero PTO force reference),
    ``P`` or ``PI`` (Test 4).  ``incident``: ``"uniform"`` (every float driven by the WP15 wave,
    propagated by the BEM) or ``"device"`` (each float driven by the Test-1 record at its own
    centre, ``bodyClass.setIncidentWave``; see incident.py).  Returns dict with time, theta (model
    dof, float up > 0), dtheta, tau_ctrl ``(n_t, n_dev)`` and the absorbed power ``-tau_ctrl * dtheta``."""
    import warnings
    from wecsim import bodyClass, ptoClass, simulationClass, waveClass
    from wecsim.run import wecSim
    devs = sc.LAYOUTS[layout]
    s = sc.SS[sea]
    h5 = build_h5(devs)
    d = sc.load(layout, s)
    t = d["time"]
    eta = d["waveElevation_UD"][elev_probe - 1]
    if s.name in BAD_TEST1:
        # NB: WP14 of the same Test-3/4 run, used without any timing correction; WP14 also carries a
        # weak scattered/radiated wave and the basin non-uniformity (lower ISS2-1 correlations)
        run = {"UM": "UM", "P": "CM_P", "PI": "CM_PI"}[mode]
        eta = d[f"waveElevation_{run}"][sc.CONTROL_PROBE - 1]
    if t_end is None:
        t_end = float(t[-1]) - 0.5
    t_end = round(np.floor(t_end / dt) * dt, 10)        # elevationImport needs an integer number of steps
    simu = simulationClass()
    simu.startTime, simu.endTime, simu.dt, simu.rampTime = 0.0, t_end, dt, 0.0
    simu.solver = "ode4"
    simu.cicEndTime = 6.0
    simu.explorer = "off"
    simu.verbose = 0
    simu.b2b = 1 if len(devs) > 1 else 0
    waves = waveClass("elevationImport")
    waves.elevationFile = np.column_stack([t, eta])      # in memory (parallel runs share no file)
    waves.waterDepth = sc.DEPTH
    recs = None
    if incident == "device":
        import incident as inc
        recs = inc.device_records(layout, s.name, mode, d)
    elif incident != "uniform":
        raise ValueError(f"incident must be 'uniform' or 'device', not {incident!r}")
    body = []
    for j, dv in enumerate(devs):
        b = bodyClass(str(h5))
        spec = float_spec(dv)
        b.mass = float(spec.mass)
        b.inertia = list(np.diag(spec.inertia))
        if recs is not None:
            wb = waveClass("elevationImport")
            wb.elevationFile = np.column_stack([t, recs[dv]])
            wb.waterDepth = sc.DEPTH
            b.setIncidentWave(wb, reference=sc.DEVICE_XY[dv])
        body.append(b)
    ptos = []
    for j, dv in enumerate(devs):
        a, A = hinge_vector(dv)
        p = ptoClass(f"hinge{dv}", "Rotational PTO", base="world", follower=j + 1)
        p.location = list(A)
        p.orientation["y"] = a                       # WEC-Sim rotational joints turn about the frame's y axis
        p.orientation["z"] = np.array([0.0, 0.0, 1.0])
        p.damping = 0.0
        p.stiffness = 0.0
        ptos.append(p)
    prm = json.loads((sc.ASSETS / "model_params.json").read_text())[kind]
    n = len(devs)
    if mode == "UM":
        c, k = np.zeros(n), np.zeros(n)
    else:
        phi, psi = sc.CONTROL[s.family][mode]
        c, k = np.full(n, phi), np.full(n, psi)
    plug = HingePTO(ptos, c, k, np.full(n, prm["B_v"]), np.full(n, prm["dK"]), T_lag=T_lag)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = wecSim(simu, [waves], body, None, ptos, None, plugins=[plug], response=True)
    sg = plug.signals()
    th, om, tq = sg["theta"], sg["dtheta"], sg["tau_ctrl"]
    return {"time": sg["time"], "theta": th, "dtheta": om, "tau_ctrl": tq, "power": -tq * om, "output": out}
