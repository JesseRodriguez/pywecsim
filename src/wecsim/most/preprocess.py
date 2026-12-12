"""MOST pre-processing (``WEC-Sim_Applications/MOST/mostData/mostIO.m`` and the scripts it calls).

``mostIO.m``::

    cd turbSim;  Wind = RunTurbsim();          -> :func:`wecsim.most.wind.RunTurbsim`
    cd mooring;  moor_LUT = MooringLUTMaker(); -> :func:`MooringLUTMaker`
    cd windTurbine; WindTurbineMaker();        -> :func:`WindTurbineMaker`
        WTproperties_<type>   -> :func:`WTproperties_IEA15MW`  (Properties_<type>.mat, WTcomponents)
        BladeData_<type>      -> :func:`BladeData`             (Bladedata_<type>.mat, bladedata)
        Steady_States_<type>  -> :func:`Steady_States`         (SteadyStates_<type>.mat, SteadyStates)
        Controller_<type>     -> :func:`Controller`            (Control_<type>.mat, Ctrl)
        AeroLoads_<type>      -> :func:`AeroLoads`             (Aeroloads_<type>.mat, aeroloads)

All files are written next to the MATLAB scripts with the same names/variables, so the unmodified
``wecSimInputFile.m`` (which ``load``s them) runs. MATLAB's ``fmincon`` (SQP) is replaced by
SciPy's SLSQP on the same objective/constraints; ``fminsearch`` uses the exact port in
:mod:`wecsim.mooring.nlstatic`.
"""
from __future__ import annotations

import math
import os
from pathlib import Path

import numpy as np

from .bem import bem_blade_2d, bem_rotor_steady, make_bem_data

__all__ = ["mostIO", "WindTurbineMaker", "WTproperties_IEA15MW", "BladeData", "Steady_States",
           "Controller", "AeroLoads", "MooringLUTMaker", "load_struct", "save_struct"]


# ------------------------------------------------------------------------------------------------
def save_struct(path, name, d):
    from scipy.io import savemat
    savemat(str(path), {name: d}, do_compression=True, long_field_names=True)


def _todict(v):
    if hasattr(v, "_fieldnames"):
        return {k: _todict(getattr(v, k)) for k in v._fieldnames}
    if isinstance(v, np.ndarray) and v.dtype == object:
        return [_todict(x) for x in v.ravel()]
    return v


def load_struct(path, name=None):
    """``importdata``/``load`` of a .mat file holding one struct -> nested dict (squeezed)."""
    from scipy.io import loadmat
    d = loadmat(str(path), squeeze_me=True, struct_as_record=False)
    keys = [k for k in d if not k.startswith("__")]
    return _todict(d[name or keys[0]])


def _Rx(p):
    c, s = math.cos(p), math.sin(p)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def _Ry(p):
    c, s = math.cos(p), math.sin(p)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


# ------------------------------------------------------------------------------------------------
def WTproperties_IEA15MW(outdir=None):
    """``turbine_properties/WTproperties_IEA15MW.m`` -> ``WTcomponents`` (and Properties_IEA15MW.mat)."""
    W = {}
    t = W["tower"] = {}
    t["mass"] = 1.4667e+06
    t["offset"] = 15.0
    t["cog_rel"] = np.array([0, 0, 42.6852])
    t["cog"] = np.array([0, 0, t["offset"]]) + t["cog_rel"]
    t["Inertia"] = np.array([1.4215e+09, 1.4215e+09, 0])
    t["InertiaProduct"] = np.zeros(3)
    t["height"] = 129.386
    n = W["nacelle"] = {}
    n["mass"] = 646895.0
    n["mass_yawBearing"] = 28280.0
    n["cog_rel"] = np.array([-4.7201, 0, 4.2751])
    n["cog_yawBearing"] = np.array([0, 0, t["offset"] + t["height"]])
    n["cog"] = n["cog_yawBearing"] + n["cog_rel"]
    n["Inertia"] = np.array([0, 0, 24240914.0])
    n["InertiaProduct"] = np.zeros(3)
    n["Twr2Shft"] = 4.3495
    n["tiltangle"] = 6.0
    h = W["hub"] = {}
    h["overhang"] = -12.098
    h["mass"] = 69360.0
    h["cog"] = n["cog_yawBearing"] + np.array([0, 0, n["Twr2Shft"]]) + _Ry(n["tiltangle"] * np.pi / 180) @ np.array([h["overhang"], 0, 0])
    h["height"] = h["cog"][2]
    h["Inertia"] = np.array([1836784 + 973520.0, 0, 0])
    h["InertiaProduct"] = np.zeros(3)
    h["Rhub"] = 3.94
    h["precone"] = 4.0
    b = W["blade"] = {}
    b["mass"] = 68507.602
    b["cog_rel"] = np.array([0, 0, 27.601])
    Rt = _Ry(n["tiltangle"] * np.pi / 180)
    Rp = _Ry(-h["precone"] * np.pi / 180)
    b["cog"] = h["cog"][:, None] + Rt @ np.column_stack([Rp @ b["cog_rel"], _Rx(2 * np.pi / 3) @ Rp @ b["cog_rel"],
                                                         _Rx(4 * np.pi / 3) @ Rp @ b["cog_rel"]])
    I = b["mass"] * b["cog_rel"][2] ** 2
    b["Inertia"] = np.array([101086728 - I, 101086728 - I, 0])
    b["InertiaProduct"] = np.zeros(3)
    b["bladediscr"] = np.linspace(40, 115, 4)
    W["gen_eff"] = 96.55 / 100
    W["m_TOT"] = 3 * b["mass"] + h["mass"] + n["mass"] + n["mass_yawBearing"] + t["mass"]
    W["cog_TOT"] = (b["mass"] * b["cog"].sum(1) + h["mass"] * h["cog"] + n["mass"] * n["cog"]
                    + n["mass_yawBearing"] * n["cog_yawBearing"] + t["mass"] * t["cog"]) / W["m_TOT"]

    def pa(I0, m, c):
        c = np.asarray(c, float)
        return I0 + m * (c @ c * np.eye(3) - np.outer(c, c))

    I_tow = pa(np.diag(t["Inertia"]), t["mass"], t["cog"])
    I_yb = pa(np.zeros((3, 3)), n["mass_yawBearing"], n["cog_yawBearing"])
    I_nac = pa(np.diag(n["Inertia"]), n["mass"], n["cog"])
    ip = b["InertiaProduct"]
    U = np.array([[0, ip[0], ip[1]], [0, 0, ip[2]], [0, 0, 0]])
    I_bl = np.diag(b["Inertia"]) + U + U.T
    I_rot = np.diag(h["Inertia"]).astype(float)
    for i in range(3):
        Rhb = _Rx(2 / 3 * np.pi * i) @ _Ry(-h["precone"] * np.pi / 180)
        cb = Rhb @ (b["cog_rel"] + np.array([0, 0, h["Rhub"]]))
        I_rot = I_rot + pa(Rhb @ I_bl @ Rhb.T, b["mass"], cb)
    W["Inertia_Rotor_cogHub"] = I_rot[0, 0]
    I_rot[0, 0] = 0
    mrot = h["mass"] + 3 * b["mass"]
    I_rot_wrf = pa(Rt @ I_rot @ Rt.T, mrot, h["cog"])
    W["Inertia_TOT_wrf"] = I_tow + I_yb + I_nac + I_rot_wrf
    W["geometryFileTower"] = "geometry/IEA15MW_Tower.STL"
    W["geometryFileNacelle"] = "geometry/IEA15MW_Nacelle.STL"
    W["geometryFileHub"] = "geometry/IEA15MW_Hub.STL"
    W["geometryFileBlade"] = "geometry/IEA15MW_Blade.STL"
    if outdir is not None:
        save_struct(Path(outdir) / "Properties_IEA15MW.mat", "WTcomponents", W)
    return W


def _importdata(path, nheader):
    rows = []
    with open(path) as f:
        lines = f.read().splitlines()[nheader:]
    for ln in lines:
        parts = ln.split()
        if not parts:
            continue
        try:
            rows.append([float(x) for x in parts])
        except ValueError:
            break
    return np.array(rows)


def BladeData(WTcomponents, bladedir, outdir=None, blade_file="IEA-15-240-RWT_blade.dat",
              airfoil_fmt="IEA-15-240-RWT_Airfoil_{}.dat", name="IEA15MW"):
    """``turbine_properties/BladeData_IEA15MW.m`` -> ``bladedata`` (Bladedata_IEA15MW.mat)."""
    bladedir = Path(bladedir)
    d = _importdata(bladedir / blade_file, 6)
    bd = {"radius": d[:, 0] + WTcomponents["hub"]["Rhub"], "BlCrvAC": d[:, 1], "BlSwpAC": d[:, 2],
          "BlCrvAng": d[:, 3], "twist": d[:, 4], "chord": d[:, 5], "airfoil_index": d[:, 6]}
    nafs = int(bd["airfoil_index"].max())
    tabs = [_importdata(bladedir / airfoil_fmt.format(i), 54) for i in range(nafs)]
    nmax = max(t.shape[0] for t in tabs)
    amin = min(t[:, 0].min() for t in tabs)
    amax = max(t[:, 0].max() for t in tabs)
    grid = np.linspace(amin, amax, nmax)
    af = np.zeros((nmax, tabs[-1].shape[1], nafs))
    for i, t in enumerate(tabs):
        C, IA = np.unique(t[:, 0], return_index=True)
        af[:, 0, i] = grid
        for c in range(1, t.shape[1]):
            yi = np.interp(grid, C, t[IA, c])
            yi[(grid < C[0]) | (grid > C[-1])] = np.nan
            af[:, c, i] = yi
    bd["airfoil"] = af
    if outdir is not None:
        save_struct(Path(outdir) / f"Bladedata_{name}.mat", "bladedata", bd)
    return bd


def _bem_data_pre(W, bd, **settings):
    d = make_bem_data(bd, W["hub"]["precone"], W["nacelle"]["tiltangle"], **settings)
    return d


# ------------------------------------------------------------------------------------------------
def _slsqp(fun, x0, bounds, cons, maxiter=1250):
    from scipy.optimize import minimize
    res = minimize(fun, np.asarray(x0, float), method="SLSQP", bounds=bounds, constraints=cons,
                   options=dict(maxiter=maxiter, ftol=1e-12))
    return res.x


def Steady_States(WTcomponents, bladedata, outdir=None, name="IEA15MW", v_cutin=3.0, v_rated_try=10.4,
                  v_cutout=25.0, v_discr=0.5, vw_R2in_try=7.0, omega_min=5 * np.pi / 30,
                  omega_rated_try=7.56 * np.pi / 30, max_Thrust_factor=0.8, Prated=15e6):
    """``control/Steady_States_IEA15MW.m`` -> ``SteadyStates`` (.ROSCO.SS, .Baseline.SS).

    The rated point solves ``min |ω-ω_try|/ω_try + |v-v_try|/v_try + θ`` s.t. ``P = Prated`` and
    ``T <= max_Thrust`` (``fmincon`` SQP in MATLAB, SLSQP here, started from the same point; the
    optimum lies on the kink ``ω = ω_try`` which is enforced explicitly for robustness).
    """
    from scipy.optimize import brentq

    d = _bem_data_pre(WTcomponents, bladedata, rho_air=1.225, root_tol_rel=1 / 200, maxit=20,
                      func_tol2=1e-5, root_tol_rel2=1 / 200, maxit2=200, eps=1e-6)
    eff = WTcomponents["gen_eff"]
    BEM = lambda v, w, th: bem_rotor_steady(v, w, th, d)  # noqa: E731
    out = {}
    omega_min0 = omega_min
    for k in (1, 2):
        omega_min = omega_min0 if k == 1 else omega_min0
        max_Thrust = 1e20
        flag = 0
        Prat = Prated
        while flag < 2:
            # rated point on omega = omega_rated_try
            w = omega_rated_try
            if max_Thrust >= 1e19:
                f = lambda v: BEM(v, w, 0.0)[3] * w * eff - Prat  # noqa: E731
                v_r = brentq(f, 5.0, 25.0, xtol=1e-13)
                th_r = 0.0
            else:
                def eqs(x):
                    F = BEM(x[0], w, x[1])
                    return [(F[3] * w * eff - Prat) / Prat, (F[0] - max_Thrust) / max_Thrust]
                from scipy.optimize import fsolve
                v_r, th_r = fsolve(eqs, [v_rated_try, 0.02], xtol=1e-13)
                if th_r < 0:
                    th_r = 0.0
                    v_r = brentq(lambda v: BEM(v, w, 0.0)[3] * w * eff - Prat, 5.0, 25.0, xtol=1e-13)
            xr = np.array([v_r, w, th_r])
            F = BEM(*xr)
            Prat = F[3] * xr[1] * eff
            Thrust_rated = F[0]
            v_rated, omega_rated, theta_rated = xr
            if k == 2:
                flag = 2
                omega_min = 0.0
            else:
                if flag == 0:
                    max_Thrust = max_Thrust_factor * Thrust_rated
                flag += 1
        if k == 1 and omega_min != 0:
            vw_R2in = v_rated * (1 - (omega_rated - omega_min) / omega_rated)
        else:
            vw_R2in = 0.0
        vw = np.arange(v_cutin, v_cutout + v_discr / 2, v_discr)
        if vw_R2in != 0:
            j = int(np.argmin(np.abs(vw - vw_R2in)))
            vw[j] = vw_R2in
        j = int(np.argmin(np.abs(vw - v_rated)))
        vw[j] = v_rated
        omega = (omega_min * (vw < vw_R2in)
                 + (omega_min + (omega_rated - omega_min) / (v_rated - vw_R2in) * (vw - vw_R2in))
                 * ((vw >= vw_R2in) & (vw <= v_rated)) + omega_rated * (vw > v_rated))
        x = np.zeros(len(vw))
        SS = {k_: np.zeros(len(vw)) for k_ in ("WINDSPEED", "ROTSPD", "BLADEPITCH", "POWER", "THRUST", "TORQUE")}
        for j in range(len(vw)):
            x0 = x[j - 1] if j > 0 else x[0]
            v, w = vw[j], omega[j]
            cons = [{"type": "ineq", "fun": lambda th, v=v, w=w: -(BEM(v, w, th[0])[0] - max_Thrust) / 1e6}]
            if v >= v_rated:
                cons.append({"type": "eq", "fun": lambda th, v=v, w=w: (BEM(v, w, th[0])[3] * w * eff - Prat) / 1e6})
                # above rated: the power equality fixes the pitch (smallest root >= x0 region)
                g = lambda th, v=v, w=w: BEM(v, w, th)[3] * w * eff - Prat  # noqa: E731
                ths = np.linspace(0, np.pi / 2, 721)
                gv = np.array([g(t) for t in ths])
                ok = np.where(np.sign(gv[:-1]) != np.sign(gv[1:]))[0]
                if len(ok):
                    i0 = ok[0]
                    th = brentq(g, ths[i0], ths[i0 + 1], xtol=1e-14)
                else:
                    th = _slsqp(lambda t: -BEM(v, w, t[0])[3] * w * eff / 1e6, [x0], [(0, np.pi / 2)], cons)[0]
                if BEM(v, w, th)[0] > max_Thrust * (1 + 1e-9):
                    th = brentq(lambda t: BEM(v, w, t)[0] - max_Thrust, th, np.pi / 2, xtol=1e-14)
            else:
                th = _max_power_pitch(BEM, v, w, eff, max_Thrust, x0)
            x[j] = th
            F = BEM(v, w, th)
            SS["WINDSPEED"][j] = v
            SS["ROTSPD"][j] = w
            SS["BLADEPITCH"][j] = th
            SS["POWER"][j] = F[3] * w * eff
            SS["THRUST"][j] = F[0]
            SS["TORQUE"][j] = F[3]
        SS["v_rated"] = v_rated
        SS["v_R2in"] = vw_R2in
        SS["omega_rated"] = omega_rated
        SS["theta_rated"] = theta_rated
        sel = (SS["WINDSPEED"] >= SS["v_R2in"]) & (SS["WINDSPEED"] <= SS["v_rated"])
        SS["TSR_opt"] = float(np.mean(d["RhubRblade"][-1] * SS["ROTSPD"][sel] / SS["WINDSPEED"][sel]))
        out["ROSCO" if k == 1 else "Baseline"] = {"SS": SS}
    if outdir is not None:
        save_struct(Path(outdir) / f"SteadyStates_{name}.mat", "SteadyStates", out)
    return out


def _max_power_pitch(BEM, v, w, eff, Tmax, x0):
    """``fmincon(-P, x0, 0<=θ<=π/2, T<=Tmax)`` below rated: maximise power over pitch."""
    from scipy.optimize import minimize_scalar
    P = lambda th: BEM(v, w, th)[3] * w * eff  # noqa: E731
    ths = np.linspace(0, 0.35, 141)
    feas = [t for t in ths if BEM(v, w, t)[0] <= Tmax]
    if not feas:
        feas = list(np.linspace(0.35, np.pi / 2, 200))
    Ps = np.array([P(t) for t in feas])
    i = int(np.argmax(Ps))
    if i == 0 and BEM(v, w, 0.0)[0] > Tmax:
        # thrust constraint active (peak shaving): the optimum sits on T(θ) = Tmax
        from scipy.optimize import brentq
        t1 = feas[0]
        t0 = max(t1 - (ths[1] - ths[0]), 0.0)
        return brentq(lambda t: BEM(v, w, t)[0] - Tmax, t0, t1, xtol=1e-14)
    lo = feas[max(i - 1, 0)]
    hi = feas[min(i + 1, len(feas) - 1)]
    if hi > lo:
        r = minimize_scalar(lambda t: -P(t), bounds=(lo, hi), method="bounded", options=dict(xatol=1e-10))
        th = float(r.x)
        if P(th) < Ps[i]:
            th = feas[i]
    else:
        th = feas[i]
    if th < 1e-6 and P(0.0) >= P(th):
        th = 0.0
    return th


# ------------------------------------------------------------------------------------------------
def Controller(WTcomponents, bladedata, SteadyStates, outdir=None, name="IEA15MW"):
    """``control/Controller_IEA15MW.m`` -> ``Ctrl`` (ROSCO, Baseline, YawControl)."""
    from scipy.optimize import minimize_scalar  # noqa: F401
    from ..mooring.nlstatic import fminsearch

    torqueMaxRate = 4.5e6
    thetaMaxRate = np.deg2rad(7)
    omegaFilter = {"A": np.array([[-5.0, -5.0], [1.0, 0.0]]), "B": np.array([[1.0], [0.0]]),
                   "C": np.array([[0.0, 5.0]]), "D": 0.0}
    wn_C, csi_C = 0.12, 1.5
    wn_th_R, csi_th_R = 0.33, 5.1
    kb, kt = 1.0, 1e-3
    KV = 0.31
    windFilter = {"A": np.array([[-1.0, -0.25], [1.0, 0.0]]), "B": np.array([[1.0], [0.0]]),
                  "C": np.array([[0.0, 0.25]]), "D": 0.0}
    pitchFilter = {"A": 6.0, "B": 10.0}
    SPSFilter = {"A": 1 / 1.6}
    wn_th_BL, csi_th_BL = 0.15, 0.3
    Ctrl = {"YawControl": {"maxYawRate": 0.5 * np.pi / 180, "Kp": 0.05, "Ki": 0.001, "Kd": 1000.0,
                           "tau_system": 20.0}}
    delta_rel = 1e-6
    d = _bem_data_pre(WTcomponents, bladedata, rho_air=1.225, root_tol_rel=1 / 40, maxit=12,
                      func_tol2=1e-3, root_tol_rel2=1 / 40, maxit2=50, eps=1e-6)
    BEM = lambda v, w, th: bem_rotor_steady(v, w, th, d)  # noqa: E731
    Irot = WTcomponents["Inertia_Rotor_cogHub"]
    eff = WTcomponents["gen_eff"]
    om_dot = lambda C, v, w, th: (BEM(v, w, th)[3] - C) / Irot  # noqa: E731
    # ---------------- ROSCO
    SS = {k: np.asarray(v) for k, v in SteadyStates["ROSCO"]["SS"].items()}
    n = len(SS["WINDSPEED"])
    A_om = np.zeros(n); B_th = np.zeros(n)
    for i in range(n):
        dw = delta_rel * SS["ROTSPD"][i]
        A_om[i] = (om_dot(SS["TORQUE"][i], SS["WINDSPEED"][i], SS["ROTSPD"][i] + dw, SS["BLADEPITCH"][i])
                   - om_dot(SS["TORQUE"][i], SS["WINDSPEED"][i], SS["ROTSPD"][i] - dw, SS["BLADEPITCH"][i])) / 2 / dw
        dth = delta_rel * SS["BLADEPITCH"][i] + delta_rel * float(SS["BLADEPITCH"][i] == 0)
        B_th[i] = (om_dot(SS["TORQUE"][i], SS["WINDSPEED"][i], SS["ROTSPD"][i], SS["BLADEPITCH"][i] + dth)
                   - om_dot(SS["TORQUE"][i], SS["WINDSPEED"][i], SS["ROTSPD"][i], SS["BLADEPITCH"][i] - dth)) / 2 / dth
    B_C = -1 / Irot
    rated = SS["WINDSPEED"] == SS["v_rated"]
    above = SS["WINDSPEED"] >= SS["v_rated"]
    KP_tau = 1 / B_C * (2 * csi_C * wn_C + A_om[rated][0])
    KI_tau = 1 / B_C * wn_C ** 2
    theta = SS["BLADEPITCH"][above]
    KP_theta = 1 / B_th[above] * (2 * csi_th_R * wn_th_R + A_om[above])
    KI_theta = 1 / B_th[above] * wn_th_R ** 2
    theta_min = SS["BLADEPITCH"].copy()
    th0 = 0.0
    idx = int(np.where(rated)[0][0])
    Tmax = SS["THRUST"].max()
    for i in range(idx + 1, n):
        x, *_ = fminsearch(lambda th: abs(BEM(SS["WINDSPEED"][i], SS["ROTSPD"][i], float(th[0]))[0] - Tmax), [th0])
        theta_min[i] = x[0]
        th0 = theta_min[i]
    Ctrl["ROSCO"] = dict(TSR_opt=SS["TSR_opt"], Rtip=float(np.asarray(bladedata["radius"]).ravel()[-1]),
                         omegaMax=SS["ROTSPD"][-1], omegaMin=SS["ROTSPD"][0], torqueMax=SS["TORQUE"][-1],
                         KV=KV, thetaMaxRate=thetaMaxRate, torqueMaxRate=torqueMaxRate, SPS_kb=kb, SPS_kt=kt,
                         WS=SS["WINDSPEED"], theta=theta, KP_tau=KP_tau, KI_tau=KI_tau, KP_theta=KP_theta,
                         KI_theta=KI_theta, MINBLADEPITCH=theta_min, windFilter=windFilter,
                         omegaFilter=omegaFilter, pitchFilter=pitchFilter, SPSFilter=SPSFilter, SS=SS)
    # ---------------- Baseline
    SS = {k: np.asarray(v) for k, v in SteadyStates["Baseline"]["SS"].items()}
    og, ii = np.unique(SS["ROTSPD"], return_index=True)
    omega_gen = np.concatenate([[0, SS["ROTSPD"][0] - 1e-5], og, [SS["ROTSPD"][-1] * 1.5]])
    Cgen = np.concatenate([[0, 0], SS["TORQUE"][ii], [SS["TORQUE"][-1]]])
    KP = -2 * Irot * csi_th_BL * wn_th_BL * SS["ROTSPD"][-1]
    KI = -Irot * wn_th_BL ** 2 * SS["ROTSPD"][-1]
    idx = int(np.where(SS["WINDSPEED"] == SS["v_rated"])[0][0])
    theta = SS["BLADEPITCH"][idx:]
    PS = np.zeros(len(theta))
    for i in range(idx, len(SS["WINDSPEED"])):
        dth = delta_rel * SS["BLADEPITCH"][i] + delta_rel * float(SS["BLADEPITCH"][i] == 0)
        P2 = BEM(SS["WINDSPEED"][i], SS["ROTSPD"][i], SS["BLADEPITCH"][i] + dth)[3] * SS["ROTSPD"][i] * eff
        P1 = BEM(SS["WINDSPEED"][i], SS["ROTSPD"][i], SS["BLADEPITCH"][i] - dth)[3] * SS["ROTSPD"][i] * eff
        PS[i - idx] = (P2 - P1) / 2 / dth
    c = np.polyfit(theta, PS, 2)
    Ctrl["Baseline"] = dict(omega_gen=omega_gen, Cgen=Cgen, omegaMax=SS["ROTSPD"][-1],
                            torqueMaxRate=torqueMaxRate, thetaMaxRate=thetaMaxRate, KP=KP, KI=KI,
                            c1=c[0], c2=c[1], c3=c[2], omegaFilter=omegaFilter, SS=SS,
                            PitchSensitivity=PS)
    if outdir is not None:
        save_struct(Path(outdir) / f"Control_{name}.mat", "Ctrl", Ctrl)
    return Ctrl


# ------------------------------------------------------------------------------------------------
def _isoutlier_movmedian(Z, window, axis):
    """MATLAB ``isoutlier(Z,'movmedian',window,dim)``: |z - movmedian| > 3 * 1.4826 * movMAD."""
    Z = np.moveaxis(np.asarray(Z, float), axis, 0)
    n = Z.shape[0]
    kb, kf = (window - 1) // 2, window // 2   # odd window: centred
    out = np.zeros_like(Z, bool)
    for i in range(n):
        seg = Z[max(0, i - kb):min(n, i + kf + 1)]
        med = np.median(seg, axis=0)
        mad = 1.482602218505602 * np.median(np.abs(seg - med), axis=0)
        out[i] = np.abs(Z[i] - med) > 3 * mad
    return np.moveaxis(out, 0, axis)


def _spline2(x, y, Z, xi, yi):
    """interp2(X,Y,Z,XI,YI,'spline') on a grid: tensor not-a-knot spline (rows=y, cols=x)."""
    from scipy.interpolate import CubicSpline

    def sp(xx, vv, xq, ax):
        if len(xx) < 2:
            raise ValueError("not enough points")
        if len(xx) < 4:
            return np.apply_along_axis(lambda v: np.polyval(np.polyfit(xx, v, len(xx) - 1), xq), ax, vv)
        return CubicSpline(xx, vv, axis=ax, bc_type="not-a-knot")(xq)
    T = sp(x, Z, xi, 1)
    return sp(y, T, yi, 0)


def AeroLoads(WTcomponents, bladedata, SteadyStates, outdir=None, name="IEA15MW"):
    """``aeroloads/AeroLoads_IEA15MW.m`` -> ``aeroloads`` (blade-root load look-up tables)."""
    wind_vec = np.arange(-2, 25.0 + 0.25, 0.5)
    o_discr, theta_discr = 17, 15
    o_A, theta_A = 3.6 * np.pi / 30, 12 * np.pi / 180
    window = 7
    d = _bem_data_pre(WTcomponents, bladedata, rho_air=1.225, root_tol_rel=1 / 200, maxit=20,
                      func_tol2=1e-5, root_tol_rel2=1 / 200, maxit2=200, eps=1e-6)
    o_discr += int(o_discr % 2 == 0)
    theta_discr += int(theta_discr % 2 == 0)
    omegaerr = np.linspace(-o_A, o_A, o_discr)
    bperr = np.linspace(-theta_A, theta_A, theta_discr)
    wind_vec = np.unique(np.concatenate([[0.0], wind_vec]))
    out = {}
    for ctrl in ("ROSCO", "Baseline"):
        SS = SteadyStates[ctrl]["SS"]
        ws = np.concatenate([[0.0], np.asarray(SS["WINDSPEED"])])
        from .wind import _interp_extrap
        omega_vec = np.maximum(0, _interp_extrap(ws, np.concatenate([[0.0], SS["ROTSPD"]]), wind_vec))
        bp_vec = np.maximum(0, _interp_extrap(ws, np.concatenate([[0.0], SS["BLADEPITCH"]]), wind_vec))
        F = np.zeros((len(wind_vec), o_discr, theta_discr, 6))
        for i in range(len(wind_vec)):
            for ii in range(o_discr):
                for iii in range(theta_discr):
                    F[i, ii, iii] = bem_blade_2d(wind_vec[i], omega_vec[i] + omegaerr[ii], bp_vec[i] + bperr[iii], d)
        Fno = np.zeros_like(F)
        for c in range(6):
            for j in range(len(wind_vec)):
                Z = F[j, :, :, c].copy()
                oi = _isoutlier_movmedian(Z, window, 0)
                oj = _isoutlier_movmedian(Z, window, 1)
                both = oi & oj
                ri, cj = np.where(both)
                keep_r = np.setdiff1d(np.arange(o_discr), np.unique(ri))
                keep_c = np.setdiff1d(np.arange(theta_discr), np.unique(cj))
                try:
                    if not both.any():
                        raise ValueError
                    Zi = _spline2(bperr[keep_c], omegaerr[keep_r], Z[np.ix_(keep_r, keep_c)], bperr, omegaerr)
                    Z[both] = Zi[both]
                    Fno[j, :, :, c] = Z
                except Exception:
                    Fno[j, :, :, c] = F[j, :, :, c]
        out[ctrl] = dict(SS=SS, wind_vec=wind_vec, omega_vec=omega_vec, bladepitch_vec=bp_vec,
                         omegaerr=omegaerr, bladepitcherr=bperr, F_aero=Fno)
    if outdir is not None:
        save_struct(Path(outdir) / f"Aeroloads_{name}.mat", "aeroloads", out)
    return out


def WindTurbineMaker(windturbine_dir, aeroloads=True):
    """``windTurbine/WindTurbineMaker.m`` for ``WindTurbine_type = 'IEA15MW'``."""
    wd = Path(windturbine_dir)
    tp, ctl, aer = wd / "turbine_properties", wd / "control", wd / "aeroloads"
    W = WTproperties_IEA15MW(tp)
    bd = BladeData(W, tp / "BladeData" / "IEA-15MW", tp)
    SS = Steady_States(W, bd, ctl)
    Ctrl = Controller(W, bd, SS, ctl)
    res = dict(WTcomponents=W, bladedata=bd, SteadyStates=SS, Ctrl=Ctrl)
    if aeroloads:
        res["aeroloads"] = AeroLoads(W, bd, SS, aer)
    return res


# ------------------------------------------------------------------------------------------------
def MooringLUTMaker(outdir=None, X=None, Y=None, Z=None, RX=None, RY=None, RZ=None):
    """``mooring/MooringLUTMaker.m``: 6-D quasi-static catenary mooring load table + linearisation.

    Uses the MATLAB-exact ``fminsearch`` port (slow in pure Python for the full default grid of
    55125 poses; pass coarser breakpoints for quick use).
    """
    from ..mooring.nlstatic import fminsearch

    rho, g, depth, dd, lma = 1025.0, 9.80665, 200.0, 0.333, 685.0
    nl = 3
    nodes = np.array([[-58.0, 0, -14], [-837.0, 0, -np.inf]]).T
    L, EA, CB = 850.0, 3.27e9, 1.0
    HV_try = np.array([1e6, 2e6])
    LUT = dict(X=np.arange(-10, 20.1, 5.0) if X is None else np.asarray(X, float),
               Y=np.arange(-15, 15.1, 5.0) if Y is None else np.asarray(Y, float),
               Z=np.arange(-10, 10.1, 2.5) if Z is None else np.asarray(Z, float),
               RX=np.deg2rad(np.arange(-5, 15.1, 5.0)) if RX is None else np.asarray(RX, float),
               RY=np.deg2rad(np.arange(-5, 15.1, 5.0)) if RY is None else np.asarray(RY, float),
               RZ=np.deg2rad(np.arange(-10, 10.1, 5.0)) if RZ is None else np.asarray(RZ, float))
    beta = np.linspace(0, 360 * (1 - 1 / nl), nl)
    w = (lma - np.pi * dd ** 2 / 4 * rho) * g
    nodes[nodes == -np.inf] = -depth
    N = np.tile(nodes, (1, nl))
    for i in range(1, nl):
        cb, sb = math.cos(math.radians(beta[i])), math.sin(math.radians(beta[i]))
        N[:, 2 * i:2 * i + 2] = np.array([[cb, -sb, 0], [sb, cb, 0], [0, 0, 1]]) @ N[:, 2 * i:2 * i + 2]

    def calc_HV(HV, h, r):
        LB = L - HV[1] / w
        if LB > 0:
            gg = LB - HV[0] / CB / w
            lam = float(gg > 0) * gg
            x = LB + HV[0] / w * math.asinh(w * (L - LB) / HV[0]) + HV[0] * L / EA + CB * w / 2 / EA * (gg * lam - LB ** 2)
            z = HV[0] / w * (math.sqrt(1 + (w * (L - LB) / HV[0]) ** 2) - 1) + w * (L - LB) ** 2 / 2 / EA
        else:
            Va = HV[1] - w * L
            x = HV[0] / w * (math.asinh((Va + w * L) / HV[0]) - math.asinh(Va / HV[0])) + HV[0] * L / EA
            z = HV[0] / w * (math.sqrt(1 + ((Va + w * L) / HV[0]) ** 2) - math.sqrt(1 + (Va / HV[0]) ** 2)) \
                + (Va * L + w * L ** 2 / 2) / EA
        return math.sqrt((x - r) ** 2 + (z - h) ** 2)

    from ..mooring.nlstatic import Rzyx
    shape = tuple(len(LUT[k]) for k in ("X", "Y", "Z", "RX", "RY", "RZ"))
    FF = np.zeros(shape + (6,))
    for idx in np.ndindex(*shape):
        i, l_, j, n_, k, o = idx
        R = Rzyx(LUT["RZ"][o], LUT["RY"][k], LUT["RX"][n_])
        Fm = np.zeros(6)
        for m in range(nl):
            fl = R @ N[:, 2 * m]
            DX = N[:, 2 * m + 1] - (fl + np.array([LUT["X"][i], LUT["Y"][l_], LUT["Z"][j]]))
            h, r = abs(DX[2]), float(np.linalg.norm(DX[:2]))
            HV, *_ = fminsearch(lambda hv: calc_HV(hv, h, r), HV_try, MaxIter=150, TolFun=1e-5, TolX=1e-5)
            alpha = math.atan(DX[1] / DX[0]) + math.pi * (DX[0] < 0)
            F = np.array([HV[0] * math.cos(alpha), HV[0] * math.sin(alpha), -HV[1]])
            Fm += np.concatenate([F, np.cross(fl, F)])
        FF[idx] = Fm
    for c, key in enumerate(("FX", "FY", "FZ", "MX", "MY", "MZ")):
        LUT[key] = FF[..., c]
    K, x0, F0 = lineariseMatrix(LUT, np.zeros(6))
    LUT_out = dict(LUT)
    if outdir is not None:
        save_struct(Path(outdir) / "Mooring_IEA15MW_VolturnUS.mat", "moor_LUT", LUT_out)
    return LUT_out, K


def lineariseMatrix(LUT, x0):
    """``lineariseMatrix`` of MooringLUTMaker.m: central (or one-sided) difference stiffness."""
    keys = ("X", "Y", "Z", "RX", "RY", "RZ")
    F = ("FX", "FY", "FZ", "MX", "MY", "MZ")
    i0 = [int(np.argmin(np.abs(x0[i] - np.asarray(LUT[k])))) for i, k in enumerate(keys)]
    x0a = np.array([LUT[k][i0[i]] for i, k in enumerate(keys)])
    F0 = np.array([LUT[f][tuple(i0)] for f in F])
    K = np.zeros((6, 6))
    for i in range(6):
        for j in range(6):
            n = len(LUT[keys[j]])
            ip = list(i0); im = list(i0)
            if 0 < i0[j] < n - 1:
                ip[j] += 1; im[j] -= 1
            elif i0[j] < n - 1:
                ip[j] += 1
            elif i0[j] > 0:
                im[j] -= 1
            else:
                continue
            K[i, j] = -(LUT[F[i]][tuple(ip)] - LUT[F[i]][tuple(im)]) / (LUT[keys[j]][ip[j]] - LUT[keys[j]][im[j]])
    return K, x0a, F0


# ------------------------------------------------------------------------------------------------
def mostIO(mostdata_dir, turbsim=True, mooring=False, windturbine=True, aeroloads=True, **kw):
    """Port of ``mostData/mostIO.m``. The mooring LUT (not used by the MOST app, which uses the
    MooringNLStatic block) is off by default because of its pure-Python cost."""
    from .wind import RunTurbsim
    md = Path(mostdata_dir)
    res = {}
    if turbsim:
        res["Wind"] = RunTurbsim(md / "turbSim", **kw.get("turbsim_kw", {}))
    if mooring:
        res["moor_LUT"] = MooringLUTMaker(md / "mooring", **kw.get("mooring_kw", {}))
    if windturbine:
        res.update(WindTurbineMaker(md / "windTurbine", aeroloads=aeroloads))
    return res
