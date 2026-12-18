"""BEMIO ``.h5`` I/O: writeBEMIOH5.m, readBEMIOH5.m, readH5ToStruct.m and rebuildHydroStruct.m.

Layout convention
-----------------
MATLAB writes ``permute(X, [k ... 2 1])`` with ``h5write``; because HDF5 is row-major and MATLAB
column-major, h5py then sees exactly the MATLAB array ``X`` (``hydro`` dimension order), padded
with trailing singleton dimensions up to the permutation length. MATLAB row vectors (``T``, ``w``,
``ra_t``, ``cb(:,i)'``, ...) appear as ``(n, 1)`` datasets and scalars as ``(1, 1)``. All numeric
datasets are float64, strings are scalar fixed-length NULLTERM ASCII, and every numeric dataset
carries variable-length ASCII ``description``/``units`` attributes (null dataspace when empty)
– exactly what ``h5create``/``h5write``/``h5writeatt`` produce, so MATLAB WEC-Sim can read the
files written here and vice versa.
"""
from __future__ import annotations

import os
from pathlib import Path

import h5py
import numpy as np

from ._util import Struct
from .hydrodata import HydroData

__all__ = ["write_bemio_h5", "read_bemio_h5", "read_h5_to_struct", "rebuild_hydro_struct"]


# ----------------------------------------------------------------------------------------------
# writer
# ----------------------------------------------------------------------------------------------
def _write_text(f: h5py.File, path: str, text: str) -> None:
    """``writeH5Text``: scalar dataset, H5T_C_S1 of size numel(data), NULLTERM, ASCII."""
    grp_path, name = path.rsplit("/", 1)
    grp = f.require_group(grp_path) if grp_path else f
    data = text.encode("ascii")
    tid = h5py.h5t.C_S1.copy()
    tid.set_size(max(len(data), 1))
    tid.set_strpad(h5py.h5t.STR_NULLTERM)
    sid = h5py.h5s.create(h5py.h5s.SCALAR)
    did = h5py.h5d.create(grp.id, name.encode(), tid, sid)
    did.write(h5py.h5s.ALL, h5py.h5s.ALL, np.array(data, dtype=f"S{max(len(data), 1)}"), mtype=tid)


_VSTR = h5py.string_dtype("ascii")


def _write_param(f: h5py.File, path: str, values, description: str, units: str, ndim: int = 2) -> None:
    """``writeH5Parameter``: float64 dataset + description/units attributes.

    ``values`` is the MATLAB array *before* the permute in writeBEMIOH5.m, in MATLAB order;
    ``ndim`` is the length of the permutation (trailing singleton dims are padded).
    """
    a = np.asarray(values, dtype=float)
    if a.ndim < ndim:
        a = a.reshape(a.shape + (1,) * (ndim - a.ndim))
    ds = f.create_dataset(path.lstrip("/"), data=a, dtype="<f8")
    for key, val in (("description", description), ("units", units)):
        if val:
            ds.attrs.create(key, data=val, dtype=_VSTR)
        else:
            ds.attrs.create(key, data=h5py.Empty(_VSTR))


def _row(x) -> np.ndarray:
    """A MATLAB 1xN row vector as written by h5write -> h5py shape (N, 1)."""
    return np.atleast_1d(np.asarray(x, dtype=float)).ravel()[:, None]


def write_bemio_h5(hydro: HydroData, filename: str | os.PathLike | None = None) -> Path:
    """Write ``hydro`` to a BEMIO ``.h5`` file; mirror of ``writeBEMIOH5.m``.

    ``filename`` defaults to ``hydro.file + '.h5'`` in the current directory (as MATLAB).
    Returns the path written.
    """
    print("Writing data in h5 format...")
    filename = Path(filename) if filename is not None else Path(f"{hydro.file}.h5")
    nb = int(hydro.Nb)
    with h5py.File(filename, "w") as f:
        _write_text(f, "bem_data/code", str(hydro.code))
        for i in range(nb):
            _write_text(f, f"body{i + 1}/properties/name", str(hydro.body[i]))
        h_inf = np.isinf(hydro.h)
        if h_inf:
            _write_text(f, "simulation_parameters/water_depth", "infinite")

        P = _write_param
        P(f, "/simulation_parameters/scaled", 0, "", "")
        P(f, "/simulation_parameters/g", hydro.g, "Gravitational acceleration", "m/s^2")
        P(f, "/simulation_parameters/rho", hydro.rho, "Water density", "kg/m^3")
        P(f, "/simulation_parameters/T", _row(hydro.T), "Wave periods", "s")
        P(f, "/simulation_parameters/w", _row(hydro.w), "Wave frequencies", "rad/s")
        if not h_inf:
            P(f, "/simulation_parameters/water_depth", hydro.h, "Water depth", "m")
        P(f, "/simulation_parameters/wave_dir", _row(hydro.theta), "Wave direction", "deg")

        n = 0
        m_add = 0
        dof = np.asarray(hydro.dof, dtype=int)
        has_gbm = hydro.gbm is not None
        for i in range(nb):
            m = int(dof[i])
            b = f"/body{i + 1}"
            s = slice(n, n + m)
            P(f, f"{b}/properties/body_number", i + 1, "Number of rigid body from the BEM simulation", "")
            P(f, f"{b}/properties/cb", _row(hydro.cb[:, i]), "Center of buoyancy", "m")
            P(f, f"{b}/properties/cg", _row(hydro.cg[:, i]), "Center of gravity", "m")
            P(f, f"{b}/properties/disp_vol", np.ravel(hydro.Vo)[i], "Displaced volume", "m^3")
            P(f, f"{b}/properties/dof", m, "Degrees of freedom", "")
            P(f, f"{b}/properties/dof_start", m_add + 1, "Degrees of freedom", "")
            P(f, f"{b}/properties/dof_end", m_add + m, "Degrees of freedom", "")
            if has_gbm:
                P(f, f"{b}/properties/mass", hydro.gbm[s, :, 0], "Generalized body modes mass", "kg", 3)
                P(f, f"{b}/properties/damping", hydro.gbm[s, :, 1], "Generalized body modes damping", "N-s/m", 3)
                P(f, f"{b}/properties/stiffness", hydro.gbm[s, :, 2], "Generalized body modes stiffness", "N/m", 3)
                P(f, f"{b}/hydro_coeffs/linear_restoring_stiffness", hydro.gbm[s, m_add:m_add + m, 3],
                  "Hydrostatic stiffness (normalized by rho*g)", "N/m", 3)
            else:
                P(f, f"{b}/hydro_coeffs/linear_restoring_stiffness", hydro.Khs[:, :, i],
                  "Hydrostatic stiffness matrix (normalized by rho*g)", "N/m")
            m_add += m
            hc = f"{b}/hydro_coeffs"
            P(f, f"{hc}/added_mass/inf_freq", hydro.Ainf[s, :], "Infinite frequency added mass (normalized by rho)", "kg")
            P(f, f"{hc}/added_mass/all", hydro.A[s], "Added mass (normalized by rho)", "kg", 3)
            ex = f"{hc}/excitation"
            P(f, f"{ex}/im", hydro.ex_im[s], "Imaginary component of excitation force (normalized by rho*g)", "N", 3)
            P(f, f"{ex}/mag", hydro.ex_ma[s], "Magnitude of excitation force (normalized by rho*g)", "N", 3)
            P(f, f"{ex}/phase", hydro.ex_ph[s], "Phase angle of excitation force", "rad", 3)
            P(f, f"{ex}/re", hydro.ex_re[s], "Real component of excitation force (normalized by rho*g)", "N", 3)
            P(f, f"{ex}/scattering/im", hydro.sc_im[s], "Imaginary component of scattering force (normalized by rho*g)", "N", 3)
            P(f, f"{ex}/scattering/mag", hydro.sc_ma[s], "Magnitude of scattering force (normalized by rho*g)", "N", 3)
            P(f, f"{ex}/scattering/phase", hydro.sc_ph[s], "Phase angle of scattering force", "rad", 3)
            P(f, f"{ex}/scattering/re", hydro.sc_re[s], "Real component of scattering force (normalized by rho*g)", "N", 3)
            P(f, f"{ex}/froude-krylov/im", hydro.fk_im[s], "Imaginary component of Froude-Krylov force (normalized by rho*g)", "N", 3)
            P(f, f"{ex}/froude-krylov/mag", hydro.fk_ma[s], "Magnitude of Froude-Krylov force (normalized by rho*g)", "N", 3)
            P(f, f"{ex}/froude-krylov/phase", hydro.fk_ph[s], "Phase angle of Froude-Krylov force", "rad", 3)
            P(f, f"{ex}/froude-krylov/re", hydro.fk_re[s], "Real component of Froude-Krylov force (normalized by rho*g)", "N", 3)
            P(f, f"{ex}/impulse_response_fun/f", hydro.ex_K[s], "Impulse response function", "", 3)
            P(f, f"{ex}/impulse_response_fun/t", _row(hydro.ex_t), "Time vector for the impulse resonse function", "s")
            P(f, f"{ex}/impulse_response_fun/w", _row(hydro.ex_w),
              "Interpolated frequencies used to compute the impulse response function", "rad/s")

            if hydro.QTFs is not None and i < len(hydro.QTFs) and len(hydro.QTFs[i].get("Diff", []) or []) > 0:
                q = hydro.QTFs[i]
                base = f"{ex}/QTF{i + 1}"
                for d in range(m):
                    for kind, lst in (("Sum", q.Sum), ("Diff", q.Diff)):
                        e = lst[d]
                        pre = f"{base}/{kind}{d + 1}"
                        desc = {"PER_i": ("Periodic Time of QTF", "s"), "BETA_i": ("ith Wave direction", ""),
                                "BETA_j": ("jth Wave direction", ""),
                                "PHS_F_ij": ("Phase of QTF", "s" if kind == "Sum" else ""),
                                "Re_F_ij": ("Real component of QTF Coeffcients", ""),
                                "Im_F_ij": ("Imaginary component of QTF Coeffcients", "")}
                        for fld, (ds, un) in desc.items():
                            # column vectors (n x 1) in MATLAB -> h5py (1, n)
                            P(f, f"{pre}/{fld}", np.asarray(e[fld], dtype=float).ravel()[None, :], ds, un)

            for fld, grp, desc in (("md_mc", "momentum_conservation", "Value of mean drift force (momentum conservation)"),
                                   ("md_cs", "control_surface", "Value of mean drift force (control surface)"),
                                   ("md_pi", "pressure_integration", "Value of mean drift force (pressure integration)")):
                v = getattr(hydro, fld)
                if v is not None:
                    P(f, f"{hc}/mean_drift/{grp}/val", v[s], desc, "", 3)

            rd = f"{hc}/radiation_damping"
            P(f, f"{rd}/all", hydro.B[s], "Radiation damping (normalized by rho*w)", "N-s/m", 3)
            P(f, f"{rd}/impulse_response_fun/K", hydro.ra_K[s], "Impulse response function", "", 3)
            P(f, f"{rd}/impulse_response_fun/t", _row(hydro.ra_t), "Time vector for the impulse resonse function", "s")
            P(f, f"{rd}/impulse_response_fun/w", _row(hydro.ra_w),
              "Interpolated frequencies used to compute the impulse response function", "rad/s")
            if hydro.ss_A is not None:
                P(f, f"{rd}/state_space/A/all", hydro.ss_A[s], "State Space A Coefficient", "", 4)
                P(f, f"{rd}/state_space/B/all", hydro.ss_B[s], "State Space B Coefficient", "", 4)
                P(f, f"{rd}/state_space/C/all", hydro.ss_C[s], "State Space C Coefficient", "", 4)
                P(f, f"{rd}/state_space/D/all", hydro.ss_D[s], "State Space D Coefficient", "")
                P(f, f"{rd}/state_space/K/all", hydro.ss_K[s], "State Space K Coefficient", "", 4)
                P(f, f"{rd}/state_space/it", hydro.ss_O[s], "Order of state space realization", "")
                P(f, f"{rd}/state_space/r2t", hydro.ss_R2[s], "State space curve fitting R**2 value", "")
                P(f, f"{rd}/state_space/conv", hydro.ss_conv[s], "State space conversion status", "")
            n += m
    return filename


# ----------------------------------------------------------------------------------------------
# readers
# ----------------------------------------------------------------------------------------------
def _ds(f: h5py.File, path: str):
    """Dataset value (h5py order == MATLAB ``reverseDimensionOrder(h5read(...))`` order) or None."""
    path = path.lstrip("/")
    if path not in f:
        return None
    v = f[path][()]
    if isinstance(v, bytes):
        return v.decode("ascii", errors="replace").rstrip("\x00")
    if isinstance(v, np.ndarray) and v.dtype.kind in "SO":
        x = v.ravel()[0]
        return x.decode() if isinstance(x, bytes) else str(x)
    return np.asarray(v)


def _vec(x) -> np.ndarray | None:
    return None if x is None else np.asarray(x, dtype=float).ravel()


def _scalar(x):
    if x is None or isinstance(x, str):
        return x
    return float(np.asarray(x).ravel()[0])


def _drop_trailing(x: np.ndarray, keep: int = 3) -> np.ndarray:
    """MATLAB drops trailing singleton dims (beyond the 2nd); applied to 4-D SS arrays."""
    while x.ndim > keep and x.shape[-1] == 1:
        x = x[..., 0]
    return x


def read_bemio_h5(filename: str | os.PathLike, number: int, meanDrift: int = 0) -> Struct:
    """Read body ``number`` (1-based) of a BEMIO ``.h5`` into the ``hydroData`` structure used by
    bodyClass; mirror of ``readBEMIOH5(filename, number, meanDrift)``.

    Returned layout (nested :class:`Struct`, MATLAB field names)::

        simulation_parameters: scaled, direction (Nh,), waterDepth ('infinite' | float),
                               w (Nf,), T (Nf,)  [+ rho, g: extra, not read by MATLAB]
        properties: name, number (+ alias body_number), centerGravity (3,), centerBuoyancy (3,),
                    volume, dof, dofStart, dofEnd (1-based ints, as in MATLAB)
        hydro_coeffs:
            linear_restoring_stiffness (6,6) [(dof,dof) with GBM]
            excitation: re, im (dof,Nh,Nf); impulse_response_fun: f (dof,Nh,Nt), t (Nt,)
                        QTFs: Sum/Diff (lists over dof of Struct(PER_i, BETA_i, BETA_j,
                        PHS_F_ij, Re_F_ij, Im_F_ij))  [only if present]
            added_mass: all (dof,6Nb,Nf), inf_freq (dof,6Nb)
            radiation_damping: all (dof,6Nb,Nf); impulse_response_fun: K (dof,6Nb,Nt), t (Nt,)
                               state_space: it (dof,6Nb), A.all (dof,6Nb,O,O),
                               B.all (dof,6Nb,O), C.all (dof,6Nb,1,O), D.all (dof,6Nb)
            mean_drift (dof,Nh,Nf): zeros (meanDrift=0), control surface (1),
                                    momentum conservation (2), pressure integration (3)
        gbm: mass, stiffness, damping  [only for generalised body modes]

    Optional groups (IRFs, state space, GBM, QTFs) are only present if in the file, exactly like
    the ``try`` blocks of readBEMIOH5.m.
    """
    number = int(number)
    b = f"/body{number}"
    hd = Struct(simulation_parameters=Struct(), properties=Struct(), hydro_coeffs=Struct())
    with h5py.File(filename, "r") as f:
        sp = hd.simulation_parameters
        sp.scaled = _scalar(_ds(f, "/simulation_parameters/scaled"))
        sp.direction = _vec(_ds(f, "/simulation_parameters/wave_dir"))
        sp.waterDepth = _scalar(_ds(f, "/simulation_parameters/water_depth"))
        sp.w = _vec(_ds(f, "/simulation_parameters/w"))
        sp.T = _vec(_ds(f, "/simulation_parameters/T"))
        if "simulation_parameters/rho" in f:
            sp.rho = _scalar(_ds(f, "/simulation_parameters/rho"))
        if "simulation_parameters/g" in f:
            sp.g = _scalar(_ds(f, "/simulation_parameters/g"))

        pr = hd.properties
        pr.name = _ds(f, f"{b}/properties/name")
        pr.number = _scalar(_ds(f, f"{b}/properties/body_number"))
        pr.body_number = pr.number
        pr.centerGravity = _vec(_ds(f, f"{b}/properties/cg"))
        pr.centerBuoyancy = _vec(_ds(f, f"{b}/properties/cb"))
        pr.volume = _scalar(_ds(f, f"{b}/properties/disp_vol"))
        pr.dof = 6
        pr.dofStart = (number - 1) * 6 + 1
        pr.dofEnd = (number - 1) * 6 + 6
        for key, h5name in (("dof", "dof"), ("dofStart", "dof_start"), ("dofEnd", "dof_end")):
            v = _ds(f, f"{b}/properties/{h5name}")
            if v is not None:
                pr[key] = int(round(_scalar(v)))

        hc = hd.hydro_coeffs
        hcb = f"{b}/hydro_coeffs"
        lrs = _ds(f, f"{hcb}/linear_restoring_stiffness")
        hc.linear_restoring_stiffness = _drop_trailing(lrs, 2)

        ex = hc.excitation = Struct()
        ex.re = _ds(f, f"{hcb}/excitation/re")
        ex.im = _ds(f, f"{hcb}/excitation/im")
        irf_f = _ds(f, f"{hcb}/excitation/impulse_response_fun/f")
        irf_t = _ds(f, f"{hcb}/excitation/impulse_response_fun/t")
        if irf_f is not None or irf_t is not None:
            ex.impulse_response_fun = Struct()
            if irf_f is not None:
                ex.impulse_response_fun.f = irf_f
            if irf_t is not None:
                ex.impulse_response_fun.t = _vec(irf_t)
            irf_w = _ds(f, f"{hcb}/excitation/impulse_response_fun/w")
            if irf_w is not None:     # frequency grid of the IRF (used by body-specific incident waves)
                ex.impulse_response_fun.w = _vec(irf_w)

        qbase = f"{hcb}/excitation/QTF{number}"
        if qbase.lstrip("/") in f:
            q = Struct(Sum=[], Diff=[])
            try:
                for d in range(1, pr.dof + 1):
                    for kind in ("Sum", "Diff"):
                        e = Struct()
                        for fld in ("PER_i", "BETA_i", "BETA_j", "PHS_F_ij", "Re_F_ij", "Im_F_ij"):
                            v = _ds(f, f"{qbase}/{kind}{d}/{fld}")
                            if v is None:
                                raise KeyError(fld)
                            e[fld] = _vec(v)
                        q[kind].append(e)
            except KeyError:
                pass
            ex.QTFs = q

        am = hc.added_mass = Struct()
        am.all = _ds(f, f"{hcb}/added_mass/all")
        am.inf_freq = _ds(f, f"{hcb}/added_mass/inf_freq")

        rd = hc.radiation_damping = Struct()
        rd.all = _ds(f, f"{hcb}/radiation_damping/all")
        K = _ds(f, f"{hcb}/radiation_damping/impulse_response_fun/K")
        t = _ds(f, f"{hcb}/radiation_damping/impulse_response_fun/t")
        if K is not None or t is not None:
            rd.impulse_response_fun = Struct()
            if K is not None:
                rd.impulse_response_fun.K = K
            if t is not None:
                rd.impulse_response_fun.t = _vec(t)
        ssb = f"{hcb}/radiation_damping/state_space"
        it = _ds(f, f"{ssb}/it")
        ss_parts = {k: _ds(f, f"{ssb}/{k}/all") for k in ("A", "B", "C", "D")}
        if it is not None or any(v is not None for v in ss_parts.values()):
            ss = rd.state_space = Struct()
            if it is not None:
                ss.it = it
            for k, v in ss_parts.items():
                if v is not None:
                    ss[k] = Struct(all=_drop_trailing(v, 3) if k in ("A", "B", "C") else v)

        # GBM (note the MATLAB indexing quirk: rows/cols dofStart+6:dofEnd of the per-body block)
        ds0, de0 = pr.dofStart, pr.dofEnd
        mats = {}
        try:
            for key in ("mass", "stiffness", "damping"):
                v = _ds(f, f"{b}/properties/{key}")
                if v is None:
                    raise KeyError(key)
                v = _drop_trailing(v, 2)
                if de0 > v.shape[0] or de0 > v.shape[1]:
                    raise IndexError(key)
                mats[key] = v[ds0 + 5:de0, ds0 + 5:de0]
            hd.gbm = Struct(**mats)
        except (KeyError, IndexError):
            if mats:  # MATLAB assigns field by field inside the try
                hd.gbm = Struct(**mats)

        md = int(meanDrift)
        if md == 0:
            hc.mean_drift = 0.0 * ex.re
        elif md in (1, 2, 3):
            grp = {1: "control_surface", 2: "momentum_conservation", 3: "pressure_integration"}[md]
            v = _ds(f, f"{hcb}/mean_drift/{grp}/val")
            if v is None:
                raise KeyError(f"{hcb}/mean_drift/{grp}/val not found in {filename}")
            hc.mean_drift = v
        else:
            raise ValueError(f"Wrong flag for mean drift force in body({number}).")
    return hd


def read_h5_to_struct(filename: str | os.PathLike) -> HydroData:
    """Read a whole BEMIO ``.h5`` back into a :class:`HydroData`; mirror of ``readH5ToStruct.m``
    (GBM matrices are re-assembled as the inverse of writeBEMIOH5)."""
    filename = Path(filename)
    h = HydroData()
    with h5py.File(filename, "r") as f:
        h.code = _ds(f, "/bem_data/code")
        h.file = filename.stem
        h.rho = _scalar(_ds(f, "/simulation_parameters/rho"))
        h.theta = _vec(_ds(f, "/simulation_parameters/wave_dir"))
        h.Nh = h.theta.size
        wd = _ds(f, "/simulation_parameters/water_depth")
        h.h = np.inf if isinstance(wd, str) and wd == "infinite" else _scalar(wd)
        h.w = _vec(_ds(f, "/simulation_parameters/w"))
        h.T = _vec(_ds(f, "/simulation_parameters/T"))
        h.g = _scalar(_ds(f, "/simulation_parameters/g"))
        h.Nf = h.w.size
        i = 1
        while f"body{i}/properties/name" in f:
            h.body.append(_ds(f, f"/body{i}/properties/name"))
            i += 1
        h.Nb = len(h.body)
        print(f"Number of bodies in h5 file = {h.Nb} ")
        dof = [int(round(_scalar(_ds(f, f"/body{i}/properties/dof")))) for i in range(1, h.Nb + 1)]
        h.dof = np.asarray(dof, dtype=int)
        nd = int(h.dof.sum())
        h.cg = np.zeros((3, h.Nb))
        h.cb = np.zeros((3, h.Nb))
        h.Vo = np.zeros(h.Nb)
        khs = []
        acc: dict[str, np.ndarray] = {}

        def put(name, b, s, path, extra_shape_from=None):
            v = _ds(f, path)
            if v is None:
                return
            if name not in acc:
                acc[name] = np.zeros((nd,) + v.shape[1:])
            acc[name][s] = v

        for bi in range(1, h.Nb + 1):
            b = f"/body{bi}"
            hc = f"{b}/hydro_coeffs"
            h.cg[:, bi - 1] = _vec(_ds(f, f"{b}/properties/cg"))
            h.Vo[bi - 1] = _scalar(_ds(f, f"{b}/properties/disp_vol"))
            h.cb[:, bi - 1] = _vec(_ds(f, f"{b}/properties/cb"))
            khs.append(_drop_trailing(_ds(f, f"{hc}/linear_restoring_stiffness"), 2))
            s0 = int(round(_scalar(_ds(f, f"{b}/properties/dof_start")))) - 1
            s1 = int(round(_scalar(_ds(f, f"{b}/properties/dof_end"))))
            s = slice(s0, s1)
            for name, path in (
                ("Ainf", "added_mass/inf_freq"), ("A", "added_mass/all"), ("B", "radiation_damping/all"),
                ("ex_ma", "excitation/mag"), ("ex_ph", "excitation/phase"), ("ex_re", "excitation/re"),
                ("ex_im", "excitation/im"), ("sc_ma", "excitation/scattering/mag"),
                ("sc_ph", "excitation/scattering/phase"), ("sc_re", "excitation/scattering/re"),
                ("sc_im", "excitation/scattering/im"), ("fk_ma", "excitation/froude-krylov/mag"),
                ("fk_ph", "excitation/froude-krylov/phase"), ("fk_re", "excitation/froude-krylov/re"),
                ("fk_im", "excitation/froude-krylov/im"), ("ra_K", "radiation_damping/impulse_response_fun/K"),
                ("ex_K", "excitation/impulse_response_fun/f"),
                ("ss_A", "radiation_damping/state_space/A/all"), ("ss_B", "radiation_damping/state_space/B/all"),
                ("ss_C", "radiation_damping/state_space/C/all"), ("ss_D", "radiation_damping/state_space/D/all"),
                ("ss_K", "radiation_damping/state_space/K/all"), ("ss_O", "radiation_damping/state_space/it"),
                ("ss_R2", "radiation_damping/state_space/r2t"), ("ss_conv", "radiation_damping/state_space/conv"),
                ("md_mc", "mean_drift/momentum_conservation/val"), ("md_cs", "mean_drift/control_surface/val"),
                ("md_pi", "mean_drift/pressure_integration/val"),
            ):
                put(name, bi, s, f"{hc}/{path}")
            for name, path in (("ra_t", "radiation_damping/impulse_response_fun/t"),
                               ("ra_w", "radiation_damping/impulse_response_fun/w"),
                               ("ex_t", "excitation/impulse_response_fun/t"),
                               ("ex_w", "excitation/impulse_response_fun/w")):
                v = _ds(f, f"{hc}/{path}")
                if v is not None:
                    setattr(h, name, _vec(v))
            mass = _ds(f, f"{b}/properties/mass")
            if mass is not None:
                if "gbm" not in acc:
                    acc["gbm"] = np.zeros((nd, nd, 4))
                acc["gbm"][s, :, 0] = mass[..., 0]
                acc["gbm"][s, :, 1] = _ds(f, f"{b}/properties/damping")[..., 0]
                acc["gbm"][s, :, 2] = _ds(f, f"{b}/properties/stiffness")[..., 0]
                acc["gbm"][s, s, 3] = _drop_trailing(_ds(f, f"{hc}/linear_restoring_stiffness"), 2)
        if all(k.shape == (6, 6) for k in khs):
            h.Khs = np.stack(khs, axis=2)
        for name, v in acc.items():
            if name == "ss_K" and v.ndim == 4:
                v = v[..., 0]
            setattr(h, name, v)
    return h


def rebuild_hydro_struct(hydro: HydroData, iBod: int, meanDrift: int = 0) -> Struct:
    """Build the per-body ``hydroData`` directly from a ``hydro`` struct (no file round trip);
    mirror of ``rebuildHydroStruct(hydro, iBod, meanDrift)`` (``iBod`` is 1-based).

    Note: as in MATLAB, with generalised body modes ``linear_restoring_stiffness`` is
    ``gbm(dofStart:dofEnd, :, 4)`` here (all columns), not the square block written to .h5.
    """
    iBod = int(iBod)
    hd = Struct(simulation_parameters=Struct(), properties=Struct(), hydro_coeffs=Struct())
    sp = hd.simulation_parameters
    sp.scaled = 0
    sp.direction = np.atleast_1d(np.asarray(hydro.theta, dtype=float))
    sp.waterDepth = "infinite" if np.isinf(hydro.h) else float(hydro.h)
    sp.w = np.asarray(hydro.w, dtype=float)
    sp.T = np.asarray(hydro.T, dtype=float)
    sp.rho = hydro.rho
    sp.g = hydro.g
    pr = hd.properties
    pr.name = hydro.body if isinstance(hydro.body, str) else hydro.body[iBod - 1]
    pr.number = iBod
    pr.body_number = iBod
    pr.centerGravity = np.asarray(hydro.cg)[:, iBod - 1].copy()
    pr.centerBuoyancy = np.asarray(hydro.cb)[:, iBod - 1].copy()
    pr.volume = float(np.ravel(hydro.Vo)[iBod - 1])
    dof = np.asarray(hydro.dof, dtype=int)
    pr.dof = int(dof[iBod - 1])
    dofStart = int(dof[: iBod - 1].sum()) + 1 if iBod > 1 else 1
    dofEnd = dofStart - 1 + pr.dof
    pr.dofStart, pr.dofEnd = dofStart, dofEnd
    s = slice(dofStart - 1, dofEnd)
    hc = hd.hydro_coeffs
    if hydro.gbm is not None:
        hc.linear_restoring_stiffness = hydro.gbm[s, :, 3]
    else:
        hc.linear_restoring_stiffness = hydro.Khs[:, :, iBod - 1]
    ex = hc.excitation = Struct(re=hydro.ex_re[s], im=hydro.ex_im[s])
    if hydro.ex_K is not None or hydro.ex_t is not None:
        ex.impulse_response_fun = Struct()
        if hydro.ex_K is not None:
            ex.impulse_response_fun.f = hydro.ex_K[s]
        if hydro.ex_t is not None:
            ex.impulse_response_fun.t = np.asarray(hydro.ex_t).ravel()
        if getattr(hydro, "ex_w", None) is not None:
            ex.impulse_response_fun.w = np.asarray(hydro.ex_w).ravel()
    if hydro.QTFs is not None and iBod <= len(hydro.QTFs) and "Sum" in hydro.QTFs[iBod - 1]:
        q = hydro.QTFs[iBod - 1]
        keep = ("PER_i", "BETA_i", "BETA_j", "PHS_F_ij", "Re_F_ij", "Im_F_ij")
        ex.QTFs = Struct(Sum=[Struct(**{k: e[k] for k in keep}) for e in q.Sum[: pr.dof]],
                         Diff=[Struct(**{k: e[k] for k in keep}) for e in q.Diff[: pr.dof]])
    hc.added_mass = Struct(all=hydro.A[s], inf_freq=hydro.Ainf[s, :])
    rd = hc.radiation_damping = Struct(all=hydro.B[s])
    if hydro.ra_K is not None or hydro.ra_t is not None:
        rd.impulse_response_fun = Struct()
        if hydro.ra_K is not None:
            rd.impulse_response_fun.K = hydro.ra_K[s]
        if hydro.ra_t is not None:
            rd.impulse_response_fun.t = np.asarray(hydro.ra_t).ravel()
    if hydro.ss_A is not None:
        rd.state_space = Struct(it=hydro.ss_O[s], A=Struct(all=hydro.ss_A[s]),
                                B=Struct(all=_drop_trailing(hydro.ss_B[s], 3)),
                                C=Struct(all=hydro.ss_C[s]), D=Struct(all=hydro.ss_D[s]))
    if hydro.gbm is not None:
        g = slice(dofStart + 5, dofEnd)
        hd.gbm = Struct(mass=hydro.gbm[g, g, 0], damping=hydro.gbm[g, g, 1], stiffness=hydro.gbm[g, g, 2])
    md = int(meanDrift)
    if md == 0:
        hc.mean_drift = 0.0 * ex.re
    elif md == 1:
        hc.mean_drift = hydro.md_cs[s]
    elif md == 2:
        hc.mean_drift = hydro.md_mc[s]
    elif md == 3:
        hc.mean_drift = hydro.md_pi[s]
    else:
        raise ValueError(f"Wrong flag for mean drift force in body({iBod}).")
    return hd
