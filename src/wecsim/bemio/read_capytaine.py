"""readCAPYTAINE.m – read a Capytaine NetCDF (``.nc``) result file into a :class:`HydroData`."""
from __future__ import annotations

import os
import warnings
from pathlib import Path

import numpy as np

from ._util import read_raw_lines, textscan_floats
from .hydrodata import HydroData
from .normalize import add_default_plot_vars, normalize_bem

__all__ = ["read_capytaine", "read_netcdf"]

_STD_DOFS = ["surge", "sway", "heave", "roll", "pitch", "yaw"]


# ----------------------------------------------------------------------------------------------
# minimal NetCDF access (netCDF4 if installed, else h5py for NetCDF-4/HDF5 files)
# ----------------------------------------------------------------------------------------------
def read_netcdf(filename: str | os.PathLike) -> tuple[dict, dict]:
    """Return ``(variables, dimensions)`` where ``variables[name] = (dim_names, array)`` with
    dimensions in NetCDF (C) order and ``dimensions[name] = length``."""
    try:
        import netCDF4  # type: ignore
    except ImportError:  # pragma: no cover - exercised only without netCDF4
        netCDF4 = None
    if netCDF4 is not None:
        out = {}
        with netCDF4.Dataset(str(filename)) as ds:
            ds.set_auto_mask(False)
            ds.set_auto_chartostring(False)
            dims = {k: len(v) for k, v in ds.dimensions.items()}
            for name, var in ds.variables.items():
                out[name] = (tuple(var.dimensions), np.asarray(var[...]))
        return out, dims
    with open(filename, "rb") as fh:
        magic = fh.read(4)
    if magic[:3] == b"CDF":  # NetCDF-3 classic / 64-bit offset (Capytaine's default writer)
        from scipy.io import netcdf_file

        out = {}
        with netcdf_file(str(filename), "r", mmap=False) as nc:
            dims = {k: (v if v is not None else 0) for k, v in nc.dimensions.items()}
            for name, var in nc.variables.items():
                data = np.array(var.data)
                if data.dtype.kind in "fiu":
                    data = data.astype(data.dtype.newbyteorder("="))
                out[name] = (tuple(var.dimensions), data)
        return out, dims
    import h5py  # NetCDF-4 (HDF5) files

    out = {}
    dims = {}
    with h5py.File(filename, "r") as f:
        for name, obj in f.items():
            if not isinstance(obj, h5py.Dataset):
                continue
            if obj.attrs.get("CLASS", b"") == b"DIMENSION_SCALE":
                dims[name] = obj.shape[0] if obj.ndim else 0
                if b"This is a netCDF dimension but not a netCDF variable" in bytes(
                        np.atleast_1d(obj.attrs.get("NAME", b""))[0]):
                    continue
            dnames = tuple(Path(obj.dims[i][0].name).name if len(obj.dims[i]) else f"dim{i}"
                           for i in range(obj.ndim))
            out[name] = (dnames, obj[()])
    return out, dims


def _chars_to_str(a: np.ndarray) -> list[str]:
    """Char array (rows x strlen, S1) -> list of strings with NULs erased."""
    a = np.asarray(a)
    if a.dtype.kind == "S" and a.dtype.itemsize == 1:
        a2 = np.atleast_2d(a)
        return [b"".join(r.tolist()).decode("latin-1").replace("\x00", "") for r in a2]
    if a.ndim == 0:
        x = a.item()
        return [(x.decode() if isinstance(x, bytes) else str(x)).replace("\x00", "")]
    return [(x.decode() if isinstance(x, bytes) else str(x)).replace("\x00", "") for x in a.ravel()]


def _permute(var: tuple, order: list[str]) -> np.ndarray:
    dims, data = var
    return np.transpose(data, [dims.index(d) for d in order])


# ----------------------------------------------------------------------------------------------
def _sorted_dof_list(old_dofs: list[str], body_names: list[str]):
    """``sorted_dof_list`` local function of readCAPYTAINE.m (inds are 1-based, 0 = missing)."""
    body_names = [b.lower() for b in body_names]
    if len(body_names) == 1:
        if "+" in body_names[0]:
            split_names = body_names[0].split("+")
            sep = "__"
        else:
            split_names = [""]
            sep = ""
    else:
        split_names = body_names
        sep = "__"
    n_per_body = []
    sorted_dofs: list[str] = []
    for name in split_names:
        body_dofs = [d for d in old_dofs if (name + sep) in d]
        std_body = [name + sep + s for s in _STD_DOFS]
        gbm = [d for d in body_dofs if not any(s in d for s in std_body)]
        sorted_dofs += std_body + gbm
        n_per_body.append(len(body_dofs))
    inds = np.zeros(len(sorted_dofs), dtype=int)
    for j, od in enumerate(old_dofs):
        for i, sd in enumerate(sorted_dofs):
            if od.lower() == sd:
                inds[i] = j + 1
    reset = bool(np.any(inds != np.arange(1, len(sorted_dofs) + 1)))
    return sorted_dofs, inds, reset, n_per_body, split_names


def _reorder(tmp: np.ndarray, iinds, rinds, nd: int, reset: bool, tail_shape: tuple) -> np.ndarray:
    if not reset:
        return tmp
    out = np.zeros((nd, nd) + tail_shape)
    for j in range(nd):
        for k in range(nd):
            if j < len(iinds) and k < len(rinds) and iinds[j] != 0 and rinds[k] != 0:
                out[j, k] = tmp[iinds[j] - 1, rinds[k] - 1]
    return out


def read_capytaine(filename: str | os.PathLike, hydrostatics_sub_dir: str | None = None) -> HydroData:
    """Read a Capytaine ``.nc`` file; mirror of ``readCAPYTAINE(hydro, filename, hydrostatics_sub_dir)``.

    Hydrostatics (cg, cb, Vo) and stiffness are read from Nemoh-style ``Hydrostatics[_i].dat`` /
    ``KH[_i].dat`` files in the .nc directory (``hydrostatics_sub_dir`` is appended to that
    directory *as a string*, as MATLAB's ``append`` does) or, failing that, from the .nc file
    (``center_of_mass``, ``center_of_buoyancy``, ``volume``, ``hydrostatic_stiffness``).
    Capytaine's ``exp(-i w t)`` convention is converted by negating the imaginary parts.
    """
    print("Reading Capytaine netcdf output file...")
    filename = Path(filename)
    hydro = HydroData()
    hydro.code = "CAPYTAINE"
    base_dir = filename.parent
    if hydrostatics_sub_dir:
        hs_dir = Path(str(base_dir) + str(hydrostatics_sub_dir))
    else:
        hs_dir = base_dir
    hydro.file = filename.stem

    V, D = read_netcdf(filename)
    req = ["complex", "body_name", "g", "rho", "water_depth", "influenced_dof", "radiating_dof",
           "omega", "wave_direction", "added_mass", "radiation_damping", "diffraction_force",
           "Froude_Krylov_force"]
    low = [v.lower() for v in V]
    # MATLAB: contains(lower(req_var), lower(cpt_vars)) -> req name contains any variable name
    missing = [r for r in req if not any(v in r.lower() for v in low)]
    if missing:
        raise ValueError("".join(f"Capytaine output does not contain: {m} \n" for m in missing))

    hydro.body = _chars_to_str(V["body_name"][1])[0].split("+")
    rdofs = [s.lower() for s in _chars_to_str(V["radiating_dof"][1])]
    idofs = [s.lower() for s in _chars_to_str(V["influenced_dof"][1])]
    r_sorted, rinds, reset_r, r_n, _ = _sorted_dof_list(rdofs, hydro.body)
    i_sorted, iinds, reset_i, i_n, _ = _sorted_dof_list(idofs, hydro.body)
    if len(r_n) != len(i_n):
        raise ValueError("Error:read_capytaine: Number of bodies in radiating and influenced dofs does not match.")
    hydro.Nb = len(i_n)
    hydro.dof = np.array([max(6, n) for n in i_n], dtype=int)
    nd = int(hydro.dof.sum())

    comp = _chars_to_str(V["complex"][1])
    if comp[0] == "re" and comp[1] == "im":
        i_re, i_im = 0, 1
    elif comp[0] == "im" and comp[1] == "re":
        i_im, i_re = 0, 1
    else:
        raise ValueError("Error:BEMIO:Read_Capytaine: check complex dimension indices")
    if len(i_sorted) != len(r_sorted):
        raise ValueError("Error:BEMIO:Read_Capytaine: Length of influenced and radiating degrees of freedom do not match.")
    if len(i_sorted) < 6 * hydro.Nb:
        warnings.warn("Warning:BEMIO:Read_Capytaine: Length of influenced and radiating degrees of freedom is less"
                      "than 6*Nb (standard dofs for each body). Check input / BEM simulation.")

    hydro.rho = float(V["rho"][1])
    hydro.g = float(V["g"][1])
    hydro.h = float(V["water_depth"][1])
    hydro.Nf = int(D["omega"])
    hydro.Nh = int(D["wave_direction"])
    hydro.w = np.asarray(V["omega"][1], dtype=float).ravel()
    hydro.T = 2 * np.pi / hydro.w
    hydro.theta = 180 / np.pi * np.asarray(V["wave_direction"][1], dtype=float).ravel()

    # -- hydrostatics: cg, cb, Vo --------------------------------------------------------------
    cg = np.zeros((3, hydro.Nb))
    cb = np.zeros((3, hydro.Nb))
    Vo = np.zeros(hydro.Nb)
    for m in range(hydro.Nb):
        p = hs_dir / ("Hydrostatics.dat" if hydro.Nb == 1 else f"Hydrostatics_{m}.dat")
        if p.is_file():
            raw = read_raw_lines(p)
            for i in range(3):
                toks = raw[i].split()
                cb[i, m] = float(toks[2])
                cg[i, m] = float(toks[6])
            Vo[m] = float(raw[3].split()[2])
        else:
            if all(k in V for k in ("center_of_mass", "center_of_buoyancy", "volume")):
                # ncread returns (3, Nb) for NetCDF dims (Nb, 3)
                cg = np.asarray(V["center_of_mass"][1], dtype=float).reshape(-1, 3).T
                cb = np.asarray(V["center_of_buoyancy"][1], dtype=float).reshape(-1, 3).T
                Vo = np.asarray(V["volume"][1], dtype=float).ravel()
            else:
                warnings.warn("Hydrostatics data not included in .nc nor .dat files! "
                              "Value of zero assigned to cg, cb, Vo.")
                cg = np.zeros((3, hydro.Nb))
                cb = np.zeros((3, hydro.Nb))
                Vo = np.zeros(hydro.Nb)
    hydro.cg, hydro.cb, hydro.Vo = cg, cb, Vo

    # -- linear restoring stiffness -------------------------------------------------------------
    first = hs_dir / ("KH.dat" if hydro.Nb == 1 else "KH_0.dat")
    Khs = np.zeros((6, 6, hydro.Nb))
    if first.is_file():
        for m in range(hydro.Nb):
            p = hs_dir / ("KH.dat" if hydro.Nb == 1 else f"KH_{m}.dat")
            raw = read_raw_lines(p)
            for i in range(6):
                Khs[i, :, m] = textscan_floats(raw[i])[:6]
    elif "hydrostatic_stiffness" in V:
        tmp = _permute(V["hydrostatic_stiffness"], ["influenced_dof", "radiating_dof"])
        KHS = _reorder(tmp, iinds, rinds, nd, reset_i or reset_r, ())
        if np.all(hydro.dof > 6):
            hydro.gbm = np.zeros((nd, nd, 4))
            hydro.gbm[:, :, 3] = KHS
            warnings.warn("Additional modes detected. Capytaine does not allow non-zero mechanical inertia, "
                          "damping, or stiffness for generalized body modes, these have been presumed zero. "
                          "Modify hydro.gbm(:,:,[1:3]) to consider non-zero values. The hydrostatic stiffness "
                          "of these modes (hydro.gbm(:,:,4)) are calculated from BEM.")
        for m in range(hydro.Nb):
            Khs[:, :, m] = KHS[6 * m:6 * m + 6, 6 * m:6 * m + 6]
    else:
        warnings.warn("Hydrostatic stiffness not included in .nc nor .dat files! Value of zero assigned to Khs.")
    hydro.Khs = Khs

    # -- radiation coefficients -----------------------------------------------------------------
    def rad(name):
        dims = V[name][0]
        if hydro.Nb == 1 or "body_name" not in dims:
            tmp = _permute(V[name], ["influenced_dof", "radiating_dof", "omega"])
        else:
            tmp = _permute(V[name], ["influenced_dof", "radiating_dof", "omega", "body_name"]).sum(axis=3)
        return _reorder(tmp, iinds, rinds, nd, reset_i or reset_r, (hydro.Nf,))

    hydro.A = np.asarray(rad("added_mass"), dtype=float)
    hydro.B = np.asarray(rad("radiation_damping"), dtype=float)

    # -- excitation (FK + diffraction) ------------------------------------------------------------
    def exc(name):
        dims = V[name][0]
        if hydro.Nb == 1 or "body_name" not in dims:
            tmp = _permute(V[name], ["influenced_dof", "wave_direction", "omega", "complex"])
        else:
            tmp = _permute(V[name], ["influenced_dof", "wave_direction", "omega", "complex", "body_name"]).sum(axis=4)
        if reset_i:
            out = np.zeros((nd, hydro.Nh, hydro.Nf, 2))
            for j in range(nd):
                if j < len(iinds) and iinds[j] != 0:
                    out[j] = tmp[iinds[j] - 1]
            tmp = out
        re = np.asarray(tmp[:, :, :, i_re], dtype=float)
        im = -np.asarray(tmp[:, :, :, i_im], dtype=float)
        return re, im, (re**2 + im**2) ** 0.5, np.angle(re + 1j * im)

    hydro.fk_re, hydro.fk_im, hydro.fk_ma, hydro.fk_ph = exc("Froude_Krylov_force")
    hydro.sc_re, hydro.sc_im, hydro.sc_ma, hydro.sc_ph = exc("diffraction_force")
    hydro.ex_re = hydro.sc_re + hydro.fk_re
    hydro.ex_im = hydro.sc_im + hydro.fk_im
    hydro.ex_ma = (hydro.ex_re**2 + hydro.ex_im**2) ** 0.5
    hydro.ex_ph = np.angle(hydro.ex_re + 1j * hydro.ex_im)

    normalize_bem(hydro)
    add_default_plot_vars(hydro)

    # -- remove frequencies whose data are all NaN ----------------------------------------------
    mask = (np.all(np.isnan(hydro.A), axis=(0, 1)) | np.all(np.isnan(hydro.B), axis=(0, 1))
            | np.all(np.isnan(hydro.ex_re), axis=(0, 1)) | np.all(np.isnan(hydro.ex_im), axis=(0, 1)))
    if np.any(mask):
        warnings.warn(f"BEM results contain NaN data at low frequencies. Removing {int(mask.sum())} "
                      f"frequencies ({', '.join(f'{x:.3f}' for x in hydro.w[mask])}).")
        keep = ~mask
        hydro.Nf -= int(mask.sum())
        hydro.w = hydro.w[keep]
        hydro.T = hydro.T[keep]
        for name in ("A", "B", "fk_re", "fk_im", "fk_ma", "fk_ph", "sc_re", "sc_im", "sc_ma", "sc_ph",
                     "ex_re", "ex_im", "ex_ma", "ex_ph"):
            setattr(hydro, name, getattr(hydro, name)[:, :, keep])
    return hydro
