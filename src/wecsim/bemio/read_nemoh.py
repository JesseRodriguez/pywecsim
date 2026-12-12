"""readNEMOH.m – read a NEMOH (v2.x / v3.x) working folder into a :class:`HydroData`."""
from __future__ import annotations

import os
import re
from pathlib import Path

import numpy as np

from ._util import find_file_ci, matlab_linspace, matlab_trapz, read_raw_lines, textscan_floats
from .hydrodata import HydroData
from .normalize import add_default_plot_vars, normalize_bem
from .qtf import build_qtfs, read_qtf_table
from .wavenumber import calc_wave_number

__all__ = ["read_nemoh"]


def _subdir(filedir: Path, name: str) -> Path | None:
    for cand in (name.lower(), name.capitalize()):
        p = filedir / cand
        if p.is_dir():
            return p
    q = find_file_ci(filedir, name)
    return q if q is not None and q.is_dir() else None


def _open(directory: Path, name: str) -> Path:
    p = find_file_ci(directory, name)
    if p is None:
        raise FileNotFoundError(directory / name)
    return p


def _read_tec_blocks(path: Path, markers: tuple[str, ...], nf: int) -> list[np.ndarray]:
    """For each line containing one of ``markers``, the following ``nf`` numeric rows."""
    raw = read_raw_lines(path)
    blocks = []
    for n, ln in enumerate(raw):
        if any(m in ln for m in markers):
            blocks.append(np.vstack([textscan_floats(raw[n + k]) for k in range(1, nf + 1)]))
    return blocks


def read_nemoh(filedir: str | os.PathLike) -> HydroData:
    """Read a NEMOH working folder; mirror of ``readNEMOH(hydro, filedir)``.

    The folder must contain ``Nemoh.cal``, ``Mesh/Hydrostatics[_i].dat``, ``Mesh/KH[_i].dat``,
    ``Results/RadiationCoefficients.tec`` and ``Results/ExcitationForce.tec`` (optionally
    ``DiffractionForce.tec``, ``FKForce.tec``, Kochin files for mean drift, and
    ``Results/QTF/OUT_QTF[PM]_N_*.dat``). Directory/file names are matched case-insensitively
    (as on MATLAB's default Windows/macOS file systems). NEMOH phases are negated
    (``-ph``) as in BEMIO.
    """
    filedir_s = str(filedir)
    filedir = Path(filedir)
    meshdir = _subdir(filedir, "mesh")
    if meshdir is None:
        raise FileNotFoundError("mesh (or Mesh) directory not found in working folder")
    resultsdir = _subdir(filedir, "results")
    if resultsdir is None:
        raise FileNotFoundError("results (or Results) directory not found in working folder")

    print("Reading NEMOH output file...")
    hydro = HydroData()
    hydro.code = "NEMOH"
    toks = [t for t in re.split(r"[ \\/]+", filedir_s) if t]
    hydro.file = toks[-1]

    # -- Nemoh.cal -------------------------------------------------------------------------------
    raw = read_raw_lines(_open(filedir, "Nemoh.cal"))
    body: list[str] = []
    for ln in raw:
        if "Fluid specific volume" in ln:
            hydro.rho = textscan_floats(ln)[0]
        if "Gravity" in ln:
            hydro.g = textscan_floats(ln)[0]
        if "Water depth" in ln:
            v = textscan_floats(ln)[0]
            hydro.h = np.inf if v == 0 else v
        if "Number of bodies" in ln:
            hydro.Nb = int(textscan_floats(ln)[0])
        if "Name of mesh file" in ln:
            tmp = re.split(r"[.\\]+", ln)
            body.append(tmp[-2])
        if "Number of wave frequencies" in ln:
            t = textscan_floats(ln)[:4]
            if t.size < 4:
                hydro.Nf = int(t[0])
                hydro.w = matlab_linspace(t[1], t[2], int(t[0]))
                hydro.T = 2 * np.pi / hydro.w
            else:
                hydro.Nf = int(t[1])
                if t[0] == 1:
                    hydro.w = matlab_linspace(t[2], t[3], int(t[1]))
                    hydro.T = 2 * np.pi / hydro.w
                elif t[0] == 2:
                    hydro.w = 2 * np.pi * matlab_linspace(t[2], t[3], int(t[1]))
                    hydro.T = 2 * np.pi / hydro.w
                else:
                    hydro.T = matlab_linspace(t[2], t[3], int(t[1]))
                    hydro.w = 2 * np.pi / hydro.T
        if "Number of wave directions" in ln:
            t = textscan_floats(ln)[:3]
            hydro.Nh = int(t[0])
            hydro.theta = matlab_linspace(t[1], t[2], int(t[0]))
    hydro.body = body
    Nb, Nf = int(hydro.Nb), int(hydro.Nf)

    # -- Hydrostatics / KH ------------------------------------------------------------------------
    hydro.dof = np.full(Nb, 6, dtype=int)
    hydro.cg = np.zeros((3, Nb))
    hydro.cb = np.zeros((3, Nb))
    hydro.Vo = np.zeros(Nb)
    hydro.Khs = np.zeros((6, 6, Nb))
    for m in range(Nb):
        raw = read_raw_lines(_open(meshdir, "Hydrostatics.dat" if Nb == 1 else f"Hydrostatics_{m}.dat"))
        for i in range(3):
            t = raw[i].split()
            hydro.cg[i, m] = float(t[6])
            hydro.cb[i, m] = float(t[2])
        hydro.Vo[m] = float(raw[3].split()[2])
    for m in range(Nb):
        raw = read_raw_lines(_open(meshdir, "KH.dat" if Nb == 1 else f"KH_{m}.dat"))
        for i in range(6):
            hydro.Khs[i, :, m] = textscan_floats(raw[i])[:6]

    # -- Radiation coefficients ---------------------------------------------------------------------
    blocks = _read_tec_blocks(_open(resultsdir, "RadiationCoefficients.tec"), ("Motion of body",), Nf)
    nd = (blocks[0].shape[1] - 1) // 2
    hydro.A = np.zeros((len(blocks), nd, Nf))
    hydro.B = np.zeros((len(blocks), nd, Nf))
    for i, blk in enumerate(blocks):
        hydro.A[i] = blk[:, 1::2].T
        hydro.B[i] = blk[:, 2::2].T

    # -- Excitation / diffraction / Froude-Krylov --------------------------------------------------
    def force(path, markers):
        blks = _read_tec_blocks(path, markers, Nf)
        n = (blks[0].shape[1] - 1) // 2
        ma = np.zeros((n, len(blks), Nf))
        ph = np.zeros((n, len(blks), Nf))
        for i, blk in enumerate(blks):
            ma[:, i, :] = blk[:, 1::2].T
            ph[:, i, :] = -blk[:, 2::2].T  # -ph, since NEMOH's x-dir is flipped
        return ma, ph, ma * np.cos(ph), ma * np.sin(ph)

    hydro.ex_ma, hydro.ex_ph, hydro.ex_re, hydro.ex_im = force(
        _open(resultsdir, "ExcitationForce.tec"), ("Excitation force", "Diffraction force"))
    for prefix, fname, markers in (("sc", "DiffractionForce.tec", ("Diffraction force",)),
                                   ("fk", "FKForce.tec", ("FKforce",))):
        p = find_file_ci(resultsdir, fname)
        if p is not None and p.is_file():
            vals = force(p, markers)
        else:
            vals = tuple(np.full(hydro.ex_ma.shape, np.nan) for _ in range(4))
        for k, v in zip(("ma", "ph", "re", "im"), vals):
            setattr(hydro, f"{prefix}_{k}", v)

    # -- Kochin files -> mean drift (momentum conservation, far-field) ----------------------------
    if find_file_ci(resultsdir, "Kochin.    1.dat") is not None:
        _nemoh_kochin_drift(hydro, meshdir, resultsdir)

    normalize_bem(hydro)
    add_default_plot_vars(hydro)

    # -- QTFs -------------------------------------------------------------------------------------
    qtfdir = find_file_ci(resultsdir, "QTF")
    if qtfdir is not None and qtfdir.is_dir():
        _read_nemoh_qtfs(hydro, qtfdir)
    return hydro


def _read_nemoh_qtfs(hydro: HydroData, qtfdir: Path) -> None:
    names_p: dict[int, Path] = {}
    names_m: dict[int, Path] = {}
    for p in sorted(qtfdir.iterdir()):
        if "OUT_QTFP_N_" in p.name:
            names_p[int(p.stem[-1]) + 1] = p
        elif "OUT_QTFM_N_" in p.name:
            names_m[int(p.stem[-1]) + 1] = p
    if not names_p and not names_m:
        return
    if not names_p:
        print("Warning: The fast varying QTF file is missing.")
    if not names_m:
        print("Warning: The slowly varying QTF file is missing.")
    sums, diffs = {}, {}
    for nB in sorted(set(names_p) | set(names_m)):
        for store, path in ((sums, names_p[nB]), (diffs, names_m[nB])):
            tab, head = read_qtf_table(path, header=True)
            out = tab.copy()
            for j in range(tab.shape[1]):
                # MATLAB precedence: (contains(h,'rad/s') && j==1) || j==2  -> column 2 always
                if ("rad/s" in head and j == 0) or j == 1:
                    out[:, j] = 2 * np.pi / tab[:, j]
                elif ("Hz" in head and j == 0) or j == 1:
                    out[:, j] = 1 / tab[:, j]
                else:
                    out[:, j] = tab[:, j]
            store[nB] = out
    hydro.QTFs = build_qtfs(sums, diffs, int(hydro.Nb), hydro.rho, hydro.g)


def _nemoh_kochin_drift(hydro: HydroData, meshdir: Path, resultsdir: Path) -> None:
    """Far-field mean drift from NEMOH Kochin functions (readNEMOH.m, 'READING KOCHIN FILES').

    Port of the MATLAB block (Delhommeau thesis eq. 2.170); only surge/sway drift (``md_mc``).
    """
    nb_DOF = hydro.ex_ma.shape[0]
    nBodies = int(hydro.Nb)
    nw = int(hydro.Nf)
    ncol = nb_DOF * nBodies + 1
    kochin = {}
    theta = None
    for j in range(nw):
        for i in range(ncol):
            x = ncol * j + i + 1
            fname = "Kochin." + str(x).rjust(5) + ".dat"
            K = textscan_floats(" ".join(_open(resultsdir, fname).read_text().split()))
            nt = K.size // 3
            theta = K[0:3 * nt:3]
            kochin[x] = K[1:3 * nt:3] * np.exp(1j * K[2:3 * nt:3])
    w = hydro.w
    Fe = hydro.ex_re - 1j * hydro.ex_im
    A, B = hydro.A, hydro.B
    M = np.zeros(A.shape[:2])
    for m in range(nBodies):
        for nn in range(3):
            M[nn + 6 * m, nn + 6 * m] = hydro.Vo[m] * hydro.rho
        p = _open(meshdir, "Inertia_hull.dat" if nBodies == 1 else f"Inertia_{m}.dat")
        vals = textscan_floats(" ".join(p.read_text().split()))
        for k in range(3):
            M[6 * m + k + 3, 6 * m + 3:6 * m + 6] = vals[3 * k:3 * k + 3]
    KHyd = np.squeeze(hydro.Khs)
    RAO = np.zeros((len(w), nb_DOF), dtype=complex)
    for k in range(len(w)):
        for j in range(nb_DOF):
            # Fe(j,k) uses linear indexing into the (ndof, Nh, Nf) array, i.e. heading 1
            Fe_jk = Fe.reshape(Fe.shape[0], -1, order="F")[j, k]
            RAO[k, j] = Fe_jk / (-(M[j, j] + A[j, j, k]) * w[k] ** 2 - 1j * w[k] * B[j, j, k] + KHyd[j, j])
    ampl_wave = 1.0
    depth = hydro.h
    H = np.zeros((theta.size, nw), dtype=complex)
    m0 = np.zeros(nw)
    k0 = np.zeros(nw)
    for j in range(nw):
        m0[j] = calc_wave_number(w[j], depth)
        k0[j] = w[j] ** 2 / 9.81
        local = np.zeros((theta.size, ncol), dtype=complex)
        local[:, 0] = ampl_wave * kochin[ncol * j + 1] * np.exp(1j * np.pi / 2)
        for i in range(1, ncol):
            x = ncol * j + i + 1
            local[:, i] = ampl_wave * RAO[j, i - 1] * kochin[x] * np.exp(1j * np.pi / 2) * (-1j * w[j])
        H[:, j] = local.sum(axis=1)
    md = np.zeros_like(hydro.ex_ma)
    for k in range(int(hydro.Nh)):
        rad = np.pi / 180 * hydro.theta[k]
        d = np.abs(theta - rad)
        ind = int(np.nonzero(d == d.min())[0].min())
        Fx = np.zeros(nw)
        Fy = np.zeros(nw)
        for j in range(nw):
            c1 = -2 * np.pi * ampl_wave * hydro.rho * w[j]
            c2 = -(8 * np.pi * hydro.rho * m0[j] * (k0[j] * depth) ** 2) / (
                depth * (m0[j] ** 2 * depth ** 2 - k0[j] ** 2 * depth ** 2 + k0[j] * depth))
            g = H[:, j].real * np.imag(np.conj(H[:, j]))
            Fx[j] = c1 * np.cos(rad) * np.imag(H[ind, j]) + c2 * np.imag(matlab_trapz(theta, g * np.cos(theta)))
            Fy[j] = c1 * np.sin(rad) * np.imag(H[ind, j]) + c2 * np.imag(matlab_trapz(theta, g * np.sin(theta)))
        md[0, k, :] = Fx
        md[1, k, :] = Fy
    hydro.md_mc = md
