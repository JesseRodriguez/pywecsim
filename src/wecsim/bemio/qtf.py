"""Second-order QTF helpers: BEMIO/QTFs/assignIDs.m, triToFullMatrix.m and the QTF-reading
blocks at the end of readWAMIT.m / readNEMOH.m."""
from __future__ import annotations

import math
import os
from pathlib import Path

import numpy as np

from ._util import Struct, textscan_floats

__all__ = ["assign_ids", "tri_to_full_matrix", "read_qtf_table", "build_qtfs"]


def _unique_stable_ids(v: np.ndarray) -> np.ndarray:
    """Third output of ``unique(v, 'stable')`` (1-based)."""
    ids = np.empty(v.size, dtype=float)
    seen: dict[float, int] = {}
    for k, x in enumerate(v):
        if x not in seen:
            seen[x] = len(seen) + 1
        ids[k] = seen[x]
    return ids


def assign_ids(dof_data: np.ndarray) -> np.ndarray:
    """Mirror of ``assignIDs.m``: append columns ``id_i``, ``id_j`` (1-based)."""
    id_j = _unique_stable_ids(dof_data[:, 1])
    id_i = _unique_stable_ids(dof_data[:, 0])
    return np.column_stack([dof_data, id_i, id_j])


_COL_NAMES = ["PER_i", "PER_j", "BETA_i", "BETA_j", "MOD_F_ij", "PHS_F_ij", "Re_F_ij", "Im_F_ij", "i", "j"]


def tri_to_full_matrix(dof_data: np.ndarray, type_: str, dof: int, rho: float, g: float) -> Struct:
    """Mirror of ``triToFullMatrix.m`` (including its quirks: PHS is also scaled by rho*g, and
    for the 'diff' type the diagonal ends up as ``Re + i Im`` because of the conj overwrite).

    Matrices are flattened column-major (MATLAB ``F(:)``).
    """
    n = int(math.floor(math.sqrt(2 * dof_data.shape[0] + 0.25) - 0.5 + 0.5))  # MATLAB round
    L = 1.0
    g_rho = rho * g
    d = np.delete(dof_data, 4, axis=1)
    ii = d[:, -2].astype(int) - 1
    jj = d[:, -1].astype(int) - 1
    out = Struct()
    nrow = d.shape[0]
    for col in range(d.shape[1] - 2):
        name = _COL_NAMES[col]
        if name == "Re_F_ij":
            F = np.zeros((n, n), dtype=complex)
            if type_ == "diff":
                elements = d[:, col] - 1j * d[:, col + 1]
                for r in range(nrow):
                    F[ii[r], jj[r]] = elements[r]
                    F[jj[r], ii[r]] = np.conj(F[ii[r], jj[r]])
            else:
                elements = d[:, col] + 1j * d[:, col + 1]
                for r in range(nrow):
                    F[ii[r], jj[r]] = elements[r]
                    F[jj[r], ii[r]] = F[ii[r], jj[r]]
            scale = g_rho * L if dof in (1, 2, 3) else g_rho * L**2
            out[name] = np.real(F).ravel(order="F") * scale
            out[_COL_NAMES[col + 1]] = np.imag(F).ravel(order="F") * scale
        elif name == "Im_F_ij":
            pass
        elif name in ("MOD_F_ij", "PHS_F_ij"):
            F = np.zeros((n, n))
            elements = d[:, col] * g_rho * L
            for r in range(nrow):
                F[ii[r], jj[r]] = elements[r]
                F[jj[r], ii[r]] = elements[r]
            out[name] = F.ravel(order="F")
        else:
            tri = np.zeros((n, n))
            for r in range(nrow):
                tri[ii[r], jj[r]] = d[r, col]
            out[name] = np.diag(tri).copy()
    return out


def read_qtf_table(path: str | os.PathLike, header: bool = False) -> tuple[np.ndarray, str]:
    """``textscan(fid,'%f %f %f %f %d %f %f %f %f')`` -> (rows x 9 array, header line)."""
    with open(path, "r", encoding="latin-1") as fh:
        text = fh.read()
    head = ""
    if header:
        nl = text.find("\n")
        head, text = (text, "") if nl < 0 else (text[:nl], text[nl + 1:])
    vals = textscan_floats(" ".join(text.split()))
    nrow = vals.size // 9
    tab = vals[: nrow * 9].reshape(nrow, 9)
    # %d column is read as an integer (MATLAB int32 rounds)
    tab[:, 4] = np.floor(tab[:, 4] + 0.5)
    return tab, head


def build_qtfs(qtf_sum: dict[int, np.ndarray], qtf_diff: dict[int, np.ndarray], Nb: int,
               rho: float, g: float) -> list[Struct]:
    """Assemble ``hydro.QTFs(1:Nb)`` from per-body sum/difference tables (1-based body keys)."""
    qtfs = [Struct() for _ in range(Nb)]
    for nB in sorted(set(qtf_sum) | set(qtf_diff)):
        s = assign_ids(qtf_sum[nB])
        dtab = assign_ids(qtf_diff[nB])
        q = Struct(Sum=[], Diff=[])
        for dof in range(1, int(np.max(s[:, 4])) + 1):
            q.Sum.append(tri_to_full_matrix(s[s[:, 4] == dof], "sum", dof, rho, g))
            q.Diff.append(tri_to_full_matrix(dtab[dtab[:, 4] == dof], "diff", dof, rho, g))
        while len(qtfs) < nB:
            qtfs.append(Struct())
        qtfs[nB - 1] = q
    return qtfs


def find_files(directory: str | os.PathLike) -> list[Path]:
    d = Path(directory)
    return sorted(p for p in d.iterdir()) if d.is_dir() else []
