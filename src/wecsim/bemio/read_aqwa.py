"""readAQWA.m – read ANSYS AQWA ``.AH1`` + ``.LIS`` output into a :class:`HydroData`."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from ._util import massign, read_raw_lines, str2num, textscan_floats, wrap_to_pi
from .hydrodata import HydroData
from .normalize import add_default_plot_vars, normalize_bem
from .wavenumber import calc_wave_number

__all__ = ["read_aqwa"]


def _if_all_one(v: np.ndarray) -> bool:
    """MATLAB ``if tmp1 == 1`` on a vector: true iff non-empty and all elements equal 1."""
    return v.size > 0 and bool(np.all(v == 1))


def read_aqwa(ah1Filename: str | os.PathLike, lisFilename: str | os.PathLike) -> HydroData:
    """Read AQWA output; mirror of ``readAQWA(hydro, ah1Filename, lisFilename)``.

    Excitation (``FORCERAO``) and Froude-Krylov/diffraction phases are converted from AQWA's
    body-COG reference to the global origin (``-phase - k (x_cg cos(beta) + y_cg sin(beta))``)
    and wrapped with ``wrapToPi``. BEMIO quirks are reproduced on purpose: ``fk_re/fk_im`` and
    ``sc_re/sc_im`` are computed with ``cos(ph*pi/180)`` although ``ph`` is already in radians,
    and the diffraction phase shift uses the COG of the body last processed in the FK block.
    """
    print("Reading AQWA output file...")
    ah1Filename = Path(ah1Filename)
    hydro = HydroData()
    hydro.code = "AQWA"
    V182 = 0
    hydro.file = ah1Filename.stem
    raw1 = read_raw_lines(ah1Filename)
    raw2 = read_raw_lines(lisFilename)

    n = 0
    TF = True
    while TF:
        if "LHFR" in raw1[n]:
            V182 = 1
        n += 1
        TF = raw1[n].startswith("*")

    tmp = str2num(raw1[n])
    COGidx = next(i for i, ln in enumerate(raw1) if "COG" in ln)
    DRAFTidx = next(i for i, ln in enumerate(raw1) if "DRAFT" in ln)
    hydro.Nb = (DRAFTidx - COGidx) - 1
    Nb = hydro.Nb
    hydro.body = [f"body{i + 1}" for i in range(Nb)]
    hydro.dof = np.full(Nb, 6, dtype=int)
    hydro.Nh = int(tmp[1])
    hydro.Nf = int(tmp[2])
    Nh, Nf = hydro.Nh, hydro.Nf
    theta: list[float] = []
    for _ in range(int(np.ceil(Nh / 6))):
        theta += str2num(raw1[n]).tolist()
        n += 1
    hydro.theta = np.asarray(theta[3:], dtype=float)
    hydro.A = np.zeros((Nb * 6, Nb * 6, Nf))
    hydro.B = np.zeros((Nb * 6, Nb * 6, Nf))
    w: list[float] = []
    for _ in range(int(np.ceil(Nf / 6))):
        w += str2num(raw1[n]).tolist()
        n += 1
    hydro.w = np.asarray(w, dtype=float)
    hydro.T = 2 * np.pi / hydro.w

    deepWater = 0
    waterDepth = None
    cg = None
    Khs = None
    ex_ma = ex_ph = None
    k_last = None  # MATLAB loop variable ``k`` leaks out of the AH1 loops into the LIS parsing
    for ln in range(n, len(raw1)):
        line = raw1[ln]
        if "GENERAL" in line:
            t = str2num(raw1[ln + 1])
            if V182 == 1:
                hydro.h, hydro.rho, hydro.g = t[1], t[2], t[3]
            else:
                hydro.h, hydro.rho, hydro.g = t[0], t[1], t[2]
            if np.isinf(hydro.h) or hydro.h >= 200:
                deepWater, waterDepth = 1, 200
            else:
                deepWater, waterDepth = 0, hydro.h
        if "COG" in line:
            for i in range(Nb):
                t = str2num(raw1[ln + i + 1])
                cg = massign(cg, (slice(0, 3), i), t[1:4])
        if "DRAFT" in line:
            pass  # draft is read but unused by BEMIO
        if ("HYDSTIFFNESS" in line) or ("MASS" in line and "ADDEDMASS" not in line):
            f = 0 if "HYDSTIFFNESS" in line else 1
            for j in range(Nb):
                for i in range(6):
                    t = str2num(raw1[ln + j * 6 + i + 1])
                    if t.size > 6:
                        t = t[1:]
                    if f == 0:
                        Khs = massign(Khs, (i, slice(0, 6), j), t)
        if (("ADDEDMASS" in line and "LF" not in line and "HF" not in line)
                or ("DAMPING" in line and "LF" not in line)):
            f = 0 if "ADDEDMASS" in line else 1
            flag = False
            ind = None
            for m in range(Nb):
                for k in range(Nb):
                    k_last = k + 1
                    for j in range(Nf):
                        for i in range(6):
                            idx = ln + m * Nb * Nf * 6 + k * Nf * 6 + j * 6 + i + 1
                            t = str2num(raw1[idx]) if idx < len(raw1) else np.zeros(0)
                            if t.size == 0:
                                flag = True
                                break
                            if t.size > 6:
                                ind = t[:3].astype(int)
                                t = t[3:]
                            tgt = hydro.A if f == 0 else hydro.B
                            tgt[(ind[0] - 1) * 6 + i, (ind[1] - 1) * 6:ind[1] * 6, ind[2] - 1] = t
                        if flag:
                            break
                    if flag:
                        break
                if flag:
                    break
        if "FORCERAO" in line:
            for k in range(Nb):
                k_last = k + 1
                for j in range(Nh):
                    for i in range(Nf):
                        base = ln + k * Nh * Nf * 2 + j * Nf * 2 + i * 2
                        t1 = str2num(raw1[base + 1])
                        t2 = str2num(raw1[base + 2])
                        ind = t1[:3].astype(int)
                        t1 = t1[3:]
                        sl = slice((ind[0] - 1) * 6, ind[0] * 6)
                        ex_ma = massign(ex_ma, (sl, ind[1] - 1, ind[2] - 1), t1)
                        kw = calc_wave_number(hydro.w[i], waterDepth, hydro.g, deepWater)
                        ph = wrap_to_pi(-t2 * np.pi / 180 - kw * (cg[0, k] * np.cos(hydro.theta[j] * np.pi / 180)
                                                                 + cg[1, k] * np.sin(hydro.theta[j] * np.pi / 180)))
                        ex_ph = massign(ex_ph, (sl, ind[1] - 1, ind[2] - 1), ph)
            hydro.ex_ma, hydro.ex_ph = ex_ma, ex_ph
            hydro.ex_re = ex_ma * np.cos(ex_ph)
            hydro.ex_im = ex_ma * np.sin(ex_ph)
    hydro.cg = cg
    hydro.Khs = Khs

    # ---- .LIS file --------------------------------------------------------------------------
    V2020 = False
    Vo: list[float] = []
    cb_cols: list[np.ndarray] = []
    lnlog = set()
    k = k_last
    fk = {"ma": None, "ph": None}
    sc = {"ma": None, "ph": None}

    def body_flag(s: str):
        # str2num(raw2{..}(end-9:end-8))
        return str2num(s[-10:-8]) if len(s) >= 10 else np.zeros(0)

    for ln in range(len(raw2)):
        line = raw2[ln]
        if ln in lnlog:
            continue
        if "MESH BASED DISPLACEMENT" in line:
            Vo += textscan_floats(line[line.find("=") + 1:]).tolist()
        elif "POSITION OF THE CENTRE OF BUOYANCY" in line:
            col = []
            for i in range(3):
                s = raw2[ln + i]
                col += textscan_floats(s[s.find("=") + 1:]).tolist()
            cb_cols.append(np.asarray(col))
        elif ("FROUDE KRYLOV FORCES-VARIATION WITH WAVE PERIOD" in line) or (
                "DIFFRACTION FORCES-VARIATION WITH WAVE PERIOD/FREQUENCY" in line and "FROUDE KRYLOV +" not in line):
            is_fk = "FROUDE KRYLOV FORCES-VARIATION WITH WAVE PERIOD" in line
            headerCount = 0
            kk = body_flag(raw2[ln - 2])
            if kk.size == 0:
                kk = body_flag(raw2[ln - 3])
                V2020 = True
            kk = int(kk[0])
            if is_fk:
                k = kk
            store = fk if is_fk else sc
            for j in range(Nh):
                for i in range(Nf):
                    if not V2020:
                        t1 = str2num(raw2[ln + 6 + j * (Nf + 9) + i])
                    else:
                        if j >= 1 and i == 0:
                            t1 = str2num(raw2[ln + 6 + j * Nf + 10 * headerCount + i])
                            if _if_all_one(t1):
                                headerCount += 1
                        t1 = str2num(raw2[ln + 6 + j * Nf + 10 * headerCount + i])
                    t1 = t1[3:] if i == 0 else t1[2:]
                    t2 = t1[1::2]
                    t1 = t1[0::2]
                    sl = slice((kk - 1) * 6, kk * 6)
                    store["ma"] = massign(store["ma"], (sl, j, i), t1)
                    kw = calc_wave_number(hydro.w[i], waterDepth, hydro.g, deepWater)
                    kc = k - 1  # FK: own body; diffraction: body of the last FK block (BEMIO quirk)
                    ph = wrap_to_pi(-t2 * np.pi / 180 - kw * (cg[0, kc] * np.cos(hydro.theta[j] * np.pi / 180)
                                                             + cg[1, kc] * np.sin(hydro.theta[j] * np.pi / 180)))
                    store["ph"] = massign(store["ph"], (sl, j, i), ph)
            # BEMIO applies an extra *pi/180 to phases already in radians (kept for fidelity)
            if is_fk:
                hydro.fk_ma, hydro.fk_ph = fk["ma"], fk["ph"]
                hydro.fk_re = fk["ma"] * np.cos(fk["ph"] * np.pi / 180)
                hydro.fk_im = fk["ma"] * np.sin(fk["ph"] * np.pi / 180)
            else:
                hydro.sc_ma, hydro.sc_ph = sc["ma"], sc["ph"]
                hydro.sc_re = sc["ma"] * np.cos(sc["ph"] * np.pi / 180)
                hydro.sc_im = sc["ma"] * np.sin(sc["ph"] * np.pi / 180)
            last = ln + 6 + (Nh - 1) * Nf + headerCount * 10 + (Nf - 1)
            lnlog.update(range(ln, last + 1))
    hydro.Vo = np.asarray(Vo, dtype=float)
    hydro.cb = np.column_stack(cb_cols) if cb_cols else np.zeros((3, 0))

    normalize_bem(hydro)
    add_default_plot_vars(hydro)
    return hydro
