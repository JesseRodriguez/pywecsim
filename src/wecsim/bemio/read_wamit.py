"""readWAMIT.m – read a WAMIT ``.out`` file (plus optional ``.3sc``, ``.3fk``, ``.cfg``,
``.mmx``, ``.hst`` and QTF files) into a :class:`HydroData`."""
from __future__ import annotations

import os
import re
from pathlib import Path

import numpy as np

from ._util import massign, read_raw_lines, textscan_floats
from .hydrodata import HydroData
from .normalize import add_default_plot_vars, normalize_bem
from .qtf import build_qtfs, read_qtf_table

__all__ = ["read_wamit"]

_STAR = "*******************************"
_EXC = "EXCITING FORCES AND MOMENTS"
_RAO = "RESPONSE AMPLITUDE OPERATORS"
_MD_MC = "SURGE, SWAY & YAW DRIFT FORCES (Momentum Conservation)"
_MD_CS = "SURGE, SWAY, HEAVE, ROLL, PITCH & YAW DRIFT FORCES (Control Surface)"
_MD_PI = "SURGE, SWAY, HEAVE, ROLL, PITCH & YAW DRIFT FORCES (Pressure Integration)"
_WH = "Wave Heading"


def _after_colon(s: str) -> np.ndarray:
    i = s.find(":")
    return textscan_floats(s[i + 1:])


def _strsplit(s: str, delims: str) -> list[str]:
    """MATLAB ``strsplit`` with CollapseDelimiters=true (leading/trailing empties kept)."""
    return re.split("[" + re.escape(delims) + "]+", s)


def read_wamit(filename: str | os.PathLike, exCoeff: str | None = None) -> HydroData:
    """Read WAMIT output; mirror of ``readWAMIT(hydro, filename, exCoeff)``.

    Parameters
    ----------
    filename : path to the WAMIT ``.out`` file.
    exCoeff : ``'diffraction'`` (default), ``'haskind'`` or ``'rao'``.

    Notes
    -----
    * Mean-drift blocks (momentum conservation / control surface / pressure integration) are
      stored in ``md_mc`` / ``md_cs`` / ``md_pi`` (only the real part ``ma*cos(ph)``, as BEMIO).
    * ``.3sc``/``.3fk`` (scattering / Froude-Krylov) and generalised-body-mode files
      (``.cfg``, ``.mmx``, ``.hst``) are read from next to the ``.out`` file when present.
    * QTF files (names containing ``11s/10s/12s/qcs`` and ``11d/10d/12d/qcd``) are searched for in
      the directory of ``filename`` (MATLAB searches the current folder, which in all BEMIO
      examples is the same folder).
    """
    if not exCoeff:
        exCoeff = "diffraction"
    filename = Path(filename)
    hydro = HydroData()
    hydro.code = "WAMIT"
    hydro.file = filename.stem

    raw = read_raw_lines(filename)
    hydro.rho = 1000.0
    N = len(raw)
    hydro.Nf = 0
    hydro.Nb = 0
    body: list[str] = []
    T_list: list[float] = []
    cg = None
    cb = None
    Vo = None
    Khs = None
    A = B = Ainf = None
    ex = {"ma": None, "ph": None, "re": None, "im": None}
    md = {"md_mc": None, "md_cs": None, "md_pi": None}
    theta: np.ndarray | None = None
    T = None  # period-type flag of readWAMIT.m (0: infinite, 1: zero, 2: finite)

    for n in range(N):
        line = raw[n]
        if ((("Input from Geometric Data File" in line) or ("N=" in line))
                and ((".GDF" in line) or (".gdf" in line))):
            tmp = [t for t in _strsplit(line, " .") if t]
            body.append(tmp[-2])
        if "Gravity:" in line:
            toks = line.split()
            hydro.g = float(toks[1])
        if "Water depth:" in line:
            toks = line.split()
            hydro.h = np.inf if toks[2].lower().startswith("infinite") else float(toks[2])
        if "XBODY =" in line:
            hydro.Nb += 1
            vals = [float(v) for v in re.findall(r"[XYZ]BODY\s*=\s*([-+0-9.EeDd]+)", line)]
            cg = massign(cg, (slice(0, 3), hydro.Nb - 1), vals)
        if "Volumes (VOLX,VOLY,VOLZ):" in line:
            Vo = massign(Vo, (hydro.Nb - 1,), np.median(_after_colon(line)))
        if "Center of Buoyancy (Xb,Yb,Zb):" in line:
            cb = massign(cb, (slice(0, 3), hydro.Nb - 1), cg[:, hydro.Nb - 1] + _after_colon(line)[:3])
        if "Hydrostatic and gravitational" in line:
            b = hydro.Nb - 1
            Khs = massign(Khs, (slice(0, 6), slice(0, 6), b), np.zeros((6, 6)))
            t1 = _after_colon(raw[n + 1])
            Khs[2, 2:5, b] = t1
            Khs[2:5, 2, b] = t1
            t2 = _after_colon(raw[n + 2])
            Khs[3, 3:6, b] = t2
            Khs[3:5, 3, b] = t2[:2]
            t3 = _after_colon(raw[n + 3])
            Khs[4, 4:6, b] = t3
        if "Wave period" in line:
            if "Wave period = infinite" in line:
                T = 0
            if "Wave period = zero" in line:
                T = 1
            if "Wave period (sec)" in line:
                T = 2
                hydro.Nf += 1
                k = line.find("=")
                per = textscan_floats(line[k + 1:])[0]
                T_list.append(per)
            i = 4
            while n + i < N and (_STAR not in raw[n + i]) and (_EXC not in raw[n + i]) and (_RAO not in raw[n + i]):
                tmp = textscan_floats(raw[n + i])
                r, c = int(tmp[0]) - 1, int(tmp[1]) - 1
                if T == 0:
                    pass  # A0 (zero-frequency added mass) is read but not stored by BEMIO
                elif T == 1:
                    Ainf = massign(Ainf, (r, c), tmp[2])
                elif T == 2:
                    A = massign(A, (r, c, hydro.Nf - 1), tmp[2])
                    B = massign(B, (r, c, hydro.Nf - 1), tmp[3])
                i += 1
        if ((("HASKIND EXCITING FORCES AND MOMENTS" in line) and exCoeff == "haskind")
                or (("DIFFRACTION EXCITING FORCES AND MOMENTS" in line) and exCoeff == "diffraction")
                or ((_RAO in line) and exCoeff == "rao")):
            hydro.Nh = 0
            i = n + 1
            th: list[float] = []
            while i < N and _WH in raw[i]:
                hydro.Nh += 1
                th.append(_after_colon(raw[i])[0])
                i += 2
                while i < N and not any(s in raw[i] for s in (_STAR, _EXC, _RAO, _MD_MC, _MD_CS, _WH)):
                    tmp = textscan_floats(raw[i])
                    ma = tmp[1]
                    ph = np.deg2rad(tmp[2])
                    idx = (int(abs(tmp[0])) - 1, hydro.Nh - 1, hydro.Nf - 1)
                    ex["ma"] = massign(ex["ma"], idx, ma)
                    ex["ph"] = massign(ex["ph"], idx, ph)
                    ex["re"] = massign(ex["re"], idx, ma * np.cos(ph))
                    ex["im"] = massign(ex["im"], idx, ma * np.sin(ph))
                    i += 1
                if i >= N:
                    break
            theta = np.asarray(th, dtype=float)
        for key, marker, stops in (
            ("md_mc", _MD_MC, (_STAR, _EXC, _RAO, _MD_MC, _MD_CS, _MD_PI, _WH)),
            ("md_cs", _MD_CS, (_STAR, _EXC, _RAO, _MD_MC, _MD_CS, _MD_PI, _WH)),
            # readWAMIT.m's pressure-integration loop lists _MD_MC twice and omits _MD_PI
            ("md_pi", _MD_PI, (_STAR, _EXC, _RAO, _MD_MC, _MD_CS, _WH)),
        ):
            if marker in line:
                hydro.Nh = 0
                i = n + 1
                if key == "md_mc":
                    # hydro.md_mc(:,:,Nf) = hydro.ex_ma(:,:,Nf).*0  (sizes the array)
                    ema = ex["ma"]
                    md[key] = massign(md[key], (slice(0, ema.shape[0]), slice(0, ema.shape[1]), hydro.Nf - 1),
                                      ema[:, :, hydro.Nf - 1] * 0)
                th = []
                while i < N and _WH in raw[i]:
                    hydro.Nh += 1
                    th.append(_after_colon(raw[i])[0])
                    i += 2
                    while i < N and not any(s in raw[i] for s in stops):
                        tmp = textscan_floats(raw[i])
                        ma = tmp[1]
                        ph = np.deg2rad(tmp[2])
                        if np.isnan(ma):
                            ma, ph = 0.0, 0.0
                        md[key] = massign(md[key], (int(abs(tmp[0])) - 1, hydro.Nh - 1, hydro.Nf - 1),
                                          ma * np.cos(ph))
                        i += 1
                    if i >= N:
                        break
                theta = np.asarray(th, dtype=float)

    hydro.body = body
    hydro.T = np.asarray(T_list, dtype=float)
    hydro.w = 2 * np.pi / hydro.T
    hydro.theta = theta
    hydro.cg = cg
    hydro.cb = cb
    hydro.Vo = Vo
    hydro.Khs = Khs
    hydro.A = A
    hydro.B = B
    hydro.Ainf = Ainf
    hydro.ex_ma, hydro.ex_ph, hydro.ex_re, hydro.ex_im = ex["ma"], ex["ph"], ex["re"], ex["im"]
    for key, v in md.items():
        if v is not None:
            # pad so the frequency dimension equals Nf (no-op for well-formed files, where every
            # frequency has a drift block)
            if v.shape[2] < hydro.Nf:
                v = massign(v, (0, 0, hydro.Nf - 1), 0.0)
            setattr(hydro, key, v)

    base = filename.with_suffix("")

    # -- Scattering / Froude-Krylov (.3sc / .3fk) ---------------------------------------------
    for prefix, ext in (("sc", ".3sc"), ("fk", ".3fk")):
        arrs = {k: np.full(hydro.ex_ma.shape, np.nan) for k in ("ma", "ph", "re", "im")}
        fpath = Path(str(base) + ext)
        if fpath.is_file():
            raw2 = read_raw_lines(fpath)
            nnz = int(np.floor(np.count_nonzero(hydro.ex_ma) / hydro.Nf / hydro.Nh + 0.5))
            n = 0
            for i in range(hydro.Nf):
                for j in range(hydro.Nh):
                    for _ in range(nnz):
                        n += 1
                        tmp = textscan_floats(raw2[n])
                        d = int(tmp[2]) - 1
                        for k, val in (("ma", tmp[3]), ("ph", np.deg2rad(tmp[4])), ("re", tmp[5]), ("im", tmp[6])):
                            arrs[k] = massign(arrs[k], (d, j, i), val, fill=0.0)
        for k in ("ma", "ph", "re", "im"):
            setattr(hydro, f"{prefix}_{k}", arrs[k])

    # -- Generalised body modes -------------------------------------------------------------
    hydro.dof = np.full(hydro.Nb, 6, dtype=int)
    cfg = Path(str(base) + ".cfg")
    if cfg.is_file():
        for ln in read_raw_lines(cfg):
            if "NEWMDS" in ln or "NMODESFSP" in ln:
                tmp = [t for t in _strsplit(ln, "()= ")]
                if len(ln) >= 7 and ln[6] == "(":
                    hydro.dof[int(float(tmp[1])) - 1] += int(float(tmp[2]))
                else:
                    hydro.dof[0] += int(float(tmp[1]))
        if hydro.dof.sum() > hydro.Nb * 6:
            gbm = None
            nd = int(hydro.dof.sum())
            raw3 = read_raw_lines(Path(str(base) + ".mmx"))
            for n, ln in enumerate(raw3):
                if "External force matrices" in ln:
                    for k in range(1, nd * nd + 1):
                        tmp = textscan_floats(raw3[n + k + 1])
                        r, c = int(tmp[0]) - 1, int(tmp[1]) - 1
                        gbm = massign(gbm, (r, c, 0), tmp[2])
                        gbm = massign(gbm, (r, c, 1), tmp[3])
                        gbm = massign(gbm, (r, c, 2), tmp[4])
            raw4 = read_raw_lines(Path(str(base) + ".hst"))
            for ln in raw4[1:]:
                tmp = textscan_floats(ln)
                gbm = massign(gbm, (int(tmp[0]) - 1, int(tmp[1]) - 1, 3), tmp[2])
            hydro.gbm = gbm

    normalize_bem(hydro)
    add_default_plot_vars(hydro)

    # -- QTFs ---------------------------------------------------------------------------------
    try:
        _read_wamit_qtfs(hydro, filename.parent)
    except Exception:  # readWAMIT.m wraps this block in try/end
        pass
    return hydro


def _read_wamit_qtfs(hydro: HydroData, directory: Path) -> None:
    names_s: dict[int, Path] = {}
    names_d: dict[int, Path] = {}
    for p in sorted(directory.iterdir()):
        name = p.name
        if any(s in name for s in ("11s", "10s", "12s", "qcs")):
            names_s[int(p.stem[-1])] = p
        elif any(s in name for s in ("11d", "10d", "12d", "qcd")):
            names_d[int(p.stem[-1])] = p
    if not names_s and not names_d:
        return
    if not names_s:
        print("Warning: The fast varying QTF file is missing.")
    if not names_d:
        print("Warning: The slowly varying QTF file is missing.")
    sums, diffs = {}, {}
    for nB in sorted(set(names_s) | set(names_d)):
        sums[nB] = read_qtf_table(names_s[nB])[0]
        diffs[nB] = read_qtf_table(names_d[nB])[0]
    hydro.QTFs = build_qtfs(sums, diffs, hydro.Nb, hydro.rho, hydro.g)
