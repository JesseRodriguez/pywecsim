"""Multiple Condition Runs (wecSimMCR.m) and parallel runs (wecSimPCT.m).

A *model factory* returns a fresh model dict ``{simu, waves, body, constraint, pto, mooring}``.
It is either a case directory (``wecSimInputFile.m`` + ``.slx``), a Python input file defining
those names, or a picklable callable (a top-level function) returning the dict.
"""
from __future__ import annotations

import os
import re
from concurrent.futures import ProcessPoolExecutor

import numpy as np

_IDX = re.compile(r"^(\w+)(?:\((\d+)\))?$")


def _load(factory):
    if callable(factory):
        return factory()
    path = os.fspath(factory)
    if os.path.isdir(path) or path.endswith(".m"):
        from .io.matlab_input import load_wecsim_case
        if path.endswith(".m"):
            return load_wecsim_case(os.path.dirname(path) or ".", os.path.basename(path))
        return load_wecsim_case(path)
    if path.endswith(".py"):
        ns: dict = {"__file__": path}
        cwd = os.getcwd()
        os.chdir(os.path.dirname(os.path.abspath(path)))
        try:
            with open(os.path.basename(path)) as f:
                exec(compile(f.read(), path, "exec"), ns)
        finally:
            os.chdir(cwd)
        return {k: ns.get(k) for k in ("simu", "waves", "body", "constraint", "pto", "mooring")}
    raise ValueError(f"cannot load model from {factory!r}")


def _as_list(x):
    if x is None:
        return []
    if isinstance(x, (list, tuple)):
        return list(x)
    try:
        return [v for v in x if v is not None]
    except TypeError:
        return [x]


def set_path(model: dict, path: str, value):
    """Assign e.g. ``'waves.height'``, ``'pto(1).damping'``, ``'body(2).quadDrag.cd'``."""
    parts = path.split(".")
    m = _IDX.match(parts[0])
    if not m:
        raise ValueError(path)
    root = m.group(1)
    if len(parts) == 1 and not m.group(2):
        # bare workspace variable (e.g. header 'WeightCase'): replace it
        if root in model:
            model[root] = value
        elif root in model.get("namespace", {}):
            model["namespace"][root] = value
        else:
            raise KeyError(f"MCR header {path!r}: unknown variable {root!r}")
        return
    if root in model:
        obj = model[root]
    elif root in model.get("namespace", {}):
        obj = model["namespace"][root]          # workspace variables, e.g. controller(1).*
    else:
        raise KeyError(f"MCR header {path!r}: unknown variable {root!r}")
    if m.group(2):
        obj = _as_list(obj)[int(m.group(2)) - 1]
    elif isinstance(obj, (list, tuple)):
        obj = obj[0]
    for p in parts[1:-1]:
        mm = _IDX.match(p)
        obj = obj[mm.group(1)] if isinstance(obj, dict) else getattr(obj, mm.group(1))
        if mm.group(2):
            obj = obj[int(mm.group(2)) - 1]
    last = parts[-1]
    if isinstance(obj, dict):
        obj[last] = value
    else:
        setattr(obj, last, value)


def build_mcr(model: dict):
    """Reproduce the case table that wecSimMCR builds (header + cases)."""
    simu = model["simu"]
    waves = _as_list(model["waves"])[0]
    if getattr(simu, "mcrMatFile", ""):
        from scipy.io import loadmat
        m = loadmat(simu.mcrMatFile, squeeze_me=True, struct_as_record=False)["mcr"]
        header = [str(h) for h in np.atleast_1d(m.header)]
        cases = np.asarray(m.cases, dtype=object)
        if cases.ndim < 2:      # squeeze_me collapsed an N x 1 (or 1 x n) cell/array
            cases = cases.reshape(-1, len(header))
        return {"header": header, "cases": cases}
    header = ["waves.height", "waves.period"]
    rows = []
    if getattr(simu, "mcrExcelFile", ""):
        ss = np.nan_to_num(xlsread(simu.mcrExcelFile))
        for i in range(1, ss.shape[0]):
            for j in range(1, ss.shape[1]):
                if ss[i, j] > 0:
                    rows.append([ss[i, 0], ss[0, j]])
    else:
        for H in np.atleast_1d(waves.height):
            for T in np.atleast_1d(waves.period):
                rows.append([H, T])
    cases = np.array(rows, dtype=object)
    seeds = np.atleast_1d(waves.phaseSeed)
    if seeds.size > 1:
        header.append("waves.phaseSeed")
        cases = np.vstack([np.column_stack([cases, np.full(len(cases), s, dtype=object)]) for s in seeds])
    for n, p in enumerate(_as_list(model.get("pto")), start=1):
        c = np.atleast_1d(p.damping); k = np.atleast_1d(p.stiffness)
        if c.size > 1 or k.size > 1:
            header += [f"pto({n}).damping", f"pto({n}).stiffness"]
            blocks = []
            for kk in k:
                for cc in c:
                    blocks.append(np.column_stack([cases, np.full(len(cases), cc, dtype=object),
                                                   np.full(len(cases), kk, dtype=object)]))
            cases = np.vstack(blocks)
    return {"header": header, "cases": cases}


def xlsread(path) -> np.ndarray:
    """Numeric sheet 1 of an .xlsx file like MATLAB ``xlsread`` (non-numeric cells -> NaN,
    leading/trailing all-NaN rows and columns trimmed). Uses pandas/openpyxl when installed,
    otherwise a minimal OOXML reader (no extra dependency)."""
    try:
        import pandas as pd
        a = pd.read_excel(path, header=None).apply(pd.to_numeric, errors="coerce").to_numpy(float)
    except ImportError:
        import xml.etree.ElementTree as ET
        import zipfile
        tag = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
        with zipfile.ZipFile(path) as z:
            names = sorted(n for n in z.namelist() if re.match(r"xl/worksheets/sheet\d+\.xml$", n))
            root = ET.fromstring(z.read(names[0]))
        cells = {}
        for c in root.iter(tag + "c"):
            v = c.find(tag + "v")
            if v is None or c.get("t") in ("s", "str", "inlineStr", "e", "b"):
                continue                       # text / error / boolean cells -> NaN (xlsread)
            m = re.match(r"([A-Z]+)(\d+)", c.get("r"))
            j = 0
            for ch in m.group(1):
                j = j * 26 + ord(ch) - 64
            cells[(int(m.group(2)) - 1, j - 1)] = float(v.text)
        if not cells:
            return np.zeros((0, 0))
        a = np.full((max(i for i, _ in cells) + 1, max(j for _, j in cells) + 1), np.nan)
        for (i, j), v in cells.items():
            a[i, j] = v
    rows = np.where(~np.all(np.isnan(a), axis=1))[0]
    cols = np.where(~np.all(np.isnan(a), axis=0))[0]
    if rows.size == 0 or cols.size == 0:
        return np.zeros((0, 0))
    return a[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]


def _case_dir(factory, model):
    d = model.get("dir") if isinstance(model, dict) else None
    if d is None and isinstance(model, dict):
        d = getattr(model.get("simu"), "caseDir", None) or None
    if d is None and not callable(factory):
        p = os.fspath(factory)
        d = p if os.path.isdir(p) else os.path.dirname(os.path.abspath(p))
    return os.fspath(d) if d is not None else None


def load_file(model: dict, fname):
    """``LoadFile`` MCR column (initializeWecSim.m: ``load(mcr.cases{imcr,n})``): the variables
    of the .mat file overwrite the workspace. A MATLAB struct (or struct array) named like a
    model object (``simu``, ``waves``, ``body``, ``pto``, ...) updates that object's fields; all
    other variables go to ``model['workspace']``."""
    from scipy.io import loadmat
    try:
        m = loadmat(os.fspath(fname), squeeze_me=True, struct_as_record=False)
    except NotImplementedError:          # MATLAB v7.3 (HDF5) mat-file
        from .io.mlab import _load_mat73
        fn = os.fspath(fname)
        m = _load_mat73(fn if fn.endswith(".mat") or not os.path.isfile(fn + ".mat") else fn + ".mat")
    ws = model.setdefault("workspace", {})
    for k, v in m.items():
        if k.startswith("__"):
            continue
        src = None
        if k in model and model[k] is not None:
            if hasattr(v, "_fieldnames"):
                src = [v]
            elif (isinstance(v, np.ndarray) and v.dtype == object and v.size
                  and all(hasattr(x, "_fieldnames") for x in v.flat)):
                src = list(v.flat)
        if src is None:
            ws[k] = v
            continue
        for o, sv in zip(_as_list(model[k]), src):
            for fn in sv._fieldnames:
                if isinstance(o, dict):
                    o[fn] = getattr(sv, fn)
                else:
                    setattr(o, fn, getattr(sv, fn))


def _run_one(args):
    factory, header, row, imcr, keep, summary_fn, overrides, user_fn, mcr = args
    from .run import wecSim
    model = _load(factory)
    for h, v in (overrides or {}).items():
        set_path(model, h, v)
    case_dir = _case_dir(factory, model)
    cwd = os.getcwd()
    try:
        # WEC-Sim runs every case from the case directory (relative spectrumFile, LoadFile, ...)
        if case_dir:
            os.chdir(case_dir)
        for h, v in zip(header, row):
            v = v.item() if hasattr(v, "item") and np.size(v) == 1 else v
            if h == "LoadFile":
                load_file(model, v)
            else:
                set_path(model, h, v)
        simu = model["simu"]
        simu.verbose = 0
        # user Simulink blocks: ``model['plugins']`` is a list or a callable(model) -> list, evaluated
        # *after* the case parameters were applied (so e.g. 'controller(1).proportional.Kp' works)
        plugins = model.get("plugins")
        if callable(plugins):
            plugins = plugins(model)
        out = wecSim(simu, model["waves"], model["body"], model.get("constraint"), model.get("pto"),
                     model.get("mooring"), plugins=plugins, response=False,
                     cable=model.get("cable"))
        out.pop("model", None)
        res = {"imcr": imcr, "case": dict(zip(header, row))}
        if summary_fn is not None:
            res["summary"] = summary_fn(out)
        if user_fn is not None:
            # userDefinedFunctionsMCR.m equivalent, called after every case
            res["user"] = user_fn(imcr=imcr, mcr=mcr, output=out, model=model)
    finally:
        os.chdir(cwd)
    if keep:
        res["output"] = out
    return res


def default_summary(out):
    """Mean absorbed power per PTO over the second half of the run (common MCR metric)."""
    s = {}
    for p in out["ptos"]:
        n = len(p["time"]) // 2
        s[p["name"]] = float(-np.sum(p["powerInternalMechanics"][n:], axis=1).mean())
    return s


def wecSimMCR(factory, mcr=None, parallel=False, n_jobs=None, keep_output=False,
              summary=default_summary, overrides=None, userDefinedFunctionsMCR=None):
    """Run all conditions. ``parallel=True`` is wecSimPCT (process pool over all cores).

    ``overrides`` (e.g. ``{'simu.endTime': 150}``) is applied to every freshly loaded model
    *before* the case values (e.g. to shorten runs). ``userDefinedFunctionsMCR(imcr=, mcr=,
    output=, model=)`` is called after every case like userDefinedFunctionsMCR.m (``imcr``
    1-based, ``output`` the raw output dict); its return value is stored under ``'user'``.
    Each case runs inside the case directory (relative ``spectrumFile`` / ``LoadFile`` ...).

    Returns a list of dicts ``{imcr, case, summary[, user][, output]}`` in case order.
    """
    base = _load(factory)
    if mcr is None:
        case_dir = _case_dir(factory, base)
        cwd = os.getcwd()
        try:
            if case_dir:
                os.chdir(case_dir)   # mcrMatFile / mcrExcelFile are relative to the case
            mcr = build_mcr(base)
        finally:
            os.chdir(cwd)
    header = list(mcr["header"])
    cases = np.atleast_2d(np.asarray(mcr["cases"], dtype=object))
    mcr = {"header": header, "cases": cases}
    jobs = [(factory, header, row, i + 1, keep_output, summary, overrides,
             userDefinedFunctionsMCR, mcr) for i, row in enumerate(cases)]
    if parallel and len(jobs) > 1:
        if callable(factory) and getattr(factory, "__name__", "") == "<lambda>":
            raise ValueError("parallel MCR needs a picklable factory (top-level function or path)")
        with ProcessPoolExecutor(max_workers=n_jobs or os.cpu_count()) as ex:
            return list(ex.map(_run_one, jobs))
    return [_run_one(j) for j in jobs]


def wecSimPCT(factory, mcr=None, n_jobs=None, **kw):
    return wecSimMCR(factory, mcr=mcr, parallel=True, n_jobs=n_jobs, **kw)
