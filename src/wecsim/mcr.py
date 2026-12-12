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
    obj = model[m.group(1)]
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
        cases = np.atleast_2d(np.asarray(m.cases, dtype=object))
        return {"header": header, "cases": cases}
    header = ["waves.height", "waves.period"]
    rows = []
    if getattr(simu, "mcrExcelFile", ""):
        import pandas as pd
        ss = pd.read_excel(simu.mcrExcelFile, header=None).to_numpy(dtype=float)
        ss = np.nan_to_num(ss)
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


def _run_one(args):
    factory, header, row, imcr, keep, summary_fn = args
    from .run import wecSim
    model = _load(factory)
    for h, v in zip(header, row):
        if h == "LoadFile":
            continue
        set_path(model, h, v.item() if hasattr(v, "item") else v)
    simu = model["simu"]
    simu.verbose = 0
    out = wecSim(simu, model["waves"], model["body"], model.get("constraint"), model.get("pto"),
                 model.get("mooring"), response=False,
                 cable=model.get("cable"))
    out.pop("model", None)
    res = {"imcr": imcr, "case": dict(zip(header, row))}
    if summary_fn is not None:
        res["summary"] = summary_fn(out)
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
              summary=default_summary):
    """Run all conditions. ``parallel=True`` is wecSimPCT (process pool over all cores).

    Returns a list of dicts ``{imcr, case, summary[, output]}`` in case order.
    """
    base = _load(factory)
    mcr = mcr or build_mcr(base)
    header = list(mcr["header"])
    cases = np.atleast_2d(np.asarray(mcr["cases"], dtype=object))
    jobs = [(factory, header, row, i + 1, keep_output, summary) for i, row in enumerate(cases)]
    if parallel and len(jobs) > 1:
        if callable(factory) and getattr(factory, "__name__", "") == "<lambda>":
            raise ValueError("parallel MCR needs a picklable factory (top-level function or path)")
        with ProcessPoolExecutor(max_workers=n_jobs or os.cpu_count()) as ex:
            return list(ex.map(_run_one, jobs))
    return [_run_one(j) for j in jobs]


def wecSimPCT(factory, mcr=None, n_jobs=None, **kw):
    return wecSimMCR(factory, mcr=mcr, parallel=True, n_jobs=n_jobs, **kw)
