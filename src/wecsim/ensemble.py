"""Small uncertainty-ensemble toolkit (pywecsim extension).

Latin-hypercube sampling of uncertain model inputs, parallel evaluation of a user model function,
percentile bands of the outputs and the coverage of measured values::

    from wecsim.ensemble import Param, Ensemble, coverage

    ens = Ensemble([Param("cd_scale", 0.5, 2.0, "loguniform"),
                    Param("inertia_scale", 0.85, 1.15)], n=30, seed=1)
    results = ens.run(my_model, jobs=8)          # my_model(dict) -> {"heave_std": ..., ...}
    cov = coverage({"heave_std": 0.031}, results, q=(5, 95))

``my_model`` must be a picklable top-level function when ``jobs > 1`` (process pool).  Each
result is a flat dict of scalars; failed members are reported as ``None`` and skipped by the band
statistics.  The samples and results can be written with :func:`save` for later analysis.
"""
from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

__all__ = ["Param", "latin_hypercube", "Ensemble", "band", "coverage", "save"]


@dataclass
class Param:
    """Uncertain input: ``name``, bounds ``low``-``high`` and the marginal distribution
    (``'uniform'`` or ``'loguniform'``; ``'choice'`` picks one of ``values`` uniformly)."""
    name: str
    low: float = 0.0
    high: float = 1.0
    dist: str = "uniform"
    values: tuple | None = None

    def transform(self, u):
        u = np.asarray(u, float)
        if self.dist == "uniform":
            return self.low + u * (self.high - self.low)
        if self.dist == "loguniform":
            if self.low <= 0 or self.high <= 0:
                raise ValueError(f"{self.name}: loguniform needs positive bounds")
            return np.exp(np.log(self.low) + u * (np.log(self.high) - np.log(self.low)))
        if self.dist == "choice":
            if not self.values:
                raise ValueError(f"{self.name}: 'choice' needs values")
            idx = np.minimum((u * len(self.values)).astype(int), len(self.values) - 1)
            return np.asarray(self.values, dtype=object)[idx]
        raise ValueError(f"{self.name}: unknown distribution {self.dist!r}")


def latin_hypercube(n, d, seed=None):
    """(n, d) Latin-hypercube sample on [0, 1): one point per stratum of every dimension,
    strata permuted independently, uniform jitter inside the strata."""
    rng = np.random.default_rng(seed)
    u = (np.arange(n)[:, None] + rng.random((n, d))) / n
    for j in range(d):
        u[:, j] = u[rng.permutation(n), j]
    return u


class Ensemble:
    """Latin-hypercube ensemble over ``params`` with ``n`` members (``nominal`` adds a member
    with every parameter at ``nominal[name]`` as member 0)."""

    def __init__(self, params, n, seed=0, nominal=None):
        self.params = list(params)
        names = [p.name for p in self.params]
        if len(set(names)) != len(names):
            raise ValueError("parameter names must be unique")
        self.n, self.seed = int(n), seed
        self.u = latin_hypercube(self.n, len(self.params), seed)
        cols = {p.name: p.transform(self.u[:, j]) for j, p in enumerate(self.params)}
        self.samples = [{k: (v[i].item() if hasattr(v[i], "item") else v[i]) for k, v in cols.items()}
                        for i in range(self.n)]
        if nominal is not None:
            self.samples.insert(0, dict(nominal))
        self.results = None

    def run(self, fn, jobs=1):
        """Evaluate ``fn(sample) -> dict`` for every member (in a process pool if jobs > 1)."""
        if jobs > 1:
            with ProcessPoolExecutor(max_workers=jobs) as ex:
                futs = [ex.submit(fn, s) for s in self.samples]
                res = []
                for f in futs:
                    try:
                        res.append(f.result())
                    except Exception as e:  # noqa: BLE001 - a failed member must not kill the ensemble
                        res.append({"_error": repr(e)})
        else:
            res = []
            for s in self.samples:
                try:
                    res.append(fn(s))
                except Exception as e:  # noqa: BLE001
                    res.append({"_error": repr(e)})
        self.results = [None if (r is None or "_error" in r) else r for r in res]
        self.errors = [r.get("_error") if isinstance(r, dict) else None for r in res]
        return self.results


def band(values, q=(5, 95)):
    """dict(lo, hi, median, n) of the finite values at percentiles ``q``."""
    v = np.asarray([x for x in values if x is not None and np.isfinite(x)], float)
    if v.size == 0:
        return dict(lo=np.nan, hi=np.nan, median=np.nan, n=0)
    lo, hi = np.percentile(v, q)
    return dict(lo=float(lo), hi=float(hi), median=float(np.median(v)), n=int(v.size))


def _finite(r):
    vals = [v for v in r.values() if isinstance(v, (int, float, np.floating, np.integer))]
    return bool(np.all(np.isfinite(np.asarray(vals, float)))) if vals else True


def coverage(measured, results, q=(5, 95)):
    """For every key of ``measured``: the ensemble band of that output and whether the measured
    value lies inside it (``inside``), with the signed distance to the band in band widths
    (``excess``: 0 inside, > 0 above, < 0 below).  A member whose result contains any non-finite
    number (a diverged simulation) is dropped from every band, not only from the affected key;
    ``n`` gives the number of members used."""
    results = [r if r is not None and _finite(r) else None for r in results]
    out = {}
    for key, m in measured.items():
        b = band([r.get(key) if r else None for r in results], q)
        width = max(b["hi"] - b["lo"], 1e-300)
        inside = bool(b["lo"] <= m <= b["hi"]) if b["n"] else False
        excess = 0.0 if inside else (float((m - b["hi"]) / width) if m > b["hi"] else float((m - b["lo"]) / width))
        out[key] = dict(measured=float(m), inside=inside, excess=excess, **b)
    return out


def save(path, ensemble, extra=None):
    """Write samples, results and parameter definitions of an ensemble as JSON."""
    payload = dict(params=[asdict(p) for p in ensemble.params], n=ensemble.n, seed=ensemble.seed,
                   samples=ensemble.samples, results=ensemble.results, **(extra or {}))
    Path(path).write_text(json.dumps(payload, indent=1, default=float))
    return Path(path)
