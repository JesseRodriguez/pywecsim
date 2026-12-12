"""MATLAB runtime shims used by scripts produced by :mod:`wecsim.io.matlab_input`.

A translated ``wecSimInputFile.m`` starts with ``from wecsim.io.mlab import *`` and uses:

* :class:`MList`   - 1-based list so ``body(1)`` -> ``body[1]`` (grows like a MATLAB array).
* :class:`MStruct` - MATLAB struct: a ``dict`` that also allows attribute access.
* :func:`mat`      - MATLAB ``[...]`` concatenation (vectors become 1-D float arrays).
* :func:`colon`    - ``a:b`` / ``a:s:b`` (inclusive).
* :func:`getfield` / :func:`setfield` - dotted field access that works on objects, dicts and
  MStructs and creates missing intermediate structs (like MATLAB).
* :func:`msetindex` - 1-based indexed assignment with MATLAB auto-growth.
* MATLAB functions (``zeros``, ``ones``, ``eye``, ``diag``, ``linspace``, ``deg2rad``, ...).
* :func:`unsupported` - raised/warned for statements that could not be translated.
"""
from __future__ import annotations

import builtins as _b
import math
import os
import warnings
from types import SimpleNamespace

import numpy as np

__all__ = [
    "MList", "MStruct", "MatlabTranslationError", "msetcell", "UnsupportedMatlab", "mat", "cell", "colon",
    "getfield", "setfield", "msetindex", "mindex", "mtimes", "mrdivide", "mldivide", "mpower",
    "transpose", "ctranspose", "mnot", "unsupported", "np", "pi", "Inf", "inf", "NaN", "nan", "eps",
    "true", "false", "i", "j",
    "zeros", "ones", "eye", "diag", "linspace", "logspace", "sqrt", "deg2rad", "rad2deg", "sin",
    "cos", "tan", "asin", "acos", "atan", "atan2", "sinh", "cosh", "tanh", "asinh", "acosh",
    "atanh", "exp", "log", "log10", "log2", "abs", "floor", "ceil", "round", "fix", "mod", "rem",
    "sign", "hypot", "real", "imag", "conj", "angle", "sum", "cumsum", "prod", "mean", "max", "min",
    "length", "numel", "size", "ndims", "isempty", "repmat", "reshape", "cross", "dot", "norm",
    "inv", "det", "interp1", "meshgrid", "find", "any", "all", "num2str", "str2num", "str2double",
    "sprintf", "fprintf", "disp", "strcat", "strcmp", "strcmpi", "upper", "lower", "fullfile",
    "filesep", "exist", "isfield", "fieldnames", "fields", "struct", "load", "wrapTo360", "wrapTo180",
    "wrapToPi", "wrapTo2Pi", "rand", "randn", "rng", "isnumeric", "ischar", "isstring", "double",
    "int32", "logical", "numel", "horzcat", "vertcat", "cat", "flip", "fliplr", "flipud", "sort",
    "unique", "trapz", "cumtrapz", "isrow", "iscolumn", "floor", "nthroot", "factorial", "power",
    "times", "plus", "minus", "rdivide", "erf", "gamma", "pwd", "warning", "error", "tic", "toc",
    "clc", "close", "clear", "figure", "hold", "format", "rmfield", "deal", "cellfun", "isa",
    "squeeze", "fileparts", "isequal", "arrayfun", "blkdiag", "chol", "readBEMIOH5", "num2cell",
    "numel", "kron", "expm", "pinv", "trace", "rank", "floor", "isnan", "isinf", "nnz", "cumprod",
    "std", "var", "median", "polyfit", "polyval", "roots", "conv", "abs", "strrep", "strsplit",
    "strjoin", "contains", "startsWith", "endsWith", "regexprep", "int2str", "mat2str", "isfile",
    "isfolder", "exp", "ss", "c2d", "mcopy", "msize_end", "setdiff", "intersect",
    "union", "ismember", "plot", "xlabel", "ylabel", "zlabel", "title", "legend", "xlim", "ylim",
    "zlim", "grid", "subplot", "axis", "semilogx", "semilogy", "loglog", "colorbar", "sgtitle",
    "savefig", "saveas", "run", "ssdata", "mfull", "eig", "svd", "tf",
]


class MatlabTranslationError(Exception):
    """Raised when a MATLAB statement cannot be translated (strict mode)."""


class UnsupportedMatlab(MatlabTranslationError):
    """Raised at run time by statements the translator could not convert."""


#: when True, :func:`unsupported` raises; when False it only warns (set by the loader)
STRICT = {"value": True}


def unsupported(source: str, reason: str = "unsupported MATLAB construct"):
    """Placeholder emitted for untranslatable statements. Raises :class:`UnsupportedMatlab`
    (strict mode, the default) or issues a ``UserWarning``."""
    msg = f"{reason}: {source.strip()}"
    if STRICT["value"]:
        raise UnsupportedMatlab(msg)
    warnings.warn("skipped " + msg, stacklevel=2)


# ---------------------------------------------------------------------------------------------
class MList(list):
    """1-based, auto-growing list mirroring a MATLAB object/struct array.

    ``body = MList(); body[1] = bodyClass(...)`` ; ``body[1]`` is the first element.
    With ``factory`` (e.g. ``MStruct``), reading/writing past the end creates new elements
    (MATLAB struct-array semantics: ``turb(1).Dr = 0.75``).
    """

    def __init__(self, items=(), factory=None):
        super().__init__(items)
        self._factory = factory

    def _idx(self, k):
        if isinstance(k, slice):
            raise TypeError("MList does not support slicing; use .to_list()")
        k = int(k)
        if k < 1:
            raise IndexError(f"MATLAB index must be a positive integer (got {k})")
        return k - 1

    def _grow(self, n):
        while len(self) < n:
            list.append(self, self._factory() if self._factory else None)

    def __getitem__(self, k):
        if isinstance(k, (list, np.ndarray)):  # struct-array subset: s(idx)
            ks = np.atleast_1d(k)
            if ks.dtype == bool:
                ks = np.flatnonzero(ks) + 1
            return MList([self[int(i)] for i in ks], factory=self._factory)
        i = self._idx(k)
        if i >= len(self):
            if self._factory is None:
                raise IndexError(f"index ({k}) exceeds the number of elements ({len(self)})")
            self._grow(i + 1)
        return list.__getitem__(self, i)

    def __setitem__(self, k, v):
        i = self._idx(k)
        self._grow(i + 1)
        list.__setitem__(self, i, v)

    def to_list(self) -> list:
        return list(self)

    def __repr__(self):
        return f"MList({list.__repr__(self)})"


class MStruct(dict):
    """MATLAB struct: dict with attribute access (``s.a`` == ``s['a']``)."""

    def __getattr__(self, k):
        if k.startswith("__"):
            raise AttributeError(k)
        try:
            return self[k]
        except KeyError:
            raise AttributeError(f"reference to non-existent field '{k}'") from None

    def __setattr__(self, k, v):
        self[k] = v

    def __delattr__(self, k):
        del self[k]

    def __repr__(self):
        return f"MStruct({dict.__repr__(self)})"


def _is_mapping(o):
    return isinstance(o, dict)


def getfield(obj, path: str, *more):
    """``getfield(s, 'a.b.c')`` -> s.a.b.c for objects, dicts, MStructs, SimpleNamespaces."""
    parts = path.split(".") + [str(m) for m in more]
    cur = obj
    for p in parts:
        if _is_mapping(cur):
            if p not in cur:
                raise AttributeError(f"reference to non-existent field '{p}'")
            cur = cur[p]
        else:
            cur = getattr(cur, p)
    return cur


def setfield(obj, path: str, value):
    """``setfield(s, 'a.b.c', v)``: assigns, creating intermediate :class:`MStruct` as MATLAB does.
    Returns ``obj``."""
    parts = path.split(".")
    cur = obj
    for p in parts[:-1]:
        if _is_mapping(cur):
            nxt = cur.get(p)
            if nxt is None or (isinstance(nxt, np.ndarray) and nxt.size == 0):
                nxt = MStruct()
                cur[p] = nxt
        else:
            nxt = getattr(cur, p, None)
            if nxt is None or (isinstance(nxt, np.ndarray) and nxt.size == 0):
                nxt = MStruct()
                setattr(cur, p, nxt)
        cur = nxt
    if _is_mapping(cur):
        cur[parts[-1]] = value
    else:
        setattr(cur, parts[-1], value)
    return obj


# ---------------------------------------------------------------------------------------------
def _as_index(k, n=None):
    """1-based MATLAB index (scalar, vector, colon-string ':' or bool mask) -> numpy index."""
    if isinstance(k, str) and k == ":":
        return slice(None)
    if isinstance(k, slice):
        return k
    a = np.asarray(k)
    if a.dtype == bool:
        return a
    if a.ndim == 0:
        return int(a) - 1
    return a.astype(int).ravel() - 1


def mindex(x, *idx):
    """1-based read ``x(i, j, ...)`` with MATLAB semantics.

    One index into a matrix is linear (column-major). With 3+ indices scalar subscripts keep
    their (singleton) dimension like MATLAB (``A(:,2,:)`` is ``N x 1 x M``); trailing singleton
    dimensions beyond the 2nd are dropped. A result with a single element from all-scalar
    subscripts is returned as a scalar."""
    if isinstance(x, list):
        k = _as_index(idx[0])
        return x[k] if isinstance(k, int) else [x[int(i)] for i in np.atleast_1d(np.arange(len(x))[k])]
    x = np.asarray(x)
    if len(idx) == 1:
        flat = x.ravel(order="F") if x.ndim > 1 else x
        return flat[_as_index(idx[0])]
    if len(idx) == 2:
        i0, i1 = _as_index(idx[0]), _as_index(idx[1])
        if x.ndim == 1:  # vector: x(1,k) / x(k,1)
            return x[i1] if (isinstance(i0, int) and i0 == 0) else x[i0]
        if isinstance(i1, int) and not isinstance(i0, int):
            return x[i0, i1:i1 + 1 if i1 != -1 else None]  # column stays a column (n x 1)
        return x[i0, i1] if (isinstance(i0, int) or isinstance(i1, int)) else x[np.ix_(
            np.arange(x.shape[0])[i0], np.arange(x.shape[1])[i1])]
    if x.ndim < len(idx):
        x = x.reshape(x.shape + (1,) * (len(idx) - x.ndim))
    keep = []
    all_scalar = True
    for k, n in zip(idx, x.shape):
        ii = _as_index(k)
        if isinstance(ii, slice):
            all_scalar = False
            keep.append(np.arange(n)[ii])
        elif isinstance(ii, int):
            keep.append(np.array([ii if ii >= 0 else n + ii]))
        else:
            all_scalar = False
            keep.append(np.arange(n)[ii] if np.asarray(ii).dtype == bool else np.asarray(ii))
    out = x[np.ix_(*keep)]
    if all_scalar:
        return out.reshape(()).item()
    while out.ndim > 2 and out.shape[-1] == 1:
        out = out[..., 0]
    return out


def mcopy(x):
    """MATLAB value semantics for ``a = b``: structs/arrays/cells are copied; handle objects
    (WEC-Sim classes) are shared."""
    import copy
    if isinstance(x, MList):
        return MList([mcopy(e) for e in x], factory=x._factory)
    if isinstance(x, list):
        return [mcopy(e) for e in x]
    if isinstance(x, (np.ndarray, dict)) or type(x).__name__ in ("HydroData", "Struct", "MStruct"):
        return copy.deepcopy(x)
    return x


def msize_end(x, dim=None, nd=1):
    """Value of MATLAB ``end`` for array ``x`` (``None`` = undefined -> 0)."""
    if x is None:
        return 0
    if isinstance(x, (list, str)):
        return len(x)
    if nd == 1:
        return int(np.size(x))
    s = np.shape(x)
    if len(s) == 1:
        s = (1, s[0])
    return s[dim] if dim < len(s) else 1


def msetindex(x, idx, value):
    """1-based indexed assignment ``x(idx) = value`` with MATLAB auto-growth; returns the array.

    ``idx`` is a tuple of 1-based indices (int, int arrays, bool masks or ``':'``)."""
    if not isinstance(idx, tuple):
        idx = (idx,)
    if x is None or (isinstance(x, (list, tuple)) and len(x) == 0):
        x = np.zeros(0)
    x = np.asarray(x)
    v = np.asarray(value)
    dt = np.result_type(x.dtype, v.dtype, float) if v.dtype.kind != "U" else object
    x = x.astype(dt, copy=True)
    pidx = tuple(_as_index(k) for k in idx)

    def need(k, cur, vdim):
        if isinstance(k, slice):
            return _b.max(cur, vdim)
        a = np.asarray(k)
        if a.dtype == bool:
            return _b.max(cur, a.size)
        return _b.max(cur, int(a.max()) + 1 if a.size else 0)

    vshape = [d for d in v.shape if d != 1] if v.ndim else []
    if len(pidx) == 1:
        if x.ndim > 1 and 1 not in x.shape:  # linear indexing into a matrix
            x1 = x.ravel(order="F")
            x1[pidx[0]] = value
            return x1.reshape(x.shape, order="F")
        col = x.ndim == 2 and x.shape[1] == 1
        x1 = x.ravel()
        n = need(pidx[0], x1.size, v.size if v.ndim else 0)
        if n > x1.size:
            x1 = np.concatenate([x1, np.zeros(n - x1.size, dtype=x1.dtype)])
        x1[pidx[0]] = value
        return x1.reshape(-1, 1) if col else x1
    nd = len(pidx)
    if nd == 2 and x.ndim == 1 and x.size:
        # 1-D arrays stand for MATLAB row *or* column vectors: x(k,1) / x(1,k) on a vector
        if isinstance(pidx[1], int) and pidx[1] == 0 and not isinstance(pidx[0], slice):
            return msetindex(x, (idx[0],), value)
        if isinstance(pidx[0], int) and pidx[0] == 0 and not isinstance(pidx[1], slice):
            return msetindex(x, (idx[1],), value)
    if x.ndim < nd:
        x = x.reshape((1,) * (nd - x.ndim) + x.shape) if x.size else np.zeros((0,) * nd, dtype=x.dtype)
    nslice = [k for k, p in enumerate(pidx) if isinstance(p, slice)]
    vd = {}
    if vshape and nslice:
        if len(vshape) == len(nslice):
            vd = dict(zip(nslice, vshape))
        elif len(nslice) == 1:
            vd = {nslice[0]: v.size}
    target = tuple(need(p, s, vd.get(k, 0)) for k, (p, s) in enumerate(zip(pidx, x.shape)))
    if _b.any(t > s for t, s in zip(target, x.shape)):
        y = np.zeros(target, dtype=x.dtype)
        y[tuple(slice(0, s) for s in x.shape)] = x
        x = y
    arrays = [p for p in pidx if not isinstance(p, (slice, int))]
    if len(arrays) >= 2 or (arrays and len(pidx) >= 2):
        # MATLAB subscripts form a cartesian product (np.ix_), not numpy's pairwise indexing
        pidx = np.ix_(*[np.arange(n)[p] if isinstance(p, slice) else np.atleast_1d(np.arange(n)[p])
                        for p, n in zip(pidx, x.shape)])
        v = np.asarray(value)
        tshape = tuple(len(np.ravel(a)) for a in pidx)
        if v.size == np.prod(tshape) and v.shape != tshape and v.size > 1:
            value = v.reshape(tshape)
    x[pidx] = value
    return x


# ---------------------------------------------------------------------------------------------
def _is_str(v):
    return isinstance(v, str)


def mat(rows):
    """MATLAB bracket concatenation. ``rows`` is a list of rows (each a list) or a single row.

    Row vectors and column vectors of scalars become 1-D float arrays; matrices are 2-D.
    Strings in a row are concatenated (``['abc' 'def']``)."""
    if not isinstance(rows, list):
        rows = [rows]
    if len(rows) == 0 or not _b.any(isinstance(r, list) for r in rows):
        rows = [rows]
    rows = [r for r in rows if not (isinstance(r, list) and len(r) == 0)]
    if not rows:
        return np.zeros(0)
    if _b.any(_b.any(getattr(e, "_is_lti", False) for e in r) for r in rows):
        from ..lti import tf_matrix          # [lpf 0; 0 lpf] -> transfer matrix
        return tf_matrix(rows)
    if _b.all(_b.all(_is_str(e) for e in r) for r in rows):
        joined = ["".join(r) for r in rows]
        return joined[0] if len(joined) == 1 else joined
    hrows = []
    for r in rows:
        parts = [np.atleast_1d(np.asarray(e, dtype=complex if np.iscomplexobj(e) else float))
                 for e in r]
        parts = [p for p in parts if p.size]
        if not parts:
            continue
        if _b.all(p.ndim == 1 for p in parts):
            hrows.append(np.concatenate(parts))
        else:
            m = _b.max(p.shape[0] for p in parts if p.ndim == 2)
            hrows.append(np.hstack([p if p.ndim == 2 else (p[:, None] if p.size == m and m > 1
                                                            else p[None, :]) for p in parts]))
    if not hrows:
        return np.zeros(0)
    if len(hrows) == 1:
        return hrows[0]
    if _b.all(h.ndim == 1 for h in hrows):
        sizes = {h.size for h in hrows}
        if len(sizes) > 1 or 1 in sizes:
            return np.concatenate(hrows)  # column vector -> 1-D
        return np.vstack(hrows)
    ncol = _b.max(h.shape[1] for h in hrows if h.ndim == 2)
    if ncol == 1:  # stacking columns -> column vector
        return np.concatenate([h.ravel() for h in hrows]).reshape(-1, 1)
    return np.vstack([h if h.ndim == 2 else h[None, :] for h in hrows])


def msetcell(c, k, value):
    """``c{k} = value`` (1-based, grows the list)."""
    c = list(c) if c is not None else []
    k = int(k)
    c.extend([None] * _b.max([0, k - len(c)]))
    c[k - 1] = value
    return c


def cell(*args):
    """``cell(n)`` / ``cell(m, n)`` -> nested lists of None; ``{...}`` literals are Python lists."""
    if not args:
        return []
    if len(args) == 1:
        n = int(np.atleast_1d(args[0])[0])
        return [[None] * n for _ in range(n)] if n > 1 else [None] * n
    m, n = int(args[0]), int(args[1])
    return [None] * n if m == 1 else [[None] * n for _ in range(m)]


def colon(a, b, c=None):
    """``a:b`` (``colon(a, b)``) or ``a:s:b`` (``colon(a, s, b)``), inclusive like MATLAB."""
    if c is None:
        start, step, stop = a, 1, b
    else:
        start, step, stop = a, b, c
    start, step, stop = (float(np.squeeze(v)) for v in (start, step, stop))
    if step == 0 or (step > 0 and start > stop) or (step < 0 and start < stop):
        return np.zeros(0)
    n = int(math.floor((stop - start) / step + 1e-10)) + 1
    out = start + step * np.arange(n)
    if float(start).is_integer() and float(step).is_integer():
        return out.astype(int)
    return out


def _mul_is_scalar(a):
    return np.ndim(a) == 0


def mtimes(a, b):
    """MATLAB ``*``: scalar product or matrix product."""
    if _mul_is_scalar(a) or _mul_is_scalar(b):
        return np.multiply(a, b) if isinstance(a, np.ndarray) or isinstance(b, np.ndarray) else a * b
    return np.asarray(a) @ np.asarray(b)


def mrdivide(a, b):
    """MATLAB ``/``."""
    if _mul_is_scalar(b):
        return a / b
    return np.linalg.lstsq(np.atleast_2d(b).T, np.atleast_2d(a).T, rcond=None)[0].T


def mldivide(a, b):
    """MATLAB ``\\``."""
    if _mul_is_scalar(a):
        return b / a
    return np.linalg.lstsq(np.atleast_2d(a), b, rcond=None)[0]


def mpower(a, b):
    """MATLAB ``^``."""
    if _mul_is_scalar(a) and _mul_is_scalar(b):
        return a ** b
    return np.linalg.matrix_power(np.asarray(a), int(b))


def transpose(a):
    """MATLAB ``.'`` (1-D vectors are returned unchanged)."""
    if isinstance(a, np.ndarray) and a.ndim == 2:
        return a.T
    return a


def ctranspose(a):
    """MATLAB ``'`` (conjugate transpose)."""
    a = transpose(a)
    return np.conj(a) if np.iscomplexobj(a) else a


def mnot(a):
    return np.logical_not(a) if isinstance(a, np.ndarray) else (not a)


# ---------------------------------------------------------------------------------------------
pi = math.pi
Inf = inf = math.inf
NaN = nan = math.nan
eps = float(np.finfo(float).eps)
true, false = True, False
i = j = 1j


def _shape(args):
    args = list(args)
    if "like" in args:
        k = args.index("like")
        del args[k:k + 2]
    args = [a for a in args if not isinstance(a, str)]
    if len(args) == 0:
        return ()
    if len(args) == 1:
        a = np.atleast_1d(args[0]).astype(int)
        return (int(a[0]), int(a[0])) if a.size == 1 else tuple(int(x) for x in a)
    return tuple(int(x) for x in args)


def _vec_shape(shape):
    # MATLAB zeros(1,n) -> 1-D row (consistent with mat()); zeros(n,1) stays an (n,1) column so
    # block-matrix concatenation ([A b], [B1 B2]) keeps MATLAB orientation.
    if len(shape) == 2 and shape[0] == 1 and shape != (1, 1):
        return (shape[1],)
    return shape


def zeros(*args):
    return np.zeros(_vec_shape(_shape(args)))


def ones(*args):
    return np.ones(_vec_shape(_shape(args)))


def mfull(value, *args):
    """``NaN(m, n)`` / ``Inf(m, n)`` / ``true(m, n)``."""
    return np.full(_vec_shape(_shape(args)), value) if args else value


def eye(*args):
    s = _shape(args) or (1, 1)
    return np.eye(s[0], s[1] if len(s) > 1 else s[0])


def diag(v, k=0):
    return np.diag(np.asarray(v, dtype=float), k)


def linspace(a, b, n=100):
    return np.linspace(a, b, int(n))


def logspace(a, b, n=50):
    return np.logspace(a, b, int(n))


sqrt, sin, cos, tan = np.sqrt, np.sin, np.cos, np.tan
asin, acos, atan, atan2 = np.arcsin, np.arccos, np.arctan, np.arctan2
sinh, cosh, tanh, asinh, acosh, atanh = np.sinh, np.cosh, np.tanh, np.arcsinh, np.arccosh, np.arctanh
exp, log, log10, log2, abs, floor, ceil = np.exp, np.log, np.log10, np.log2, np.abs, np.floor, np.ceil
fix, sign, hypot, real, imag, conj, angle = np.fix, np.sign, np.hypot, np.real, np.imag, np.conj, np.angle
deg2rad, rad2deg = np.deg2rad, np.rad2deg
cross, dot, det, inv = np.cross, np.dot, np.linalg.det, np.linalg.inv
power, times, plus, minus, rdivide = np.power, np.multiply, np.add, np.subtract, np.divide
flipud, fliplr = np.flipud, np.fliplr
erf = np.vectorize(math.erf)
gamma = np.vectorize(math.gamma)
factorial = np.vectorize(math.factorial)
double = np.asarray
logical = lambda x: np.asarray(x, dtype=bool)  # noqa: E731
int32 = lambda x: np.asarray(np.round(x), dtype=np.int32)  # noqa: E731


def round(x, n=0):  # noqa: A001 - MATLAB rounds half away from zero
    s = 10.0 ** n
    return np.sign(x) * np.floor(np.abs(x) * s + 0.5) / s


def nthroot(x, n):
    return np.sign(x) * np.abs(x) ** (1.0 / n)


def mod(a, b):
    return np.mod(a, b) if np.all(b != 0) else a


def rem(a, b):
    return np.fmod(a, b)


def _dim(x, d):
    return None if d is None else int(d) - 1


def sum(x, d=None):  # noqa: A001
    x = np.asarray(x)
    return np.sum(x, axis=_dim(x, d) if d is not None else (0 if x.ndim > 1 else None))


def cumsum(x, d=None):
    x = np.asarray(x)
    return np.cumsum(x, axis=_dim(x, d) if d is not None else (0 if x.ndim > 1 else None))


def prod(x, d=None):
    x = np.asarray(x)
    return np.prod(x, axis=_dim(x, d) if d is not None else (0 if x.ndim > 1 else None))


def mean(x, d=None):
    x = np.asarray(x)
    return np.mean(x, axis=_dim(x, d) if d is not None else (0 if x.ndim > 1 else None))


def max(a, b=None, d=None, nargout=1):  # noqa: A001
    if nargout == 2:
        a = np.asarray(a)
        k = np.argmax(a, axis=0 if a.ndim > 1 else None)
        return np.max(a, axis=0 if a.ndim > 1 else None), k + 1
    if b is not None and not (isinstance(b, np.ndarray) and b.size == 0):
        return np.maximum(a, b)
    a = np.asarray(a)
    return np.max(a, axis=_dim(a, d) if d is not None else (0 if a.ndim > 1 else None))


def min(a, b=None, d=None, nargout=1):  # noqa: A001
    if nargout == 2:
        a = np.asarray(a)
        k = np.argmin(a, axis=0 if a.ndim > 1 else None)
        return np.min(a, axis=0 if a.ndim > 1 else None), k + 1
    if b is not None and not (isinstance(b, np.ndarray) and b.size == 0):
        return np.minimum(a, b)
    a = np.asarray(a)
    return np.min(a, axis=_dim(a, d) if d is not None else (0 if a.ndim > 1 else None))


def length(x):
    if isinstance(x, (str, list, tuple)):
        return len(x)
    s = np.shape(x)
    return 0 if 0 in s else (_b.max(s) if s else 1)





def numel(x):
    return len(x) if isinstance(x, (list, tuple, str)) else int(np.size(x))


def size(x, d=None, nargout=1):
    if isinstance(x, (list, tuple)):
        s = (1, len(x))
    elif isinstance(x, str):
        s = (1, len(x))
    else:
        s = np.shape(x)
        s = (1, s[0]) if len(s) == 1 else ((1, 1) if len(s) == 0 else s)
    if d is not None:
        d = int(d)
        return s[d - 1] if d <= len(s) else 1
    if nargout > 1:
        s = tuple(s) + (1,) * (nargout - len(s))
        return s[:nargout - 1] + (int(np.prod(s[nargout - 1:])),)
    return np.array(s)


def ndims(x):
    return _b.max([2, np.ndim(x)])


def isempty(x):
    if x is None:
        return True
    if isinstance(x, (str, list, tuple, dict)):
        return len(x) == 0
    return np.size(x) == 0


def repmat(a, m, n=None):
    if n is None:
        m, n = (m, m) if np.ndim(m) == 0 else tuple(m)
    a = np.asarray(a)
    out = np.tile(np.atleast_2d(a) if a.ndim < 2 else a, (int(m), int(n)))
    return out.ravel() if a.ndim <= 1 and int(m) == 1 else out


def reshape(a, *shape):
    if len(shape) == 1:
        shape = tuple(np.atleast_1d(shape[0]).tolist())
    shape = tuple(-1 if (isinstance(s, np.ndarray) and s.size == 0) or s is None else int(s)
                  for s in shape)
    return np.reshape(np.asarray(a), shape, order="F")


def norm(x, p=2):
    return np.linalg.norm(x, p)


def interp1(x, y, xq, method="linear", extrap=None):
    method = str(method).lower()
    if method == "linear" and extrap is None:
        return np.interp(xq, x, y, left=np.nan, right=np.nan)
    from scipy.interpolate import CubicSpline, interp1d
    if method in ("spline", "cubic", "pchip"):
        if method == "pchip":
            from scipy.interpolate import PchipInterpolator
            return PchipInterpolator(x, y, extrapolate=True)(xq)
        return CubicSpline(x, y, bc_type="not-a-knot")(xq)
    return interp1d(x, y, kind=method, bounds_error=False,
                    fill_value="extrapolate" if extrap == "extrap" else np.nan)(xq)


def meshgrid(x, y=None, nargout=2):
    X, Y = np.meshgrid(x, x if y is None else y)
    return X if nargout == 1 else (X, Y)


def find(x, n=None):
    idx = np.flatnonzero(np.ravel(np.asarray(x), order="F")) + 1
    return idx[: int(n)] if n is not None else idx


def any(x):  # noqa: A001
    return bool(np.any(x))


def all(x):  # noqa: A001
    return bool(np.all(x))


def num2str(x, fmt=None):
    if isinstance(x, str):
        return x
    if fmt is not None and isinstance(fmt, str):
        return sprintf(fmt, x)
    a = np.atleast_1d(x)
    out = []
    for v in a.ravel():
        v = float(v)
        out.append(str(int(v)) if v.is_integer() else f"{v:.5g}")
    return "  ".join(out)


def str2num(s):
    return float(s)


def str2double(s):
    try:
        return float(s)
    except (TypeError, ValueError):
        return math.nan


def _cfmt(fmt):
    return fmt.replace("\\n", "\n").replace("\\t", "\t")


def sprintf(fmt, *args):
    flat = []
    for a in args:
        if isinstance(a, str):
            flat.append(a)
        else:
            flat.extend(np.atleast_1d(a).ravel().tolist())
    fmt = _cfmt(fmt)
    try:
        return fmt % tuple(flat) if flat else fmt % ()
    except TypeError:
        return fmt % tuple(flat[: fmt.count("%")])


def fprintf(fmt, *args):
    print(sprintf(fmt, *args), end="")


def disp(x):
    print(x)


def strcat(*args):
    """MATLAB strcat; with cell-array (list) arguments the result is element-wise (a list)."""
    lists = [a for a in args if isinstance(a, list)]
    if lists:
        n = len(lists[0])
        return [strcat(*[a[k] if isinstance(a, list) else a for a in args]) for k in range(n)]
    return "".join(str(a).rstrip() if isinstance(a, str) else num2str(a) for a in args)


def strcmp(a, b):
    if isinstance(a, list):
        return np.array([x == b for x in a])
    return a == b


def strcmpi(a, b):
    return str(a).lower() == str(b).lower()


def upper(s):
    return s.upper()


def lower(s):
    return s.lower()


filesep = "/"


def fullfile(*parts):
    return os.path.join(*[str(p) for p in parts])


def pwd():
    return os.getcwd()


def exist(name, kind=None):
    if name in _CALLER_NS.get("ns", {}):
        return 1
    if os.path.isfile(name) or os.path.isfile(name + ".m"):
        return 2
    if os.path.isdir(name):
        return 7
    return 0


_CALLER_NS: dict = {}


def isfield(s, name):
    if isinstance(s, dict):
        return name in s
    return hasattr(s, name)


def fieldnames(s):
    if isinstance(s, dict):
        return list(s.keys())
    return list(vars(s).keys())


fields = fieldnames


def rmfield(s, name):
    s = MStruct(s)
    s.pop(name, None)
    return s


def struct(*args):
    """``struct('a', 1, 'b', 2)`` -> MStruct (cell values create struct arrays: not supported)."""
    s = MStruct()
    for k, v in zip(args[::2], args[1::2]):
        s[k] = v
    return s


def isa(x, cls):
    return type(x).__name__ == cls


def isnumeric(x):
    return isinstance(x, (int, float, complex, np.ndarray, np.number)) and not isinstance(x, bool)


def ischar(x):
    return isinstance(x, str)


isstring = ischar


def isrow(x):
    return np.ndim(x) == 1 or (np.ndim(x) == 2 and np.shape(x)[0] == 1)


def iscolumn(x):
    return np.ndim(x) == 2 and np.shape(x)[1] == 1


def horzcat(*a):
    return mat([list(a)])


def vertcat(*a):
    return mat([[x] for x in a])


def cat(d, *a):
    return np.concatenate([np.atleast_1d(x) for x in a], axis=int(d) - 1 if int(d) > 1 else 0)


def flip(x, d=None):
    return np.flip(x, axis=None if d is None else int(d) - 1)


def sort(x, *args, nargout=1):
    x = np.asarray(x)
    desc = _b.any(isinstance(a, str) and a.lower() == "descend" for a in args)
    k = np.argsort(-x if desc else x, kind="stable", axis=0 if x.ndim > 1 else -1)
    out = np.take_along_axis(x, k, axis=0 if x.ndim > 1 else -1)
    return (out, k + 1) if nargout == 2 else out


def unique(x):
    return np.unique(x)


def trapz(*args):
    return np.trapezoid(args[-1], args[0]) if len(args) > 1 else np.trapezoid(args[0])


def cumtrapz(*args):
    from scipy.integrate import cumulative_trapezoid
    return cumulative_trapezoid(args[-1], args[0], initial=0) if len(args) > 1 else \
        cumulative_trapezoid(args[0], initial=0)


def wrapTo360(a):
    a = np.mod(a, 360.0)
    return np.where((a == 0) & (np.asarray(a) > 0), 360.0, a)


def wrapTo180(a):
    return np.mod(np.asarray(a) + 180.0, 360.0) - 180.0


def wrapToPi(a):
    return np.mod(np.asarray(a) + np.pi, 2 * np.pi) - np.pi


def wrapTo2Pi(a):
    return np.mod(a, 2 * np.pi)


_RNG = {"gen": np.random.default_rng()}


def rng(seed=None, *args):
    _RNG["gen"] = np.random.default_rng(None if seed in (None, "shuffle") else int(seed))


def rand(*args):
    s = _shape(args)
    return _RNG["gen"].random(s) if s else float(_RNG["gen"].random())


def randn(*args):
    s = _shape(args)
    return _RNG["gen"].standard_normal(s) if s else float(_RNG["gen"].standard_normal())


def load(filename, *varnames):
    """MATLAB ``load``: returns an :class:`MStruct` of the variables in a .mat (or ASCII) file."""
    fn = str(filename)
    if not os.path.isfile(fn) and os.path.isfile(fn + ".mat"):
        fn = fn + ".mat"
    if fn.lower().endswith(".mat"):
        from scipy.io import loadmat
        try:
            d = loadmat(fn, squeeze_me=True, struct_as_record=False, simplify_cells=True)
        except NotImplementedError:  # v7.3 (HDF5) mat-file
            d = _load_mat73(fn)
        out = MStruct({k: _to_mstruct(v) for k, v in d.items() if not k.startswith("__")})
    else:
        out = MStruct({os.path.splitext(os.path.basename(fn))[0]: np.loadtxt(fn)})
    if varnames:
        out = MStruct({k: out[k] for k in varnames if k in out})
    return out


def _load_mat73(fn):
    """Minimal MATLAB v7.3 (HDF5) reader: structs -> MStruct, numeric -> squeezed arrays,
    char -> str, cell -> list."""
    import h5py

    def conv(f, obj):
        if isinstance(obj, h5py.Group):
            return MStruct({k: conv(f, v) for k, v in obj.items() if not k.startswith("#")})
        cls = obj.attrs.get("MATLAB_class", b"double")
        cls = cls.decode() if isinstance(cls, bytes) else str(cls)
        if obj.attrs.get("MATLAB_empty", 0):
            return np.zeros(0)
        a = obj[()]
        if cls == "char":
            return "".join(chr(c) for c in np.asarray(a).T.ravel())
        if cls == "cell":
            return [conv(f, f[r]) for r in np.asarray(a).T.ravel()]
        if cls == "logical":
            a = a.astype(bool)
        a = np.asarray(a).T
        if a.dtype.names and set(a.dtype.names) >= {"real", "imag"}:
            a = a["real"] + 1j * a["imag"]
        a = np.squeeze(a)
        return a.item() if a.ndim == 0 else a

    with h5py.File(fn, "r") as f:
        return {k: conv(f, v) for k, v in f.items() if not k.startswith("#")}


def _to_mstruct(v):
    if isinstance(v, dict):
        return MStruct({k: _to_mstruct(x) for k, x in v.items()})
    return v


def warning(*args):
    if args and args[0] in ("off", "on"):
        return
    warnings.warn(sprintf(*args) if args else "warning", stacklevel=2)


def error(*args):
    raise RuntimeError(sprintf(*args) if args else "error")


_TIC = {"t": 0.0}


def tic():
    import time
    _TIC["t"] = time.perf_counter()


def toc():
    import time
    return time.perf_counter() - _TIC["t"]


def _noop(*args, **kw):
    return None


clc = close = figure = hold = format = _noop


def clear(*names):
    """``clear`` is translated to ``del``; calling it directly is a no-op."""
    return None


def squeeze(x):
    x = np.squeeze(np.asarray(x))
    return x


def fileparts(p, nargout=1):
    """``[d, name, ext] = fileparts(p)``; with nargout=1 returns only the folder (MATLAB)."""
    d, f = os.path.split(str(p))
    name, ext = os.path.splitext(f)
    return d if nargout == 1 else (d, name, ext)[:nargout]


def isequal(a, *others):
    try:
        return _b.all(np.array_equal(np.asarray(a), np.asarray(o)) for o in others)
    except Exception:
        return _b.all(a == o for o in others)


def arrayfun(f, *arrays, **kw):
    """``arrayfun(f, x, 'UniformOutput', false)`` -> list; uniform output -> numpy array."""
    args = [a for a in arrays if not (isinstance(a, str) and a == "UniformOutput")]
    uniform = True
    if len(arrays) >= 2 and isinstance(arrays[-2], str) and arrays[-2] == "UniformOutput":
        uniform = bool(arrays[-1])
        args = list(arrays[:-2])
    out = [f(*xs) for xs in zip(*[np.atleast_1d(a).ravel(order="F") for a in args])]
    return np.array(out) if uniform else out


def num2cell(x):
    return list(np.atleast_1d(x).ravel(order="F"))


def blkdiag(*mats):
    from scipy.linalg import block_diag
    return block_diag(*[np.atleast_2d(m) for m in mats])


def chol(a, kind="upper"):
    L = np.linalg.cholesky(np.asarray(a, float))
    return L if str(kind).lower() == "lower" else L.T


def readBEMIOH5(filename, number, meanDrift=0):
    """MATLAB ``readBEMIOH5`` (see :func:`wecsim.bemio.h5io.read_bemio_h5`)."""
    from ..bemio.h5io import read_bemio_h5
    return read_bemio_h5(filename, int(number), int(meanDrift))


kron, expm_ = np.kron, None
pinv, trace, rank = np.linalg.pinv, np.trace, np.linalg.matrix_rank
isnan, isinf, cumprod = np.isnan, np.isinf, np.cumprod
polyfit, polyval, roots, conv = np.polyfit, np.polyval, np.roots, np.convolve
median = np.median


def expm(a):
    from scipy.linalg import expm as _expm
    return _expm(a)


def nnz(x):
    return int(np.count_nonzero(x))


def std(x, w=0):
    return np.std(x, ddof=0 if w else 1)


def var(x, w=0):
    return np.var(x, ddof=0 if w else 1)


def strrep(s, a, b):
    return s.replace(a, b)


def strsplit(s, d=" "):
    return s.split(d)


def strjoin(c, d=" "):
    return d.join(c)


def contains(s, p):
    return p in s


def startsWith(s, p):
    return s.startswith(p)


def endsWith(s, p):
    return s.endswith(p)


def regexprep(s, pat, rep):
    import re
    return re.sub(pat, rep.replace("$", "\\"), s)


def int2str(x):
    return num2str(np.round(x))


def mat2str(x):
    a = np.atleast_2d(x)
    rows = [" ".join(num2str(v) for v in r) for r in a]
    return "[" + ";".join(rows) + "]" if a.size != 1 else num2str(a.item())


def isfile(p):
    return os.path.isfile(p)


def isfolder(p):
    return os.path.isdir(p)


def ss(A, B, C, D, Ts=0):
    """Control-toolbox ``ss`` -> MStruct(A, B, C, D, Ts)."""
    B = np.asarray(B, float)
    B = B.reshape(-1, 1) if B.ndim < 2 else B  # 1-D vectors are MATLAB column vectors here
    return MStruct(A=np.atleast_2d(A), B=B, C=np.atleast_2d(C), D=np.atleast_2d(D), Ts=Ts)


def tf(num, den=None, Ts=0.0):
    """Control-toolbox ``tf`` (see :mod:`wecsim.lti`)."""
    from ..lti import tf as _tf
    return _tf(num, den, Ts)


def c2d(sys, dt, method="zoh"):
    """Control-toolbox ``c2d`` for state-space systems (scipy.signal.cont2discrete)."""
    from scipy.signal import cont2discrete
    Ad, Bd, Cd, Dd, _ = cont2discrete((sys["A"], sys["B"], sys["C"], sys["D"]), float(dt),
                                      method=str(method))
    return MStruct(A=Ad, B=Bd, C=Cd, D=Dd, Ts=float(dt))


def setdiff(a, b):
    return np.setdiff1d(np.asarray(a).ravel(), np.asarray(b).ravel())


def intersect(a, b):
    return np.intersect1d(np.asarray(a).ravel(), np.asarray(b).ravel())


def union(a, b):
    return np.union1d(np.asarray(a).ravel(), np.asarray(b).ravel())


def ismember(a, b):
    return np.isin(a, b)


def _plot_noop(*args, **kw):
    """Plotting commands are skipped in translated scripts."""
    return None


plot = xlabel = ylabel = zlabel = title = legend = xlim = ylim = zlim = grid = subplot = \
    axis = semilogx = semilogy = loglog = colorbar = sgtitle = savefig = saveas = _plot_noop


def run(script, namespace=None):
    """MATLAB ``run(script)``: translate the .m file and execute it in ``namespace`` (the
    caller's workspace; translated code passes ``globals()``) with cwd = the script's folder."""
    from pathlib import Path
    from .matlab_input import translate
    p = Path(str(script))
    if p.suffix != ".m":
        p = p.with_suffix(".m")
    p = p.resolve()
    import sys
    me = sys.modules[__name__]
    user_ns = {k: v for k, v in (namespace or {}).items()
               if not k.startswith("__") and not (callable(v) and getattr(v, "__module__", "").startswith("wecsim"))
               and type(v).__name__ != "module" and getattr(me, k, object()) is not v}
    tr = translate(p, search_dirs=[p.parent, Path.cwd()], namespace=user_ns)
    ns = namespace if namespace is not None else {}
    old = os.getcwd()
    try:
        os.chdir(p.parent)
        exec(compile(tr.code, str(p) + ".py", "exec"), ns)
    finally:
        os.chdir(old)
    return ns


def eig(a, b=None, nargout=1):
    """``e = eig(A)`` / ``[V, D] = eig(A)``."""
    if b is not None:
        from scipy.linalg import eig as _eig
        w, v = _eig(a, b)
    else:
        w, v = np.linalg.eig(np.asarray(a))
    if nargout >= 2:
        return v, np.diag(w)
    return w.reshape(-1, 1) if w.size > 1 else w


def svd(a, nargout=1):
    u, sv, vh = np.linalg.svd(np.asarray(a))
    return sv.reshape(-1, 1) if nargout == 1 else (u, np.diag(sv), vh.T)


def ssdata(sys, nargout=4):
    """Control-toolbox ``[A, B, C, D] = ssdata(sys)``."""
    return (sys["A"], sys["B"], sys["C"], sys["D"])[:nargout]


def deal(*args):
    return args if len(args) > 1 else args[0]


def cellfun(f, c, *args, **kw):
    return [f(x) for x in c]


# convenience for namespaces
ns = SimpleNamespace
