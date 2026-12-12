"""Internal helpers that emulate the MATLAB behaviour BEMIO relies on.

Nothing in here is BEMIO-specific; these are small, carefully-documented emulations of
MATLAB built-ins (``textscan``, ``str2num``, ``linspace``, ``trapz``, ``interp1``,
``wrapToPi``, growing indexed assignment, ...) so that the readers/IRF code can be written
line-for-line against the ``.m`` sources.
"""
from __future__ import annotations

import os
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterable

import numpy as np

__all__ = [
    "Struct", "read_raw_lines", "textscan_floats", "str2num", "matlab_linspace", "matlab_trapz",
    "interp1_linear", "wrap_to_pi", "massign", "find_file_ci", "isempty",
]


# ----------------------------------------------------------------------------------------------
# MATLAB-struct-like container
# ----------------------------------------------------------------------------------------------
class Struct(SimpleNamespace):
    """Attribute-access container mirroring a MATLAB ``struct``.

    Supports ``s.field``, ``s["field"]``, ``"field" in s`` (== ``isfield``), ``s.get()``,
    ``s.keys()`` and recursive conversion to/from plain ``dict`` (``to_dict``/``from_dict``).
    """

    def __getitem__(self, key: str) -> Any:
        return getattr(self, key)

    def __setitem__(self, key: str, value: Any) -> None:
        setattr(self, key, value)

    def __contains__(self, key: object) -> bool:
        return isinstance(key, str) and key in self.__dict__

    def get(self, key: str, default: Any = None) -> Any:
        return self.__dict__.get(key, default)

    def keys(self):
        return self.__dict__.keys()

    def items(self):
        return self.__dict__.items()

    def to_dict(self) -> dict:
        def conv(v):
            if isinstance(v, Struct):
                return v.to_dict()
            if isinstance(v, list):
                return [conv(x) for x in v]
            return v
        return {k: conv(v) for k, v in self.__dict__.items()}

    @classmethod
    def from_dict(cls, d: dict) -> "Struct":
        def conv(v):
            if isinstance(v, dict):
                return cls.from_dict(v)
            if isinstance(v, list):
                return [conv(x) for x in v]
            return v
        return cls(**{k: conv(v) for k, v in d.items()})


# ----------------------------------------------------------------------------------------------
# Text parsing (textscan / str2num emulation)
# ----------------------------------------------------------------------------------------------
def read_raw_lines(path: str | os.PathLike) -> list[str]:
    """Emulate ``raw = textscan(fid,'%[^\\n\\r]'); raw = raw{:}``.

    textscan skips leading white space (``' \\b\\t'``) before each field and never returns
    empty fields, so blank / all-white-space lines are dropped and every line is left-stripped.
    Trailing white space is preserved (MATLAB keeps it), which matters for code that indexes
    from the end of a line (readAQWA).
    """
    with open(path, "r", encoding="latin-1") as fh:
        text = fh.read()
    out = []
    for ln in re.split(r"[\n\r]+", text):
        s = ln.lstrip(" \t\b")
        if s:
            out.append(s)
    return out


_NUM_RE = re.compile(
    r"[ \t\b]*([-+]?(?:(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?|[Ii]nf(?![A-Za-z])|NaN(?![A-Za-z])))"
)


def textscan_floats(s: str) -> np.ndarray:
    """Emulate ``tmp = textscan(s,'%f'); tmp{1}`` – read numbers until the first non-number.

    Like textscan, adjacent numbers without separating white space (``1.0-2.0``) are read as
    two numbers.
    """
    vals = []
    pos = 0
    n = len(s)
    while pos < n:
        m = _NUM_RE.match(s, pos)
        if not m:
            break
        tok = m.group(1)
        vals.append(float(tok))
        pos = m.end()
        # a number must be followed by white space, end of string, or another sign/number
        if pos < n and not (s[pos] in " \t\b+-" or s[pos].isdigit()):
            # e.g. "12abc": textscan reads 12 then stops at the literal
            break
    return np.asarray(vals, dtype=float)


def str2num(s: str) -> np.ndarray:
    """Emulate MATLAB ``str2num`` for lines of white-space separated numbers.

    Returns an empty array whenever the line is not purely numeric (MATLAB's ``eval`` would
    error out and ``str2num`` returns ``[]``).
    """
    toks = s.replace(",", " ").split()
    if not toks:
        return np.zeros(0)
    try:
        return np.asarray([float(t) for t in toks], dtype=float)
    except ValueError:
        return np.zeros(0)


def isempty(x: Any) -> bool:
    if x is None:
        return True
    if isinstance(x, (str, list, tuple)):
        return len(x) == 0
    return np.size(x) == 0


def find_file_ci(directory: str | os.PathLike, name: str) -> Path | None:
    """Return ``directory/name`` matching case-insensitively (MATLAB on Windows/macOS is)."""
    d = Path(directory)
    p = d / name
    if p.exists():
        return p
    if not d.is_dir():
        return None
    low = name.lower()
    for q in sorted(d.iterdir()):
        if q.name.lower() == low:
            return q
    return None


# ----------------------------------------------------------------------------------------------
# Numerics
# ----------------------------------------------------------------------------------------------
def matlab_linspace(d1: float, d2: float, n: int) -> np.ndarray:
    """MATLAB ``linspace`` (``d1 + (0:n1).*(d2-d1)./n1`` with exact end points; symmetric
    intervals ``[-a, a]`` use ``(-n1:2:n1).*(a./n1)``). Verified bit-for-bit against the IRF time
    and frequency vectors stored in rm3.h5 / oswec.h5."""
    n = int(np.floor(n))
    if n < 1:
        return np.zeros(0)
    n1 = n - 1
    if n1 == 0:
        return np.array([float(d2)])
    k = np.arange(n1 + 1, dtype=float)
    d1 = float(d1)
    d2 = float(d2)
    c = (d2 - d1) * (n1 - 1)
    if np.isinf(c):
        if np.isinf(d2 - d1):
            y = d1 + (d2 / n1) * k - (d1 / n1) * k
        else:
            y = d1 + k * ((d2 - d1) / n1)
    elif d1 == -d2 and d1 != d2:
        # symmetric interval: MATLAB returns an exactly symmetric vector (-n1:2:n1).*(d2./n1)
        y = np.arange(-n1, n1 + 1, 2, dtype=float) * (d2 / n1)
    else:
        y = d1 + k * (d2 - d1) / n1
    if d1 == d2:
        y[:] = d1
    else:
        y[0] = d1
        y[-1] = d2
    return y


def matlab_trapz(x: np.ndarray, y: np.ndarray, axis: int = -1) -> np.ndarray:
    """MATLAB ``trapz(x, y, dim)``: ``diff(x).' * (y(1:end-1,:) + y(2:end,:))/2``."""
    x = np.asarray(x, dtype=float)
    y = np.moveaxis(np.asarray(y, dtype=float), axis, -1)
    dx = np.diff(x)
    return ((y[..., :-1] + y[..., 1:]) @ dx) / 2.0


def interp1_linear(x: np.ndarray, y: np.ndarray, xi: np.ndarray) -> np.ndarray:
    """MATLAB ``interp1(x, y, xi)`` (linear, NaN outside ``[min(x), max(x)]``).

    ``y`` may have leading batch dimensions; interpolation is along the last axis.
    """
    x = np.asarray(x, dtype=float).ravel()
    y = np.asarray(y, dtype=float)
    xi = np.asarray(xi, dtype=float)
    order = np.argsort(x, kind="stable")
    if np.any(order != np.arange(x.size)):
        x = x[order]
        y = y[..., order]
    idx = np.searchsorted(x, xi, side="right") - 1
    idx = np.clip(idx, 0, x.size - 2)
    x0 = x[idx]
    x1 = x[idx + 1]
    y0 = y[..., idx]
    y1 = y[..., idx + 1]
    s = (xi - x0) / (x1 - x0)
    out = y0 + s * (y1 - y0)
    # exact node hits return the node value (as MATLAB does)
    out = np.where(xi == x1, y1, out)
    out = np.where(xi == x0, y0, out)
    bad = (xi < x[0]) | (xi > x[-1]) | np.isnan(xi)
    if np.any(bad):
        out = np.where(bad, np.nan, out)
    return out


def wrap_to_2pi(lam):
    lam = np.asarray(lam, dtype=float).copy()
    positive = lam > 0
    lam = np.mod(lam, 2 * np.pi)
    lam[(lam == 0) & positive] = 2 * np.pi
    return lam


def wrap_to_pi(lam):
    """MATLAB Mapping-Toolbox ``wrapToPi``."""
    lam = np.array(lam, dtype=float, copy=True)
    scalar = lam.ndim == 0
    lam = np.atleast_1d(lam)
    q = (lam < -np.pi) | (np.pi < lam)
    lam[q] = wrap_to_2pi(lam[q] + np.pi) - np.pi
    return lam[0] if scalar else lam


def massign(arr: np.ndarray | None, idx: tuple, value, fill: float = 0.0) -> np.ndarray:
    """MATLAB-style indexed assignment ``arr(idx) = value`` that grows ``arr`` as needed.

    ``idx`` is a tuple of 0-based ``int`` or ``slice(start, stop)`` (explicit ``stop``) objects.
    New elements are zero-filled exactly like MATLAB.
    """
    need = []
    for ix in idx:
        if isinstance(ix, slice):
            need.append(int(ix.stop))
        else:
            need.append(int(ix) + 1)
    if arr is None:
        arr = np.full(need, fill, dtype=float)
    else:
        arr = np.asarray(arr)
        if arr.ndim < len(need):
            arr = arr.reshape(arr.shape + (1,) * (len(need) - arr.ndim))
        new_shape = tuple(max(a, b) for a, b in zip(arr.shape, need)) + arr.shape[len(need):]
        if new_shape != arr.shape:
            big = np.full(new_shape, fill, dtype=arr.dtype)
            big[tuple(slice(0, s) for s in arr.shape)] = arr
            arr = big
    arr[idx] = value
    return arr


def as_row(x: Iterable | float | None) -> np.ndarray:
    return np.atleast_1d(np.asarray(x, dtype=float)).ravel()
