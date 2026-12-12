"""Minimal STL reader (ASCII + binary) returning shared vertices and faces (like MATLAB stlread)."""
from __future__ import annotations

import struct

import numpy as np


def _read_raw(path):
    with open(path, "rb") as f:
        data = f.read()
    if len(data) >= 84:
        n = struct.unpack("<I", data[80:84])[0]
        if 84 + 50 * n == len(data):
            rec = np.frombuffer(data, dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]),
                                count=n, offset=84)
            return rec["v"].astype(float)
    txt = data.decode("ascii", errors="ignore")
    verts = [list(map(float, line.split()[1:4])) for line in txt.splitlines()
             if line.strip().startswith("vertex")]
    return np.asarray(verts, float).reshape(-1, 3, 3)


def read_stl(path):
    """Return (vertices (Nv,3), faces (Nf,3) int, 0-based)."""
    tri = _read_raw(path)
    flat = tri.reshape(-1, 3)
    V, inv = np.unique(np.round(flat, 10), axis=0, return_inverse=True)
    F = inv.reshape(-1, 3)
    return V, F
