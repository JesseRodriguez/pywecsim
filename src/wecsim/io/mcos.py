"""Minimal reader for MATLAB class objects (MCOS) stored in v5 .mat files.

``scipy.io.loadmat`` returns a ``MatlabOpaque`` placeholder for variables that are instances of a
MATLAB ``classdef`` (e.g. WEC-Sim's ``responseClass`` ``output`` saved in the WEC-Sim_Applications
regression files such as ``MOST/tests/turbulent/turbulent_org.mat``).  The property values live in
the file's hidden ``__function_workspace__`` "subsystem" (a nested MAT stream holding a
``FileWrapper__`` cell array).  This module decodes that subsystem (format version 4):

* cell 0 is a uint8 metadata blob: ``uint32 version, nNames, regionOffsets[8]``, then the
  null-terminated name table, then regions: class table ``(pkgIdx, nameIdx, 0, 0)``, object table
  ``(classId, 0, 0, type1Id, type2Id, depId)``, and per-object property lists
  ``nProps, (nameIdx, flag, value)*`` padded to 8 bytes (flag 1: value indexes cell ``value+2``;
  flag 0: value is a name index; flag 2: literal).
* cells 2.. hold the property values.

Only what is needed to read WEC-Sim outputs is implemented (properties of the top-level objects;
nested objects are returned as their raw metadata).
"""
from __future__ import annotations

import io
from pathlib import Path

import numpy as np

__all__ = ["load_mcos_objects", "load_response_mat", "opaque_metadata"]


def opaque_metadata(mcos):
    """Object-metadata cell array of a scipy ``MatlabOpaque`` (the FileWrapper__ ``MCOS`` value).

    Its field names changed between SciPy releases (1.17: ``s0, s1, s2, arr``; 1.18:
    ``_TypeSystem, _Class, _ObjectMetadata``); the metadata is always the last field.
    """
    e = mcos[0]
    names = getattr(e, "dtype", None) and e.dtype.names
    return e[names[-1]] if names else e[-1]


def _subsystem_filewrapper(path):
    import scipy.io as sio
    from scipy.io.matlab._mio5 import MatFile5Reader

    d = sio.loadmat(str(path))
    ws = d["__function_workspace__"].tobytes()
    hdr = b"MATLAB 5.0 MAT-file".ljust(116, b" ") + b"\x00" * 8 + ws[0:4]
    r = MatFile5Reader(io.BytesIO(hdr + ws[8:]), struct_as_record=True, squeeze_me=False)
    r.initialize_read()
    r.mat_stream.seek(128)
    h, _ = r.read_var_header()
    v = r.read_var_array(h)
    return d, opaque_metadata(v[0, 0]["MCOS"])


def _to_py(v):
    """numpy struct/cell arrays -> dict / list of dict, squeezing MATLAB 1x1 wrappers."""
    if isinstance(v, np.ndarray):
        if v.dtype.names:
            items = [{k: _to_py(e[k]) for k in v.dtype.names} for e in v.ravel(order="F")]
            return items[0] if len(items) == 1 else items
        if v.dtype == object:
            items = [_to_py(e) for e in v.ravel(order="F")]
            return items[0] if len(items) == 1 else items
        if v.dtype.kind in "US":
            return "".join(np.atleast_1d(v).astype(str).ravel())
        if v.size == 1:
            return v.reshape(()).item()
        if v.ndim == 2 and 1 in v.shape:
            return v.ravel()
        return v
    return v


def load_mcos_objects(path) -> list[dict]:
    """Return ``[{'class': name, 'props': {name: value}}, ...]`` for every MCOS object in ``path``."""
    _, fw = _subsystem_filewrapper(path)
    meta = fw[0, 0].ravel().tobytes()
    hdr = np.frombuffer(meta[:40], "<u4")
    version, n_names, off = int(hdr[0]), int(hdr[1]), [int(x) for x in hdr[2:10]]
    if version not in (2, 3, 4):
        raise ValueError(f"unsupported MCOS version {version}")
    names = [s.decode() for s in meta[40:off[0]].split(b"\0")[:n_names]]

    def u32(a, b):
        return np.frombuffer(meta[a:b], "<u4").astype(int)

    cls = u32(off[0], off[1]).reshape(-1, 4)
    objs = u32(off[2], off[3]).reshape(-1, 6)

    def prop_blocks(a, b):
        w = u32(a, b)
        blocks, i = [], 0
        while i < len(w):
            n = w[i]
            trip = w[i + 1:i + 1 + 3 * n].reshape(-1, 3)
            blocks.append(trip)
            i += 1 + 3 * n
            if i % 2:
                i += 1
        return blocks

    t1 = prop_blocks(off[1], off[2])
    t2 = prop_blocks(off[3], off[4])
    out = []
    for o in objs[1:]:
        cid, _, _, id1, id2, _ = o
        pkg, nm = cls[cid, 0], cls[cid, 1]
        cname = (names[pkg - 1] + "." if pkg else "") + names[nm - 1]
        trip = t2[id2] if id2 else t1[id1]
        props = {}
        for name_i, flag, val in trip:
            if flag == 1:
                props[names[name_i - 1]] = _to_py(fw[val + 2, 0])
            elif flag == 0:
                props[names[name_i - 1]] = names[val - 1] if val else ""
            else:
                props[names[name_i - 1]] = bool(val)
        out.append({"class": cname, "props": props})
    return out


def load_response_mat(path) -> dict:
    """Properties of the (first) ``responseClass`` object stored in a WEC-Sim ``*_org.mat``."""
    for o in load_mcos_objects(Path(path)):
        if o["class"].endswith("responseClass"):
            return o["props"]
    raise ValueError(f"no responseClass object in {path}")
