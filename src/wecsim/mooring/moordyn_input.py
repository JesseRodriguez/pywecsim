"""Build and patch MoorDyn (v2, MoorDyn-C) input files from Python.

pywecsim drives MoorDyn through its input file. This module lets users set, from Python, the
MoorDyn features that matter for seabed interaction and cable bending (ProteusDS-like cable
capabilities) without editing the file by hand:

* seabed contact: ``kBot`` [Pa/m] / ``cBot`` [Pa s/m] (normal stiffness/damping per unit
  diameter x node length), ``FrictionCoefficient`` (Coulomb mu), ``FricDamp`` (saturated-damping
  ramp coefficient) and ``StatDynFricScale`` (static/dynamic ratio), see MoorDyn ``Line.cpp``;
* bathymetry: ``SeafloorFile`` (rectangular grid, bilinear, see :class:`wecsim.core.seabed.GridSeabed`);
* line bending stiffness ``EI`` [N m^2] (and any other line-type column).

Two entry points:

* :class:`MoorDynInput` -- parse an existing file, modify it (:meth:`~MoorDynInput.set_option`,
  :meth:`~MoorDynInput.set_line_type`, :meth:`~MoorDynInput.set_seabed`) and :meth:`~MoorDynInput.write`.
* :func:`build_moordyn_input` -- write a complete file from Python lists/dicts.

For a WEC-Sim style simulation set ``mooring.moorDynPatch`` (see :func:`apply_moordyn_patch`): the
MoorDyn coupler then runs a patched copy ``<root>_pywecsim<ext>`` of ``moorDynInputFile`` written
next to the original (MoorDyn outputs follow that file name).
"""
from __future__ import annotations

import os
import re

import numpy as np

#: MoorDyn v2 line-type columns (``readLineProps``: the first 10 entries are positional)
LINE_TYPE_COLUMNS = ("name", "diam", "mass", "EA", "BA", "EI", "Cd", "Ca", "CdAx", "CaAx")
_COL_ALIASES = {
    "name": "name", "typename": "name", "linetype": "name",
    "diam": "diam", "d": "diam", "diameter": "diam",
    "mass": "mass", "massden": "mass", "mass/m": "mass", "w": "mass",
    "ea": "EA", "ba": "BA", "ba/-zeta": "BA", "zeta": "BA", "ei": "EI",
    "cd": "Cd", "cdn": "Cd", "ca": "Ca", "can": "Ca", "cdax": "CdAx", "cdt": "CdAx", "caax": "CaAx", "cat": "CaAx",
    "cl": "Cl", "df": "dF", "cf": "cF",
}

#: Python-friendly names for the seabed-related MoorDyn solver options
SEABED_OPTION_NAMES = {
    "kbot": "kBot", "cbot": "cBot", "mu": "FrictionCoefficient", "friction": "FrictionCoefficient",
    "fric_damp": "FricDamp", "stat_dyn_fric_scale": "StatDynFricScale", "depth": "WtrDpth",
    "seafloor": "SeafloorFile",
}

_SEC_LINETYPES = ("LINE DICTIONARY", "LINE TYPES")
_SEC_OPTIONS = ("OPTIONS",)


def _fmt(v):
    if isinstance(v, str):
        return v
    if isinstance(v, (bool, np.bool_)):
        return "1" if v else "0"
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    return f"{float(v):.10g}"


def _col(key):
    k = _COL_ALIASES.get(str(key).lower())
    if k is None:
        raise KeyError(f"unknown MoorDyn line-type column {key!r} (known: {LINE_TYPE_COLUMNS})")
    return k


def _check_path(p):
    p = os.path.abspath(os.fspath(p))
    if re.search(r"\s", p):
        raise ValueError(f"MoorDyn cannot read paths with whitespace: {p!r}")
    return p


class MoorDynInput:
    """Line-preserving editor for a MoorDyn v2 input file."""

    def __init__(self, text: str, path: str | None = None):
        self.lines = text.splitlines()
        self.path = path

    @classmethod
    def read(cls, path):
        with open(path, encoding="latin-1") as f:
            return cls(f.read(), os.path.abspath(path))

    # ---- sections ------------------------------------------------------------------------
    def _is_header(self, i):
        return self.lines[i].lstrip().startswith("--")

    def _section(self, keys):
        """(first data line index, end index) of the first section whose header contains a key.
        Data lines skip the column-name and units rows (as MoorDyn does for tables)."""
        for i, ln in enumerate(self.lines):
            if self._is_header(i) and any(k in ln.upper() for k in keys):
                j = i + 1
                while j < len(self.lines) and not self._is_header(j):
                    j += 1
                return i + 1, j
        return None

    # ---- options -------------------------------------------------------------------------
    def options(self) -> dict:
        """Solver options ``{name: value-string}`` (names as written in the file)."""
        sec = self._section(_SEC_OPTIONS)
        out = {}
        if sec is None:
            return out
        for ln in self.lines[sec[0]:sec[1]]:
            e = ln.split()
            if len(e) >= 2:
                out[e[1]] = e[0]
        return out

    def get_option(self, name, default=None):
        for k, v in self.options().items():
            if k.lower() == name.lower():
                return v
        return default

    def set_option(self, name, value, comment=""):
        """Set (replace or append) solver option ``name``; ``value=None`` removes it."""
        sec = self._section(_SEC_OPTIONS)
        if sec is None:
            raise ValueError("MoorDyn input has no OPTIONS section")
        new = None if value is None else f"{_fmt(value):<13s} {name}" + (f"   {comment}" if comment else "")
        for i in range(sec[0], sec[1]):
            e = self.lines[i].split()
            if len(e) >= 2 and e[1].lower() == name.lower():
                if new is None:
                    del self.lines[i]
                else:
                    self.lines[i] = new
                return self
        if new is not None:
            j = sec[1]
            while j > sec[0] and not self.lines[j - 1].strip():
                j -= 1
            self.lines.insert(j, new)
        return self

    def set_seabed(self, kbot=None, cbot=None, mu=None, fric_damp=None, stat_dyn_fric_scale=None,
                   seafloor=None, depth=None, seafloor_path=None):
        """Seabed contact/friction/bathymetry options (``None`` = leave unchanged).

        ``seafloor`` is a MoorDyn seafloor file path or a :class:`~wecsim.core.seabed.GridSeabed`
        (written to ``seafloor_path``, default ``<input root>_seafloor.txt``). MoorDyn opens the
        file relative to the process working directory, so the absolute path is written.
        """
        vals = {"kBot": kbot, "cBot": cbot, "FrictionCoefficient": mu, "FricDamp": fric_damp,
                "StatDynFricScale": stat_dyn_fric_scale, "WtrDpth": depth}
        for k, v in vals.items():
            if v is not None:
                self.set_option(k, v)
        if seafloor is not None:
            if hasattr(seafloor, "to_moordyn"):
                if seafloor_path is None:
                    if self.path is None:
                        raise ValueError("set_seabed: give seafloor_path for a GridSeabed")
                    seafloor_path = os.path.splitext(self.path)[0] + "_seafloor.txt"
                seafloor.to_moordyn(seafloor_path)
                seafloor = seafloor_path
            self.set_option("SeafloorFile", _check_path(seafloor))
        return self

    # ---- line types ----------------------------------------------------------------------
    def line_types(self) -> dict:
        """``{name: {column: value-string}}`` of the LINE TYPES table."""
        out = {}
        for i in self._line_type_rows():
            e = self.lines[i].split()
            out[e[0]] = dict(zip(LINE_TYPE_COLUMNS[1:], e[1:10]))
        return out

    def _line_type_rows(self):
        sec = self._section(_SEC_LINETYPES)
        if sec is None:
            return []
        rows = []
        for i in range(sec[0], sec[1]):
            e = self.lines[i].split()
            if len(e) >= 10 and not e[0].startswith("(") and e[1] not in ("Diam", "(m)"):
                try:
                    float(e[1])
                except ValueError:
                    continue
                rows.append(i)
        return rows

    def set_line_type(self, name, **cols):
        """Change columns of line type ``name`` (e.g. ``EI=1e4``, ``Cd=1.2``; see
        :data:`LINE_TYPE_COLUMNS`). Values may be strings (e.g. a nonlinear-EI table file)."""
        for i in self._line_type_rows():
            e = self.lines[i].split()
            if e[0] == name:
                for k, v in cols.items():
                    c = _col(k)
                    if c in ("Cl", "dF", "cF"):
                        raise KeyError("VIV columns (Cl, dF, cF) are not supported by set_line_type")
                    e[LINE_TYPE_COLUMNS.index(c)] = _fmt(v)
                self.lines[i] = "  ".join(e)
                return self
        raise KeyError(f"line type {name!r} not found (have {list(self.line_types())})")

    def set_bending_stiffness(self, EI, names=None):
        """Set ``EI`` for line types ``names`` (default: all)."""
        for n in (names or list(self.line_types())):
            self.set_line_type(n, EI=EI)
        return self

    # ---- output --------------------------------------------------------------------------
    def text(self):
        return "\n".join(self.lines) + "\n"

    def write(self, path):
        path = os.path.abspath(path)
        with open(path, "w", encoding="latin-1") as f:
            f.write(self.text())
        self.path = path
        return path


# ------------------------------------------------------------------------------------------
# builder
# ------------------------------------------------------------------------------------------
def build_moordyn_input(line_types, points, lines, options=None, rod_types=None, rods=None,
                        outputs=None, title="MoorDyn input file written by pywecsim"):
    """Assemble a MoorDyn v2 input file.

    ``line_types``: list of dicts with keys ``name, diam, mass, EA`` and optional ``BA`` (default
    -1 i.e. critical damping), ``EI`` (0), ``Cd`` (1.2), ``Ca`` (1), ``CdAx`` (0.05), ``CaAx`` (0).
    ``points``: dicts ``id, attachment ('Fixed'|'Free'|'Coupled'|'Body<n>'), x, y, z`` and optional
    ``mass, volume, CdA, Ca``. ``lines``: dicts ``id, type, a, b, length, nseg`` and optional
    ``outputs`` (e.g. ``'pt'``). ``rod_types`` (``name, diam, mass, Cd, Ca, CdEnd, CaEnd``) /
    ``rods`` (``id, type, attachment, xa..zb, nseg``) are optional. ``options``: ``{name: value}``
    in insertion order. Returns a :class:`MoorDynInput` (call ``.write(path)``).
    """
    L = ["--------------------- MoorDyn Input File ------------------------------------", title,
         "----------------------- LINE TYPES ------------------------------------------",
         "TypeName   Diam    Mass/m     EA         BA/-zeta    EI         Cd     Ca     CdAx    CaAx",
         "(name)     (m)     (kg/m)     (N)        (N-s/-)     (N-m^2)    (-)    (-)    (-)     (-)"]
    dflt = {"BA": -1.0, "EI": 0.0, "Cd": 1.2, "Ca": 1.0, "CdAx": 0.05, "CaAx": 0.0}
    for lt in line_types:
        d = {_col(k): v for k, v in lt.items()}
        L.append("  ".join(_fmt(d.get(c, dflt.get(c))) for c in LINE_TYPE_COLUMNS))
    if rod_types:
        L += ["---------------------- ROD TYPES ------------------------------------",
              "TypeName      Diam     Mass/m    Cd     Ca      CdEnd    CaEnd",
              "(name)        (m)      (kg/m)    (-)    (-)     (-)      (-)"]
        for rt in rod_types:
            L.append("  ".join(_fmt(rt.get(k, 0.0)) for k in ("name", "diam", "mass", "Cd", "Ca", "CdEnd", "CaEnd")))
    if rods:
        L += ["---------------------- RODS ----------------------------------------",
              "ID   RodType   Attachment  Xa    Ya    Za    Xb    Yb    Zb   NumSegs  RodOutputs",
              "(#)  (name)     (#/key)    (m)   (m)   (m)   (m)   (m)   (m)  (-)       (-)"]
        for r in rods:
            L.append("  ".join(_fmt(r[k]) for k in ("id", "type", "attachment", "xa", "ya", "za", "xb", "yb", "zb", "nseg"))
                     + "  " + r.get("outputs", "-"))
    L += ["---------------------- POINTS --------------------------------",
          "ID    Attachment  X       Y       Z       Mass   Volume  CdA    Ca",
          "(#)   (-)         (m)     (m)     (m)     (kg)   (m^3)   (m^2)  (-)"]
    for p in points:
        L.append("  ".join(_fmt(p.get(k, 0.0)) for k in ("id", "attachment", "x", "y", "z", "mass", "volume", "CdA", "Ca")))
    L += ["---------------------- LINES ----------------------------------------",
          "ID   LineType   AttachA  AttachB  UnstrLen  NumSegs  LineOutputs",
          "(#)   (name)     (#)      (#)       (m)       (-)     (-)"]
    for ln in lines:
        L.append("  ".join(_fmt(ln[k]) for k in ("id", "type", "a", "b", "length", "nseg")) + "  " + ln.get("outputs", "-"))
    L.append("---------------------- OPTIONS -----------------------------------------")
    for k, v in (options or {}).items():
        L.append(f"{_fmt(v):<13s} {k}")
    if outputs:
        L.append("------------------------- OUTPUTS --------------------------------------")
        L += list(outputs)
    L.append("------------------------- need this line --------------------------------------")
    return MoorDynInput("\n".join(L))


# ------------------------------------------------------------------------------------------
# mooringClass integration
# ------------------------------------------------------------------------------------------
def apply_moordyn_patch(input_file, patch, out_file=None):
    """Write a patched copy of ``input_file`` and return its path.

    ``patch`` (``mooring.moorDynPatch``) is a dict with any of:

    * ``'options'``: ``{MoorDynOptionName: value}`` (``None`` removes an option);
    * ``'seabed'``: kwargs of :meth:`MoorDynInput.set_seabed` (``kbot, cbot, mu, fric_damp,
      stat_dyn_fric_scale, seafloor, depth``);
    * ``'lineTypes'``: ``{type_name: {column: value}}`` (e.g. ``{'Chain': {'EI': 2e4}}``);
    * ``'EI'``: bending stiffness applied to every line type.

    ``out_file`` defaults to ``<root>_pywecsim<ext>`` next to ``input_file`` (so relative
    ``ICfile`` paths and output locations stay consistent).
    """
    md = MoorDynInput.read(input_file)
    root, ext = os.path.splitext(md.path)
    if out_file is None:
        out_file = root + "_pywecsim" + ext
    unknown = set(patch) - {"options", "seabed", "lineTypes", "EI"}
    if unknown:
        raise KeyError(f"moorDynPatch: unknown keys {sorted(unknown)}")
    if patch.get("EI") is not None:
        md.set_bending_stiffness(patch["EI"])
    for name, cols in (patch.get("lineTypes") or {}).items():
        md.set_line_type(name, **cols)
    if patch.get("seabed"):
        kw = dict(patch["seabed"])
        kw.setdefault("seafloor_path", root + "_pywecsim_seafloor.txt")
        md.set_seabed(**kw)
    for k, v in (patch.get("options") or {}).items():
        md.set_option(k, v)
    return md.write(out_file)


def write_seafloor_file(path, x, y, z):
    """Write a MoorDyn-C seafloor file for the grid ``z[i, j]`` at ``(x[i], y[j])``."""
    from ..core.seabed import GridSeabed
    return GridSeabed(x, y, z).to_moordyn(path)


def read_seafloor_file(path):
    """Read a MoorDyn-C seafloor file into a :class:`~wecsim.core.seabed.GridSeabed`."""
    from ..core.seabed import GridSeabed
    return GridSeabed.from_moordyn(path)
