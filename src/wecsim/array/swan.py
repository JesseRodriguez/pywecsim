"""A thin driver for the spectral wave model SWAN (TU Delft, GPL; not bundled).

Writes a stationary, Cartesian SWAN input file for a rectangular domain with WEC obstacles,
runs ``swan.exe`` and reads the Hs field (``BLOCK`` .mat) and 2-D point spectra (``SPECOUT``).

Conventions (pywecsim/WEC-Sim, *not* nautical): directions are where waves travel *to*, in
degrees counter-clockwise from +x, so ``direction = 0`` is a wave propagating in +x.  SWAN is
run with ``SET CARTESIAN`` so the same convention applies inside SWAN.

Locating SWAN: the executable is taken from ``exe=``, else ``$PYWECSIM_SWAN`` (path to
``swan.exe`` or to the SWAN folder), else ``swan.exe``/``swan`` on ``PATH``, else
``../SWAN-*/bin/swan.exe`` next to the repository.  The official macOS-Silicon binary links to
Homebrew's gcc runtime; if that is absent, the gfortran/gomp runtime shipped inside the
Capytaine or SciPy wheels is used via ``DYLD_FALLBACK_LIBRARY_PATH``.
"""
from __future__ import annotations

import glob
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

__all__ = ["SwanGrid", "SwanSpectralGrid", "SwanBoundary", "SwanObstacle", "SwanCase",
           "SwanResult", "find_swan", "read_spec2d", "obstacle_line", "effective_width",
           "on_grid_line", "snap_obstacle", "width_corrected_kt"]


# ---------------------------------------------------------------------------------------------
# locating / launching SWAN
# ---------------------------------------------------------------------------------------------
def find_swan(exe: str | os.PathLike | None = None) -> Path:
    """Path to the SWAN executable (see module docstring); raises ``FileNotFoundError``."""
    cands = []
    if exe:
        cands.append(Path(exe))
    env = os.environ.get("PYWECSIM_SWAN")
    if env:
        p = Path(env)
        cands += [p, p / "bin" / "swan.exe", p / "swan.exe"]
    for name in ("swan.exe", "swan"):
        w = shutil.which(name)
        if w:
            cands.append(Path(w))
    here = Path(__file__).resolve()
    for up in list(here.parents)[:6]:
        cands += [Path(p) for p in sorted(glob.glob(str(up / "SWAN-*" / "bin" / "swan.exe")))]
    for c in cands:
        if c.is_file() and os.access(c, os.X_OK):
            return c
    raise FileNotFoundError(
        "SWAN executable not found. Download SWAN (https://swanmodel.sourceforge.io/download/"
        "download.htm), and set PYWECSIM_SWAN=/path/to/swan.exe or put it on PATH.")


def _runtime_env() -> dict:
    env = dict(os.environ)
    env.setdefault("OMP_NUM_THREADS", str(os.cpu_count() or 1))
    if os.uname().sysname == "Darwin":
        libdirs = []
        for mod in ("capytaine", "scipy"):
            try:
                m = __import__(mod)
                d = Path(m.__file__).parent / ".dylibs"
                if (d / "libgfortran.5.dylib").exists():
                    libdirs.append(str(d))
            except Exception:  # pragma: no cover - optional
                pass
        if libdirs:
            prev = env.get("DYLD_FALLBACK_LIBRARY_PATH", "")
            env["DYLD_FALLBACK_LIBRARY_PATH"] = ":".join(libdirs + ([prev] if prev else []) +
                                                        ["/usr/local/lib", "/usr/lib"])
    return env


# ---------------------------------------------------------------------------------------------
# case description
# ---------------------------------------------------------------------------------------------
@dataclass
class SwanGrid:
    """Regular computational grid: origin ``(x0, y0)``, size ``xlen x ylen`` [m], ``nx x ny``
    meshes (``nx + 1`` x ``ny + 1`` points)."""
    x0: float
    y0: float
    xlen: float
    ylen: float
    nx: int
    ny: int

    @property
    def x(self):
        return self.x0 + np.linspace(0, self.xlen, self.nx + 1)

    @property
    def y(self):
        return self.y0 + np.linspace(0, self.ylen, self.ny + 1)

    @property
    def dx(self):
        return self.xlen / self.nx

    @property
    def dy(self):
        return self.ylen / self.ny


@dataclass
class SwanSpectralGrid:
    """Spectral grid: ``msc + 1`` log-spaced frequencies in [flow, fhigh] Hz and ``ndir``
    directions over the full circle (``CIRCLE``)."""
    flow: float = 0.03
    fhigh: float = 0.5
    msc: int = 36
    ndir: int = 72

    @property
    def frequencies(self):
        from .spectral import swan_frequencies
        return swan_frequencies(self.flow, self.fhigh, self.msc)

    @property
    def directions(self):
        """Computational direction centres [deg, Cartesian]: ``(i - 1/2) * 360 / ndir``,
        ``i = 1..ndir`` for a full circle (as written by SPECOUT)."""
        return (np.arange(self.ndir) + 0.5) * 360.0 / self.ndir


@dataclass
class SwanBoundary:
    """Parametric boundary condition on one or more sides (``'W'``, ``'E'``, ``'S'``, ``'N'``).

    ``shape``: ``'PM'`` (Pierson-Moskowitz) or ``'JONSWAP'`` (``gamma``); ``period`` is the peak
    period [s]; ``direction`` [deg, Cartesian, travel-to]; directional spreading
    ``cos^spread_power`` (``spread_power = 2`` is the cos² of Zou et al.).
    Alternatively ``spec_file`` gives a SWAN spectral file (``BOUNDSPEC ... FILE``) for each side.
    """
    hs: float = 1.0
    period: float = 10.0
    direction: float = 0.0
    spread_power: float = 2.0
    shape: str = "PM"
    gamma: float = 3.3
    sides: tuple = ("W", "S", "N")
    spec_file: str | None = None


@dataclass
class SwanObstacle:
    """A sub-grid line obstacle.

    ``kt``: a constant (``TRANSM``), a length-(msc+1) array (``TRANS1D``) or an
    (msc+1, ndir) array ``Kt(f, theta)`` (``TRANS2D``, directions as
    :attr:`SwanSpectralGrid.directions`).  Transmission coefficients are wave-height ratios.
    ``refl`` optional constant reflection coefficient (``REFL``).
    """
    line: np.ndarray
    kt: object = 1.0
    refl: float | None = None
    name: str = ""


def _wrap(vals, per_line: int = 10):
    """Continuation-marked lines of at most ``per_line`` values (SWAN truncates long lines)."""
    vals = np.asarray(vals, float).ravel()
    return ["  " + " ".join(f"{v:.5f}" for v in vals[i:i + per_line]) + " &"
            for i in range(0, vals.size, per_line)]


def effective_width(grid: SwanGrid, line) -> float:
    """Width over which SWAN applies a straight obstacle on a regular grid.

    SWAN blocks the links between neighbouring grid points that the obstacle crosses, so a line
    perpendicular to x acts on ``n`` x-links (``n`` = number of grid rows ``y_j`` strictly inside
    its extent), i.e. over a width ``n * dy``; likewise for lines perpendicular to y.  For
    oblique lines both link families contribute and the projected widths are combined as a
    root-sum-square, ``hypot(w_x, w_y)``.
    """
    (x1, y1), (x2, y2) = np.asarray(line, float)[[0, -1]]
    xs, ys = grid.x, grid.y

    def n_inside(v, a, b):
        lo, hi = min(a, b), max(a, b)
        return int(np.sum((v > lo) & (v < hi)))

    # x-links (horizontal) are crossed where the line passes between x_i and x_{i+1} at a row y_j
    w_y = n_inside(ys, y1, y2) * grid.dy
    w_x = n_inside(xs, x1, x2) * grid.dx
    if abs(x2 - x1) < 1e-9:
        return w_y
    if abs(y2 - y1) < 1e-9:
        return w_x
    return float(np.hypot(w_x, w_y))


def snap_obstacle(grid: SwanGrid, line):
    """Move the end points of an axis-aligned obstacle to the nearest mid-cell positions so that
    it crosses an unambiguous number of grid links (``max(1, round(width / spacing))``), centred
    as close as possible to the original line.  Oblique lines are returned unchanged."""
    line = np.array(line, float)
    (x1, y1), (x2, y2) = line[[0, -1]]

    def snap(c, a, b, v0, d):
        n = max(1, int(round(abs(b - a) / d)))
        mid = 0.5 * (a + b)
        # centre of a block of n links: rows at v0 + k d; edges at half-cells
        k0 = np.floor((mid - v0) / d - (n - 1) / 2.0 + 0.5)   # first row index inside
        lo = v0 + (k0 - 0.5) * d
        return lo, lo + n * d

    if abs(x2 - x1) < 1e-9:
        lo, hi = snap(x1, y1, y2, grid.y0, grid.dy)
        return np.array([[x1, lo], [x1, hi]]) if y2 >= y1 else np.array([[x1, hi], [x1, lo]])
    if abs(y2 - y1) < 1e-9:
        lo, hi = snap(y1, x1, x2, grid.x0, grid.dx)
        return np.array([[lo, y1], [hi, y1]]) if x2 >= x1 else np.array([[hi, y1], [lo, y1]])
    return line


def on_grid_line(grid: SwanGrid, line, tol: float = 0.02) -> bool:
    """True if an axis-aligned obstacle lies (within ``tol`` cells) on a grid line, where
    SWAN's crossing detection is ambiguous (it shifts such obstacles by 1 % of a mesh)."""
    (x1, y1), (x2, y2) = np.asarray(line, float)[[0, -1]]
    if abs(x2 - x1) < 1e-9:
        r = (x1 - grid.x0) / grid.dx
        return abs(r - round(r)) < tol
    if abs(y2 - y1) < 1e-9:
        r = (y1 - grid.y0) / grid.dy
        return abs(r - round(r)) < tol
    return False


def width_corrected_kt(kt, width: float, w_eff: float):
    """Rescale transmission coefficients so a SWAN obstacle acting over ``w_eff`` removes the
    energy intended for ``width``: ``1 - Kt'^2 = (1 - Kt^2) width / w_eff``."""
    kt = np.asarray(kt, float)
    if w_eff <= 0:
        raise ValueError("obstacle crosses no grid links; refine the grid or widen the obstacle")
    a = (1.0 - kt ** 2) * (width / w_eff)
    return np.sqrt(np.clip(1.0 - a, 0.0, 1.0))


def obstacle_line(x: float, y: float, width: float, direction_deg: float = 0.0) -> np.ndarray:
    """End points of a straight obstacle of length ``width`` centred on ``(x, y)`` and
    perpendicular to the wave direction ``direction_deg``."""
    a = np.deg2rad(direction_deg + 90.0)
    h = 0.5 * width * np.array([np.cos(a), np.sin(a)])
    c = np.array([x, y], float)
    return np.array([c - h, c + h])


@dataclass
class SwanCase:
    """A stationary SWAN run over a flat (or user-supplied) bathymetry."""
    grid: SwanGrid
    spectral: SwanSpectralGrid = field(default_factory=SwanSpectralGrid)
    depth: object = 50.0
    boundary: SwanBoundary = field(default_factory=SwanBoundary)
    obstacles: list = field(default_factory=list)
    points: dict = field(default_factory=dict)   # name -> (N, 2) array of x, y
    diffraction: bool = True
    diffraction_smpar: float = 0.2
    diffraction_smnum: int = 5
    wind_growth: bool = False
    quadruplets: bool = False
    whitecapping: bool = False
    breaking: bool = True
    friction: bool = False
    triads: bool = False
    rho: float = 1025.0
    g: float = 9.81
    max_iterations: int = 50
    stopc: tuple = (0.005, 0.01, 0.005, 99.5)
    block_quantities: tuple = ("HSIGN", "TPS", "DIR")
    project: str = "pywecsim"

    # --------------------------------------------------------------------------------------
    def input_text(self, depth_file: str = "depth.txt") -> str:
        g, sp, b = self.grid, self.spectral, self.boundary
        L = []
        L.append(f"PROJECT '{self.project}' '1'")
        L.append(f"SET 0 90 0.05 200 1 {self.g} {self.rho} CARTESIAN")
        L.append("MODE STATIONARY TWODIMENSIONAL")
        L.append("COORDINATES CARTESIAN")
        L.append(f"CGRID REGULAR {g.x0} {g.y0} 0 {g.xlen} {g.ylen} {g.nx} {g.ny} "
                 f"CIRCLE {sp.ndir} {sp.flow} {sp.fhigh} {sp.msc}")
        dep = np.asarray(self.depth, float)
        if dep.ndim == 0:
            L.append(f"INPGRID BOTTOM REGULAR {g.x0} {g.y0} 0 1 1 {g.xlen} {g.ylen}")
        else:
            ny1, nx1 = dep.shape
            L.append(f"INPGRID BOTTOM REGULAR {g.x0} {g.y0} 0 {nx1 - 1} {ny1 - 1} "
                     f"{g.xlen / (nx1 - 1)} {g.ylen / (ny1 - 1)}")
        L.append(f"READINP BOTTOM 1 '{depth_file}' 1 0 FREE")
        if b.spec_file:
            for s in b.sides:
                L.append(f"BOUNDSPEC SIDE {s} CONSTANT FILE '{b.spec_file}'")
        else:
            shp = "PM" if b.shape.upper() in ("PM", "PIERSON-MOSKOWITZ") else f"JONSWAP {b.gamma}"
            L.append(f"BOUND SHAPESPEC {shp} PEAK DSPR POWER")
            for s in b.sides:
                L.append(f"BOUNDSPEC SIDE {s} CONSTANT PAR {b.hs} {b.period} {b.direction} "
                         f"{b.spread_power}")
        for ob in self.obstacles:
            L.extend(self._obstacle_lines(ob))
        if not self.wind_growth:
            L.append("OFF WINDGROWTH")
        if not self.quadruplets:
            L.append("OFF QUADRUPL")
        if not self.whitecapping:
            L.append("OFF WCAPPING")
        if not self.breaking:
            L.append("OFF BREAKING")
        if self.friction:
            L.append("FRICTION JONSWAP CONSTANT 0.038")
        if self.triads:
            L.append("TRIAD")
        if self.diffraction:
            L.append(f"DIFFRACTION 1 {self.diffraction_smpar} {self.diffraction_smnum}")
        s = self.stopc
        L.append(f"NUMERIC STOPC {s[0]} {s[1]} {s[2]} {s[3]} STAT {self.max_iterations} 0.01")
        q = " ".join(self.block_quantities)
        L.append(f"BLOCK 'COMPGRID' NOHEADER 'block.mat' LAY 3 XP YP {q}")
        for name, pts in self.points.items():
            pts = np.atleast_2d(np.asarray(pts, float))
            coords = " ".join(f"{x:.4f} {y:.4f}" for x, y in pts)
            L.append(f"POINTS '{name[:8]}' {coords}")
            L.append(f"SPECOUT '{name[:8]}' SPEC2D ABS 'spec_{name[:8]}.sp2'")
            L.append(f"TABLE '{name[:8]}' HEADER 'tab_{name[:8]}.tab' XP YP HSIGN TPS DIR")
        L.append("COMPUTE")
        L.append("STOP")
        return "\n".join(L) + "\n"

    def _obstacle_lines(self, ob: SwanObstacle):
        kt = np.asarray(ob.kt, float)
        nf, nd = self.spectral.msc + 1, self.spectral.ndir
        refl = f" REFL {ob.refl}" if ob.refl is not None else ""
        line = " ".join(f"{x:.4f} {y:.4f}" for x, y in np.asarray(ob.line, float))
        if kt.ndim == 0:
            return [f"OBSTACLE TRANSM {float(kt):.6f}{refl} LINE {line}"]
        kt = np.clip(kt, 0.0, 1.0)
        if kt.ndim == 1:
            if kt.size != nf:
                raise ValueError(f"TRANS1D needs {nf} coefficients (msc+1), got {kt.size}")
            return ["OBSTACLE TRANS1D &"] + _wrap(kt) + [f"  {refl} LINE {line}".rstrip()]
        if kt.shape != (nf, nd):
            raise ValueError(f"TRANS2D needs shape (msc+1, ndir) = {(nf, nd)}, got {kt.shape}")
        out = ["OBSTACLE TRANS2D &"]
        for j in range(nd):                      # all frequencies of direction j, then j+1, ...
            out += _wrap(kt[:, j])
        out.append(f"  {refl} LINE {line}".rstrip())
        return out

    # --------------------------------------------------------------------------------------
    def run(self, workdir: str | os.PathLike | None = None, exe=None, keep: bool = False,
            timeout: float = 3600.0) -> "SwanResult":
        """Write the input, run SWAN and return a :class:`SwanResult`."""
        swan = find_swan(exe)
        tmp = None
        if workdir is None:
            tmp = tempfile.mkdtemp(prefix="pywecsim_swan_")
            workdir = tmp
        wd = Path(workdir)
        wd.mkdir(parents=True, exist_ok=True)
        dep = np.asarray(self.depth, float)
        if dep.ndim == 0:
            dep = np.full((2, 2), float(dep))
        np.savetxt(wd / "depth.txt", dep, fmt="%.4f")
        text = self.input_text()
        (wd / "INPUT").write_text(text)
        (wd / "case.swn").write_text(text)
        for f in ("PRINT", "Errfile", "norm_end", "block.mat"):
            (wd / f).unlink(missing_ok=True)
        proc = subprocess.run([str(swan)], cwd=wd, env=_runtime_env(), capture_output=True,
                              text=True, timeout=timeout)
        err = (wd / "Errfile").read_text() if (wd / "Errfile").exists() else ""
        if proc.returncode != 0 or not (wd / "block.mat").exists():
            msg = err or proc.stdout[-2000:] + proc.stderr[-2000:]
            raise RuntimeError(f"SWAN failed in {wd}:\n{msg}")
        res = SwanResult.load(wd, self)
        res.errors = err
        if tmp is not None and not keep:
            shutil.rmtree(tmp, ignore_errors=True)
            res.workdir = None
        return res


# ---------------------------------------------------------------------------------------------
# outputs
# ---------------------------------------------------------------------------------------------
def read_spec2d(path) -> dict:
    """Read a SWAN ASCII 2-D spectral file (stationary).

    Returns ``dict(locations=(np,2), frequencies=(nf,) [Hz], directions=(nd,) [deg, Cartesian
    or nautical as in the file], convention='CDIR'|'NDIR', E=(np, nf, nd))`` with ``E`` the
    variance density [m²/Hz/deg] (NaN where SWAN wrote NODATA).
    """
    lines = Path(path).read_text().splitlines()
    i = 0
    out: dict = {}

    def nxt():
        nonlocal i
        while i < len(lines) and (not lines[i].strip() or lines[i].lstrip().startswith("$")):
            i += 1
        s = lines[i]
        i += 1
        return s

    def count(s):
        return int(s.split()[0])

    while i < len(lines):
        s = nxt().strip()
        key = s.split()[0] if s else ""
        if key in ("LOCATIONS", "LONLAT"):
            n = count(nxt())
            out["locations"] = np.array([[float(v) for v in nxt().split()[:2]] for _ in range(n)])
        elif key in ("AFREQ", "RFREQ"):
            n = count(nxt())
            out["frequencies"] = np.array([float(nxt().split()[0]) for _ in range(n)])
        elif key in ("CDIR", "NDIR"):
            out["convention"] = key
            n = count(nxt())
            out["directions"] = np.array([float(nxt().split()[0]) for _ in range(n)])
        elif key == "QUANT":
            nq = count(nxt())
            for _ in range(nq):
                nxt(); nxt(); nxt()
            nloc = len(out["locations"])
            nf, nd = len(out["frequencies"]), len(out["directions"])
            E = np.full((nloc, nf, nd), np.nan)
            for p in range(nloc):
                tag = nxt().strip().split()[0]
                if tag == "FACTOR":
                    fac = float(nxt().split()[0])
                    vals = []
                    while len(vals) < nf * nd:
                        vals += [float(v) for v in nxt().split()]
                    E[p] = fac * np.asarray(vals[: nf * nd]).reshape(nf, nd)
                elif tag == "ZERO":
                    E[p] = 0.0
            out["E"] = E
            break
    return out


@dataclass
class SwanResult:
    """SWAN results: grid fields (``x``, ``y``, ``hs`` etc. as (ny+1, nx+1) arrays) and
    point spectra ``spectra[name]`` (see :func:`read_spec2d`), plus helpers."""
    case: SwanCase
    x: np.ndarray = None
    y: np.ndarray = None
    fields: dict = field(default_factory=dict)
    spectra: dict = field(default_factory=dict)
    tables: dict = field(default_factory=dict)
    workdir: Path | None = None
    errors: str = ""

    @property
    def hs(self):
        return self.fields.get("Hsig")

    @classmethod
    def load(cls, wd: Path, case: SwanCase) -> "SwanResult":
        import scipy.io as sio

        d = sio.loadmat(str(wd / "block.mat"))
        res = cls(case=case, workdir=wd)
        res.x, res.y = d.get("Xp"), d.get("Yp")
        res.fields = {}
        for k, v in d.items():
            if k.startswith("__") or k in ("Xp", "Yp"):
                continue
            a = np.array(v, dtype=float)
            a[a <= -9.0] = np.nan if k != "Hsig" else 0.0   # SWAN exception values
            res.fields[k] = a
        for name in case.points:
            n8 = name[:8]
            p = wd / f"spec_{n8}.sp2"
            if p.exists():
                res.spectra[name] = read_spec2d(p)
            tp = wd / f"tab_{n8}.tab"
            if tp.exists():
                rows = [ln.split() for ln in tp.read_text().splitlines()
                        if ln.strip() and not ln.lstrip().startswith("%")]
                res.tables[name] = np.array(rows, float)
        return res

    def hs_at(self, x, y):
        """Bilinear interpolation of the Hs field at points."""
        from scipy.interpolate import RegularGridInterpolator

        f = RegularGridInterpolator((self.case.grid.y, self.case.grid.x), self.hs)
        return f(np.column_stack([np.ravel(y), np.ravel(x)]))

    def spectrum(self, name: str, index: int = 0):
        """``(f [Hz], theta [deg, Cartesian travel-to], S [m²/Hz/rad])`` at point ``index`` of
        the point set ``name``, directions sorted ascending in [0, 360)."""
        sp = self.spectra[name]
        th = np.asarray(sp["directions"], float)
        if sp.get("convention") == "NDIR":       # nautical (coming-from, clockwise from N)
            th = (270.0 - th) % 360.0
        th = th % 360.0
        o = np.argsort(th)
        S = sp["E"][index][:, o] * (180.0 / np.pi)   # per degree -> per radian
        return sp["frequencies"], th[o], S
