"""Mesh handling for the BEM ("WAMIT step") of pywecsim.

Geometry → panel mesh utilities built on top of Capytaine's mesh classes:

* loading STL / OBJ / VTK / Nemoh / GDF files (:func:`load_mesh`), with an
  optional translation (WEC-Sim's ``geometry/*.stl`` files are written in the
  body frame, i.e. relative to the center of gravity),
* a WAMIT low-order ``.gdf`` reader/writer (:func:`read_gdf`, :func:`write_gdf`,
  :func:`load_gdf`) which also separates the interior free-surface panels that
  WAMIT uses for irregular-frequency removal (``IRR=1``) from the hull,
* clipping at the free surface / sea bottom (:func:`immersed_part`),
* panel refinement (:func:`refine_mesh`, conforming longest-edge bisection for
  triangles, bilinear subdivision for quadrilaterals),
* generation of an interior lid for irregular-frequency removal
  (:func:`generate_lid`),
* detection and exploitation of planar symmetries (:func:`detect_symmetry`,
  :func:`with_symmetry`),
* simple quality checks (:func:`mesh_quality`),
* primitive generators for tests (:func:`sphere`, :func:`cylinder`, :func:`box`).

All functions return Capytaine ``Mesh`` (or ``ReflectionSymmetricMesh``) objects.
Units are SI, z is positive upward, the undisturbed free surface is z=0.
"""
from __future__ import annotations

import logging
import re
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

LOG = logging.getLogger(__name__)

__all__ = [
    "GDFData", "read_gdf", "write_gdf", "load_gdf", "load_mesh", "save_mesh",
    "immersed_part", "refine_mesh", "generate_lid", "detect_symmetry", "with_symmetry",
    "MeshQuality", "mesh_quality", "sphere", "cylinder", "box", "mesh_from_panels",
    "translate", "merged", "coincident_panels", "remove_faces",
]


def _cpt():
    try:
        import capytaine as cpt
    except ImportError as e:  # pragma: no cover
        raise ImportError("wecsim.bem requires capytaine (pip install 'pywecsim[bem]')") from e
    return cpt


def _Mesh():
    from capytaine.meshes.meshes import Mesh
    return Mesh


def _RSM():
    from capytaine.meshes.symmetric_meshes import ReflectionSymmetricMesh
    return ReflectionSymmetricMesh


# ---------------------------------------------------------------------------
# Generic helpers
# ---------------------------------------------------------------------------

def merged(mesh):
    """Return a plain ``Mesh`` (symmetries unfolded)."""
    if hasattr(mesh, "merged") and not isinstance(mesh, _Mesh()):
        return mesh.merged()
    return mesh


def translate(mesh, shift):
    """Translated copy of ``mesh`` (no-op for a zero shift)."""
    shift = np.asarray(shift, dtype=float)
    if np.allclose(shift, 0.0):
        return mesh
    return mesh.translated(shift)


def mesh_from_panels(panels: np.ndarray, *, name: str | None = None, auto_check: bool = False):
    """Build a Capytaine mesh from an array of quadrilateral panels ``(N, 4, 3)``.

    Triangles may be given as degenerate quads (one repeated vertex), as in WAMIT
    GDF files; Capytaine's cleaning step turns them into triangles.
    """
    Mesh = _Mesh()
    panels = np.asarray(panels, dtype=float)
    if panels.ndim != 3 or panels.shape[1:] not in [(4, 3), (3, 3)]:
        raise ValueError(f"panels must have shape (N, 4, 3) or (N, 3, 3), got {panels.shape}")
    if len(panels) == 0:
        return Mesh(None, None, name=name)
    nv = panels.shape[1]
    vertices, inv = np.unique(np.round(panels.reshape(-1, 3), 10), axis=0, return_inverse=True)
    faces = inv.reshape(-1, nv)
    if nv == 3:
        faces = np.column_stack([faces, faces[:, 2]])
    return Mesh(vertices, faces, name=name, auto_check=auto_check)


def _as_array_of_faces(mesh) -> np.ndarray:
    """``(N, 4, 3)`` array of panel vertices (triangles: last vertex repeated)."""
    m = merged(mesh)
    faces = np.asarray(m.faces)
    return m.vertices[faces]


# ---------------------------------------------------------------------------
# WAMIT GDF
# ---------------------------------------------------------------------------

_FLOAT_RE = re.compile(r"^[+-]?(\d+\.?\d*|\.\d+)([eEdD][+-]?\d+)?$")


def _tokens(line: str) -> list[str]:
    return [t for t in re.split(r"[\s,]+", line.strip()) if t]


def _is_number(tok: str) -> bool:
    return bool(_FLOAT_RE.match(tok))


def _f(tok: str) -> float:
    return float(tok.replace("D", "E").replace("d", "e"))


@dataclass
class GDFData:
    """Content of a WAMIT low-order geometric data file (``.gdf``).

    Attributes mirror the WAMIT manual (section 6.1): ``ulen`` (ULEN), ``g``
    (GRAV), ``isx``/``isy`` (ISX/ISY symmetry flags) and ``panels`` of shape
    ``(NPAN, 4, 3)`` in the body coordinate system of the GDF file.
    """
    panels: np.ndarray
    ulen: float = 1.0
    g: float = 9.81
    isx: int = 0
    isy: int = 0
    header: str = ""

    @property
    def npan(self) -> int:
        return len(self.panels)

    def full_panels(self) -> np.ndarray:
        """Panels with the symmetric images (ISX/ISY) explicitly added."""
        p = self.panels
        if self.isx:
            m = p[:, ::-1, :] * np.array([-1.0, 1.0, 1.0])
            p = np.concatenate([p, m])
        if self.isy:
            m = p[:, ::-1, :] * np.array([1.0, -1.0, 1.0])
            p = np.concatenate([p, m])
        return p


def read_gdf(path: str | Path) -> GDFData:
    """Read a WAMIT low-order ``.gdf`` file (free format, as WAMIT reads it).

    The 12 coordinates of each panel are read in list-directed fashion: they
    may span several lines; trailing non-numeric tokens are ignored. Only
    ``IGDEF=0`` (flat panels) geometries are supported.
    """
    lines = Path(path).read_text(errors="replace").splitlines()
    if len(lines) < 4:
        raise ValueError(f"{path}: not a valid GDF file")
    header = lines[0].rstrip()
    t = _tokens(lines[1])
    ulen, g = _f(t[0]), _f(t[1])
    t = _tokens(lines[2])
    isx, isy = int(_f(t[0])), int(_f(t[1]))
    t = _tokens(lines[3])
    npan = int(_f(t[0]))
    if len(t) > 1 and _is_number(t[1]) and int(_f(t[1])) != 0:
        raise ValueError(f"{path}: IGDEF={t[1]} (higher-order geometry) is not supported")
    vals: list[float] = []
    panels = np.empty((npan, 12))
    i = 0
    li = 4
    while i < npan:
        if li >= len(lines):
            raise ValueError(f"{path}: NPAN={npan} announced but only {i} panels found")
        toks = _tokens(lines[li])
        li += 1
        for tok in toks:
            if _is_number(tok):
                vals.append(_f(tok))
            else:
                break  # comment
            if len(vals) == 12:
                break
        if len(vals) == 12:
            panels[i] = vals
            vals = []
            i += 1
    return GDFData(panels=panels.reshape(npan, 4, 3), ulen=ulen, g=g, isx=isx, isy=isy, header=header)


def write_gdf(path: str | Path, mesh_or_panels, *, ulen: float = 1.0, g: float = 9.81,
              isx: int = 0, isy: int = 0, header: str | None = None,
              shift: Sequence[float] | None = None) -> Path:
    """Write a WAMIT low-order ``.gdf`` file.

    Parameters
    ----------
    mesh_or_panels : capytaine mesh, ``(N,4,3)`` array, or :class:`GDFData`
    shift : optional translation applied before writing, e.g. ``-cg`` to write
        the file in the body coordinate system used with WAMIT's XBODY.
    isx, isy : WAMIT symmetry flags. When set, the caller is responsible for
        passing only the panels of the half (quarter) body.
    """
    if isinstance(mesh_or_panels, GDFData):
        gd = mesh_or_panels
        panels, ulen, g, isx, isy = gd.panels, gd.ulen, gd.g, gd.isx, gd.isy
        header = header or gd.header
    elif isinstance(mesh_or_panels, np.ndarray):
        panels = mesh_or_panels
    else:
        panels = _as_array_of_faces(mesh_or_panels)
    panels = np.asarray(panels, dtype=float)
    if panels.shape[1] == 3:
        panels = np.concatenate([panels, panels[:, 2:3]], axis=1)
    if shift is not None:
        panels = panels + np.asarray(shift, dtype=float)
    path = Path(path)
    with open(path, "w") as fh:
        fh.write((header or "pywecsim GDF export") + "\n")
        fh.write(f"{ulen:g} {g:g}\tULEN GRAV\n")
        fh.write(f"{int(isx)} {int(isy)}\tISX ISY\n")
        fh.write(f"{len(panels)}\n")
        for p in panels:
            for v in p:
                fh.write(f"  {v[0]: .8E} {v[1]: .8E} {v[2]: .8E}\n")
    return path


def load_gdf(path: str | Path, *, translation: Sequence[float] = (0.0, 0.0, 0.0),
             separate_lid: bool = True, free_surface: float = 0.0, tol: float = 1e-6,
             exploit_symmetry: bool = False, name: str | None = None):
    """Load a WAMIT ``.gdf`` file as ``(hull_mesh, lid_mesh_or_None)``.

    Parameters
    ----------
    translation : shift applied to the GDF coordinates. WAMIT GDF files are in
        the body system whose origin is at ``XBODY`` (WEC-Sim convention: the cg),
        so pass ``translation=cg`` to get the mesh in the global frame.
    separate_lid : WAMIT meshes prepared for ``IRR=1`` contain the interior
        free-surface panels in the same file. Panels lying entirely in the plane
        ``z = free_surface`` are returned separately as the lid mesh.
    exploit_symmetry : if the file uses ISX/ISY, keep the symmetry
        (``ReflectionSymmetricMesh``) instead of unfolding it.
    """
    gd = read_gdf(path)
    name = name or Path(path).stem
    shift = np.asarray(translation, dtype=float)
    panels = (gd.panels if exploit_symmetry else gd.full_panels()) + shift
    hull_p, lid_p = panels, np.zeros((0, 4, 3))
    if separate_lid:
        on_fs = np.all(np.abs(panels[:, :, 2] - free_surface) < tol, axis=1)
        hull_p, lid_p = panels[~on_fs], panels[on_fs]
    hull = mesh_from_panels(hull_p, name=name)
    lid = mesh_from_panels(lid_p, name=f"{name}_lid") if len(lid_p) else None
    if exploit_symmetry and (gd.isx or gd.isy):
        RSM = _RSM()

        def sym(m):
            if m is None:
                return None
            if gd.isx and gd.isy:
                return RSM(RSM(m, plane="xOz"), plane="yOz")
            return RSM(m, plane="yOz" if gd.isx else "xOz")
        hull, lid = sym(hull), sym(lid)
    if lid is not None:
        lid = lid.with_normal_vector_going_down()
    return hull, lid


# ---------------------------------------------------------------------------
# Generic loading / saving
# ---------------------------------------------------------------------------

def load_mesh(path: str | Path, *, file_format: str | None = None,
              translation: Sequence[float] = (0.0, 0.0, 0.0), scale: float = 1.0,
              name: str | None = None):
    """Load a mesh file (STL, OBJ, VTK, MSH, Nemoh ``.dat``, WAMIT ``.gdf``, HST, PNL ...).

    ``translation`` is applied after ``scale``. For a WAMIT ``.gdf`` all panels
    (including interior free-surface panels, if any) are returned; use
    :func:`load_gdf` to separate a lid.
    """
    cpt = _cpt()
    path = Path(path)
    fmt = (file_format or path.suffix.lstrip(".")).lower()
    if fmt == "gdf":
        hull, lid = load_gdf(path, separate_lid=False, name=name)
        mesh = hull
    else:
        if fmt == "dat":
            fmt = "nemoh" if _looks_like_nemoh(path) else fmt
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # meshio STL size-check overflow
            mesh = cpt.load_mesh(str(path), file_format="nemoh" if fmt == "nemoh" else file_format)
    if scale != 1.0:
        mesh = merged(mesh)
        mesh = _Mesh()(mesh.vertices * scale, mesh.faces, name=mesh.name, auto_check=False)
    mesh = translate(mesh, translation)
    if name is not None:
        mesh = mesh.copy(name=name)
    elif getattr(mesh, "name", None) is None:
        mesh = mesh.copy(name=path.stem)
    return mesh


def _looks_like_nemoh(path: Path) -> bool:
    try:
        first = _tokens(path.read_text(errors="replace").splitlines()[0])
        return len(first) == 2 and all(_is_number(t) for t in first)
    except Exception:
        return False


def save_mesh(mesh, path: str | Path, **kw) -> Path:
    """Save a mesh. ``.gdf`` uses :func:`write_gdf`; other formats go through meshio."""
    path = Path(path)
    if path.suffix.lower() == ".gdf":
        return write_gdf(path, mesh, **kw)
    import meshio
    m = merged(mesh)
    faces = np.asarray(m.faces)
    tri = faces[:, 2] == faces[:, 3]
    cells = []
    if tri.any():
        cells.append(("triangle", faces[tri, :3]))
    if (~tri).any():
        if path.suffix.lower() == ".stl":
            q = faces[~tri]
            cells.append(("triangle", np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])))
        else:
            cells.append(("quad", faces[~tri]))
    if path.suffix.lower() == ".stl" and len(cells) == 2:
        cells = [("triangle", np.concatenate([c[1] for c in cells]))]
    meshio.write(str(path), meshio.Mesh(m.vertices, cells), **kw)
    return path


# ---------------------------------------------------------------------------
# Clipping
# ---------------------------------------------------------------------------

def immersed_part(mesh, *, free_surface: float = 0.0, water_depth: float = np.inf):
    """Clip ``mesh`` at the free surface (and at the sea bottom in finite depth).

    Panels lying exactly on the sea bottom (e.g. a base resting on the seabed)
    are removed since they are not wetted.
    """
    if mesh is None:
        return None
    # Snap vertices lying (numerically) on the free surface / sea bottom to it,
    # otherwise clipping single-precision STL data creates sliver panels.
    m0 = merged(mesh)
    V = m0.vertices.copy()
    tol = 1e-5 * max(np.ptp(V, axis=0).max(), 1.0)
    planes = [free_surface] + ([free_surface - water_depth] if np.isfinite(water_depth) else [])
    snapped = False
    for zp in planes:
        near = (np.abs(V[:, 2] - zp) < tol) & (V[:, 2] != zp)
        if near.any():
            V[near, 2] = zp
            snapped = True
    if snapped and isinstance(mesh, _Mesh()):
        mesh = _Mesh()(V, m0.faces, name=m0.name, auto_check=False)
    clipped = mesh.immersed_part(free_surface, water_depth=water_depth)
    if np.isfinite(water_depth) and clipped.nb_faces > 0:
        m = merged(clipped)
        zb = free_surface - water_depth
        on_bottom = np.all(np.abs(m.vertices[np.asarray(m.faces)][:, :, 2] - zb) < 1e-6 * max(1.0, water_depth), axis=1)
        if on_bottom.any():
            keep = np.nonzero(~on_bottom)[0]
            LOG.info("Removing %d panels lying on the sea bottom", on_bottom.sum())
            clipped = m.extract_faces(keep, name=m.name)
    return clipped


# ---------------------------------------------------------------------------
# Refinement
# ---------------------------------------------------------------------------

def _edge_len(V, a, b):
    return np.linalg.norm(V[a] - V[b], axis=-1)


def _tri_normals(V, T):
    n = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]])
    return n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-300)


def _delaunay_flips(V: np.ndarray, T: np.ndarray, *, coplanar_deg: float = 0.5, max_passes: int = 100):
    """Lawson edge flips restricted to (nearly) coplanar triangle pairs.

    Flipping only coplanar pairs leaves the geometry unchanged while removing
    the slivers typical of CAD/STL triangulations of planar faces.
    """
    T = T.copy()
    cos_tol = np.cos(np.radians(coplanar_deg))
    for _ in range(max_passes):
        nT = len(T)
        a = T.reshape(-1)
        b = T[:, [1, 2, 0]].reshape(-1)
        tri = np.repeat(np.arange(nT), 3)
        loc = np.tile(np.arange(3), nT)
        lo, hi = np.minimum(a, b), np.maximum(a, b)
        order = np.lexsort((hi, lo))
        lo_s, hi_s = lo[order], hi[order]
        same = (lo_s[1:] == lo_s[:-1]) & (hi_s[1:] == hi_s[:-1])
        i1 = order[:-1][same]
        i2 = order[1:][same]
        # exclude non-manifold edges (shared by >2 triangles)
        if len(i1) == 0:
            break
        t1, t2 = tri[i1], tri[i2]
        l1, l2 = loc[i1], loc[i2]
        # opposite vertices
        c = T[t1, (l1 + 2) % 3]
        d = T[t2, (l2 + 2) % 3]
        ea, eb = T[t1, l1], T[t1, (l1 + 1) % 3]
        # require opposite orientation (consistent manifold) and distinct opposite vertices
        ok = (T[t2, l2] == eb) & (T[t2, (l2 + 1) % 3] == ea) & (c != d)
        n = _tri_normals(V, T)
        ok &= np.einsum("ij,ij->i", n[t1], n[t2]) > cos_tol

        def ang(p, q, r):  # angle at p in triangle p,q,r
            u, v = V[q] - V[p], V[r] - V[p]
            return np.arctan2(np.linalg.norm(np.cross(u, v), axis=1), np.einsum("ij,ij->i", u, v))
        viol = ang(c, ea, eb) + ang(d, ea, eb) - np.pi
        ok &= viol > 1e-9
        cand = np.nonzero(ok)[0]
        if len(cand) == 0:
            break
        cand = cand[np.argsort(-viol[cand])]
        used = np.zeros(nT, bool)
        chosen = []
        for k in cand:
            if not used[t1[k]] and not used[t2[k]]:
                used[t1[k]] = used[t2[k]] = True
                chosen.append(k)
        chosen = np.array(chosen)
        T[t1[chosen]] = np.column_stack([ea[chosen], d[chosen], c[chosen]])
        T[t2[chosen]] = np.column_stack([d[chosen], eb[chosen], c[chosen]])
    return T


def _collapse_flat_vertices(V: np.ndarray, T: np.ndarray, lmin: float, lmax: float, *,
                            coplanar_deg: float = 0.5, max_passes: int = 20):
    """Remove vertices lying inside planar regions by collapsing their short edges.

    A vertex ``u`` is collapsed onto a neighbour ``v`` (edge shorter than
    ``lmin``) only if all faces around ``u`` are coplanar and ``u`` is not on
    an open boundary (waterline), so that the geometry is unchanged. The
    collapse is rejected if it would flip a face, create a sliver or an edge
    longer than ``lmax``, or violate the link condition (manifoldness).
    """
    from collections import defaultdict
    T = T.copy()
    cos_tol = np.cos(np.radians(coplanar_deg))
    alive = np.ones(len(T), bool)
    for _ in range(max_passes):
        n = _tri_normals(V, T)
        vf = defaultdict(list)
        for f in np.nonzero(alive)[0]:
            for v in T[f]:
                vf[v].append(f)
        # boundary vertices (edges used once)
        Ta = T[alive]
        E = np.sort(np.concatenate([Ta[:, [0, 1]], Ta[:, [1, 2]], Ta[:, [2, 0]]]), axis=1)
        uE, cnt = np.unique(E, axis=0, return_counts=True)
        boundary = set(uE[cnt != 2].ravel().tolist())
        L = np.linalg.norm(V[uE[:, 0]] - V[uE[:, 1]], axis=1)
        cand = np.nonzero(L < lmin)[0]
        cand = cand[np.argsort(L[cand])]
        locked = set()
        changed = 0
        for k in cand:
            a, b = int(uE[k, 0]), int(uE[k, 1])
            for u, v in ((a, b), (b, a)):
                if u in locked or v in locked or u in boundary:
                    continue
                fu = vf[u]
                nu = n[fu]
                if np.any(nu @ nu[0] < cos_tol):
                    continue
                ring_u = set(T[fu].ravel().tolist()) - {u}
                fv = vf[v]
                ring_v = set(T[fv].ravel().tolist()) - {v}
                shared = [f for f in fu if v in T[f]]
                if len(shared) != 2 or len(ring_u & ring_v) != 2:
                    continue
                ok = True
                newT = {}
                for f in fu:
                    if f in shared:
                        continue
                    t = T[f].copy()
                    t[t == u] = v
                    p0, p1, p2 = V[t[0]], V[t[1]], V[t[2]]
                    nn = np.cross(p1 - p0, p2 - p0)
                    area2 = np.linalg.norm(nn)
                    el = [np.linalg.norm(p1 - p0), np.linalg.norm(p2 - p1), np.linalg.norm(p0 - p2)]
                    if area2 < 1e-12 or nn @ n[f] / area2 < 0.9 or max(el) > lmax or \
                            max(el) ** 2 / area2 > 20.0:
                        ok = False
                        break
                    newT[f] = t
                if not ok:
                    continue
                for f, t in newT.items():
                    T[f] = t
                alive[shared] = False
                locked |= ring_u | ring_v | {u, v}
                changed += 1
                break
        T = np.where(alive[:, None], T, T)  # no-op (keeps dtype)
        if not changed:
            break
        T = T[alive]
        alive = np.ones(len(T), bool)
    return T[alive]


def _refine_triangles(V: np.ndarray, T: np.ndarray, h: float, max_iter: int = 60, flips: bool = True):
    """Conforming longest-edge (Rivara) bisection until all edges <= h,
    interleaved with coplanar Delaunay flips to keep good aspect ratios."""
    V = np.asarray(V, float)
    T = np.asarray(T, int)
    if flips and len(T):
        T = _delaunay_flips(V, T)
    for _ in range(max_iter):
        nV = len(V)
        L = np.stack([_edge_len(V, T[:, 0], T[:, 1]), _edge_len(V, T[:, 1], T[:, 2]),
                      _edge_len(V, T[:, 2], T[:, 0])], axis=1)
        # rotate each triangle so that edge (0,1) is its longest edge
        k = np.argmax(L, axis=1)
        idx = (np.arange(3)[None, :] + k[:, None]) % 3
        T = np.take_along_axis(T, idx, axis=1)
        L = np.take_along_axis(L, idx, axis=1)
        if L[:, 0].max() <= h:
            break

        def key(a, b):
            return np.minimum(a, b).astype(np.int64) * nV + np.maximum(a, b)

        K = np.stack([key(T[:, 0], T[:, 1]), key(T[:, 1], T[:, 2]), key(T[:, 2], T[:, 0])], axis=1)
        marked = np.unique(K[L[:, 0] > h, 0])
        # closure: any triangle having a marked edge must have its longest edge marked
        while True:
            has = np.isin(K, marked)
            need = has.any(axis=1) & ~has[:, 0]
            if not need.any():
                break
            marked = np.union1d(marked, K[need, 0])
        has = np.isin(K, marked)
        a_, b_ = marked // nV, marked % nV
        newV = 0.5 * (V[a_] + V[b_])
        V = np.concatenate([V, newV])
        mid = lambda kk: nV + np.searchsorted(marked, kk)  # noqa: E731

        split = has[:, 0]
        keep_T = T[~split]
        S = T[split]
        Ks, Hs = K[split], has[split]
        a, b, c = S[:, 0], S[:, 1], S[:, 2]
        m = mid(Ks[:, 0])
        out = [keep_T]
        # half (m, b, c): edge b-c possibly marked
        bc = Hs[:, 1]
        m2 = np.where(bc, mid(np.where(bc, Ks[:, 1], marked[0])), -1)
        out.append(np.column_stack([m, b, c])[~bc])
        out.append(np.column_stack([m, b, m2])[bc])
        out.append(np.column_stack([m, m2, c])[bc])
        # half (a, m, c): edge c-a possibly marked
        ca = Hs[:, 2]
        m3 = np.where(ca, mid(np.where(ca, Ks[:, 2], marked[0])), -1)
        out.append(np.column_stack([a, m, c])[~ca])
        out.append(np.column_stack([m, c, m3])[ca])
        out.append(np.column_stack([m, m3, a])[ca])
        T = np.concatenate(out)
        if flips:
            T = _delaunay_flips(V, T)
    if flips and len(T):
        # coarsen the over-refined planar regions created by the bisection
        T = _collapse_flat_vertices(V, T, lmin=0.6 * h, lmax=h)
        T = _delaunay_flips(V, T)
        used = np.unique(T)
        remap = -np.ones(len(V), int)
        remap[used] = np.arange(len(used))
        V, T = V[used], remap[T]
    return V, T


def _refine_quads(V: np.ndarray, Q: np.ndarray, h: float):
    """Bilinear subdivision of each quad into nu x nv quads with edges <= h (non-conforming)."""
    P = V[Q]  # (n,4,3)
    lu = np.maximum(np.linalg.norm(P[:, 1] - P[:, 0], axis=1), np.linalg.norm(P[:, 2] - P[:, 3], axis=1))
    lv = np.maximum(np.linalg.norm(P[:, 3] - P[:, 0], axis=1), np.linalg.norm(P[:, 2] - P[:, 1], axis=1))
    nu = np.maximum(1, np.ceil(lu / h - 1e-9)).astype(int)
    nv = np.maximum(1, np.ceil(lv / h - 1e-9)).astype(int)
    panels = []
    for p, n1, n2 in zip(P, nu, nv):
        if n1 == 1 and n2 == 1:
            panels.append(p[None])
            continue
        s = np.linspace(0, 1, n1 + 1)
        t = np.linspace(0, 1, n2 + 1)
        S, Tt = np.meshgrid(s, t, indexing="ij")
        G = ((1 - S)[..., None] * (1 - Tt)[..., None] * p[0] + S[..., None] * (1 - Tt)[..., None] * p[1]
             + S[..., None] * Tt[..., None] * p[2] + (1 - S)[..., None] * Tt[..., None] * p[3])
        sub = np.stack([G[:-1, :-1], G[1:, :-1], G[1:, 1:], G[:-1, 1:]], axis=2).reshape(-1, 4, 3)
        panels.append(sub)
    return np.concatenate(panels) if panels else np.zeros((0, 4, 3))


def refine_mesh(mesh, max_edge_length: float, *, name: str | None = None):
    """Refine a mesh so that no panel edge is longer than ``max_edge_length``.

    Triangles are refined by conforming longest-edge bisection (keeps a
    watertight mesh and improves aspect ratios of coarse CAD/STL exports);
    quadrilaterals are subdivided bilinearly. Symmetric meshes are refined
    half-wise so that the symmetry is preserved.
    """
    RSM = _RSM()
    if isinstance(mesh, RSM):
        return RSM(refine_mesh(mesh.half, max_edge_length), plane=mesh.plane, name=name or mesh.name)
    Mesh = _Mesh()
    m = merged(mesh)
    if m.nb_faces == 0:
        return m
    faces = np.asarray(m.faces)
    V = m.vertices
    tri = faces[:, 2] == faces[:, 3]
    Vt, Tt = _refine_triangles(V, faces[tri, :3], max_edge_length)
    parts = [Vt[Tt]] if len(Tt) else []
    if (~tri).any():
        qp = _refine_quads(V, faces[~tri], max_edge_length)
        parts_q = qp
    else:
        parts_q = np.zeros((0, 4, 3))
    panels = []
    if parts:
        tp = parts[0]
        panels.append(np.concatenate([tp, tp[:, 2:3]], axis=1))
    if len(parts_q):
        panels.append(parts_q)
    P = np.concatenate(panels)
    verts, inv = np.unique(np.round(P.reshape(-1, 3), 10), axis=0, return_inverse=True)
    return Mesh(verts, inv.reshape(-1, 4), name=name or m.name, auto_check=False)


# ---------------------------------------------------------------------------
# Lid
# ---------------------------------------------------------------------------

def generate_lid(mesh, *, z: float | str = 0.0, faces_max_radius: float | None = None,
                 omega_max: float | None = None, g: float = 9.81):
    """Interior free-surface lid for irregular-frequency removal (or ``None``).

    ``z='auto'`` puts the lid slightly below the free surface at the deepest
    position that still removes irregular frequencies below ``omega_max``
    (Capytaine's ``lowest_lid_position``); the default ``z=0`` reproduces the
    WAMIT ``IRR=1`` approach (lid on the free surface).
    Returns ``None`` for fully submerged meshes.
    """
    if mesh is None or mesh.nb_faces == 0:
        return None
    zmax = mesh.z_span[1] if hasattr(mesh, "z_span") else merged(mesh).vertices[:, 2].max()
    if zmax < -1e-6:  # fully submerged: no waterline, no irregular frequencies
        return None
    if z == "auto":
        if omega_max is None:
            raise ValueError("generate_lid(z='auto') requires omega_max")
        with np.errstate(invalid="ignore"):
            z = float(mesh.lowest_lid_position(omega_max=omega_max, g=g))
        if not np.isfinite(z):  # no irregular frequency below omega_max: a lid at z=0 is harmless
            z = 0.0
    lid = mesh.generate_lid(z=float(z), faces_max_radius=faces_max_radius)
    if lid is None or lid.nb_faces == 0:
        return None
    return lid


# ---------------------------------------------------------------------------
# Symmetries
# ---------------------------------------------------------------------------

_PLANE_AXIS = {"xOz": 1, "yOz": 0}


def _is_symmetric(m, plane: str, rtol: float) -> bool:
    """Geometric (triangulation independent) symmetry test.

    The mesh is cut by the plane; the area, first and second moments and the
    integrated normals of the two halves must be mirror images of each other.
    """
    ax = _PLANE_AXIS[plane]
    normal = np.zeros(3)
    normal[ax] = 1.0
    halves = []
    for sgn in (-1.0, 1.0):
        h = m.clipped(origin=(0, 0, 0), normal=sgn * normal)
        if h.nb_faces == 0:
            return False
        # Quantities that are exact for flat panels whatever the triangulation
        a, c, n = h.faces_areas, h.faces_centers, h.faces_normals
        first = a @ c
        first[ax] = abs(first[ax])
        flux = a @ n
        flux[ax] = abs(flux[ax])
        vol = a @ (n * c)  # divergence-theorem volume components
        halves.append(np.concatenate([[a.sum()], first, flux, vol]))
    h1, h2 = halves
    scale = np.maximum(np.abs(h1), np.abs(h2)) + rtol * (np.abs(h1).max() + 1e-300)
    return bool(np.all(np.abs(h1 - h2) <= rtol * scale))


def detect_symmetry(mesh, *, rtol: float = 1e-3) -> list[str]:
    """Return the list of symmetry planes (``'xOz'`` (y=0), ``'yOz'`` (x=0)) of the mesh."""
    m = merged(mesh)
    if m.nb_faces == 0:
        return []
    return [p for p in ("xOz", "yOz") if _is_symmetric(m, p, rtol)]


def with_symmetry(mesh, planes: str | Iterable[str] = "auto", *, rtol: float = 1e-3):
    """Return a ``ReflectionSymmetricMesh`` exploiting the given (or detected) symmetry planes.

    The mesh is clipped by the symmetry plane(s) and only the half (quarter)
    is kept; Capytaine then solves a block-diagonalized system (about 2x / 4x
    faster). The mesh is returned unchanged if it is not symmetric.
    """
    RSM = _RSM()
    if isinstance(mesh, RSM):
        return mesh
    m = merged(mesh)
    found = detect_symmetry(m, rtol=rtol)
    if planes == "auto":
        planes = found
    else:
        planes = [planes] if isinstance(planes, str) else list(planes)
        missing = [p for p in planes if p not in found]
        if missing:
            raise ValueError(f"Mesh {m.name} is not symmetric with respect to {missing}")
    if not planes:
        return mesh
    # snap vertices lying numerically on the symmetry planes to avoid slivers
    V = m.vertices.copy()
    tol = 1e-5 * max(np.ptp(V, axis=0).max(), 1.0)
    for p in planes:
        ax = _PLANE_AXIS[p]
        V[np.abs(V[:, ax]) < tol, ax] = 0.0
    half = _Mesh()(V, m.faces, name=m.name, auto_check=False)
    if "xOz" in planes:
        half = half.clipped(origin=(0, 0, 0), normal=(0, -1, 0))
    if "yOz" in planes:
        half = half.clipped(origin=(0, 0, 0), normal=(-1, 0, 0))
    half = _Mesh()(half.vertices, half.faces, name=f"{m.name}_half", auto_check=False)
    if set(planes) == {"xOz", "yOz"}:
        return RSM(RSM(half, plane="xOz"), plane="yOz", name=m.name)
    return RSM(half, plane=planes[0], name=m.name)


# ---------------------------------------------------------------------------
# Coincident panels between bodies
# ---------------------------------------------------------------------------

def _innermost(mesh):
    """(plain half/quarter mesh, list of planes from outer to inner)."""
    RSM = _RSM()
    planes = []
    while isinstance(mesh, RSM):
        planes.append(mesh.plane)
        mesh = mesh.half
    return mesh, planes


def _rewrap(inner, planes, name=None):
    RSM = _RSM()
    for p in reversed(planes):
        inner = RSM(inner, plane=p)
    if name is not None:
        inner = inner.copy(name=name)
    return inner


def _points_on_surface(points: np.ndarray, normals: np.ndarray, mesh, tol: float) -> np.ndarray:
    """Mask of ``points`` lying on a face of ``mesh`` whose normal is opposite to ``normals``."""
    from scipy.spatial import cKDTree
    F = np.asarray(mesh.faces)
    V = mesh.vertices
    tris = np.concatenate([F[:, [0, 1, 2]], F[:, [0, 2, 3]]])
    owner = np.concatenate([np.arange(len(F)), np.arange(len(F))])
    valid = (tris[:, 1] != tris[:, 2]) & (tris[:, 0] != tris[:, 2])
    tris, owner = tris[valid], owner[valid]
    A, B, C = V[tris[:, 0]], V[tris[:, 1]], V[tris[:, 2]]
    cent = (A + B + C) / 3
    rad = np.max(np.linalg.norm(np.stack([A, B, C]) - cent, axis=2), axis=0)
    nb = mesh.faces_normals[owner]
    tree = cKDTree(cent)
    out = np.zeros(len(points), bool)
    for k, (p, n) in enumerate(zip(points, normals)):
        for t in tree.query_ball_point(p, rad.max() + tol):
            if n @ nb[t] > -0.99:
                continue
            if abs((p - A[t]) @ nb[t]) > tol:
                continue
            # barycentric test
            v0, v1, v2 = C[t] - A[t], B[t] - A[t], p - A[t]
            d00, d01, d11 = v0 @ v0, v0 @ v1, v1 @ v1
            d20, d21 = v2 @ v0, v2 @ v1
            den = d00 * d11 - d01 * d01
            if den <= 0:
                continue
            u = (d11 * d20 - d01 * d21) / den
            v = (d00 * d21 - d01 * d20) / den
            if u >= -1e-9 and v >= -1e-9 and u + v <= 1 + 1e-9:
                out[k] = True
                break
    return out


def coincident_panels(mesh_a, mesh_b, *, rtol: float = 1e-5) -> tuple[np.ndarray, np.ndarray]:
    """Panels of ``mesh_a`` (resp. ``mesh_b``) whose collocation point lies on a panel of
    the other mesh with opposite normal (overlapping walls, zero gap between two bodies).

    Such panels (e.g. the RM3 float inner wall and the spar column in WAMIT's GDF
    files) make Capytaine's influence matrices singular (NaN). For symmetric
    meshes, indices refer to the innermost half.
    """
    a, _ = _innermost(mesh_a)
    b, _ = _innermost(mesh_b)
    if a.nb_faces == 0 or b.nb_faces == 0:
        return np.zeros(0, int), np.zeros(0, int)
    scale = max(np.ptp(a.vertices, axis=0).max(), np.ptp(b.vertices, axis=0).max(), 1e-12)
    tol = rtol * scale
    ia = np.nonzero(_points_on_surface(a.faces_centers, a.faces_normals, b, tol))[0]
    ib = np.nonzero(_points_on_surface(b.faces_centers, b.faces_normals, a, tol))[0]
    return ia, ib


def remove_faces(mesh, indices):
    """Remove faces (indices into the innermost half for symmetric meshes)."""
    inner, planes = _innermost(mesh)
    keep = np.setdiff1d(np.arange(inner.nb_faces), indices)
    new = inner.extract_faces(keep, name=inner.name)
    return _rewrap(new, planes, name=getattr(mesh, "name", None))


# ---------------------------------------------------------------------------
# Quality
# ---------------------------------------------------------------------------

@dataclass
class MeshQuality:
    """Summary of simple mesh quality metrics (see :func:`mesh_quality`)."""
    nb_faces: int
    nb_triangles: int
    nb_quads: int
    area_min: float
    area_max: float
    max_radius: float
    mean_radius: float
    aspect_ratio_max: float
    aspect_ratio_mean: float
    nb_degenerate: int
    nb_non_planar: int
    volumes: tuple[float, float, float]
    open_edges: int
    nb_waterline_edges: int
    max_omega_accurate: float
    first_irregular_omega: float | None
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.warnings

    def __str__(self) -> str:
        lines = [f"faces={self.nb_faces} (tri={self.nb_triangles}, quad={self.nb_quads}) "
                 f"area=[{self.area_min:.3g}, {self.area_max:.3g}] max_radius={self.max_radius:.3g}",
                 f"aspect ratio max={self.aspect_ratio_max:.3g} mean={self.aspect_ratio_mean:.3g} "
                 f"degenerate={self.nb_degenerate} non_planar={self.nb_non_planar}",
                 f"volumes (x,y,z)={tuple(round(v, 4) for v in self.volumes)} open_edges={self.open_edges} "
                 f"waterline_edges={self.nb_waterline_edges}",
                 f"omega_max (8 panels/wavelength, deep water)={self.max_omega_accurate:.3g} rad/s"
                 + (f", first irregular omega~{self.first_irregular_omega:.3g} rad/s"
                    if self.first_irregular_omega else "")]
        lines += [f"WARNING: {w}" for w in self.warnings]
        return "\n".join(lines)


def mesh_quality(mesh, *, g: float = 9.81, water_depth: float = np.inf) -> MeshQuality:
    """Compute simple quality metrics of a (hull) mesh and flag common problems.

    Checks: degenerate panels, non-planar quads, aspect ratio, consistency of
    the three volume estimates (detects inward/mixed normals and holes), open
    (boundary) edges away from the waterline, and the maximum frequency that the
    panel size resolves (wavelength >= 8 panel radii... Capytaine's criterion).
    """
    m = merged(mesh)
    faces = np.asarray(m.faces)
    V = m.vertices
    P = V[faces]
    tri = faces[:, 2] == faces[:, 3]
    areas = m.faces_areas
    radii = m.faces_radiuses
    # aspect ratio: longest edge / (2*sqrt(area/pi)) normalised; use longest/shortest non-zero edge
    e = np.linalg.norm(P[:, [1, 2, 3, 0]] - P, axis=2)
    e_t = np.where(tri[:, None] & (np.arange(4)[None, :] == 2), np.nan, e)
    e_t = np.where(e_t < 1e-12, np.nan, e_t)
    with np.errstate(invalid="ignore", divide="ignore"):
        ar = np.nanmax(e_t, axis=1) / np.nanmin(e_t, axis=1)
    ar = np.nan_to_num(ar, nan=np.inf)
    degenerate = int(np.sum(areas < 1e-10 * max(areas.max(), 1e-300)))
    # non-planarity of quads
    nq = 0
    if (~tri).any():
        Q = P[~tri]
        n = np.cross(Q[:, 2] - Q[:, 0], Q[:, 3] - Q[:, 1])
        n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-300
        dev = np.abs(np.einsum("ij,ij->i", Q[:, 0] - Q.mean(axis=1), n))
        diag = np.linalg.norm(Q[:, 2] - Q[:, 0], axis=1)
        nq = int(np.sum(dev > 1e-3 * diag))
    # volumes via divergence theorem
    nrm = m.faces_normals
    c = m.faces_centers
    vols = tuple(float(np.sum(areas * nrm[:, i] * c[:, i])) for i in range(3))
    # open edges (boundary edges) not on the waterline
    edges = []
    for k in range(4):
        a, b = faces[:, k], faces[:, (k + 1) % 4]
        valid = a != b
        edges.append(np.sort(np.column_stack([a[valid], b[valid]]), axis=1))
    E = np.concatenate(edges)
    uniq, cnt = np.unique(E, axis=0, return_counts=True)
    bnd = uniq[cnt == 1]
    on_wl = np.all(np.abs(V[bnd][:, :, 2]) < 1e-6, axis=1) if len(bnd) else np.zeros(0, bool)
    on_bottom = (np.all(np.abs(V[bnd][:, :, 2] + water_depth) < 1e-6, axis=1)
                 if (len(bnd) and np.isfinite(water_depth)) else np.zeros(len(bnd), bool))
    open_edges = int(np.sum(~on_wl & ~on_bottom))
    nwl = int(np.sum(on_wl))
    lam_min = 8 * radii.max()
    omega_acc = float(np.sqrt(2 * np.pi * g / lam_min)) if lam_min > 0 else np.inf
    try:
        cpt = _cpt()
        b = cpt.FloatingBody(mesh=m)
        omega_irr = float(b.first_irregular_frequency_estimate(g=g)) if nwl else None
    except Exception:
        omega_irr = None
    warns = []
    if degenerate:
        warns.append(f"{degenerate} degenerate (zero-area) panels")
    if nq:
        warns.append(f"{nq} non-planar quadrilateral panels")
    if np.max(ar) > 20:
        warns.append(f"max aspect ratio {np.max(ar):.1f} > 20 (consider refine_mesh)")
    vmean = np.mean(vols)
    if vmean <= 0 and not on_bottom.any():
        warns.append("negative volume: normals probably point inward")
    elif np.ptp(vols) > 0.02 * abs(vmean) and not on_bottom.any():
        warns.append(f"inconsistent volume estimates {vols}: holes or flipped normals")
    if open_edges:
        warns.append(f"{open_edges} open (boundary) edges away from the waterline")
    return MeshQuality(
        nb_faces=int(m.nb_faces), nb_triangles=int(tri.sum()), nb_quads=int((~tri).sum()),
        area_min=float(areas.min()), area_max=float(areas.max()),
        max_radius=float(radii.max()), mean_radius=float(radii.mean()),
        aspect_ratio_max=float(np.max(ar)), aspect_ratio_mean=float(np.mean(ar[np.isfinite(ar)])),
        nb_degenerate=degenerate, nb_non_planar=nq, volumes=vols, open_edges=open_edges,
        nb_waterline_edges=nwl, max_omega_accurate=omega_acc, first_irregular_omega=omega_irr,
        warnings=warns,
    )


# ---------------------------------------------------------------------------
# Primitives (mainly for tests)
# ---------------------------------------------------------------------------

def sphere(radius: float = 1.0, center: Sequence[float] = (0, 0, 0), *, faces_max_radius: float | None = None,
           resolution: tuple[int, int] = (12, 24), name: str = "sphere"):
    """Sphere panel mesh (full, not clipped)."""
    cpt = _cpt()
    if faces_max_radius is not None:
        return cpt.mesh_sphere(radius=radius, center=tuple(center), faces_max_radius=faces_max_radius, name=name)
    return cpt.mesh_sphere(radius=radius, center=tuple(center), resolution=resolution, name=name)


def cylinder(radius: float = 1.0, length: float = 2.0, center: Sequence[float] = (0, 0, 0), *,
             vertical: bool = True, faces_max_radius: float | None = None,
             resolution: tuple[int, int, int] = (4, 24, 8), name: str = "cylinder"):
    """Closed cylinder (vertical axis by default) panel mesh."""
    cpt = _cpt()
    f = cpt.mesh_vertical_cylinder if vertical else cpt.mesh_horizontal_cylinder
    if faces_max_radius is not None:
        return f(radius=radius, length=length, center=tuple(center), faces_max_radius=faces_max_radius, name=name)
    return f(radius=radius, length=length, center=tuple(center), resolution=resolution, name=name)


def box(size: Sequence[float] = (1.0, 1.0, 1.0), center: Sequence[float] = (0, 0, 0), *,
        faces_max_radius: float | None = None, resolution: tuple[int, int, int] = (8, 8, 8),
        name: str = "box"):
    """Closed rectangular box panel mesh."""
    cpt = _cpt()
    if faces_max_radius is not None:
        return cpt.mesh_parallelepiped(size=tuple(size), center=tuple(center), faces_max_radius=faces_max_radius,
                                       name=name)
    return cpt.mesh_parallelepiped(size=tuple(size), center=tuple(center), resolution=resolution, name=name)
