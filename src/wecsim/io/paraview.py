"""ParaView export (replaces source/functions/paraview/writeParaview*.m).

Writes, for each output time (decimated by ``simu.paraview['dt']``):

* ``<path>/bodies/body<i>_<name>/body<i>_<k>.vtp``  body STL (vertices relative to the CG, as in
  WEC-Sim geometry files) moved to the instantaneous pose
* ``<path>/waves/waves_<k>.vtp``                    free-surface grid from waveClass.waveElevationGrid
* ``<path>/mooring/...``                            MoorDyn line nodes when available
* ``<path>/<case>.pvd``                             a ParaView collection referencing all of the above

Usage::

    output = wecSim(...)
    write_paraview(output, simu, body, waves, path='vtk')
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from ..core.rotations import euler_xyz_to_rotmat


def _vtp(path, points, polys, point_data=None, cell_data=None):
    points = np.asarray(points, float)
    polys = np.asarray(polys, int)
    nv = polys.shape[1]
    lines = ['<?xml version="1.0"?>',
             '<VTKFile type="PolyData" version="0.1" byte_order="LittleEndian">',
             "<PolyData>",
             f'<Piece NumberOfPoints="{len(points)}" NumberOfPolys="{len(polys)}">',
             "<Points>", '<DataArray type="Float64" NumberOfComponents="3" format="ascii">',
             " ".join(f"{x:.6g}" for x in points.ravel()), "</DataArray>", "</Points>",
             "<Polys>", '<DataArray type="Int64" Name="connectivity" format="ascii">',
             " ".join(map(str, polys.ravel())), "</DataArray>",
             '<DataArray type="Int64" Name="offsets" format="ascii">',
             " ".join(map(str, nv * np.arange(1, len(polys) + 1))), "</DataArray>", "</Polys>"]
    for tag, data in (("PointData", point_data), ("CellData", cell_data)):
        if data:
            lines.append(f"<{tag}>")
            for name, arr in data.items():
                arr = np.asarray(arr, float)
                nc = 1 if arr.ndim == 1 else arr.shape[1]
                lines.append(f'<DataArray type="Float64" Name="{name}" NumberOfComponents="{nc}" format="ascii">')
                lines.append(" ".join(f"{x:.6g}" for x in arr.ravel()))
                lines.append("</DataArray>")
            lines.append(f"</{tag}>")
    lines += ["</Piece>", "</PolyData>", "</VTKFile>"]
    Path(path).write_text("\n".join(lines))


def _vtp_lines(path, points, cell_data=None):
    """PolyData polyline through ``points`` (one VTK line cell per segment)."""
    points = np.asarray(points, float)
    n = len(points)
    lines = ['<?xml version="1.0"?>',
             '<VTKFile type="PolyData" version="0.1" byte_order="LittleEndian">',
             "<PolyData>",
             f'<Piece NumberOfPoints="{n}" NumberOfLines="{max(n - 1, 0)}">',
             "<Points>", '<DataArray type="Float64" NumberOfComponents="3" format="ascii">',
             " ".join(f"{x:.6g}" for x in points.ravel()), "</DataArray>", "</Points>",
             "<Lines>", '<DataArray type="Int64" Name="connectivity" format="ascii">',
             " ".join(f"{j} {j + 1}" for j in range(n - 1)), "</DataArray>",
             '<DataArray type="Int64" Name="offsets" format="ascii">',
             " ".join(str(2 * (j + 1)) for j in range(n - 1)), "</DataArray>", "</Lines>"]
    if cell_data:
        lines.append("<CellData>")
        for name, arr in cell_data.items():
            lines.append(f'<DataArray type="Float64" Name="{name}" format="ascii">')
            lines.append(" ".join(f"{x:.6g}" for x in np.asarray(arr, float).ravel()))
            lines.append("</DataArray>")
        lines.append("</CellData>")
    lines += ["</Piece>", "</PolyData>", "</VTKFile>"]
    Path(path).write_text("\n".join(lines))


def _pose_matrix(pos6):
    a, b, c = pos6[3:6]
    return euler_xyz_to_rotmat(a, b, c), np.asarray(pos6[:3], float)


def write_paraview(output, simu, body, waves=None, path=None, start=None, end=None, dt=None,
                   domainSize=None, grid=50, case_name="wecsim"):
    """Write VTK files of the simulation for ParaView. Returns the .pvd path."""
    from .stl import read_stl
    pv = getattr(simu, "paraview", {}) or {}
    path = Path(path or pv.get("path") or "vtk")
    path.mkdir(parents=True, exist_ok=True)
    bodies = output.bodies if hasattr(output, "bodies") else output["bodies"]
    get = (lambda o, k: o[k] if isinstance(o, dict) else getattr(o, k))
    t = np.asarray(get(bodies[0], "time"), float).ravel()
    start = pv.get("startTime") if start is None else start
    end = pv.get("endTime") if end is None else end
    dt = pv.get("dt") if dt is None else dt
    start = t[0] if start is None else start
    end = t[-1] if end is None else end
    dt = (t[1] - t[0]) if (dt is None and len(t) > 1) else (dt or 1.0)
    want = np.arange(start, end + 1e-9, dt)
    idx = np.unique([int(np.argmin(np.abs(t - w))) for w in want])
    entries = []
    blist = list(body) if isinstance(body, (list, tuple)) else [b for b in body]
    for i, b in enumerate(blist):
        if b.geometryFile in (None, "", "NONE") or not os.path.exists(b.geometryFile):
            continue
        V, F = read_stl(b.geometryFile)
        d = path / "bodies" / f"body{i+1}_{b.name or i+1}"
        d.mkdir(parents=True, exist_ok=True)
        pos = np.asarray(get(bodies[i], "position"), float)
        # simu.pressure = 1: per-cell pressures as cell data (writeParaviewBody.m)
        press = {}
        for key, name in (("cellPressures_hydrostatic", "hydrostatic_pressure"),
                          ("cellPressures_waveLinear", "linear_wave_pressure"),
                          ("cellPressures_waveNonLinear", "nonlinear_wave_pressure")):
            try:
                arr = np.asarray(get(bodies[i], key), float)
            except (KeyError, AttributeError):
                continue
            if arr.ndim == 2 and arr.shape == (len(t), len(F)):
                press[name] = arr
        for k, n in enumerate(idx):
            R, r = _pose_matrix(pos[n])
            P = V @ R.T + r
            fn = d / f"body{i+1}_{k}.vtp"
            _vtp(fn, P, F, cell_data={nm: a[n] for nm, a in press.items()} or None)
            entries.append((t[n], f"body{i+1}", fn))
    if waves is not None and hasattr(waves, "waveElevationGrid"):
        L = domainSize or getattr(simu, "domainSize", 200.0)
        xs = np.linspace(-L / 2, L / 2, grid)
        X, Y = np.meshgrid(xs, xs)
        quads = []
        for j in range(grid - 1):
            for i in range(grid - 1):
                a = j * grid + i
                quads.append([a, a + 1, a + grid + 1, a + grid])
        quads = np.array(quads)
        d = path / "waves"
        d.mkdir(parents=True, exist_ok=True)
        for k, n in enumerate(idx):
            try:
                Z = np.asarray(waves.waveElevationGrid(t[n], X, Y, n + 1, simu.gravity), float)
            except Exception:
                Z = np.zeros_like(X)
            P = np.column_stack([X.ravel(), Y.ravel(), Z.ravel()])
            fn = d / f"waves_{k}.vtp"
            _vtp(fn, P, quads, point_data={"elevation": Z.ravel()})
            entries.append((t[n], "waves", fn))
    # MoorDyn lines (writeParaviewMooring.m): node positions Node<j>p[xyz] of output.moorDyn
    moordyn = getattr(output, "moorDyn", None) if not isinstance(output, dict) else output.get("moorDyn")
    for im, md in enumerate(moordyn or [], start=1):
        keys = md.keys() if hasattr(md, "keys") else []
        for ln in sorted((k for k in keys if k.startswith("Line") and k[4:].isdigit()), key=lambda k: int(k[4:])):
            L = md[ln]
            if not L or "Time" not in L or "Node0px" not in L:
                continue
            tl = np.asarray(L["Time"], float).ravel()
            nn = 0
            while f"Node{nn}px" in L:
                nn += 1
            # segment tensions: MoorDyn v2 numbers them Seg1..Seg<n>, v1 Seg0..Seg<n-1>
            seg = next((s for s in (list(range(1, nn)), list(range(nn - 1)))
                        if s and all(f"Seg{k}Te" in L for k in s)), [])
            d = path / "mooring" / f"mooring{im}_{ln}"
            d.mkdir(parents=True, exist_ok=True)
            for k, n in enumerate(idx):
                P = np.array([[np.interp(t[n], tl, np.asarray(L[f"Node{j}p{c}"], float).ravel())
                               for c in "xyz"] for j in range(nn)])
                cd = ({"tension": [np.interp(t[n], tl, np.asarray(L[f"Seg{s}Te"], float).ravel())
                                   for s in seg]} if seg else None)
                fn = d / f"{ln}_{k}.vtp"
                _vtp_lines(fn, P, cell_data=cd)
                entries.append((t[n], f"mooring{im}_{ln}", fn))
    pvd = path / f"{case_name}.pvd"
    parts = sorted({e[1] for e in entries})
    lines = ['<?xml version="1.0"?>', '<VTKFile type="Collection" version="0.1">', "<Collection>"]
    for tt, part, fn in entries:
        lines.append(f'<DataSet timestep="{tt:.6g}" part="{parts.index(part)}" file="{os.path.relpath(fn, path)}"/>')
    lines += ["</Collection>", "</VTKFile>"]
    pvd.write_text("\n".join(lines))
    return pvd
