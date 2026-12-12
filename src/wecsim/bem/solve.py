"""High-level BEM driver: geometry -> Capytaine solve -> WEC-Sim-ready NetCDF.

This is pywecsim's replacement for the commercial WAMIT step of the WEC-Sim
workflow. The output is a Capytaine ``xarray.Dataset`` laid out exactly as in
WEC-Sim's ``examples/BEMIO/CAPYTAINE/*/main.py`` scripts, so that it can be read
by WEC-Sim's ``readCAPYTAINE.m`` (and pywecsim's ``wecsim.bemio.read_capytaine``):

* coordinates ``omega``, ``radiating_dof``, ``influenced_dof``, ``wave_direction``
  (radians), scalar ``rho``, ``g``, ``water_depth``, ``body_name`` (``"a+b"`` for
  multibody, dofs named ``"<body>__Surge"``...),
* ``added_mass``/``radiation_damping`` ``(omega, radiating_dof, influenced_dof)``
  including all body-to-body coupling terms (6Nb x 6Nb),
* ``diffraction_force``/``Froude_Krylov_force``/``excitation_force``
  (complex, split into a ``complex=['re','im']`` dimension on export),
* ``inertia_matrix`` and ``hydrostatic_stiffness`` ``(influenced_dof, radiating_dof)``,
* ``center_of_mass``/``center_of_buoyancy`` ``(body, space_coordinate)`` and
  ``volume`` ``(body)`` (the fallback names read by ``readCAPYTAINE.m``),
* optionally ``mean_drift_force`` and ``added_mass_inf`` (infinite-frequency added mass).

:func:`save_wecsim_nc` writes the NetCDF file and the Nemoh-style
``Hydrostatics[_i].dat``/``KH[_i].dat`` files next to it, as the reference
scripts do with ``capytaine.io.legacy.export_hydrostatics``.
"""
from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from . import mesh as _mesh

LOG = logging.getLogger(__name__)

RIGID_DOFS = ("Surge", "Sway", "Heave", "Roll", "Pitch", "Yaw")

__all__ = ["BodySpec", "PreparedBody", "prepare_body", "run_bem", "save_wecsim_nc",
           "export_wamit", "default_n_jobs", "RIGID_DOFS"]


def _cpt():
    return _mesh._cpt()


# ---------------------------------------------------------------------------
# Body specification
# ---------------------------------------------------------------------------

@dataclass
class BodySpec:
    """Description of one body of a BEM case.

    Parameters
    ----------
    mesh : capytaine mesh, or path to a mesh file (STL, GDF, Nemoh .dat, OBJ, VTK, ...).
    name : body name (default: file stem). Used for the dof names ``<name>__Surge``.
    cg : center of gravity (global frame, m).
    mesh_origin : ``"global"`` if the mesh coordinates are in the global (earth) frame,
        ``"cg"`` if they are relative to ``cg`` (WEC-Sim ``geometry/*.stl`` files and
        WAMIT ``.gdf`` files used with ``XBODY = cg``).
    translation : additional translation applied to the mesh (after ``mesh_origin``).
    dofs : ``"rigid6"`` (default) or a subset of ``RIGID_DOFS``.
    generalized_modes : optional mapping ``name -> mode`` of generalized body modes
        (WEC-Sim GBM) appended after the rigid dofs. A mode is a
        ``capytaine.CustomDof``, a callable ``f(xyz) -> (dx, dy, dz)`` or an array
        ``(nb_faces, 3)`` defined on the final (clipped/refined) hull mesh.
    rotation_center : center of rotation of the rigid dofs (default: ``cg``), as WAMIT
        ``XBODY`` = cg in WEC-Sim's examples.
    mass : body mass (kg); default: displaced mass (freely floating equilibrium).
    inertia : 3x3 inertia tensor about ``cg`` (kg m^2) or full 6x6 matrix; default:
        Capytaine's estimate assuming the displaced mass uniformly distributed on the hull.
    lid : ``None`` (use the run-level setting), ``True``/``False``, ``"auto"`` (lid slightly
        below the free surface, Capytaine's ``lowest_lid_position``) or a lid mesh.
    lid_faces_max_radius : panel size of the generated lid.
    max_panel_size : refine the clipped hull until no panel edge is longer than this (m).
    symmetry : ``False``, ``"auto"`` or a list of planes (``"xOz"``, ``"yOz"``) to exploit.
    """
    mesh: Any = None
    name: str | None = None
    cg: Sequence[float] = (0.0, 0.0, 0.0)
    mesh_origin: str = "global"
    translation: Sequence[float] = (0.0, 0.0, 0.0)
    dofs: str | Sequence[str] = "rigid6"
    generalized_modes: Mapping[str, Any] | None = None
    rotation_center: Sequence[float] | None = None
    mass: float | None = None
    inertia: Any = None
    lid: Any = None
    lid_faces_max_radius: float | None = None
    max_panel_size: float | None = None
    symmetry: Any = False
    stl_path: str | Path | None = None  # alias for ``mesh=path``

    def __post_init__(self):
        if self.mesh is None and self.stl_path is not None:
            self.mesh = self.stl_path
        if self.mesh is None:
            raise ValueError("BodySpec requires a mesh (object or file path)")
        if self.mesh_origin not in ("global", "cg"):
            raise ValueError("mesh_origin must be 'global' or 'cg'")
        if self.name is None:
            if isinstance(self.mesh, (str, Path)):
                self.name = Path(self.mesh).stem
            else:
                self.name = getattr(self.mesh, "name", None) or "body"
        self.cg = np.asarray(self.cg, dtype=float)


@dataclass
class PreparedBody:
    """A Capytaine ``FloatingBody`` ready for the BEM solve, with its hydrostatics."""
    spec: BodySpec
    body: Any                 # capytaine FloatingBody (immersed, with lid)
    hydrostatics_body: Any    # FloatingBody clipped at the free surface only
    volume: float
    center_of_buoyancy: np.ndarray
    mass: float
    waterplane_area: float
    quality: Any = None
    timings: dict = field(default_factory=dict)

    @property
    def name(self) -> str:
        return self.body.name


def _rigid_dofs(spec: BodySpec):
    cpt = _cpt()
    rc = np.asarray(spec.rotation_center if spec.rotation_center is not None else spec.cg, float)
    only = None if spec.dofs in ("rigid6", None) else list(spec.dofs)
    if only is not None:
        bad = [d for d in only if d not in RIGID_DOFS]
        if bad:
            raise ValueError(f"Unknown rigid dofs {bad}; valid: {RIGID_DOFS}")
    return cpt.rigid_body_dofs(only=only, rotation_center=rc)


def _generalized_dofs(spec: BodySpec):
    cpt = _cpt()
    from capytaine.bodies.dofs import AbstractDof
    out = {}
    for name, mode in (spec.generalized_modes or {}).items():
        if isinstance(mode, AbstractDof):
            out[name] = mode
        elif callable(mode):
            out[name] = cpt.CustomDof(motion=mode)
        else:
            out[name] = np.asarray(mode, float)
        if name in RIGID_DOFS:
            raise ValueError(f"generalized mode name {name!r} clashes with a rigid dof")
    return out


def _load(spec: BodySpec):
    """Return (hull_mesh_global_frame, gdf_lid_or_None)."""
    shift = np.asarray(spec.translation, float) + (spec.cg if spec.mesh_origin == "cg" else 0.0)
    m = spec.mesh
    if isinstance(m, (str, Path)):
        p = Path(m)
        if p.suffix.lower() == ".gdf":
            return _mesh.load_gdf(p, translation=shift, separate_lid=True, name=spec.name)
        return _mesh.load_mesh(p, translation=shift, name=spec.name), None
    return _mesh.translate(m, shift), None


def _user_inertia(spec: BodySpec, mass: float, dof_names: list[str]) -> np.ndarray:
    """6x6 (or larger) rigid-body mass matrix about the rotation center."""
    I = np.asarray(spec.inertia, float)
    n = len(dof_names)
    if I.shape == (n, n):
        return I
    if I.shape == (6, 6):
        M6 = I
    elif I.shape == (3, 3):
        rc = np.asarray(spec.rotation_center if spec.rotation_center is not None else spec.cg, float)
        r = spec.cg - rc
        S = np.array([[0, -r[2], r[1]], [r[2], 0, -r[0]], [-r[1], r[0], 0]])
        M6 = np.zeros((6, 6))
        M6[:3, :3] = mass * np.eye(3)
        M6[:3, 3:] = -mass * S
        M6[3:, :3] = mass * S
        M6[3:, 3:] = I - mass * S @ S  # parallel axis theorem
    else:
        raise ValueError(f"inertia must be 3x3, 6x6 or {n}x{n}, got {I.shape}")
    M = np.zeros((n, n))
    idx = [RIGID_DOFS.index(d) if d in RIGID_DOFS else -1 for d in dof_names]
    for i, a in enumerate(idx):
        for j, b in enumerate(idx):
            if a >= 0 and b >= 0:
                M[i, j] = M6[a, b]
    return M


def prepare_body(spec: BodySpec, *, rho: float = 1000.0, g: float = 9.81, water_depth: float = np.inf,
                 lid: Any = True, lid_z: float | str = 0.0, omega_max: float | None = None) -> PreparedBody:
    """Load, clip, (symmetrize), refine a body mesh, add a lid, dofs and hydrostatics."""
    cpt = _cpt()
    t0 = time.perf_counter()
    hull, gdf_lid = _load(spec)
    # hydrostatics need the closed hull up to the free surface; the BEM mesh additionally
    # drops panels resting on the sea bottom.
    hull_fs = _mesh.immersed_part(hull)
    hull_bem = _mesh.immersed_part(hull, water_depth=water_depth) if np.isfinite(water_depth) else hull_fs
    same = hull_bem is hull_fs or hull_bem.nb_faces == hull_fs.nb_faces
    planes: list[str] = []
    if spec.symmetry:
        planes = _mesh.detect_symmetry(hull_bem) if spec.symmetry in (True, "auto") else (
            [spec.symmetry] if isinstance(spec.symmetry, str) else list(spec.symmetry))
        if planes:
            hull_bem = _mesh.with_symmetry(hull_bem, planes)
            LOG.info("%s: exploiting symmetry planes %s", spec.name, planes)
    if spec.max_panel_size:
        hull_bem = _mesh.refine_mesh(hull_bem, spec.max_panel_size, name=spec.name)
    if same:
        hull_fs = hull_bem
    elif spec.max_panel_size:
        hull_fs = _mesh.refine_mesh(hull_fs, spec.max_panel_size)
    hull_bem = hull_bem.copy(name=spec.name)

    # ---- lid for irregular frequencies
    lid_opt = spec.lid if spec.lid is not None else lid
    lid_mesh = None
    if lid_opt is not False and lid_opt is not None:
        if hasattr(lid_opt, "nb_faces"):
            lid_mesh = lid_opt
        elif gdf_lid is not None and lid_opt is True and lid_z == 0.0:
            lid_mesh = gdf_lid  # WAMIT IRR=1 free-surface panels shipped with the GDF
            if planes:
                lid_mesh = _mesh.with_symmetry(lid_mesh, planes)
        else:
            z = "auto" if lid_opt == "auto" else lid_z
            lid_mesh = _mesh.generate_lid(hull_bem, z=z, faces_max_radius=spec.lid_faces_max_radius,
                                          omega_max=omega_max, g=g)

    dofs = dict(_rigid_dofs(spec))
    dofs.update(_generalized_dofs(spec))
    body = cpt.FloatingBody(mesh=hull_bem, lid_mesh=lid_mesh, dofs=dofs, center_of_mass=spec.cg,
                            mass=spec.mass, name=spec.name)

    # ---- hydrostatics (computed on the hull clipped at the free surface only)
    if same:
        hs_body = body
    else:
        hs_body = cpt.FloatingBody(mesh=hull_fs, dofs=dict(_rigid_dofs(spec)), center_of_mass=spec.cg,
                                   mass=spec.mass, name=spec.name)
    volume = float(hs_body.volume)
    cb = np.asarray(hs_body.center_of_buoyancy, float)
    mass = float(spec.mass) if spec.mass is not None else rho * volume
    dof_names = list(body.dofs)
    K = np.zeros((len(dof_names), len(dof_names)))
    try:
        Ks = hs_body.compute_hydrostatic_stiffness(rho=rho, g=g)
        for i, a in enumerate(dof_names):
            for j, b in enumerate(dof_names):
                if a in Ks.influenced_dof.values and b in Ks.radiating_dof.values:
                    K[i, j] = float(Ks.sel(influenced_dof=a, radiating_dof=b))
    except Exception as e:  # pragma: no cover
        LOG.warning("%s: hydrostatic stiffness failed (%s); set to zero", spec.name, e)
    if spec.inertia is not None:
        M = _user_inertia(spec, mass, dof_names)
    else:
        rigid_only = cpt.FloatingBody(mesh=hs_body.mesh, dofs=dict(_rigid_dofs(spec)), center_of_mass=spec.cg,
                                      mass=spec.mass, name=spec.name)
        Mr = rigid_only.compute_rigid_body_inertia(rho=rho)
        M = np.zeros_like(K)
        for i, a in enumerate(dof_names):
            for j, b in enumerate(dof_names):
                if a in Mr.influenced_dof.values and b in Mr.radiating_dof.values:
                    M[i, j] = float(Mr.sel(influenced_dof=a, radiating_dof=b))
    body.hydrostatic_stiffness = body.add_dofs_labels_to_matrix(K)
    body.inertia_matrix = body.add_dofs_labels_to_matrix(M)
    try:
        awp = float(hs_body.waterplane_area)
    except Exception:
        awp = 0.0
    pb = PreparedBody(spec=spec, body=body, hydrostatics_body=hs_body, volume=volume, center_of_buoyancy=cb,
                      mass=mass, waterplane_area=awp)
    pb.timings["prepare"] = time.perf_counter() - t0
    LOG.info("%s: %d hull panels%s, V=%.4g m3, cb=%s", spec.name, body.mesh.nb_faces,
             f" + {lid_mesh.nb_faces} lid panels" if lid_mesh is not None else "", volume, np.round(cb, 4))
    return pb


# ---------------------------------------------------------------------------
# Solve
# ---------------------------------------------------------------------------

def _handle_coincident_panels(prepared: list[PreparedBody], mode: str) -> None:
    cpt = _cpt()
    remove: dict[int, set] = {i: set() for i in range(len(prepared))}
    for i in range(len(prepared)):
        for j in range(i + 1, len(prepared)):
            ma, mb = prepared[i].body.mesh, prepared[j].body.mesh
            if _mesh._innermost(ma)[1] != _mesh._innermost(mb)[1]:
                ma_, mb_ = _mesh.merged(ma), _mesh.merged(mb)
                ia, ib = _mesh.coincident_panels(ma_, mb_)
                if len(ia):
                    raise ValueError(f"{len(ia)} coincident panels between bodies {prepared[i].name} and "
                                     f"{prepared[j].name} (with different symmetries); fix the meshes")
                continue
            ia, ib = _mesh.coincident_panels(ma, mb)
            if len(ia):
                if mode == "error":
                    raise ValueError(f"{len(ia)} coincident panels between bodies {prepared[i].name} and "
                                     f"{prepared[j].name}")
                LOG.warning("Removing %d coincident panel pairs between %s and %s (zero gap, no fluid)",
                            len(ia), prepared[i].name, prepared[j].name)
                remove[i].update(ia.tolist())
                remove[j].update(ib.tolist())
    for i, idx in remove.items():
        if not idx:
            continue
        pb = prepared[i]
        b = pb.body
        if any(isinstance(d, np.ndarray) for d in b.dofs.values()):
            raise ValueError(f"cannot remove coincident panels of {b.name}: dofs defined as arrays on the mesh")
        new = cpt.FloatingBody(mesh=_mesh.remove_faces(b.mesh, sorted(idx)), lid_mesh=b.lid_mesh, dofs=b.dofs,
                               center_of_mass=b.center_of_mass, mass=b.mass, name=b.name)
        new.inertia_matrix = b.inertia_matrix
        new.hydrostatic_stiffness = b.hydrostatic_stiffness
        pb.body = new


def make_green_function(green_function: Any = None):
    """Green function used by :func:`run_bem`.

    ``None``/``"default"``: Capytaine's Delhommeau Green function with a finer
    tabulation in the vertical direction (``tabulation_nz=1000``,
    ``tabulation_zmin=-500``, ``tabulation_nr=1000``). The stock tabulation produces
    isolated spikes in the coefficients of deeply submerged, large bodies (e.g. the
    RM3 heave plate at 29 m depth: up to 3% in A33 and 60% in B33 at single
    frequencies); the finer grid removes them at no measurable cost.
    ``"capytaine"``: Capytaine's stock ``Delhommeau()`` (bit-compatible with the
    reference datasets of WEC-Sim's ``examples/BEMIO/CAPYTAINE``).
    ``"hams"``: ``HAMS_GF()``. Any Green function object is passed through.
    """
    cpt = _cpt()
    if green_function is None or green_function == "default":
        return cpt.Delhommeau(tabulation_nr=1000, tabulation_nz=1000, tabulation_zmin=-500.0)
    if isinstance(green_function, str):
        key = green_function.lower()
        if key == "capytaine":
            return cpt.Delhommeau()
        if key == "hams":
            return cpt.HAMS_GF()
        raise ValueError(f"unknown green_function {green_function!r}")
    return green_function


def default_n_jobs() -> int:
    """Number of worker processes used by default (performance cores on Apple Silicon)."""
    try:
        import subprocess
        out = subprocess.run(["sysctl", "-n", "hw.perflevel0.physicalcpu"], capture_output=True, text=True,
                             timeout=2)
        n = int(out.stdout.strip())
        if n > 0:
            return n
    except Exception:
        pass
    return max(1, (os.cpu_count() or 2))


def _as_specs(bodies) -> list[BodySpec]:
    if isinstance(bodies, (BodySpec, PreparedBody)):
        bodies = [bodies]
    out = []
    for b in bodies:
        if isinstance(b, Mapping):
            b = BodySpec(**b)
        out.append(b)
    return out


def run_bem(bodies, omega: Sequence[float] | None = None, *,
            period: Sequence[float] | None = None,
            wave_directions: Sequence[float] = (0.0,),
            water_depth: float = np.inf, rho: float = 1000.0, g: float = 9.81,
            irregular_frequency_lid: bool | str = True, lid_z: float | str = 0.0,
            n_jobs: int | None = -1, n_threads: int | None = None,
            method: str = "direct", green_function: Any = None,
            infinite_frequency: bool = False, mean_drift: bool | str = False,
            radiating_dofs: Sequence[str] | None = None,
            coincident: str = "remove",
            progress_bar: bool = False, output: str | Path | None = None,
            check_wavelength: bool = True) -> Any:
    """Solve the first-order radiation/diffraction problem (the "WAMIT step").

    Parameters
    ----------
    bodies : list of :class:`BodySpec` (or dicts of its fields, or :class:`PreparedBody`).
        Several bodies are solved together (all hydrodynamic interactions, 6Nb x 6Nb).
    omega : wave angular frequencies (rad/s). Alternatively ``period`` (s).
    wave_directions : wave headings in **degrees** (WEC-Sim convention; 0 = waves
        travelling towards +x). Stored in radians in the dataset (Capytaine convention).
    water_depth : ``np.inf`` (deep water) or depth h > 0 (m).
    irregular_frequency_lid : add an interior lid on the free surface (``True``), slightly below
        it (``"auto"``) or none (``False``). WAMIT-shipped GDF lids are reused when present.
    method : ``"direct"`` (default; potential formulation as in WAMIT, markedly closer to WAMIT for
        thin structures such as the RM3 heave plate) or ``"indirect"`` (source formulation, Capytaine's
        default; required for mean drift, selected automatically when ``mean_drift`` is set).
    green_function : see :func:`make_green_function` (default: refined Delhommeau tabulation).
    n_jobs : number of parallel worker processes (joblib); ``-1`` = all performance cores,
        ``1`` = sequential (each solve then uses all threads).
    n_threads : threads per worker (default: cores // n_jobs).
    infinite_frequency : also solve the radiation problems at omega = inf and store
        ``added_mass_inf`` ``(radiating_dof, influenced_dof)``.
    mean_drift : ``"near_field"`` (or ``True``) / ``"far_field"``: also compute the mean drift
        force (``mean_drift_force`` ``(omega, wave_direction, influenced_dof)``) from the RAO of
        the freely floating bodies (no PTO/mooring). Requires the indirect method.
    coincident : what to do with coincident panels of two different bodies (zero gap, e.g.
        the RM3 float inner wall and the spar column in WAMIT's GDF files), which make the
        BEM matrices singular: ``"remove"`` (default; they bound no fluid) or ``"error"``.
    output : if given, the dataset is also saved with :func:`save_wecsim_nc`.

    Returns
    -------
    xarray.Dataset in Capytaine's layout (complex-valued forces), with hydrostatics.
    """
    import xarray as xr
    cpt = _cpt()
    if omega is None:
        if period is None:
            raise ValueError("run_bem needs omega or period")
        omega = 2 * np.pi / np.asarray(period, float)
    omega = np.sort(np.atleast_1d(np.asarray(omega, float)))
    dirs_rad = np.radians(np.atleast_1d(np.asarray(wave_directions, float)))
    t_start = time.perf_counter()

    prepared: list[PreparedBody] = []
    for b in _as_specs(bodies):
        if isinstance(b, PreparedBody):
            prepared.append(b)
        else:
            prepared.append(prepare_body(b, rho=rho, g=g, water_depth=water_depth,
                                         lid=irregular_frequency_lid, lid_z=lid_z, omega_max=omega.max()))
    names = [p.name for p in prepared]
    if len(set(names)) != len(names):
        raise ValueError(f"body names must be unique, got {names}")
    if len(prepared) > 1:
        _handle_coincident_panels(prepared, coincident)
    if len(prepared) == 1:
        body = prepared[0].body
    else:
        body = cpt.Multibody([p.body for p in prepared])
    t_prep = time.perf_counter() - t_start

    rdofs = list(body.dofs) if radiating_dofs is None else list(radiating_dofs)
    coords = {"omega": omega, "radiating_dof": rdofs, "wave_direction": dirs_rad,
              "water_depth": [float(water_depth)], "rho": [float(rho)], "g": [float(g)]}
    if mean_drift == "far_field":
        coords["theta"] = np.linspace(0, 2 * np.pi, 181)
    test_matrix = xr.Dataset(coords=coords)

    if mean_drift and method != "indirect":
        LOG.warning("mean drift requires the indirect method: switching method to 'indirect'")
        method = "indirect"
    solver = cpt.BEMSolver(method=method, green_function=make_green_function(green_function))

    n_problems = len(omega) * (len(rdofs) + len(dirs_rad))
    if n_jobs is None or n_jobs == -1:
        n_jobs = default_n_jobs()
    n_jobs = int(max(1, min(n_jobs, len(omega))))
    if n_threads is None:
        n_threads = max(1, default_n_jobs() // n_jobs)
    LOG.info("Solving %d problems (%d freqs x (%d dofs + %d dirs)) with n_jobs=%d, n_threads=%d",
             n_problems, len(omega), len(rdofs), len(dirs_rad), n_jobs, n_threads)
    keep_details = bool(mean_drift)
    t0 = time.perf_counter()
    ds = solver.fill_dataset(test_matrix, body, n_jobs=n_jobs, n_threads=n_threads, keep_details=keep_details,
                             progress_bar=progress_bar, _check_wavelength=check_wavelength)
    t_solve = time.perf_counter() - t0
    bad = np.isnan(ds["added_mass"]).all(dim=[d for d in ds["added_mass"].dims if d != "omega"])
    if bool(bad.any()):
        LOG.warning("BEM returned NaN at omega = %s rad/s (in finite depth Capytaine cannot solve kh < ~0.1); "
                    "readCAPYTAINE / wecsim.bemio.read_capytaine drop these frequencies",
                    np.round(ds.omega.values[bad.values], 4))

    if infinite_frequency:
        tm_inf = xr.Dataset(coords={"omega": [np.inf], "radiating_dof": rdofs,
                                    "water_depth": [float(water_depth)], "rho": [float(rho)], "g": [float(g)]})
        ds_inf = solver.fill_dataset(tm_inf, body, n_jobs=1, n_threads=default_n_jobs(),
                                     progress_bar=False, _check_wavelength=False)
        ds["added_mass_inf"] = ds_inf["added_mass"].squeeze("omega", drop=True).reset_coords(drop=True)
        ds["added_mass_inf"].attrs["long_name"] = "Added mass at infinite frequency"

    if mean_drift:
        ds = _add_mean_drift(ds, body, solver, mean_drift)
        drop = [v for v in ds.data_vars if v.startswith(("sources_", "potential_", "pressure_"))]
        ds = ds.drop_vars(drop)

    ds = _add_body_hydrostatics(ds, prepared, rho)
    ds = _reference_layout(ds)
    ds.attrs.update({
        "pywecsim_bem": "wecsim.bem.run_bem",
        "wave_direction_units": "rad",
        "n_jobs": int(n_jobs), "n_threads": int(n_threads),
        "time_prepare_s": round(t_prep, 3), "time_solve_s": round(t_solve, 3),
        "nb_panels": int(body.mesh.nb_faces),
        "nb_lid_panels": int(body.lid_mesh.nb_faces) if body.lid_mesh is not None else 0,
    })
    LOG.info("BEM solve done in %.1f s (prep %.1f s)", t_solve, t_prep)
    if output is not None:
        save_wecsim_nc(ds, output)
    return ds


_LAYOUT = {
    "added_mass": ("omega", "radiating_dof", "influenced_dof"),
    "radiation_damping": ("omega", "radiating_dof", "influenced_dof"),
    "diffraction_force": ("omega", "wave_direction", "influenced_dof"),
    "Froude_Krylov_force": ("omega", "wave_direction", "influenced_dof"),
    "excitation_force": ("omega", "wave_direction", "influenced_dof"),
    "inertia_matrix": ("influenced_dof", "radiating_dof"),
    "hydrostatic_stiffness": ("influenced_dof", "radiating_dof"),
    "added_mass_inf": ("radiating_dof", "influenced_dof"),
    "mean_drift_force": ("omega", "wave_direction", "influenced_dof"),
}


def _reference_layout(ds):
    """Dimension order of WEC-Sim's reference Capytaine files (examples/BEMIO/CAPYTAINE)."""
    for v, dims in _LAYOUT.items():
        if v in ds and set(ds[v].dims) == set(dims):
            ds[v] = ds[v].transpose(*dims)
    for c in ("radiating_dof", "influenced_dof"):
        ds[c] = ds[c].astype(str)
    return ds


def _add_mean_drift(ds, body, solver, kind):
    cpt = _cpt()
    from capytaine.post_pro.rao import rao as cpt_rao
    rao = cpt_rao(ds)
    if kind == "far_field":
        md = cpt.compute_far_field_mean_drift_force(ds, rao=rao)
        var = [v for v in md.data_vars if "mean_drift" in v][0]
    else:
        md = cpt.compute_near_field_mean_drift_force(ds, body, rao=rao, solver=solver)
        var = [v for v in md.data_vars if "mean_drift" in v][0]
    out = md[var]
    if "other_wave_direction" in out.dims:  # keep the unidirectional (diagonal) terms
        import xarray as xr
        out = xr.concat([out.sel(wave_direction=d, other_wave_direction=d, method="nearest").drop_vars(
            ["other_wave_direction"], errors="ignore") for d in out.wave_direction.values], dim="wave_direction")
        out = out.assign_coords(wave_direction=md.wave_direction.values)
    if np.iscomplexobj(out.values):
        out = out.real
    ds["mean_drift_force"] = out
    ds["mean_drift_force"].attrs.update(long_name=f"Mean drift force ({kind if kind != True else 'near_field'}) "
                                                  "per unit wave amplitude squared, freely floating RAO")
    return ds


def _add_body_hydrostatics(ds, prepared: list[PreparedBody], rho: float):
    import xarray as xr
    nb = len(prepared)
    names = [p.name for p in prepared]
    cog = np.array([p.spec.cg for p in prepared])
    cob = np.array([p.center_of_buoyancy for p in prepared])
    vol = np.array([p.volume for p in prepared])
    mass = np.array([p.mass for p in prepared])
    awp = np.array([p.waterplane_area for p in prepared])
    rc = np.array([np.asarray(p.spec.rotation_center if p.spec.rotation_center is not None else p.spec.cg, float)
                   for p in prepared])
    # WEC-Sim's readCAPYTAINE.m needs the Capytaine 2.x scalar ``body_name``
    # ("body1+body2" for a multibody); Capytaine 3 calls it ``body``.
    ds = ds.assign_coords(body_name="+".join(names))
    for v in ("center_of_mass", "center_of_buoyancy", "rotation_center", "volume", "disp_mass", "draught",
              "space_coordinate", "body"):
        if v in ds.variables:
            ds = ds.drop_vars(v)
    ds = ds.assign_coords(space_coordinate=("space_coordinate", ["x", "y", "z"]))
    if nb == 1:
        ds["center_of_mass"] = xr.DataArray(cog[0], dims=("space_coordinate",))
        ds["center_of_buoyancy"] = xr.DataArray(cob[0], dims=("space_coordinate",))
        ds["rotation_center"] = xr.DataArray(rc[0], dims=("space_coordinate",))
        ds["volume"] = xr.DataArray(vol[0])
        ds["mass"] = xr.DataArray(mass[0])
        ds["waterplane_area"] = xr.DataArray(awp[0])
    else:
        ds = ds.assign_coords(body=("body", names))
        ds["center_of_mass"] = xr.DataArray(cog, dims=("body", "space_coordinate"))
        ds["center_of_buoyancy"] = xr.DataArray(cob, dims=("body", "space_coordinate"))
        ds["rotation_center"] = xr.DataArray(rc, dims=("body", "space_coordinate"))
        ds["volume"] = xr.DataArray(vol, dims=("body",))
        ds["mass"] = xr.DataArray(mass, dims=("body",))
        ds["waterplane_area"] = xr.DataArray(awp, dims=("body",))
    ds["center_of_mass"].attrs.update(long_name="Center of gravity", units="m")
    ds["center_of_buoyancy"].attrs.update(long_name="Center of buoyancy", units="m")
    ds["volume"].attrs.update(long_name="Displaced volume", units="m3")
    ds["mass"].attrs.update(long_name="Body mass", units="kg")
    return ds


# ---------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------

def _sanitize_attrs(attrs: dict) -> dict:
    out = {}
    for k, v in attrs.items():
        if isinstance(v, (bool, np.bool_)):
            out[k] = int(v)
        elif isinstance(v, (int, np.integer)):
            out[k] = np.int32(v) if abs(int(v)) < 2 ** 31 else float(v)
        elif isinstance(v, (float, np.floating, str)):
            out[k] = v
        else:
            out[k] = str(v)
    return out


def _body_names(ds) -> list[str]:
    if "body" in ds.coords and ds["body"].ndim == 1:
        return [str(b) for b in ds["body"].values]
    return [str(ds["body_name"].values)]


def write_hydrostatics_dat(ds, directory: str | Path) -> list[Path]:
    """Write Nemoh-style ``Hydrostatics[_i].dat`` and ``KH[_i].dat`` (read by ``readCAPYTAINE.m``).

    Same format as ``capytaine.io.legacy.export_hydrostatics`` used by WEC-Sim's
    ``examples/BEMIO/CAPYTAINE/*/main.py``.
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    names = _body_names(ds)
    nb = len(names)
    dofs = [str(d) for d in ds["influenced_dof"].values]
    K = ds["hydrostatic_stiffness"].transpose("influenced_dof", "radiating_dof").values
    files = []
    for i, name in enumerate(names):
        cob = np.atleast_2d(ds["center_of_buoyancy"].values)[i]
        cog = np.atleast_2d(ds["center_of_mass"].values)[i]
        vol = float(np.atleast_1d(ds["volume"].values)[i])
        if nb == 1:
            idx = list(range(len(dofs)))
            hf, kf = directory / "Hydrostatics.dat", directory / "KH.dat"
        else:
            idx = [k for k, d in enumerate(dofs) if d.startswith(name + "__")]
            hf, kf = directory / f"Hydrostatics_{i}.dat", directory / f"KH_{i}.dat"
        with open(hf, "w") as fh:
            for j in range(3):
                fh.write(f"XF = {cob[j]:7.4f} - XG = {cog[j]:7.4f} \n")
            fh.write(f"Displacement = {vol:1.6E}\n")
        np.savetxt(kf, K[np.ix_(idx, idx)], fmt="%1.6E")
        files += [hf, kf]
    return files


def save_wecsim_nc(ds, path: str | Path, *, hydrostatics_dat: bool = True,
                   netcdf_format: str = "NETCDF3_64BIT_OFFSET") -> Path:
    """Save a :func:`run_bem` dataset as a Capytaine NetCDF file readable by ``readCAPYTAINE.m``.

    Complex variables are split along a ``complex = ['re', 'im']`` dimension
    (``capytaine.io.xarray.separate_complex_values``) and strings are stored as
    char arrays, exactly as in the reference files of
    ``WEC-Sim/examples/BEMIO/CAPYTAINE/*/outputs/*.nc`` (NetCDF-3 64-bit offset).
    With ``hydrostatics_dat=True`` the ``Hydrostatics*.dat``/``KH*.dat`` files are
    also written next to the ``.nc`` file (``readCAPYTAINE`` looks for them there first).
    """
    from capytaine.io.xarray import separate_complex_values
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    out = separate_complex_values(ds)
    for c in ("radiating_dof", "influenced_dof"):
        out[c] = out[c].astype(str)
    if "body_name" in out.variables:
        out["body_name"] = out["body_name"].astype(str)
    if "body" in out.coords and out["body"].ndim:
        out["body"] = out["body"].astype(str)
    for v in list(out.variables):
        if out[v].dtype == object:
            out[v] = out[v].astype(str)
        if out[v].dtype == bool:
            out[v] = out[v].astype(np.int8)
        out[v].attrs = _sanitize_attrs(out[v].attrs)
        out[v].encoding = {}
    out.attrs = _sanitize_attrs(out.attrs)
    if path.exists():
        path.unlink()
    out.to_netcdf(path, format=netcdf_format, engine="netcdf4" if netcdf_format.startswith("NETCDF") else None)
    if hydrostatics_dat:
        write_hydrostatics_dat(ds, path.parent)
    return path


def export_wamit(ds, prefix: str | Path, **kw) -> None:
    """Export to WAMIT-style output files (``.1``, ``.3``, ``.hst`` ...) via Capytaine."""
    cpt = _cpt()
    cpt.export_dataset(str(prefix), ds, format="wamit", **kw)
