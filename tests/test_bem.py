"""Tests of wecsim.bem (WAMIT-replacement BEM front end).

Fast tests use small sphere meshes; full RM3/OSWEC validation runs are marked ``slow``.
"""
from __future__ import annotations

import os

import numpy as np
import pytest

cpt = pytest.importorskip("capytaine")
xr = pytest.importorskip("xarray")
os.environ.setdefault("CAPYTAINE_PROGRESS_BAR", "False")
cpt.set_logging("ERROR")

from wecsim.bem import BodySpec, mesh as M, run_bem, save_wecsim_nc  # noqa: E402


# ---------------------------------------------------------------------------
# mesh
# ---------------------------------------------------------------------------

def test_gdf_roundtrip(tmp_path):
    sph = M.immersed_part(M.sphere(1.0, faces_max_radius=0.3))
    p = M.write_gdf(tmp_path / "s.gdf", sph, shift=(0, 0, 0.5), header="sphere")
    gd = M.read_gdf(p)
    assert gd.npan == sph.nb_faces and gd.header == "sphere"
    hull, lid = M.load_gdf(p, translation=(0, 0, -0.5))
    assert lid is None
    np.testing.assert_allclose(np.sort(hull.faces_areas), np.sort(sph.faces_areas), rtol=1e-6)


def test_wamit_gdf_with_lid(ref):
    f = ref / "WEC-Sim/examples/BEMIO/WAMIT/RM3/float.gdf"
    if not f.exists():
        pytest.skip("RM3 gdf missing")
    hull, lid = M.load_gdf(f, translation=(0, 0, -0.72))
    assert hull.nb_faces == 1728 and lid.nb_faces == 1008  # rm3.out: 1728 panels, 1008 free-surface panels
    q = M.mesh_quality(hull)
    np.testing.assert_allclose(q.volumes, 725.833, rtol=1e-5)  # rm3.out VOLX/VOLY/VOLZ
    assert q.open_edges == 0
    assert np.all(lid.faces_normals[:, 2] < 0)
    assert M.detect_symmetry(hull) == ["xOz", "yOz"]


def test_refine_and_symmetry():
    box = M.immersed_part(M.box((4.0, 2.0, 2.0), (0, 0, -0.5), resolution=(2, 1, 1)))
    sym = M.with_symmetry(box)
    assert type(sym).__name__ == "ReflectionSymmetricMesh"
    r = M.refine_mesh(sym, 0.4)
    full = M.merged(r)
    P = full.vertices[full.faces]
    e = np.linalg.norm(P[:, [1, 2, 3, 0]] - P, axis=2)
    assert e.max() <= 0.4 + 1e-9
    q = M.mesh_quality(r)
    np.testing.assert_allclose(q.volumes, 4 * 2 * 1.5, rtol=1e-9)
    # triangle (STL-like) refinement keeps the volume and closes the surface
    tri = M.mesh_from_panels(np.concatenate([P[:, [0, 1, 2]], P[:, [0, 2, 3]]]))
    rt = M.refine_mesh(tri, 0.25)
    qt = M.mesh_quality(rt)
    np.testing.assert_allclose(qt.volumes, 12.0, rtol=1e-9)
    assert qt.open_edges == 0 and qt.aspect_ratio_max < 5


def test_lid_generation():
    sph = M.immersed_part(M.sphere(1.0, faces_max_radius=0.2))
    lid = M.generate_lid(sph)
    assert lid is not None and abs(lid.vertices[:, 2]).max() < 1e-12
    assert 0.8 * np.pi < lid.faces_areas.sum() < 1.2 * np.pi
    sub = M.sphere(0.5, (0, 0, -2), faces_max_radius=0.2)
    assert M.generate_lid(sub) is None


# ---------------------------------------------------------------------------
# solver (fast)
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def sphere_ds():
    sph = M.sphere(1.0, faces_max_radius=0.12)
    spec = BodySpec(mesh=sph, name="sphere", cg=(0, 0, -0.2), symmetry="auto")
    return run_bem([spec], omega=[0.8, 1.6, 2.4], wave_directions=[0.0, 45.0], n_jobs=1,
                   infinite_frequency=True)


def test_sphere_physics(sphere_ds):
    ds = sphere_ds
    rho, g = 1000.0, 9.81
    V = 2 / 3 * np.pi
    np.testing.assert_allclose(float(ds.volume), V, rtol=2e-2)
    K = ds.hydrostatic_stiffness.sel(influenced_dof="Heave", radiating_dof="Heave")
    np.testing.assert_allclose(float(K), rho * g * np.pi, rtol=2e-2)
    A = ds.added_mass.transpose("omega", "radiating_dof", "influenced_dof").values
    B = ds.radiation_damping.transpose("omega", "radiating_dof", "influenced_dof").values
    scale = np.abs(A).max()
    np.testing.assert_allclose(A, np.swapaxes(A, 1, 2), atol=2e-3 * scale)
    assert np.all(np.diagonal(B, axis1=1, axis2=2)[:, :3] >= -1e-6 * np.abs(B).max())
    # hemisphere heave added mass ~ 0.4-0.9 rho V in this range (Hulme 1982)
    a33 = ds.added_mass.sel(radiating_dof="Heave", influenced_dof="Heave").values / (rho * V)
    assert np.all((a33 > 0.3) & (a33 < 1.0))
    ainf = float(ds.added_mass_inf.sel(radiating_dof="Heave", influenced_dof="Heave")) / (rho * V)
    np.testing.assert_allclose(ainf, 0.5, atol=0.06)  # hemisphere: A33(inf) = rho V / 2
    # axisymmetry: excitation magnitude independent of heading
    fe = np.abs(ds.excitation_force.sel(influenced_dof="Heave"))
    np.testing.assert_allclose(fe.isel(wave_direction=0), fe.isel(wave_direction=1), rtol=2e-2)


def _check_readcapytaine_layout(nc):
    """The checks/permutes done by WEC-Sim's readCAPYTAINE.m, in Python."""
    import netCDF4
    d = netCDF4.Dataset(nc)
    d.set_auto_chartostring(False)  # raw char arrays, as MATLAB's ncread sees them
    assert d.file_format == "NETCDF3_64BIT_OFFSET"  # as the reference files
    req = ["complex", "body_name", "g", "rho", "water_depth", "influenced_dof", "radiating_dof", "omega",
           "wave_direction", "added_mass", "radiation_damping", "diffraction_force", "Froude_Krylov_force"]
    for v in req:
        assert v in d.variables, v
    cplx = [b"".join(r.compressed()).decode() for r in d["complex"][:]]
    assert cplx == ["re", "im"]
    body = b"".join(d["body_name"][:].compressed()).decode()
    names = body.split("+")
    rdofs = ["".join(c.decode() for c in r.compressed()) for r in d["radiating_dof"][:]]
    assert len(rdofs) >= 6 * len(names)
    for v in ("added_mass", "radiation_damping"):
        assert set(d[v].dimensions) == {"omega", "radiating_dof", "influenced_dof"}
    for v in ("diffraction_force", "Froude_Krylov_force"):
        assert set(d[v].dimensions) == {"complex", "omega", "wave_direction", "influenced_dof"}
    assert d["center_of_mass"].shape[-1] == 3 and "volume" in d.variables
    d.close()
    return names, rdofs


def test_save_wecsim_nc(sphere_ds, tmp_path):
    nc = save_wecsim_nc(sphere_ds, tmp_path / "sphere.nc")
    names, rdofs = _check_readcapytaine_layout(nc)
    assert names == ["sphere"] and rdofs[:3] == ["Surge", "Sway", "Heave"]
    assert (tmp_path / "Hydrostatics.dat").exists() and (tmp_path / "KH.dat").exists()
    kh = np.loadtxt(tmp_path / "KH.dat")
    np.testing.assert_allclose(kh[2, 2], float(sphere_ds.hydrostatic_stiffness.sel(influenced_dof="Heave",
                                                                                     radiating_dof="Heave")),
                               rtol=1e-6)
    from capytaine.io.xarray import merge_complex_values
    back = merge_complex_values(xr.load_dataset(nc))
    np.testing.assert_allclose(back.excitation_force.values, sphere_ds.excitation_force.values)


def test_multibody_and_config(tmp_path):
    cfg = {
        "name": "two",
        "water_depth": 20.0,
        "frequencies": {"start": 1.0, "stop": 2.0, "num": 2},
        "wave_directions": [0.0],
        "solver": {"n_jobs": 2},
        "bodies": [
            {"name": "a", "mesh": M.sphere(0.8, faces_max_radius=0.3), "cg": [0, 0, 0]},
            {"name": "b", "mesh": M.cylinder(0.5, 2.0, (3.0, 0, 0), faces_max_radius=0.3), "cg": [3.0, 0, -0.5]},
        ],
    }
    from wecsim.bem import run_case
    ds, out = run_case(cfg, output_dir=tmp_path)
    assert ds.added_mass.shape == (2, 12, 12)
    assert str(ds.body_name.values) == "a+b"
    names, rdofs = _check_readcapytaine_layout(out["nc"])
    assert names == ["a", "b"] and rdofs[6] == "b__Surge"
    for i in (0, 1):
        assert (tmp_path / f"Hydrostatics_{i}.dat").exists() and (tmp_path / f"KH_{i}.dat").exists()
    # interaction terms are present and (nearly) reciprocal
    a_ab = ds.added_mass.sel(radiating_dof="a__Surge", influenced_dof="b__Surge").values
    a_ba = ds.added_mass.sel(radiating_dof="b__Surge", influenced_dof="a__Surge").values
    assert np.all(np.abs(a_ab) > 0)
    np.testing.assert_allclose(a_ab, a_ba, rtol=0.05, atol=1e-3 * np.abs(ds.added_mass.values).max())


def test_generalized_mode():
    sph = M.sphere(1.0, faces_max_radius=0.3)
    spec = BodySpec(mesh=sph, name="s", dofs=["Heave"],
                    generalized_modes={"bulge": lambda p: (0.0, 0.0, p[0] ** 2)})
    ds = run_bem([spec], omega=[1.0], n_jobs=1)
    assert list(ds.radiating_dof.values) == ["Heave", "bulge"]
    assert np.isfinite(ds.added_mass.values).all()


# ---------------------------------------------------------------------------
# reference Capytaine case shipped with WEC-Sim (fast: few frequencies)
# ---------------------------------------------------------------------------

def test_reproduces_wecsim_capytaine_sphere(ref):
    d = ref / "WEC-Sim/examples/BEMIO/CAPYTAINE/sphere"
    if not (d / "outputs/sphere_hydrodynamics.nc").exists():
        pytest.skip("reference sphere case missing")
    from capytaine.io.xarray import merge_complex_values
    refds = merge_complex_values(xr.load_dataset(d / "outputs/sphere_hydrodynamics.nc"))
    om = refds.omega.values[[20, 60, 120]]
    spec = BodySpec(mesh=M.load_mesh(d / "sphere.dat"), name="floating_sphere", cg=(0, 0, -2.0))
    ds = run_bem([spec], omega=om, water_depth=50.0, n_jobs=1, green_function="capytaine",
                 method="indirect")  # settings of the reference script
    for v in ("added_mass", "radiation_damping"):
        a = ds[v].transpose("omega", "radiating_dof", "influenced_dof").values
        b = refds[v].sel(omega=om).transpose("omega", "radiating_dof", "influenced_dof").values
        np.testing.assert_allclose(a, b, rtol=1e-3, atol=1e-4 * np.abs(b).max())
    a = ds.excitation_force.values
    b = refds.excitation_force.sel(omega=om).transpose(*ds.excitation_force.dims).values
    np.testing.assert_allclose(a, b, rtol=1e-3, atol=1e-4 * np.abs(b).max())
    np.testing.assert_allclose(ds.hydrostatic_stiffness.values, refds.hydrostatic_stiffness.values,
                               rtol=1e-6, atol=1e-6 * np.abs(refds.hydrostatic_stiffness.values).max())
    np.testing.assert_allclose(ds.inertia_matrix.values, refds.inertia_matrix.values,
                               rtol=1e-6, atol=1e-6 * np.abs(refds.inertia_matrix.values).max())


def test_bemio_read_capytaine_roundtrip(sphere_ds, tmp_path):
    """Our NetCDF is consumed by wecsim.bemio.read_capytaine (port of readCAPYTAINE.m)."""
    rc = pytest.importorskip("wecsim.bemio.read_capytaine")
    nc = save_wecsim_nc(sphere_ds, tmp_path / "sphere.nc")
    hydro = rc.read_capytaine(nc)
    assert hydro.Nb == 1
    np.testing.assert_allclose(np.ravel(hydro.cg), [0, 0, -0.2], atol=1e-4)
    K33 = float(sphere_ds.hydrostatic_stiffness.sel(influenced_dof="Heave", radiating_dof="Heave"))
    np.testing.assert_allclose(np.asarray(hydro.Khs)[2, 2, 0], K33 / (1000 * 9.81), rtol=1e-5)
    A33 = sphere_ds.added_mass.sel(radiating_dof="Heave", influenced_dof="Heave").values
    np.testing.assert_allclose(np.asarray(hydro.A)[2, 2, :], A33 / 1000.0, rtol=1e-8)  # normalizeBEM: A/rho
