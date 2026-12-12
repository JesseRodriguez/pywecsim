# Meshing

`wecsim.bem.mesh` wraps Capytaine's mesh classes with the operations a WAMIT user expects. It
reads WEC-Sim's geometry files and WAMIT `.gdf` files, clips at the free surface, refines,
adds a lid, detects symmetry and runs quality checks.

## Loading geometry

```python
from wecsim.bem import mesh

hull = mesh.load_mesh("geometry/float.stl", translation=(0, 0, -0.72))   # STL in the CG frame
hull = mesh.load_mesh("float.gdf")                                        # WAMIT low-order GDF
hull, lid = mesh.load_gdf("rm3.gdf", translation=(0, 0, -0.72))          # hull + WAMIT lid panels
```

| Function | Purpose |
|---|---|
| `load_mesh(path, file_format=None, translation=(0,0,0), scale=1.0, name=None)` | STL, OBJ, VTK, MSH, Nemoh `.dat`, WAMIT `.gdf`, HST, PNL ... |
| `read_gdf(path)` / `write_gdf(path, mesh_or_panels, ulen=1, g=9.81, isx=0, isy=0, ...)` | WAMIT low-order `.gdf` reader/writer (`GDFData`, symmetry flags `ISX`/`ISY` unfolded) |
| `load_gdf(path, translation=..., separate_lid=True, ...)` | returns `(hull, lid_or_None)`. WAMIT GDFs with `IRR=1` contain interior free-surface panels, which are separated from the hull and reused as the lid |
| `save_mesh(mesh, path)` | `.gdf` via `write_gdf`, other formats via meshio |
| `sphere`, `cylinder`, `box` | primitive shapes for quick studies |

!!! note "Frames"
    WEC-Sim's `geometry/*.stl` files are written **relative to the centre of gravity**. In a
    YAML case use `mesh_origin: cg` with the body's `cg`. In Python, translate by the CG when
    loading.

## Preparing the hull

`run_bem` does all of this for each `BodySpec`. The individual steps are available for
inspection:

```python
wet = mesh.immersed_part(hull, free_surface=0.0, water_depth=float("inf"))  # clip at z = 0 (and sea bed)
fine = mesh.refine_mesh(wet, max_edge_length=0.7)                           # split panels
lid = mesh.generate_lid(fine, z=0.0, omega_max=5.2)                         # interior lid (or None)
planes = mesh.detect_symmetry(fine)                                         # ['xOz', 'yOz']
sym = mesh.with_symmetry(fine, "auto")                                      # ReflectionSymmetricMesh
print(mesh.mesh_quality(fine, water_depth=float("inf")))
```

| Function | Notes |
|---|---|
| `immersed_part` | clips at the free surface (and the sea bed in finite depth) |
| `refine_mesh(mesh, max_edge_length)` | splits panels until no edge is longer than the target |
| `generate_lid(mesh, z=0.0 \| 'auto', faces_max_radius=None, omega_max=None)` | lid for irregular-frequency removal; `'auto'` puts it slightly below the free surface |
| `detect_symmetry` / `with_symmetry` | `xOz` (y = 0) and `yOz` (x = 0) planes; halves or quarters the BEM cost |
| `coincident_panels(a, b)` / `remove_faces` | find and remove zero-gap panels between bodies |
| `mesh_quality(mesh, g=9.81, water_depth=inf)` | `MeshQuality` with warnings (see below) |

## Mesh quality checks

`mesh_quality` returns a `MeshQuality` (`.ok` is `True` when there are no warnings):

| Metric | Why it matters |
|---|---|
| `nb_faces`, `nb_triangles`, `nb_quads`, `area_min/max` | size of the problem; degenerate panels |
| `max_radius`, `mean_radius` | panel size; sets `max_omega_accurate`, the highest frequency resolved with 8 panels per wavelength |
| `aspect_ratio_max/mean`, `nb_non_planar` | badly shaped panels degrade the integrals |
| `volumes (x, y, z)` | the three divergence-theorem volumes should agree; a mismatch means holes or flipped normals |
| `open_edges`, `nb_waterline_edges` | a watertight wetted hull has open edges only at the waterline |
| `first_irregular_omega` | first irregular frequency without a lid: use a lid if it is inside your range |

```text
>>> h = mesh.load_mesh("geometry/float.stl", translation=(0, 0, -0.72))   # RM3 float
>>> print(mesh.mesh_quality(mesh.refine_mesh(mesh.immersed_part(h), 0.7)))
faces=5328 (tri=5328, quad=0) area=[0.0303, 0.17] max_radius=0.435
aspect ratio max=4.07 mean=1.68 degenerate=0 non_planar=0
volumes (x,y,z)=(728.3817, 728.3817, 728.3817) open_edges=0 waterline_edges=196
omega_max (8 panels/wavelength, deep water)=4.21 rad/s, first irregular omega~1.93 rad/s
```

## Practical advice

- **Panel size:** `mesh_quality(...).max_omega_accurate` is the highest frequency with 8 panels
  per wavelength. WAMIT-quality results above it need a finer mesh. The RM3 validation used
  0.7 m (float) and 1.2 m (plate) panels up to \(\omega = 5.2\) rad/s.
- **Irregular frequencies:** keep `irregular_frequency_lid: true` for surface-piercing bodies.
  Without a lid, spikes appear in \(A\) and \(B\) at the interior sloshing frequencies (you can
  also post-process with `bemio.clean_bem`).
- **Thin plates and gaps:** use the `direct` method (default). Zero-thickness plates cannot be
  modelled by a closed-surface BEM, so give plates a real thickness. Zero gaps between bodies
  (coincident panels) are removed by default. See [Accuracy](accuracy.md#limitations).
- **Symmetry:** `symmetry: auto` is safe. It only uses planes that the clipped mesh really has,
  within `rtol = 1e-3`.
- **Generalized modes:** pass `generalized_modes={"bend1": f}` in `BodySpec` (Python API). WEC-Sim
  reads them as extra DOFs (`dof > 6`), see [Bodies](../user-guide/bodies.md).
