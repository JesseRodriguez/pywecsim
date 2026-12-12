# BEM (WAMIT replacement)

::: wecsim.bem.solve
    options:
      members: [BodySpec, PreparedBody, prepare_body, run_bem, save_wecsim_nc, export_wamit, write_hydrostatics_dat, default_n_jobs, make_green_function]

::: wecsim.bem.wamit_like
    options:
      members: [run_case, load_config, frequencies_from_config]

::: wecsim.bem.mesh
    options:
      members: [load_mesh, save_mesh, read_gdf, write_gdf, load_gdf, GDFData, immersed_part, refine_mesh, generate_lid, detect_symmetry, with_symmetry, coincident_panels, remove_faces, mesh_quality, MeshQuality, sphere, cylinder, box, merged, translate, mesh_from_panels]
