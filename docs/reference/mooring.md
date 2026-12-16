# Moorings

::: wecsim.mooring
    options:
      members: [make_mooring_model, make_mooring_models, linearize_mooring_model, mooring_point_motion, transfer_force_to_point]

::: wecsim.mooring.base.MooringModel

::: wecsim.mooring.matrix
    options:
      members: [MooringMatrixModel, MooringLookupTableModel]

::: wecsim.mooring.nlstatic
    options:
      members: [NonlinearStaticMooringModel, nonLinearStaticMooring, nonlinearStaticSetup, fminsearch, fminsearch_scipy]

::: wecsim.mooring.moordyn_coupling
    options:
      members: [MoorDynCoupler, MoorDynModel, read_moordyn_output, moordyn_linear_stiffness]

::: wecsim.mooring.moordyn_input
    options:
      members: [MoorDynInput, build_moordyn_input, apply_moordyn_patch, write_seafloor_file, read_seafloor_file]

::: wecsim.mooring.analytic
    options:
      members: [cantilever_elastica, cantilever_elastica_shape, cantilever_small_deflection, grounded_catenary, solve_grounded_catenary]
