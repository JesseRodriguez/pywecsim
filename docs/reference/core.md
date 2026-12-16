# Solver core

::: wecsim.core.solver
    options:
      members: [ForcePlugin, Context, WecSimModel, BodyModel]

::: wecsim.core.hydro
    options:
      members: [ramp, Excitation, ConvolutionRadiation, ConvolutionSurface, StateSpaceRadiation]

::: wecsim.core.advanced
    options:
      members: [auto_plugins, MorisonPlugin, NonlinearHydroPlugin, YawExcitationPlugin, FullDirExcitationPlugin, QTFPlugin, GBMPlugin]

::: wecsim.core.heave_plate
    options:
      members: [heave_plate_table, heave_plate_law, heave_plate_coefficients]

::: wecsim.core.seabed
    options:
      members: [SeabedContactPlugin, FlatSeabed, PlaneSeabed, GridSeabed, make_seabed, seabed_contact_forces, spring_dashpot_impact, damping_for_restitution]

::: wecsim.core.multibody
    options:
      members: [MultibodySystem, Joint, RigidBody, joint_primitives, JOINT_LIBRARY]

::: wecsim.core.integrators
    options:
      members: [integrate_fixed, integrate_variable]

::: wecsim.core.postprocess
    options:
      members: [build_output]
