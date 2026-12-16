# Controls & PTO-Sim

::: wecsim.controls
    options:
      members: [PassiveController, ReactiveController, LatchingController, DeclutchingController, CallableController, from_wecsim_controller]

::: wecsim.ptosim
    options:
      members: [ptoSimClass, setup_ptosim, make_block, PTOSimDiagram, Block, response_bus, run_prescribed]

::: wecsim.ptosim.electric
    options:
      members: [DirectDriveLinearGenerator, DirectDriveRotaryGenerator, ElectricGeneratorEC, SimpleDirectDrivePTO]

::: wecsim.ptosim.hydraulic
    options:
      members: [CheckValve, RectifyingCheckValve, CompressibleFluidPiston, GasChargedAccumulator, HydraulicMotor]

::: wecsim.ptosim.motion
    options:
      members: [RotaryToLinearCrank, RotaryToLinearAdjustableRod]

::: wecsim.ptosim.signals

::: wecsim.ptosim.chains
    options:
      members: [direct_drive_diagram, hydraulic_diagram, reactive_dd_diagram]

::: wecsim.pto.tendon
    options:
      members: [TendonPTOPlugin, identify_friction_inertia, damper_pair, friction_force, TableInverse]

