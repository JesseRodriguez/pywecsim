# Top-level & objects

::: wecsim
    options:
      members: [run_case]
      show_root_heading: true

::: wecsim.run
    options:
      members: [wecSim, initialize]

::: wecsim.objects.simulation.simulationClass

::: wecsim.objects.body.bodyClass

::: wecsim.objects.connections
    options:
      members: [constraintClass, ptoClass, CONSTRAINT_BLOCKS, PTO_BLOCKS]

::: wecsim.objects.mooring.mooringClass

::: wecsim.objects.cable
    options:
      members: [cableClass, calc_cable_tension]
