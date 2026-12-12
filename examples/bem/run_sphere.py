"""Minimal pywecsim BEM example: a floating sphere, solved with Capytaine and saved for WEC-Sim/BEMIO."""
from pathlib import Path

import numpy as np

from wecsim.bem import BodySpec, mesh, run_bem, save_wecsim_nc

here = Path(__file__).parent
sphere = mesh.sphere(radius=5.0, center=(0, 0, 0), faces_max_radius=0.6)
print(mesh.mesh_quality(mesh.immersed_part(sphere)))
ds = run_bem([BodySpec(mesh=sphere, name="sphere", cg=(0, 0, -2.0), symmetry="auto")],
             omega=np.linspace(0.1, 3.0, 30), wave_directions=[0.0], water_depth=np.inf,
             infinite_frequency=True)
save_wecsim_nc(ds, here / "hydroData_sphere" / "sphere.nc")
print(ds.added_mass.sel(radiating_dof="Heave", influenced_dof="Heave").values)
print(f"solved in {ds.attrs['time_solve_s']} s")
