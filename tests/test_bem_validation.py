"""Slow validation of wecsim.bem against WEC-Sim's WAMIT results (rm3.h5).

Full plots/tables: ``examples/bem/validation/validate_wamit.py``.
"""
from __future__ import annotations

import os

import numpy as np
import pytest

pytest.importorskip("capytaine")
h5py = pytest.importorskip("h5py")
os.environ.setdefault("CAPYTAINE_PROGRESS_BAR", "False")

from wecsim.bem import BodySpec, run_bem  # noqa: E402

pytestmark = pytest.mark.slow
RHO, G = 1000.0, 9.81


def _wamit(h5file, body, n_b):
    h = h5py.File(h5file, "r")
    w = h["simulation_parameters/w"][()].ravel()
    g = h[f"body{body}"]
    A = g["hydro_coeffs/added_mass/all"][()] * RHO
    B = g["hydro_coeffs/radiation_damping/all"][()] * RHO * w
    F = (g["hydro_coeffs/excitation/re"][()] + 1j * g["hydro_coeffs/excitation/im"][()]) * RHO * G
    return w, A, B, F


def _err(ours, w, w_ref, theirs):
    ref = np.interp(w, w_ref, theirs)
    return np.max(np.abs(ours - ref)) / np.max(np.abs(ref))


def test_rm3_gdf_vs_wamit(ref):
    W = ref / "WEC-Sim/examples/BEMIO/WAMIT/RM3"
    h5 = ref / "WEC-Sim/examples/RM3/hydroData/rm3.h5"
    if not (W / "float.gdf").exists() or not h5.exists():
        pytest.skip("RM3 data missing")
    omega = np.linspace(0.2, 3.0, 15)
    specs = [BodySpec(mesh=W / "float.gdf", name="float", cg=(0, 0, -0.72), mesh_origin="cg", symmetry="auto"),
             BodySpec(mesh=W / "spar.gdf", name="spar", cg=(0, 0, -21.29), mesh_origin="cg", symmetry="auto")]
    ds = run_bem(specs, omega=omega)
    # float: everything within a few % of the peak value
    w_ref, A, B, F = _wamit(h5, 1, 2)
    sel = dict(radiating_dof="float__Heave", influenced_dof="float__Heave")
    assert _err(ds.added_mass.sel(**sel).values, omega, w_ref, A[2, 2]) < 0.03
    assert _err(ds.radiation_damping.sel(**sel).values, omega, w_ref, B[2, 2]) < 0.03
    for i, d in [(0, "Surge"), (2, "Heave"), (4, "Pitch")]:
        fe = np.abs(ds.excitation_force.sel(influenced_dof=f"float__{d}").isel(wave_direction=0).values)
        assert _err(fe, omega, w_ref, np.abs(F[i, 0])) < 0.03, d
    # spar (0.1 m thick heave plate; the default direct method matches WAMIT within ~1%,
    # the indirect method is ~5% low on A33)
    w_ref, A, B, F = _wamit(h5, 2, 2)
    sel = dict(radiating_dof="spar__Heave", influenced_dof="spar__Heave")
    assert _err(ds.added_mass.sel(**sel).values, omega, w_ref, A[2, 8]) < 0.03
    for i, d in [(0, "Surge"), (2, "Heave"), (4, "Pitch")]:
        fe = np.abs(ds.excitation_force.sel(influenced_dof=f"spar__{d}").isel(wave_direction=0).values)
        assert _err(fe, omega, w_ref, np.abs(F[i, 0])) < 0.03, d
