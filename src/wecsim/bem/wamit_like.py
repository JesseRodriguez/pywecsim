"""Run a BEM case from a simple YAML / JSON / dict configuration (the WAMIT replacement).

Example ``rm3.yaml``::

    name: rm3
    output_dir: hydroData          # relative to the config file
    rho: 1000.0
    g: 9.81
    water_depth: infinite          # or a depth in m
    frequencies: {start: 0.02, stop: 5.2, num: 260}   # rad/s; or omega: [...], or periods: [...]
    wave_directions: [0.0]         # degrees (WEC-Sim convention)
    irregular_frequency_lid: true  # true | false | auto
    infinite_frequency: true       # also store added_mass_inf
    mean_drift: false              # false | near_field | far_field
    solver: {n_jobs: -1, method: direct}
    bodies:
      - name: float
        mesh: geometry/float.stl   # STL, GDF, Nemoh .dat, OBJ, VTK ...
        mesh_origin: cg            # WEC-Sim geometry files are relative to the cg
        cg: [0, 0, -0.72]
        max_panel_size: 0.8
        symmetry: auto
      - name: spar
        mesh: geometry/plate.stl
        mesh_origin: cg
        cg: [0, 0, -21.29]
        max_panel_size: 1.5
        symmetry: auto

Run with ``python -m wecsim.bem.wamit_like rm3.yaml`` or :func:`run_case`. The
result is ``<output_dir>/<name>.nc`` (+ ``Hydrostatics_*.dat``/``KH_*.dat``) in the
layout expected by WEC-Sim's ``readCAPYTAINE.m`` / ``wecsim.bemio.read_capytaine``.
"""
from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from .solve import BodySpec, export_wamit, run_bem, save_wecsim_nc

LOG = logging.getLogger(__name__)

__all__ = ["load_config", "frequencies_from_config", "run_case", "main"]

_BODY_KEYS = {"mesh", "stl_path", "name", "cg", "mesh_origin", "translation", "dofs", "generalized_modes",
              "rotation_center", "mass", "inertia", "lid", "lid_faces_max_radius", "max_panel_size", "symmetry"}


def load_config(config: str | Path | Mapping[str, Any]) -> tuple[dict, Path]:
    """Return ``(config_dict, base_dir)``; YAML or JSON files are accepted."""
    if isinstance(config, Mapping):
        return dict(config), Path.cwd()
    path = Path(config)
    text = path.read_text()
    if path.suffix.lower() == ".json":
        cfg = json.loads(text)
    else:
        import yaml
        cfg = yaml.safe_load(text)
    return cfg, path.resolve().parent


def frequencies_from_config(cfg: Mapping[str, Any]) -> np.ndarray:
    """Angular frequencies (rad/s) from ``frequencies``/``omega``/``periods`` entries."""
    f = cfg.get("frequencies", cfg.get("omega"))
    if f is None and "periods" in cfg:
        return np.sort(2 * np.pi / np.asarray(cfg["periods"], float))
    if f is None:
        raise ValueError("config needs 'frequencies' (or 'omega' / 'periods')")
    if isinstance(f, Mapping):
        if "omega" in f:
            return np.asarray(f["omega"], float)
        if "periods" in f:
            return np.sort(2 * np.pi / np.asarray(f["periods"], float))
        if "step" in f:
            return np.arange(f["start"], f["stop"] + 0.5 * f["step"], f["step"], dtype=float)
        return np.linspace(float(f["start"]), float(f["stop"]), int(f["num"]))
    return np.asarray(f, float)


def _depth(v) -> float:
    if v is None or (isinstance(v, str) and v.lower() in ("inf", "infinite", "deep")):
        return np.inf
    return float(v)


def run_case(config: str | Path | Mapping[str, Any], *, output_dir: str | Path | None = None,
             overrides: Mapping[str, Any] | None = None):
    """Run a BEM case described by a config (path or dict). Returns ``(dataset, outputs)``.

    ``outputs`` maps ``"nc"`` (and ``"wamit"`` if requested) to the written paths.
    """
    cfg, base = load_config(config)
    if overrides:
        cfg.update(overrides)
    name = cfg.get("name", "bem")
    out_dir = Path(output_dir) if output_dir is not None else base / cfg.get("output_dir", ".")
    bodies = []
    for b in cfg["bodies"]:
        unknown = set(b) - _BODY_KEYS
        if unknown:
            raise ValueError(f"unknown body keys {sorted(unknown)}; allowed: {sorted(_BODY_KEYS)}")
        b = dict(b)
        for key in ("mesh", "stl_path"):
            if isinstance(b.get(key), str) and not Path(b[key]).is_absolute():
                b[key] = str(base / b[key])
        bodies.append(BodySpec(**b))
    solver = dict(cfg.get("solver", {}))
    omega = frequencies_from_config(cfg)
    t0 = time.perf_counter()
    ds = run_bem(
        bodies, omega,
        wave_directions=cfg.get("wave_directions", [0.0]),
        water_depth=_depth(cfg.get("water_depth", np.inf)),
        rho=float(cfg.get("rho", 1000.0)), g=float(cfg.get("g", 9.81)),
        irregular_frequency_lid=cfg.get("irregular_frequency_lid", True),
        lid_z=cfg.get("lid_z", 0.0),
        infinite_frequency=bool(cfg.get("infinite_frequency", False)),
        mean_drift=cfg.get("mean_drift", False),
        n_jobs=solver.get("n_jobs", -1), n_threads=solver.get("n_threads"),
        method=solver.get("method", "direct"),
        green_function=solver.get("green_function"),
        progress_bar=bool(cfg.get("progress_bar", False)),
    )
    LOG.info("case %s solved in %.1f s", name, time.perf_counter() - t0)
    outputs: dict[str, Path] = {}
    outs = cfg.get("outputs", {"nc": True})
    if outs.get("nc", True):
        outputs["nc"] = save_wecsim_nc(ds, out_dir / f"{name}.nc",
                                       hydrostatics_dat=outs.get("hydrostatics_dat", True))
    if outs.get("wamit", False):
        export_wamit(ds, out_dir / name)
        outputs["wamit"] = out_dir / name
    return ds, outputs


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="python -m wecsim.bem.wamit_like",
                                description="Run a WAMIT-like BEM case with Capytaine (pywecsim)")
    p.add_argument("config", help="YAML or JSON case file")
    p.add_argument("-o", "--output-dir", default=None)
    p.add_argument("-j", "--n-jobs", type=int, default=None)
    p.add_argument("-v", "--verbose", action="store_true")
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO if a.verbose else logging.WARNING, format="%(levelname)s %(message)s")
    ov = None
    if a.n_jobs is not None:
        cfg, _ = load_config(a.config)
        ov = {"solver": {**cfg.get("solver", {}), "n_jobs": a.n_jobs}}
    ds, outputs = run_case(a.config, output_dir=a.output_dir, overrides=ov)
    for k, v in outputs.items():
        print(f"{k}: {v}")
    print(f"solve time: {ds.attrs.get('time_solve_s')} s, panels: {ds.attrs.get('nb_panels')}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
