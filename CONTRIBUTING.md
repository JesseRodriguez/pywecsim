# Contributing to pywecsim

Thanks for your interest in improving pywecsim! Bug reports, ported cases, new features,
documentation fixes and validation results are all welcome.

## Development setup

```bash
git clone https://github.com/JesseRodriguez/pywecsim.git
cd pywecsim
uv venv --python 3.12 && source .venv/bin/activate     # or python -m venv .venv
uv pip install -e ".[all,test]"
scripts/fetch_reference_data.sh                        # WEC-Sim, WEC-Sim_Applications, MoorDyn -> ../ref
export PYWECSIM_REF="$(cd .. && pwd)/ref"              # optional; ../ref is the default
```

The reference repositories are pinned to the commits pywecsim is validated against. Tests that
need them are skipped when they are missing.

## Running the tests

```bash
pytest -m "not slow"          # ~290 fast tests: what CI runs
pytest                        # everything, including slow MoorDyn / MOST / application runs
pytest tests/test_regression_wecsim.py -q     # one file
```

Every change should keep the WEC-Sim regression tests passing. If your change alters numerical
results, explain why in the pull request and show the new agreement with WEC-Sim's stored outputs
(for example `python scripts/make_validation_figures.py`).

## Coding conventions

- **Mirror WEC-Sim.** User-facing classes and attributes use WEC-Sim's exact camelCase names and
  defaults (`simu.rampTime`, `body.hydroStiffness`, `pto.damping`), so a `wecSimInputFile.m`
  translates line by line. Internal helpers use snake_case.
- **Cite the source.** Docstrings name the WEC-Sim file (or Simulink block) a function mirrors.
  Deliberately reproduced WEC-Sim quirks are marked as such in a comment.
- **Indexing.** 0-based internally. Fields that mirror MATLAB values (`dofStart`, body numbers in
  `base`/`follower`) keep WEC-Sim's 1-based values and are converted where used.
- **Array layout.** Follow the dimension order h5py returns for a BEMIO `.h5` (the MATLAB order).
- **MATLAB numerics.** `interp1(...,'spline')` is not-a-knot (`CubicSpline(bc_type='not-a-knot')`),
  `interp1` defaults to linear, and `trapz`/`cumtrapz` follow MATLAB.
- **Dependencies.** Core: NumPy, SciPy, h5py, Matplotlib. Anything else must be an optional
  extra and imported lazily.
- **Python ≥ 3.11**, type hints where they help, no compiled extensions beyond pip wheels.
- **Extending.** New force models and Simulink-block ports should be `ForcePlugin` subclasses
  (see `docs/user-guide/plugins.md`), not changes to the solver core.

## Porting a WEC-Sim application or case

Follow `examples/applications/_common.py`:

1. `examples/applications/<AppPath>/run.py` with `main(short=False, outdir=None, show=False) -> dict`.
   It loads the **unmodified** case from the reference data (`load_case`), adds user Simulink
   blocks as plugins, runs, asserts its validation checks, and writes figures to `figures/`.
2. `short=True` must finish quickly; it runs in `tests/test_applications.py`. Set
   `SLOW = True` at module level if the short run still takes more than ~30 s.
3. A `README.md` with the physics, a *Simulink → Python* mapping table, the validation results
   and the known gaps. The docs site builds its applications gallery from these READMEs.

## Documentation

The site is built with MkDocs Material from `docs/` (`mkdocs.yml`). The applications gallery
and the tutorial notebooks (`examples/tutorials/*.ipynb`, rendered without execution) are added
at build time by `docs/hooks/pywecsim_docs.py`.

```bash
uv pip install -r docs/requirements.txt
mkdocs serve                  # http://127.0.0.1:8000
mkdocs build --strict         # must pass (CI)
```

API pages are generated from docstrings with mkdocstrings (NumPy style).

## Pull requests

1. Branch from `main` and keep each PR focused.
2. Add or update tests, plus docs for user-visible changes.
3. Run `pytest -m "not slow"` and `mkdocs build --strict` locally.
4. Describe what changed, why, and how it was validated against WEC-Sim.

## Licensing and attribution

pywecsim is released under the Apache-2.0 licence. It re-implements WEC-Sim (Apache-2.0, NREL and
Sandia) and ports code and data from WEC-Sim, WEC-Sim_Applications and MOST, as recorded in
`NOTICE`. When you port more WEC-Sim material, keep the attribution and cite the original file.
Capytaine (GPL-3.0) is an optional dependency and must stay optional and lazily imported. By
contributing you agree that your contribution is licensed under Apache-2.0.
