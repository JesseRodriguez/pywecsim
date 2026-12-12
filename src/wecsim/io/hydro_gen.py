"""Generate the BEMIO ``.h5`` files a WEC-Sim case needs by running its ``bemio.m`` scripts.

WEC-Sim_Applications ships only the raw BEM outputs (``*.out``, NEMOH/AQWA/Capytaine files) and a
``hydroData/bemio.m`` per data set; the ``.h5`` files are produced by running those scripts.
:func:`generate_hydro_data` finds the scripts a case (or a whole directory tree) needs and runs
them through the MATLAB translator (:func:`~wecsim.io.matlab_input.run_matlab_script`) with
``plotBEMIO`` disabled.
"""
from __future__ import annotations

import re
import time
import traceback
import warnings
from dataclasses import dataclass, field
from pathlib import Path

__all__ = ["generate_hydro_data", "find_bemio_scripts", "referenced_h5_files", "BemioRun"]

_H5_RE = re.compile(r"""['"]([^'"\n]*?\.h5)['"]""")


@dataclass
class BemioRun:
    script: str
    status: str                 # 'ran' | 'skipped' | 'failed'
    written: list = field(default_factory=list)
    error: str = ""
    seconds: float = 0.0

    def __str__(self):
        s = f"{self.status:7s} {self.script}"
        if self.written:
            s += f"  ({len(self.written)} h5)"
        if self.error:
            s += f"  -- {self.error}"
        return s


def referenced_h5_files(input_file) -> list[Path]:
    """Literal ``'*.h5'`` paths in a MATLAB file, resolved against its directory."""
    p = Path(input_file)
    text = p.read_text(errors="replace")
    text = "\n".join(line.split("%", 1)[0] for line in text.splitlines())
    out = []
    for m in _H5_RE.finditer(text):
        s = m.group(1)
        if "*" in s:
            continue
        out.append((p.parent / s).resolve())
    return out


def _scripts_in(d: Path) -> list[Path]:
    return sorted(d.glob("bemio*.m")) if d.is_dir() else []


def find_bemio_scripts(path) -> dict[Path, set[Path]]:
    """``{bemio script: set of referenced .h5 files expected from it}`` for a case/app dir."""
    path = Path(path).resolve()
    found: dict[Path, set[Path]] = {}
    if path.is_file():
        return {path: set()}
    inputs = sorted(path.rglob("wecSimInputFile*.m")) + sorted(path.rglob("*.m"))
    seen = set()
    for f in inputs:
        if f in seen or f.name.startswith("bemio"):
            continue
        seen.add(f)
        try:
            refs = referenced_h5_files(f)
        except OSError:
            continue
        for h in refs:
            for s in _scripts_in(h.parent):
                found.setdefault(s, set()).add(h)
    for s in list(_scripts_in(path)) + sorted(path.rglob("hydroData/bemio*.m")):
        found.setdefault(s.resolve(), set())
    return found


def _needed(script: Path, expected: set[Path]) -> bool:
    if expected:
        return not all(h.is_file() for h in expected)
    return not any(script.parent.glob("*.h5"))


def generate_hydro_data(path, *, force: bool = False, h5_dir=None, strict: bool = True,
                        plot: bool = False, verbose: bool = False) -> list[BemioRun]:
    """Run the ``bemio*.m`` scripts needed by ``path`` (a case dir, an application tree, a
    ``hydroData`` dir or a single script).

    A script is skipped when the ``.h5`` files the input files reference from its directory all
    exist (or, if nothing references it, when its directory already holds any ``.h5``), unless
    ``force``. ``h5_dir`` writes the generated files elsewhere (e.g. a temp dir for validation).
    Returns one :class:`BemioRun` per script."""
    from . import bemio_compat
    from .matlab_input import run_matlab_script

    results = []
    for script, expected in sorted(find_bemio_scripts(path).items()):
        if not force and h5_dir is None and not _needed(script, expected):
            results.append(BemioRun(str(script), "skipped"))
            continue
        n0 = len(bemio_compat.WRITTEN)
        t0 = time.perf_counter()
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                run_matlab_script(script, strict=strict, h5_dir=h5_dir, plot=plot)
            r = BemioRun(str(script), "ran", bemio_compat.WRITTEN[n0:])
        except Exception as e:  # report and continue with the other scripts
            tb = traceback.extract_tb(e.__traceback__)
            where = next((f"{Path(fr.filename).name}:{fr.lineno}" for fr in reversed(tb)
                          if "wecsim" in fr.filename or fr.filename.endswith(".m.py")), "")
            r = BemioRun(str(script), "failed", bemio_compat.WRITTEN[n0:],
                         f"{type(e).__name__}: {str(e)[:300]} [{where}]")
        r.seconds = time.perf_counter() - t0
        if verbose:
            print(r)
        results.append(r)
    return results
