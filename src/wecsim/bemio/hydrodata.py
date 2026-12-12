"""``HydroData``: the BEMIO ``hydro`` structure.

Mirrors the MATLAB ``hydro`` struct produced by ``readWAMIT``/``readNEMOH``/``readCAPYTAINE``/
``readAQWA`` and extended by ``radiationIRF``, ``radiationIRFSS`` and ``excitationIRF``. Field names
are kept *exactly* as in MATLAB so ported code reads like BEMIO. Arrays use MATLAB dimension order
(which is also what h5py sees in a BEMIO ``.h5`` file):

=================  =============================  ==========================================
field              shape                          meaning (normalisation as in normalizeBEM.m)
=================  =============================  ==========================================
code, file         str                            BEM code name, base file name
body               list[str] (Nb)                 body names
Nb, Nf, Nh         int                            # bodies, frequencies, headings
w, T               (Nf,)                          wave frequencies [rad/s], periods [s]
theta              (Nh,)                          wave headings [deg]
h, rho, g          float                          water depth (``inf`` = deep), density, gravity
Vo                 (Nb,)                          displaced volumes
cg, cb             (3, Nb)                        centre of gravity / buoyancy
dof                (Nb,) int                      dofs per body (6 + generalised modes)
Khs                (6, 6, Nb)                     hydrostatic stiffness / (rho g)
A, B               (ndof, ndof, Nf)               added mass / rho, damping / (rho w)
Ainf               (ndof, ndof)                   infinite-frequency added mass / rho
ex_*, sc_*, fk_*   (ndof, Nh, Nf)                 excitation / scattering / Froude-Krylov:
                                                  ``_re, _im, _ma`` / (rho g), ``_ph`` [rad]
md_mc/md_cs/md_pi  (ndof, Nh, Nf)                 mean drift (momentum cons./control surf./press.)
ra_K               (ndof, ndof, Nt)               radiation IRF / rho
ra_t, ra_w         (Nt,), (Nw,)                   IRF time and frequency vectors
ss_A               (ndof, ndof, Omax, Omax)       state-space realisation of ra_K
ss_B               (ndof, ndof, Omax, 1)
ss_C               (ndof, ndof, 1, Omax)
ss_D               (ndof, ndof)
ss_K               (ndof, ndof, Nt)               IRF reproduced by the SS model
ss_conv, ss_R2,    (ndof, ndof)                   status (1 conv, 2 hit Omax), R^2, order
ss_O                                              (written to .h5 as ``conv``, ``r2t``, ``it``)
ex_K               (ndof, Nh, Nt)                 excitation IRF / (rho g)
ex_t, ex_w         (Nt,), (Nw,)
gbm                (ndof, ndof, 4)                generalised body modes: mass, damping,
                                                  stiffness, hydrostatic stiffness
QTFs               list[Struct] (Nb)              second-order QTFs (``Sum``/``Diff`` lists per dof)
plotDofs, plotBodies, plotDirections              addDefaultPlotVars.m
=================  =============================  ==========================================

``None`` means "field not present" (MATLAB ``~isfield``); use :meth:`HydroData.isfield`.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field, fields
from typing import Any

import numpy as np

__all__ = ["HydroData"]


@dataclass
class HydroData:
    code: str | None = None
    file: str | None = None
    body: list[str] = field(default_factory=list)
    Nb: int = 0
    Nf: int = 0
    Nh: int = 0
    w: np.ndarray | None = None
    T: np.ndarray | None = None
    theta: np.ndarray | None = None
    h: float | None = None
    rho: float | None = None
    g: float | None = None
    Vo: np.ndarray | None = None
    cg: np.ndarray | None = None
    cb: np.ndarray | None = None
    dof: np.ndarray | None = None
    Khs: np.ndarray | None = None
    A: np.ndarray | None = None
    B: np.ndarray | None = None
    Ainf: np.ndarray | None = None
    ex_ma: np.ndarray | None = None
    ex_ph: np.ndarray | None = None
    ex_re: np.ndarray | None = None
    ex_im: np.ndarray | None = None
    sc_ma: np.ndarray | None = None
    sc_ph: np.ndarray | None = None
    sc_re: np.ndarray | None = None
    sc_im: np.ndarray | None = None
    fk_ma: np.ndarray | None = None
    fk_ph: np.ndarray | None = None
    fk_re: np.ndarray | None = None
    fk_im: np.ndarray | None = None
    md_mc: np.ndarray | None = None
    md_cs: np.ndarray | None = None
    md_pi: np.ndarray | None = None
    ra_K: np.ndarray | None = None
    ra_t: np.ndarray | None = None
    ra_w: np.ndarray | None = None
    ss_A: np.ndarray | None = None
    ss_B: np.ndarray | None = None
    ss_C: np.ndarray | None = None
    ss_D: np.ndarray | None = None
    ss_K: np.ndarray | None = None
    ss_conv: np.ndarray | None = None
    ss_R2: np.ndarray | None = None
    ss_O: np.ndarray | None = None
    ex_K: np.ndarray | None = None
    ex_t: np.ndarray | None = None
    ex_w: np.ndarray | None = None
    gbm: np.ndarray | None = None
    QTFs: list | None = None
    plotDofs: np.ndarray | None = None
    plotBodies: np.ndarray | None = None
    plotDirections: Any = None

    # -- MATLAB-ish conveniences -------------------------------------------------------------
    def isfield(self, name: str) -> bool:
        """``isfield(hydro, name)``: the field exists and is not ``None``."""
        return getattr(self, name, None) is not None

    def __getitem__(self, key: str) -> Any:
        return getattr(self, key)

    def __setitem__(self, key: str, value: Any) -> None:
        setattr(self, key, value)

    def __contains__(self, key: object) -> bool:
        return isinstance(key, str) and self.isfield(key)

    def copy(self) -> "HydroData":
        return copy.deepcopy(self)

    def to_dict(self) -> dict:
        return {f.name: getattr(self, f.name) for f in fields(self)}

    @classmethod
    def from_dict(cls, d: dict) -> "HydroData":
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in names})

    @property
    def ndof(self) -> int:
        """``sum(hydro.dof)``."""
        return int(np.sum(self.dof)) if self.dof is not None else 0

    def __repr__(self) -> str:  # compact
        parts = []
        for f in fields(self):
            v = getattr(self, f.name)
            if v is None:
                continue
            if isinstance(v, np.ndarray):
                parts.append(f"{f.name}=<{v.dtype}{list(v.shape)}>")
            elif isinstance(v, list) and len(v) > 4:
                parts.append(f"{f.name}=[{len(v)} items]")
            else:
                parts.append(f"{f.name}={v!r}")
        return "HydroData(" + ", ".join(parts) + ")"
