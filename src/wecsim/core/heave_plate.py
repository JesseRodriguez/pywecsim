"""Published heave-plate drag and added-mass coefficients versus the Keulegan-Carpenter number.

The datasets below are digitised from the cited figures (provenance of every table in its
``source`` entry) and are used through :mod:`wecsim.core.coefficients` as built-in KC laws
``"heave_plate:<name>"`` (absolute Cd or Ca, log-KC interpolation, power-law extrapolation
below the smallest measured KC over at most a factor :data:`EXTRAP_FACTOR` in KC (and not below
:data:`KC_MIN`), constant beyond).  KC is
always ``2 pi a / D`` (oscillation amplitude ``a``, plate diameter or width ``D``).  Brown et al.
(projected area normal to the flow), Li et al. (plate area) and Tao & Thiagarajan (disk area)
reference Cd to the plate area projected normal to the motion; **D5 states neither its reference
area nor its KC length** (it cites a Morison formulation only), so for an annular plate such as
the Triton ring the choice between the annulus and the full disc (a factor 3 at ID/OD 0.82) and
between OD and ID is an assumption of the user (see ``reference_area`` in the D5 entries).  The
added-mass coefficients have *different* reference masses (see ``ca_reference``) and are only
comparable within one dataset.

Choosing a dataset is a geometry decision, not a fit: :data:`HEAVE_PLATE_DATA` records the
plate shape, thickness ratio, edge, frequency parameter beta = D^2 f / nu, and Reynolds number
of each source.  :func:`heave_plate_coefficients` builds the ``coefficients`` dict of a
Morison element set for a given dataset.

Sources
-------
* D5: Oscilla Power / NREL / Sandia (2018), *Triton: numerical survivability report* (MHKDR
  submission 303, D5), Fig. 6 (heave Cd and Ca of the Triton reaction ring, forced oscillation
  at 1:75-1:36 scale, Re 1e3-2e4, with full-scale CFD points) and Fig. 8 (surge, 1:75).
* Brown, Thomson & Rusch (2018), "Hydrodynamic coefficients of heave plates, with application
  to wave energy conversion", IEEE J. Oceanic Eng. 43(4):983-996, doi:10.1109/JOE.2017.2762258,
  Fig. 9 (constant coefficients, Oscillator 30.5 cm plates, beta 2.3e4-3.7e5; miniWEC 1.5 m
  plates) and Table IV (miniWEC constant coefficients).
* Li, Liu, Zhao & Teng (2013), "Experimental investigation of the hydrodynamic characteristics
  of heave plates using forced oscillation", Ocean Eng. 66:82-91,
  doi:10.1016/j.oceaneng.2013.04.012, Fig. 7 (Plate 1: 400 mm square, t = 5 mm, rectangular
  edge, depth 1.0 m, f = 0.2-1.0 Hz).
* Tao & Thiagarajan (2003b), "Low KC flow regimes of oscillating sharp edges. II. Hydrodynamic
  forces", Appl. Ocean Res. 25:53-62, doi:10.1016/S0141-1187(03)00046-4, Fig. 3 (numerical
  form-drag coefficient of a disk on a cylinder, t_d/D_d = 0.0104, 0.0417, 0.1, beta =
  158 463) and Eq. (12)-(14) (Cd = 4.0 KC^-1/4 for thin disks); Part I (Appl. Ocean Res.
  25:21-35, doi:10.1016/S0141-1187(03)00031-2) defines the vortex-shedding regimes (no
  coefficient data).
* Graham (1980), J. Fluid Mech. 97:331-346: 2-D sharp edge Cd = 11.8 KC^-1/3 (quoted in Tao &
  Thiagarajan 2003b, Eq. 12).
"""
from __future__ import annotations

import numpy as np

#: lower KC limit of the power-law extrapolation (below it the coefficient is held constant)
KC_MIN = 0.05
#: the power-law extrapolation extends at most this factor below the smallest measured KC
EXTRAP_FACTOR = 3.0


def _a(x):
    return np.asarray(x, float)


#: Digitised datasets. ``kc``/``cd``/``ca`` arrays (``ca`` may be None); ``source`` records the
#: figure and the reading method.
HEAVE_PLATE_DATA = {
    # ------------------------------------------------------------------ Triton reaction ring (D5)
    "triton_d5_heave": dict(
        kc=_a([0.52, 1.05, 1.57, 2.09, 2.62, 3.14, 3.67, 4.19, 4.71, 5.24, 5.76, 6.28]),
        cd=_a([5.5, 4.0, 3.2, 2.6, 2.45, 2.2, 2.0, 1.9, 1.8, 1.65, 1.6, 1.5]),
        ca=_a([2.9, 2.85, 2.85, 2.85, 2.85, 2.8, 2.8, 2.85, 2.8, 2.8, 2.8, 2.78]),
        ca_reference="not stated (matches the BEM added mass on the ring's displaced volume)",
        geometry="Triton 1:30-family reaction ring: open-cell annulus, ID/OD 0.82, height/OD 0.18",
        kc_definition="2 pi a / OD (assumed: the tested amplitudes are multiples of OD/12)",
        reference_area="not stated in D5 (annulus assumed by the Triton examples; full disc is 3.0x)",
        re="1e3-2e4 (lab); CFD at full scale", beta="not stated",
        source="D5 Fig. 6 (left: Cd, right: Ca), median of the 1:75-1:36 points in each KC column, "
               "read by eye from the embedded raster (560x420 px; +-0.1 in Cd above KC 2, +-0.5 below)"),
    "triton_d5_heave_upper": dict(
        kc=_a([0.52, 1.05, 1.57, 2.09, 2.62, 3.14, 3.67, 4.19, 4.71, 5.24, 5.76, 6.28]),
        cd=_a([24.0, 10.8, 5.4, 3.6, 2.8, 2.6, 2.2, 2.0, 1.9, 1.7, 1.6, 1.5]), ca=None,
        geometry="as triton_d5_heave", kc_definition="2 pi a / OD", re="highest-Re points (1.2e4-1.9e4)",
        beta="not stated",
        source="D5 Fig. 6, highest Cd (= highest Re) point of each KC column; D5 notes that the "
               "lab Cd at low KC and high Re exceeds the CFD by up to an order of magnitude"),
    "triton_d5_heave_lower": dict(
        kc=_a([0.52, 1.05, 1.57, 2.09, 2.62, 3.14, 3.67, 4.19, 4.71, 5.24, 5.76, 6.28]),
        cd=_a([3.0, 2.6, 2.5, 2.3, 2.2, 2.0, 1.9, 1.8, 1.75, 1.6, 1.55, 1.45]), ca=None,
        geometry="as triton_d5_heave", kc_definition="2 pi a / OD", re="lowest points / full-scale CFD",
        beta="not stated",
        source="D5 Fig. 6, lowest point of each KC column (coincides with the full-scale CFD "
               "pentagrams: Cd 3.0 at KC 0.52 and 1.65 at KC 4.2)"),
    "triton_d5_surge": dict(
        kc=_a([0.79, 1.58, 2.37, 3.16, 3.95, 4.74, 5.53, 6.32]),
        cd=_a([12.0, 7.8, 6.0, 5.7, 5.0, 4.95, 4.95, 4.75]),
        ca=_a([2.1, 2.2, 2.25, 2.25, 2.25, 2.3, 2.35, 2.35]),
        ca_reference="Cm - 1 (assumed: Fig. 8 plots 'Cm'; in forced oscillation the fitted "
                     "coefficient may already be the added-mass coefficient)",
        reference_area="not stated in D5",
        geometry="Triton reaction ring oscillated on its side (surge/sway), 1:75",
        kc_definition="2 pi a / D (D as in Fig. 6)", re="5e2-1.3e4", beta="not stated",
        source="D5 Fig. 8 (left: Cd, right: Cm), median per KC column, read by eye (703x556 px)"),
    # ------------------------------------------------------------------ Brown et al. 2018
    "brown2018_flat_open": dict(
        kc=_a([0.124, 0.171, 0.279, 0.61, 1.09, 1.64, 2.15, 3.28, 4.38, 5.47, 6.57, 7.69]),
        cd=_a([29.4, 28.2, 15.4, 12.4, 8.3, 6.5, 5.6, 4.7, 3.8, 3.4, 3.1, 2.86]),
        ca=_a([0.85, 1.0, 1.01, 1.37, 1.68, 2.02, 1.95, 2.2, 2.35, 2.49, 2.72, 2.82]),
        ca_reference="rho D^3 / 3 (potential-flow disc)",
        geometry="30.5 cm flat plate with 10.2 cm central hole (annular, ID/OD 0.33), Oscillator",
        kc_definition="2 pi a / D", re="Re_RMS 2e4-1e5", beta="2.3e4-3.7e5",
        source="Brown et al. 2018 Fig. 9 panels 1 and 3, small open green circles (FO), read from "
               "the embedded raster scaled to 1100 px width (log axes; +-5 % in Cd, +-0.05 in CM)"),
    "brown2018_flat_closed": dict(
        kc=_a([0.122, 0.166, 0.268, 0.59, 1.04, 1.55, 1.98, 3.12, 4.12, 5.27, 6.2, 7.3]),
        cd=_a([25.1, 21.0, 11.4, 11.7, 6.3, 5.9, 5.2, 3.7, 3.55, 2.9, 2.66, 2.3]),
        ca=_a([1.37, 1.35, 1.28, 1.49, 1.77, 2.0, 2.06, 2.38, 2.56, 2.82, 2.94, 3.16]),
        ca_reference="rho D^3 / 3",
        geometry="30.5 cm solid flat disc, Oscillator", kc_definition="2 pi a / D", re="Re_RMS 2e4-1e5",
        beta="2.3e4-3.7e5",
        source="Brown et al. 2018 Fig. 9 panels 1 and 3, small filled blue circles (FC), read as "
               "brown2018_flat_open"),
    "brown2018_miniwec": dict(
        kc=_a([0.40, 0.467]), cd=_a([3.9, 4.0]), ca=_a([0.62, 0.44]),
        ca_reference="rho D^3 / 3",
        geometry="1.5 m flat plates (closed, and open with a 0.5 m hole), free-floating miniWEC, field",
        kc_definition="2 pi a / D", re="Re_RMS 2e5-2.6e5", beta="7.5e5",
        source="Brown et al. 2018 Table IV (Cd, CM 'Cnst' for flat closed / flat open); KC of the "
               "large markers of Fig. 9 panel 1"),
    # ------------------------------------------------------------------ Li et al. 2013
    "li2013_plate1": dict(
        kc=_a([0.2, 0.4, 0.5, 0.6, 0.8, 1.0, 1.2]),
        cd=_a([8.95, 7.18, 6.37, 5.97, 5.47, 5.88, 5.75]),
        ca=_a([0.51, 0.55, 0.573, 0.59, 0.62, 0.667, 0.695]),
        ca_reference="rho A L (A = L^2, 'equivalent cube')",
        geometry="400 mm square plate, t/L = 1/80, rectangular edge, 1.0 m deep in 2.0 m water",
        kc_definition="2 pi a / L", re="1.3e4-1.2e5", beta="29 090-160 000",
        source="Li et al. 2013 Fig. 7 (left Ca, right Cd), mean over the six frequencies 0.2-1.0 Hz; "
               "marker centres extracted from the vector PDF content stream and calibrated on the "
               "axis tick marks (exact to the plotted precision)"),
    # ------------------------------------------------------------------ Tao & Thiagarajan 2003
    "tao2003_t0104": dict(
        kc=_a([0.078, 0.15, 0.222, 0.297, 0.373, 0.449, 0.523, 0.6, 0.674, 0.75]),
        cd=_a([4.91, 5.71, 5.97, 5.94, 5.68, 5.53, 5.32, 5.0, 4.68, 4.3]), ca=None,
        geometry="thin disk (t/D 0.0104) on a cylinder (D_c/D_d not varied), numerical (axisymmetric N-S)",
        kc_definition="2 pi a / D_d", re="n/a", beta="158 463",
        source="Tao & Thiagarajan 2003b Fig. 3, form-drag coefficient, diamonds; read from the "
               "embedded raster scaled to 800 px (+-0.1); the figure's sharp dip below KC 0.078 "
               "is not tabulated, so the power-law extension below 0.078 does not follow it"),
    "tao2003_t0417": dict(
        kc=_a([0.078, 0.15, 0.222, 0.297, 0.373, 0.449, 0.523, 0.6, 0.674, 0.75]),
        cd=_a([3.55, 3.55, 3.21, 3.24, 3.25, 3.80, 4.5, 4.5, 4.45, 4.2]), ca=None,
        geometry="disk t/D 0.0417 on a cylinder, numerical", kc_definition="2 pi a / D_d", re="n/a",
        beta="158 463", source="Tao & Thiagarajan 2003b Fig. 3, triangles (as tao2003_t0104)"),
    "tao2003_t1": dict(
        kc=_a([0.078, 0.15, 0.222, 0.297, 0.373, 0.449, 0.523, 0.6, 0.674, 0.75]),
        cd=_a([2.84, 3.62, 3.45, 3.37, 3.02, 2.73, 2.66, 2.23, 2.08, 1.92]), ca=None,
        geometry="disk t/D 0.1 on a cylinder, numerical", kc_definition="2 pi a / D_d", re="n/a",
        beta="158 463", source="Tao & Thiagarajan 2003b Fig. 3, squares (as tao2003_t0104)"),
}

#: Closed-form laws Cd = A KC^n
HEAVE_PLATE_POWER_LAWS = {
    "graham1980": dict(A=11.8, n=-1.0 / 3.0, source="Graham (1980), 2-D flat-plate edge, quoted in Tao & "
                                                     "Thiagarajan 2003b Eq. (12)"),
    "tao2003_thin": dict(A=4.0, n=-0.25, source="Tao & Thiagarajan 2003b, least-squares fit for t_d/D_d = "
                                                "0.0104, uni-directional shedding regime only (text after Eq. 13; "
                                                "the independent-shedding regime at lower KC follows "
                                                "0.15 KC^-3/4)"),
}


def heave_plate_table(name, quantity="cd", kc_min=KC_MIN, n_ext=24, extrap_factor=EXTRAP_FACTOR):
    """(KC, value) table of a dataset, extended below its smallest KC by the power law through
    its first two points (log-log slope clipped to [-1, 0]) down to
    ``max(kc_min, kc_smallest / extrap_factor)``."""
    if name in HEAVE_PLATE_POWER_LAWS:
        if quantity != "cd":
            raise ValueError(f"{name!r} is a drag law only")
        p = HEAVE_PLATE_POWER_LAWS[name]
        kc = np.geomspace(kc_min, 10.0, 40)
        return np.c_[kc, p["A"] * kc ** p["n"]]
    try:
        d = HEAVE_PLATE_DATA[name]
    except KeyError:
        raise ValueError(f"unknown heave-plate dataset {name!r}; available: "
                         f"{sorted(HEAVE_PLATE_DATA) + sorted(HEAVE_PLATE_POWER_LAWS)}") from None
    y = d.get(quantity)
    if y is None:
        raise ValueError(f"heave-plate dataset {name!r} has no {quantity!r} data")
    kc = d["kc"]
    order = np.argsort(kc)
    kc, y = kc[order], y[order]
    kc_lo = max(kc_min, kc[0] / extrap_factor)
    if kc[0] > kc_lo and kc.size >= 2:
        slope = np.log(y[1] / y[0]) / np.log(kc[1] / kc[0])
        slope = float(np.clip(slope, -1.0, 0.0))
        ke = np.geomspace(kc_lo, kc[0], n_ext + 1)[:-1]
        kc = np.concatenate([ke, kc])
        y = np.concatenate([y[0] * (ke / kc[n_ext]) ** slope, y])
    return np.c_[kc, y]


def heave_plate_law(name, quantity="cd", scale=1.0, offset=0.0):
    """Absolute log-interpolated coefficient law (``coefficients`` LAW dict) of a dataset:
    ``scale * table + offset``."""
    tab = heave_plate_table(name, quantity)
    tab[:, 1] = scale * tab[:, 1] + offset
    return dict(table=tab, mode="absolute", interp="log", quantity="ca" if quantity == "ca" else "cd", var="kc")


def heave_plate_coefficients(D, cd="triton_d5_heave", ca=None, axes=(0, 0, 1), kc_method="instantaneous",
                             window=None, cd_scale=1.0, ca_scale=1.0, ca_offset=0.0, elements=None):
    """``coefficients`` dict for a set of Morison elements (option 1) representing a heave plate.

    ``D`` is the plate (outer) diameter of the KC definition; ``cd``/``ca`` name datasets of
    :data:`HEAVE_PLATE_DATA` (``ca=None`` keeps the element's constant Ca); ``axes`` selects the
    body axes the laws act on (default heave); ``kc_method`` is the KC estimate
    (``'instantaneous'``: envelope of the relative velocity, see
    :class:`~wecsim.core.coefficients.KCEstimator`); ``elements`` restricts the config to a
    subset of the elements (coefficient groups).
    """
    cfg = {"D": float(D), "cd": {"kc": heave_plate_law(cd, "cd", scale=cd_scale)},
           "kc": {"method": kc_method, "window": window}, "axes": list(axes)}
    if ca is not None:
        cfg["ca"] = {"kc": heave_plate_law(ca, "ca", scale=ca_scale, offset=ca_offset)}
    if elements is not None:
        cfg["elements"] = list(map(int, elements))
    return cfg
