r"""Frequency-resolved intercepted power and SWAN transmission coefficients.

Implements the WEC-as-obstacle representation of Luczko et al. (2018, *Renew. Energy*
118:376) as used by Zou et al. (2024, *Renew. Energy* 229:120719):

1. **Intercepted power** -- the power a WEC removes from the incident waves is not only what the
   PTO absorbs, but also what viscous drag and the mooring dissipate,

   .. math:: P_{icp}(t) = P_{PTO}(t) + P_v(t) + P_m(t),

   each computed as (minus) force times velocity on the body.

2. **Spectral resolution** -- each force/velocity pair is Fourier transformed; the mean power
   carried at FFT bin :math:`k` is :math:`\bar P_k = c_k\,\Re(F_k V_k^*)` (:math:`c_k = 2`
   except at DC/Nyquist, with one-sided normalised FFT coefficients).  This is exactly the
   "mean of the product of the phase-resolved sinusoids" of Luczko et al., and by Parseval
   :math:`\sum_k \bar P_k = \overline{F(t)V(t)}` to round-off (see :func:`power_spectrum`).

3. **Rebinning** onto the SWAN frequency grid (:func:`rebin`) and **redistribution** of any
   power in excess of the incident power in a bin to the neighbouring bins
   (:func:`redistribute`; Luczko 2016, MASc thesis, UVic).

4. **Relative capture width** :math:`RCW(f) = \bar P_{icp}(f) / (J(f)\,w)`, with :math:`J` the
   incident energy flux per unit crest length (:func:`incident_power_flux`, finite depth via the
   group velocity) and :math:`w` the obstacle (device) width, and the SWAN transmission coefficient
   (a wave-*height* ratio)

   .. math:: K_t(f) = \sqrt{1 - RCW(f)}.

   :func:`transmission_2d` extends this to :math:`K_t(f,\theta)`, either with the cos² spreading
   of the intercepted power used by Zou et al. (Eqs. 23-27) or proportionally to the incident
   directional spectrum.

Sign convention: "removed" power is positive when energy leaves the wave/body system, i.e.
``-F·v`` for a force ``F`` applied *to the body*.  For WEC-Sim PTO outputs this is
``-powerInternalMechanics``.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

__all__ = [
    "power_spectrum", "swan_frequencies", "bin_edges", "rebin", "redistribute",
    "wavenumber", "group_velocity", "incident_power_flux", "incident_power_from_waves",
    "relative_capture_width", "transmission_1d", "transmission_2d", "intercepted_power",
    "InterceptedPower", "cos2_spreading",
]


# ---------------------------------------------------------------------------------------------
# 1-2. power spectrum of force x velocity
# ---------------------------------------------------------------------------------------------
def power_spectrum(force, velocity, dt: float):
    """Mean power per FFT frequency bin carried by ``force · velocity``.

    Parameters
    ----------
    force, velocity : array_like, shape (nt,) or (nt, ndof)
        Uniformly sampled time series; multi-DOF inputs are summed over DOFs (a generalised
        force/velocity dot product), as in Luczko et al. step 5.
    dt : float
        Sample interval [s].

    Returns
    -------
    f : ndarray (nf,)
        One-sided FFT frequencies [Hz].
    P : ndarray (nf,)
        Mean power in each bin [W] (sign as for ``force*velocity``).  ``P.sum()`` equals
        ``mean(sum(force*velocity, axis=1))`` to machine precision.
    """
    F = np.asarray(force, float)
    V = np.asarray(velocity, float)
    if F.shape != V.shape:
        raise ValueError(f"force {F.shape} and velocity {V.shape} must have the same shape")
    if F.ndim == 1:
        F, V = F[:, None], V[:, None]
    n = F.shape[0]
    Fk = np.fft.rfft(F, axis=0) / n
    Vk = np.fft.rfft(V, axis=0) / n
    c = np.full(Fk.shape[0], 2.0)
    c[0] = 1.0
    if n % 2 == 0:
        c[-1] = 1.0
    P = c * np.real(Fk * np.conj(Vk)).sum(axis=1)
    f = np.fft.rfftfreq(n, dt)
    return f, P


# ---------------------------------------------------------------------------------------------
# 3. SWAN frequency grid, rebinning, redistribution
# ---------------------------------------------------------------------------------------------
def swan_frequencies(flow: float, fhigh: float, msc: int) -> np.ndarray:
    """The ``msc + 1`` logarithmically spaced SWAN computational frequencies [Hz] (CGRID)."""
    return flow * (fhigh / flow) ** (np.arange(msc + 1) / msc)


def bin_edges(fc) -> np.ndarray:
    """Bin edges around (possibly log-spaced) bin centres: geometric midpoints, with the outer
    edges placed half a (local, logarithmic) step outside the end centres."""
    fc = np.asarray(fc, float)
    if fc.size < 2:
        raise ValueError("need at least two bin centres")
    if np.all(fc > 0):
        mid = np.sqrt(fc[1:] * fc[:-1])
        lo = fc[0] ** 2 / mid[0]
        hi = fc[-1] ** 2 / mid[-1]
    else:
        mid = 0.5 * (fc[1:] + fc[:-1])
        lo = fc[0] - (mid[0] - fc[0])
        hi = fc[-1] + (fc[-1] - mid[-1])
    return np.concatenate([[lo], mid, [hi]])


def rebin(f, P, fc, *, lump_ends: bool = True):
    """Sum per-bin powers ``P`` at frequencies ``f`` into bins centred on ``fc``.

    With ``lump_ends`` (default) power below/above the outer bin edges is added to the first/last
    bin so the total is conserved (the DC bin is always discarded -- it carries static
    force x mean velocity, which is zero on average for an oscillating WEC).
    Returns the binned power (same units as ``P``).
    """
    f = np.asarray(f, float)
    P = np.asarray(P, float)
    edges = bin_edges(fc)
    keep = f > 0
    f, P = f[keep], P[keep]
    idx = np.searchsorted(edges, f, side="right") - 1
    nb = len(fc)
    if lump_ends:
        idx = np.clip(idx, 0, nb - 1)
    else:
        m = (idx >= 0) & (idx < nb)
        f, P, idx = f[m], P[m], idx[m]
    out = np.zeros(nb)
    np.add.at(out, idx, P)
    return out


def redistribute(P, Pmax, *, tol: float = 1e-12, return_info: bool = False):
    """Move power in excess of the bin capacity ``Pmax`` to neighbouring bins (Luczko 2016).

    Excess power in a saturated bin is shared equally between the nearest unsaturated bins on
    either side; if one side is saturated (or absent) everything goes to the other; if both are
    saturated, the search moves outwards, filling nearest bins first.  Total power is conserved
    unless the total exceeds the total capacity, in which case every bin is capped and the
    remainder is reported as ``info['unplaced']``.  Negative bins (net power *into* the waves at
    that frequency, possible for reactive control) are treated as bins with spare capacity.

    Returns the redistributed power (and an info dict when ``return_info``).
    """
    P = np.array(P, float)
    cap = np.maximum(np.asarray(Pmax, float), 0.0)
    if P.shape != cap.shape:
        raise ValueError("P and Pmax must have the same shape")
    n = P.size
    moved = 0.0
    unplaced = 0.0
    scale = max(np.abs(P).max(initial=0.0), cap.max(initial=0.0), 1e-300)
    for _ in range(4 * n + 4):
        over = np.where(P > cap + tol * scale)[0]
        if over.size == 0:
            break
        i = over[np.argmax(P[over] - cap[over])]
        excess = P[i] - cap[i]
        P[i] = cap[i]
        moved += excess
        d = 1
        while excess > tol * scale and d < n:
            nbrs = [j for j in (i - d, i + d) if 0 <= j < n and P[j] < cap[j] - tol * scale]
            if nbrs:
                room = np.array([cap[j] - P[j] for j in nbrs])
                share = excess / len(nbrs)
                if np.all(room >= share):
                    for j in nbrs:
                        P[j] += share
                    excess = 0.0
                else:
                    # fill the smaller room first, rest to the other
                    order = np.argsort(room)
                    for k, o in enumerate(order):
                        j = nbrs[o]
                        give = min(room[o], excess / (len(nbrs) - k))
                        P[j] += give
                        excess -= give
            d += 1
        unplaced += max(excess, 0.0)
    if return_info:
        return P, {"moved": moved, "unplaced": unplaced}
    return P


# ---------------------------------------------------------------------------------------------
# 4. incident energy flux, RCW, Kt
# ---------------------------------------------------------------------------------------------
def wavenumber(omega, depth=np.inf, g: float = 9.81):
    """Linear dispersion ``omega^2 = g k tanh(k h)`` solved by Newton iteration (robust in
    shallow water, unlike the fixed-point iteration of WEC-Sim's ``calcWaveNumber``)."""
    w = np.atleast_1d(np.asarray(omega, float))
    k0 = w ** 2 / g
    if not np.isfinite(depth):
        return k0
    h = float(depth)
    # Eckart / Fenton initial guess, then Newton
    x0 = k0 * h
    with np.errstate(divide="ignore", invalid="ignore"):
        x = np.where(x0 > 0, x0 / np.sqrt(np.tanh(np.maximum(x0, 1e-300))), 0.0)
        for _ in range(50):
            th = np.tanh(x)
            fx = x * th - x0
            dfx = th + x * (1 - th ** 2)
            dx = np.where(dfx > 0, fx / dfx, 0.0)
            x = x - dx
            if np.all(np.abs(dx) <= 1e-14 * np.maximum(x, 1.0)):
                break
    return x / h


def group_velocity(f, depth=np.inf, g: float = 9.81):
    """Linear-theory group velocity [m/s] at frequency ``f`` [Hz] in water depth ``depth`` [m]."""
    f = np.atleast_1d(np.asarray(f, float))
    w = 2 * np.pi * f
    if not np.isfinite(depth):
        with np.errstate(divide="ignore"):
            return np.where(w > 0, g / (2 * w), np.inf)
    k = wavenumber(w, depth, g)
    kh = k * depth
    with np.errstate(divide="ignore", invalid="ignore"):
        cp = w / k
        n = 0.5 * (1 + np.where(kh < 175, 2 * kh / np.sinh(2 * np.minimum(kh, 175)), 0.0))
    return n * cp


def incident_power_flux(fc, f, S, depth=np.inf, rho: float = 1025.0, g: float = 9.81,
                        n_sub: int = 64):
    r"""Incident energy flux per unit crest length in each frequency bin [W/m].

    :math:`J_i = \rho g \int_{bin\,i} S(f)\,c_g(f)\,df`, with ``S`` a (1-D) variance density
    spectrum [m²/Hz] sampled at ``f`` [Hz] (linearly interpolated, zero outside), integrated over
    the bins of :func:`bin_edges` (``fc``) with ``n_sub`` sub-intervals per bin.  For a
    directional spectrum pass ``S`` with shape (nf, ndir) holding :math:`S(f,\theta)\,\Delta\theta`
    and get (nbin, ndir).
    """
    fc = np.asarray(fc, float)
    f = np.asarray(f, float)
    S = np.asarray(S, float)
    edges = bin_edges(fc)
    out_shape = (len(fc),) + S.shape[1:]
    S2 = S.reshape(len(f), -1)
    J = np.zeros((len(fc), S2.shape[1]))
    for i in range(len(fc)):
        x = np.linspace(edges[i], edges[i + 1], n_sub + 1)
        xm = 0.5 * (x[1:] + x[:-1])
        cg = group_velocity(xm, depth, g)
        dx = np.diff(x)
        for j in range(S2.shape[1]):
            Sm = np.interp(xm, f, S2[:, j], left=0.0, right=0.0)
            J[i, j] = rho * g * np.sum(Sm * cg * dx)
    return J.reshape(out_shape)


def incident_power_from_waves(waves, fc, depth=None, rho=None, g: float = 9.81):
    """Incident energy flux [W/m] per bin of ``fc`` carried by the *discrete* wave components of
    a set-up pywecsim :class:`~wecsim.waves.waveClass` (exactly what the time-domain simulation
    saw: :math:`\\tfrac12\\rho g a_k^2 c_{g,k}` summed over components in each bin).

    Returns shape (nbin,) for a 1-D directional set and (nbin, ndir) for full directional
    spectra (``spectrumImportFullDir``), summed over ``waves.direction`` otherwise.
    """
    rho = 1025.0 if rho is None else rho
    depth = (np.inf if getattr(waves, "deepWater", 0) else float(waves.waterDepth)) if depth is None else depth
    w = np.asarray(waves.omega, float).ravel()
    fk = w / (2 * np.pi)
    cg = group_velocity(fk, depth, g)
    dO = np.broadcast_to(np.asarray(waves.dOmega, float).ravel() if np.size(waves.dOmega) > 1
                         else float(waves.dOmega), w.shape)
    amp = np.asarray(waves.amplitude, float)
    if getattr(waves, "type", "") == "spectrumImportFullDir":
        a2 = amp.reshape(len(w), -1) * dO[:, None] * np.asarray(waves.dTheta, float)[None, :]
    else:
        sp = np.atleast_1d(np.asarray(waves.spread, float))
        a2 = (amp.ravel() * dO)[:, None] * sp[None, :]
        a2 = a2.sum(axis=1, keepdims=True)
    Jk = 0.5 * rho * g * a2 * cg[:, None]
    edges = bin_edges(fc)
    idx = np.clip(np.searchsorted(edges, fk, side="right") - 1, 0, len(fc) - 1)
    J = np.zeros((len(fc), Jk.shape[1]))
    np.add.at(J, idx, Jk)
    return J[:, 0] if J.shape[1] == 1 else J


def relative_capture_width(P_icp, J, width: float):
    """RCW per bin = intercepted power / (incident flux x device width); 0 where ``J == 0``."""
    P_icp = np.asarray(P_icp, float)
    cap = np.asarray(J, float) * width
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(cap > 0, P_icp / cap, 0.0)


def transmission_1d(P_icp, J, width: float, *, redistribute_excess: bool = True):
    """SWAN ``TRANS1D`` coefficients: ``Kt = sqrt(1 - RCW)`` per frequency bin.

    ``P_icp`` (binned intercepted power [W]) is first redistributed so that no bin exceeds its
    incident power ``J * width`` (unless ``redistribute_excess=False``); remaining RCW is clipped
    to [0, 1] (negative intercepted power -> Kt = 1: SWAN obstacles cannot *add* energy).
    """
    P = np.asarray(P_icp, float)
    cap = np.asarray(J, float) * width
    if redistribute_excess:
        P = redistribute(P, cap)
    rcw = np.clip(relative_capture_width(P, J, width), 0.0, 1.0)
    return np.sqrt(1.0 - rcw)


def cos2_spreading(theta_deg, theta_p_deg: float, power: float = 2.0):
    """Normalised :math:`D(\\theta) = C\\cos^{s}(\\theta-\\theta_p)` on (-90°, 90°) about
    ``theta_p`` [1/rad] (``C = 2/π`` for ``s = 2``, Zou et al. Eq. 27)."""
    from math import gamma, pi, sqrt

    d = np.deg2rad(np.asarray(theta_deg, float) - theta_p_deg)
    d = (d + np.pi) % (2 * np.pi) - np.pi
    c = gamma(power / 2 + 1) / (sqrt(pi) * gamma(power / 2 + 0.5))
    return np.where(np.abs(d) < np.pi / 2, c * np.cos(d) ** power, 0.0)


def transmission_2d(P_icp_f, J_ftheta, width: float, theta_deg, *, method: str = "proportional",
                    theta_p_deg: float | None = None, power: float = 2.0,
                    redistribute_excess: bool = True, normal_deg: float | None = None):
    """SWAN ``TRANS2D`` coefficients ``Kt(f, theta)`` (shape (nf, ndir)).

    Parameters
    ----------
    P_icp_f : (nf,) binned intercepted power [W].
    J_ftheta : (nf, ndir) incident flux per bin *and direction bin* [W/m]
        (:math:`\\rho g S(f,\\theta) c_g \\Delta f \\Delta\\theta`).
    width : device width [m].
    theta_deg : (ndir,) direction-bin centres [deg].
    method : ``'proportional'`` (default) distributes the intercepted power over directions in
        proportion to the incident power, giving a direction-independent ``Kt(f)`` that removes
        exactly ``P_icp(f)`` from the actual (possibly disturbed) spectrum.
        ``'cos2'`` follows Zou et al. Eqs. 26-27: ``P_icp(f,θ) = P_icp(f) D(θ) Δθ`` with
        ``D = C cos^s(θ - θ_p)`` (``theta_p_deg`` defaults to the peak direction of ``J``);
        bins where this exceeds the incident power are capped (Kt = 0) -- the capped excess is
        then *not* removed, as in the paper.
    normal_deg : float, optional
        Direction of the obstacle's normal (the mean wave direction for a device line).  When
        given, the flux available to the obstacle is the flux *crossing* the line,
        :math:`J(f,\\theta)\\max(\\cos(\\theta-\\theta_n), 0)`, which is what a SWAN line obstacle
        acts on, so that SWAN removes exactly ``P_icp`` (energy-conserving coupling).  ``None``
        (default) normalises by the omnidirectional flux as Luczko et al. and Zou et al.; with
        directional spreading SWAN then removes less than ``P_icp`` (about 15 % less for cos²).
    """
    J = np.asarray(J_ftheta, float)
    if normal_deg is not None:
        c = np.cos(np.deg2rad(np.asarray(theta_deg, float) - normal_deg))
        J = J * np.clip(c, 0.0, None)[None, :]
    P = np.asarray(P_icp_f, float)
    th = np.asarray(theta_deg, float)
    if J.shape != (P.size, th.size):
        raise ValueError(f"J_ftheta must have shape {(P.size, th.size)}, got {J.shape}")
    Jf = J.sum(axis=1)
    cap_f = Jf * width
    if redistribute_excess:
        P = redistribute(P, cap_f)
    if method == "proportional":
        kt = transmission_1d(P, Jf, width, redistribute_excess=False)
        return np.repeat(kt[:, None], th.size, axis=1)
    if method != "cos2":
        raise ValueError("method must be 'proportional' or 'cos2'")
    if theta_p_deg is None:
        theta_p_deg = float(th[np.argmax(J.sum(axis=0))])
    dth = np.deg2rad(np.gradient(th)) if th.size > 1 else np.array([2 * np.pi])
    D = cos2_spreading(th, theta_p_deg, power) * np.abs(dth)
    D = D / D.sum() if D.sum() > 0 else D
    Pft = P[:, None] * D[None, :]
    cap = J * width
    with np.errstate(divide="ignore", invalid="ignore"):
        rcw = np.where(cap > 0, Pft / cap, 0.0)
    return np.sqrt(1.0 - np.clip(rcw, 0.0, 1.0))


# ---------------------------------------------------------------------------------------------
# intercepted power from a pywecsim response
# ---------------------------------------------------------------------------------------------
@dataclass
class InterceptedPower:
    """Result of :func:`intercepted_power`.

    ``f`` FFT frequencies [Hz]; ``components`` maps a label (``'pto:PTO1'``, ``'drag:body1'``,
    ``'mooring:mooring1'`` ...) to the per-FFT-bin removed power [W]; ``mean`` maps the same labels
    to the time-averaged removed power [W] (which equals the spectrum's sum).
    """
    f: np.ndarray
    components: dict = field(default_factory=dict)
    mean: dict = field(default_factory=dict)
    dt: float = 0.0
    window: tuple = (0.0, 0.0)

    @property
    def total(self) -> np.ndarray:
        return np.sum(list(self.components.values()), axis=0) if self.components else np.zeros_like(self.f)

    @property
    def total_mean(self) -> float:
        return float(sum(self.mean.values()))

    def binned(self, fc, *, lump_ends: bool = True):
        """Total removed power rebinned onto bin centres ``fc`` [W]."""
        return rebin(self.f, self.total, fc, lump_ends=lump_ends)

    def binned_components(self, fc, *, lump_ends: bool = True) -> dict:
        return {k: rebin(self.f, v, fc, lump_ends=lump_ends) for k, v in self.components.items()}


def _uniform(t, *arrays):
    t = np.asarray(t, float).ravel()
    dt = np.diff(t)
    if dt.size and np.ptp(dt) <= 1e-9 * max(abs(dt.mean()), 1e-300):
        return t, float(dt.mean()), arrays
    tu = np.linspace(t[0], t[-1], len(t))
    out = [np.column_stack([np.interp(tu, t, a[:, j]) for j in range(a.shape[1])]) for a in arrays]
    return tu, float(tu[1] - tu[0]), out


def _window(t, t_start, t_end):
    t = np.asarray(t, float).ravel()
    t_end = t[-1] if t_end is None else t_end
    return (t >= t_start - 1e-9) & (t <= t_end + 1e-9)


def intercepted_power(output, *, ptos="all", drag="all", mooring="all", extra=(),
                      t_start: float | None = None, t_end: float | None = None,
                      drag_field: str = "auto") -> InterceptedPower:
    """Frequency-resolved intercepted power of a pywecsim run (Zou et al. Eqs. 15-19).

    Parameters
    ----------
    output : responseClass
        Result of :func:`wecsim.wecSim`.
    ptos, drag, mooring : ``'all'`` | list of indices | None
        Which PTOs (power ``-F_int·v`` on the PTO DOFs), body drag forces and moorings to include.
    drag_field : str
        Body field holding the viscous force.  ``'auto'`` uses ``forcePanelDrag`` (the
        panel-wise drag of ``body.panelDrag``) with the velocity relative to the fluid at the CG
        (Zou et al. Eq. 16) when that plugin is active, else ``forceMorisonAndViscous`` with the
        body velocity (Morison elements + quadratic drag).  Note: ``forceMorisonAndViscous`` is
        logged with WEC-Sim's sign (minus the applied force) and is negated accordingly.
    extra : iterable of (label, force (nt, k), velocity (nt, k))
        Additional dissipative force/velocity pairs (force applied to the body).
    t_start, t_end : float
        Analysis window [s]; default discards the ramp (``t >= rampTime`` is not known here, so
        the first 10 % of the record is discarded unless ``t_start`` is given).
    """
    t_all = None
    pairs = []

    def sel(lst, which):
        if which is None:
            return []
        if which == "all":
            return list(range(len(lst)))
        return list(which)

    for i in sel(output.ptos, ptos):
        p = output.ptos[i]
        t_all = np.asarray(p.time).ravel() if t_all is None else t_all
        F = np.asarray(p.forceInternalMechanics, float)
        V = np.asarray(p.velocity, float)
        pairs.append((f"pto:{getattr(p, 'name', i)}", -F, V))
    for i in sel(output.bodies, drag):
        b = output.bodies[i]
        t_all = np.asarray(b.time).ravel() if t_all is None else t_all
        name = getattr(b, "name", i)
        use_panel = drag_field == "forcePanelDrag" or (drag_field == "auto" and hasattr(b, "forcePanelDrag"))
        if use_panel:
            F = np.asarray(b.forcePanelDrag, float)            # applied to the body (+)
            V = np.array(b.velocity, float)
            if hasattr(b, "fluidVelocityPanelDragCG"):          # Zou Eq. 16: v_rel at the CG
                V[:, :3] -= np.asarray(b.fluidVelocityPanelDragCG, float)
        else:
            fld = "forceMorisonAndViscous" if drag_field == "auto" else drag_field
            if not hasattr(b, fld):
                continue
            F = -np.asarray(getattr(b, fld), float)             # logged as minus the applied force
            V = np.asarray(b.velocity, float)
        if np.any(F):
            pairs.append((f"drag:{name}", -F, V))
    for i in sel(output.mooring, mooring):
        m = output.mooring[i]
        t_all = np.asarray(m.time).ravel() if t_all is None else t_all
        pairs.append((f"mooring:{getattr(m, 'name', i)}", -np.asarray(m.forceMooring, float),
                      np.asarray(m.velocity, float)))
    for label, F, V in extra:
        pairs.append((label, -np.asarray(F, float).reshape(len(F), -1), np.asarray(V, float).reshape(len(V), -1)))
    if t_all is None:
        raise ValueError("output has no PTO, body or mooring time series to analyse")
    if t_start is None:
        t_start = t_all[0] + 0.1 * (t_all[-1] - t_all[0])
    m = _window(t_all, t_start, t_end)
    res = InterceptedPower(f=np.array([]), window=(float(t_all[m][0]), float(t_all[m][-1])))
    for label, F, V in pairs:
        F = np.asarray(F, float).reshape(len(F), -1)[m]
        V = np.asarray(V, float).reshape(len(V), -1)[m]
        _, dt, (F, V) = _uniform(t_all[m], F, V)
        f, P = power_spectrum(F, V, dt)
        res.f, res.dt = f, dt
        res.components[label] = P
        res.mean[label] = float(np.mean(np.sum(F * V, axis=1)))
    return res
