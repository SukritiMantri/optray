"""Interface energy physics — bare Fresnel + the per-surface E-field update.

This is the **shared** energy module (v0.4 tier 1): the sequential tracer uses it to
carry a polarization state and compute transmission/reflectance, and a future
non-sequential engine will import the same ``fresnel`` at every ray split.

Design:
  * each ray carries a **flux-normalized complex 3-vector field** ``E`` (⊥ its
    direction), so ``|E|²`` is directly the power fraction and ``E_p/E_s`` the
    polarization state;
  * at each surface we build the local s/p basis from the ray direction and the
    surface normal, apply the interface's complex s/p coefficients, and rebuild the
    field for the outgoing direction.

Tier 2 will replace :func:`fresnel`'s body with a multilayer characteristic-matrix
stack; the signature and everything downstream stay identical.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import List
import warnings
import numpy as np

# Refractive indices of common thin-film coating materials in the visible (~550 nm).
# Real for transparent dielectrics (k=0); an absorbing layer would be complex (n - ik).
# Non-dispersive for now (single values, like METALS) — n(λ) is a later refinement.
COATING_MATERIALS = {
    "MgF2":  1.38,
    "SiO2":  1.46,
    "Al2O3": 1.62,
    "Ta2O5": 2.10,
    "TiO2":  2.30,
    "ZnS":   2.35,
}

# Complex refractive indices n - ik of common mirror metals in the visible (~550 nm).
# Feeding one of these to fresnel() as n2 gives real metallic reflectance + phase.
METALS = {
    "Al": 0.96 - 6.69j,     # aluminium  (R ~ 0.92)
    "Ag": 0.14 - 3.98j,     # silver     (R ~ 0.98)
    "Au": 0.27 - 2.95j,     # gold       (R ~ 0.85, yellow — value is a visible average)
}


def fresnel(n1, n2, cos_i):
    """Bare-interface Fresnel **amplitude** coefficients (complex).

    Parameters
    ----------
    n1, n2 : incident / transmitted refractive index. Either may be **complex**
             (``n - ik``) for an absorbing medium or a metal mirror.
    cos_i  : cosine of the angle of incidence (array or scalar), in ``[0, 1]``.

    Returns ``(r_s, r_p, t_s, t_p, cos_t)`` — the s/p reflection and transmission
    amplitudes and the (possibly complex) transmitted-angle cosine from Snell.
    ``cos_t`` is complex, so total internal reflection falls out automatically
    (``|r| = 1`` with the correct phase).
    """
    n1 = np.asarray(n1, complex)
    n2 = np.asarray(n2, complex)
    cos_i = np.asarray(cos_i, complex)
    sin_i2 = 1.0 - cos_i * cos_i
    cos_t = np.sqrt(1.0 - (n1 / n2) ** 2 * sin_i2)          # complex → TIR handled
    n1ci, n2ct = n1 * cos_i, n2 * cos_t
    n2ci, n1ct = n2 * cos_i, n1 * cos_t
    r_s = (n1ci - n2ct) / (n1ci + n2ct)
    t_s = (2.0 * n1ci) / (n1ci + n2ct)
    r_p = (n2ci - n1ct) / (n2ci + n1ct)
    t_p = (2.0 * n1ci) / (n2ci + n1ct)
    return r_s, r_p, t_s, t_p, cos_t


def _resolve_index(material):
    """A coating layer's complex index from a name (COATING_MATERIALS / METALS) or a raw number."""
    if isinstance(material, str):
        if material in COATING_MATERIALS:
            return complex(COATING_MATERIALS[material])
        if material in METALS:
            return complex(METALS[material])
        raise KeyError(f"unknown coating material {material!r}")
    return complex(material)


def _parse_layer(layer):
    """A layer is ``(material, thickness)`` [optical thickness in waves] or
    ``(material, thickness, "nm")`` [physical nanometres]."""
    if len(layer) == 3:
        return layer[0], float(layer[1]), layer[2]
    return layer[0], float(layer[1]), "wave"


@dataclass
class Coating:
    """A thin-film stack on a surface (v0.4 tier 2).

    ``layers`` : ordered **outermost (incident side) → substrate**, each
                 ``(material, thickness)`` with thickness in **optical-thickness waves**
                 (a quarter-wave layer is ``0.25``), or ``(material, thickness, "nm")`` for a
                 physical thickness (use this for absorbing/metal layers — QWOT is a dielectric
                 concept). ``material`` is a name in :data:`COATING_MATERIALS` / :data:`METALS`,
                 or a raw index.
    ``design_nm`` : the reference wavelength [nm] that fixes each waves-layer's physical thickness
                 ``d = waves·design_nm / n``. The R/T is then evaluated at the ray's own wavelength,
                 so the coating performs differently away from ``design_nm``.

    The incident and substrate indices are taken from the system (the media before/after the
    surface), not from the coating. An empty stack is bare Fresnel.

    On a **refracting** surface the substrate is the glass after it. On a **mirror** the coating's
    substrate is the ``metal`` if one is set (a dielectric-enhanced metal mirror), else the ambient
    medium — so a no-metal mirror coating is a *free-standing dielectric stack* and only reflects like a
    mirror if it is a **full high-reflection (HR) stack**; for anything thinner, set ``metal=`` for a
    reflective backing (a warning is raised if a no-metal mirror coating reflects poorly)."""
    layers: List = field(default_factory=list)
    design_nm: float = 550.0

    def coefficients(self, n0, n_sub, cos_i, wl):
        """Complex ``(r_s, r_p, t_s, t_p)`` for this stack at incidence ``cos_i`` and wavelength
        ``wl`` [nm], between incident index ``n0`` and substrate index ``n_sub``. Same convention
        as :func:`fresnel`, so it drops into :func:`apply_surface` unchanged; an empty stack
        reproduces :func:`fresnel` exactly."""
        return _stack_coefficients(self.layers, self.design_nm, n0, n_sub, cos_i, wl)

    def spectrum(self, n0=1.0, n_sub=1.52, wavelengths=None, aoi_deg=0.0):
        """R/T vs **wavelength** for this stack between ``n0`` (incident) and ``n_sub`` (substrate) at a
        fixed angle of incidence ``aoi_deg``. ``wavelengths`` [nm] defaults to 400–750. Returns a
        :class:`CoatingSpectrum` (`.R_s/.R_p/.T_s/.T_p` arrays, `.R/.T` unpolarized, `.A` absorptance)."""
        wl = np.linspace(400.0, 750.0, 200) if wavelengths is None else np.asarray(wavelengths, float)
        ci = np.array([np.cos(np.deg2rad(aoi_deg))])
        Rs = np.empty(len(wl)); Rp = np.empty(len(wl)); Ts = np.empty(len(wl)); Tp = np.empty(len(wl))
        for i, w in enumerate(wl):
            rs, rp, ts, tp = self.coefficients(n0, n_sub, ci, w)
            f = _flux_factor(n0, n_sub, ci)
            Rs[i], Rp[i] = abs(rs[0]) ** 2, abs(rp[0]) ** 2
            Ts[i], Tp[i] = (f * abs(ts) ** 2)[0], (f * abs(tp) ** 2)[0]
        return CoatingSpectrum(wl, "wavelength (nm)", Rs, Rp, Ts, Tp)

    def spectrum_vs_angle(self, n0=1.0, n_sub=1.52, wl=550.0, angles_deg=None):
        """R/T vs **angle of incidence** at a fixed wavelength ``wl`` [nm]. ``angles_deg`` defaults to
        0–80°. Returns a :class:`CoatingSpectrum`."""
        ang = np.linspace(0.0, 80.0, 200) if angles_deg is None else np.asarray(angles_deg, float)
        ci = np.cos(np.deg2rad(ang))
        rs, rp, ts, tp = self.coefficients(n0, n_sub, ci, wl)
        f = _flux_factor(n0, n_sub, ci)
        return CoatingSpectrum(ang, "angle of incidence (deg)",
                               np.abs(rs) ** 2, np.abs(rp) ** 2, f * np.abs(ts) ** 2, f * np.abs(tp) ** 2)


def _flux_factor(n0, n_sub, cos_i):
    """(n_sub·cosθ_sub)/(n0·cosθ_i) — turns |t|² into transmittance (matches apply_surface)."""
    n0c, nsc = np.asarray(n0, complex), np.asarray(n_sub, complex)
    sin_i = np.sqrt(1.0 - np.asarray(cos_i, float) ** 2)
    cos_sub = np.sqrt(1.0 - (n0c * sin_i / nsc) ** 2)
    return np.real(nsc * cos_sub) / np.real(n0c * cos_i)


@dataclass
class CoatingSpectrum:
    """R/T of a coating vs wavelength or angle (see :meth:`Coating.spectrum`)."""
    x: np.ndarray                 # wavelength [nm] or angle [deg]
    xlabel: str
    R_s: np.ndarray
    R_p: np.ndarray
    T_s: np.ndarray
    T_p: np.ndarray

    @property
    def R(self):                  # unpolarized reflectance
        return 0.5 * (self.R_s + self.R_p)

    @property
    def T(self):                  # unpolarized transmittance
        return 0.5 * (self.T_s + self.T_p)

    @property
    def A(self):                  # absorptance (nonzero only for absorbing media, e.g. metals)
        return 1.0 - self.R - self.T

    def plot(self, which="RT"):
        """Quick plot of R (and T) [%] vs the swept variable."""
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(5.6, 3.4))
        if "R" in which:
            ax.plot(self.x, self.R * 100, label="R (unpol)", color="#2A3C73")
        if "T" in which:
            ax.plot(self.x, self.T * 100, label="T (unpol)", color="#E8743B")
        ax.set_xlabel(self.xlabel); ax.set_ylabel("percent"); ax.set_ylim(0, 100.5)
        ax.legend(fontsize=8); ax.grid(alpha=0.3); plt.tight_layout(); plt.show()
        return fig


def _stack_coefficients(layers, design_nm, n0, n_sub, cos_i, wl):
    """Characteristic- (transfer-) matrix R/T of a thin-film stack (Macleod admittance form),
    converted to the same amplitude convention as :func:`fresnel`. Vectorized over rays."""
    n0 = np.asarray(n0, complex)
    n_sub = np.asarray(n_sub, complex)
    cos_i = np.asarray(cos_i, complex)
    inv = n0 * np.sqrt(1.0 - cos_i ** 2)                     # Snell invariant n·sinθ (per ray)
    cos_sub = np.sqrt(1.0 - (inv / n_sub) ** 2)
    out = {}
    for pol in ("s", "p"):
        eta0 = n0 * cos_i if pol == "s" else n0 / cos_i
        etaS = n_sub * cos_sub if pol == "s" else n_sub / cos_sub
        M00 = np.ones_like(cos_i); M01 = np.zeros_like(cos_i)
        M10 = np.zeros_like(cos_i); M11 = np.ones_like(cos_i)
        for layer in layers:
            mat, th, unit = _parse_layer(layer)
            nj = _resolve_index(mat)
            d_nm = float(th) if unit == "nm" else th * design_nm / nj.real   # optical waves → nm
            cosj = np.sqrt(1.0 - (inv / nj) ** 2)
            etaj = nj * cosj if pol == "s" else nj / cosj
            delta = 2.0 * np.pi * nj * d_nm * cosj / wl                      # d, wl both nm
            c, s = np.cos(delta), np.sin(delta)
            a00, a01, a10, a11 = c, 1j * s / etaj, 1j * etaj * s, c
            M00, M01, M10, M11 = (M00 * a00 + M01 * a10, M00 * a01 + M01 * a11,
                                  M10 * a00 + M11 * a10, M10 * a01 + M11 * a11)
        B = M00 + M01 * etaS
        C = M10 + M11 * etaS
        out[pol] = ((eta0 * B - C) / (eta0 * B + C), 2.0 * eta0 / (eta0 * B + C))   # (r, t)
    r_s, t_s = out["s"]
    r_p, t_p = out["p"]
    # admittance (tangential-field) → fresnel/E-field convention (s unchanged; p flips sign + tilt)
    return r_s, -r_p, t_s, (cos_i / cos_sub) * t_p


def _any_perp(d):
    """A stable unit vector ⊥ each row of ``d`` (N,3): cross with the least-aligned axis."""
    ax = np.zeros_like(d)
    k = np.argmin(np.abs(d), axis=1)                        # the axis d leans on least
    ax[np.arange(len(d)), k] = 1.0
    p = np.cross(d, ax)
    return p / np.linalg.norm(p, axis=1, keepdims=True)


def _sp_axes(d, N, eps=1e-7):
    """Local s-axis for each ray from ``s = normalize(d × N)``, with the near-normal
    fallback (any ⊥ axis) where the plane of incidence is undefined."""
    s = np.cross(d, N)
    mag = np.linalg.norm(s, axis=1, keepdims=True)
    safe = mag[:, 0] > eps
    s_out = np.where(safe[:, None], s / np.where(mag < eps, 1.0, mag), _any_perp(d))
    return s_out


def _lab_basis(d):
    """Per-ray lab-frame transverse basis (e1≈x̂, e2≈ŷ for axial rays), ⊥ each direction in ``d``.
    Same construction the source polarization and the analyses use, so axes are consistent."""
    d = d / np.linalg.norm(d, axis=1, keepdims=True)
    up = np.array([0.0, 1.0, 0.0])
    a = np.tile(up, (len(d), 1))
    bad = np.abs(d @ up) > 0.999
    a[bad] = np.array([0.0, 0.0, 1.0])
    e1 = np.cross(a, d); e1 /= np.linalg.norm(e1, axis=1, keepdims=True)
    e2 = np.cross(d, e1)
    return e1, e2


def _rot2(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s], [s, c]])


@dataclass
class JonesElement:
    """An idealized polarization component applying a fixed **2×2 Jones matrix** (in the lab-frame
    transverse basis) to the carried field — a flat, ideal pass-through (no Fresnel loss, no reflected
    beam). Attach via ``add(..., jones=...)``. ``matrix`` is any 2×2 (rotators, circular polarizers, a
    measured element). ``Polarizer`` / ``Waveplate`` are convenience builders."""
    matrix: object

    def jones(self):
        J = np.asarray(self.matrix, complex)
        if J.shape != (2, 2):
            raise ValueError("JonesElement.matrix must be 2x2")
        return J


@dataclass
class Polarizer:
    """Ideal **linear** polarizer with transmission axis at ``angle`` [deg] (lab frame). ``extinction``
    is the intensity ratio T_max/T_min (``inf`` = ideal); the blocked axis transmits amplitude
    ``1/√extinction``."""
    angle: float = 0.0
    extinction: float = float("inf")

    def jones(self):
        eps = 0.0 if not np.isfinite(self.extinction) else 1.0 / np.sqrt(self.extinction)
        R = _rot2(np.deg2rad(self.angle))
        return (R @ np.diag([1.0, eps]) @ R.T).astype(complex)


@dataclass
class Waveplate:
    """Ideal wave plate (linear retarder): ``retardance`` in **waves** (0.25 = quarter-wave, 0.5 =
    half-wave) with the fast axis at ``angle`` [deg] (lab frame)."""
    retardance: float = 0.25
    angle: float = 0.0

    def jones(self):
        R = _rot2(np.deg2rad(self.angle)).astype(complex)
        d = np.exp(1j * 2.0 * np.pi * self.retardance)
        return R @ np.diag([1.0 + 0j, d]) @ R.T


def interface_RT(d_in, N, n1, n2, is_mirror, metal_ri=None, coating=None, wl=None):
    """Per-ray **unpolarized scalar** reflectance ``R`` and transmittance ``T`` at one interface
    (v0.5 power channel). Returns ``(R, T)`` arrays, each averaged over s and p.

    Uses the same physics as :func:`apply_surface` — bare :func:`fresnel` or the coating stack's
    :meth:`Coating.coefficients`, with the transmittance flux factor ``Re(n2·cosθ_t)/Re(n1·cosθ_i)``
    — but returns *both* R and T scalars (apply_surface only carries the physical branch). Ghost paths
    need the reflection off a *refracting* surface, which this provides.

    ``d_in`` : (M,3) incoming unit directions. ``N`` : (M,3) unit normals. For a mirror, ``T=0``
    (ideal ``R=1`` with no metal/coating; metal → Fresnel |r|²; dielectric HR coating → stack |r|²)."""
    d = d_in / np.linalg.norm(d_in, axis=1, keepdims=True)
    cos_i = np.clip(np.abs(np.sum(d * N, axis=1)), 1e-9, 1.0)           # orientation-agnostic
    has_coat = coating is not None and getattr(coating, "layers", None) is not None

    if is_mirror:
        if has_coat:                                                   # dielectric HR / enhanced mirror
            n_sub = metal_ri if metal_ri is not None else n1
            r_s, r_p, _, _ = coating.coefficients(n1, n_sub, cos_i, wl)
            R = 0.5 * (np.abs(r_s) ** 2 + np.abs(r_p) ** 2)
            return R, np.zeros_like(R)
        if metal_ri is not None:                                       # real metal mirror
            r_s, r_p, _, _, _ = fresnel(n1, metal_ri, cos_i)
            R = 0.5 * (np.abs(r_s) ** 2 + np.abs(r_p) ** 2)
            return R, np.zeros_like(R)
        return np.ones_like(cos_i), np.zeros_like(cos_i)               # ideal mirror

    # refracting surface
    if has_coat:
        r_s, r_p, t_s, t_p = coating.coefficients(n1, n2, cos_i, wl)
    else:
        r_s, r_p, t_s, t_p, _ = fresnel(n1, n2, cos_i)
    R = 0.5 * (np.abs(r_s) ** 2 + np.abs(r_p) ** 2)
    flux = _flux_factor(n1, n2, cos_i)                                 # Re(n2·cosθ_t)/Re(n1·cosθ_i)
    T = flux * 0.5 * (np.abs(t_s) ** 2 + np.abs(t_p) ** 2)
    return R, T


def apply_surface(E, d_in, d_out, N, n1, n2, is_mirror, metal_ri=None, coating=None, wl=None, jones=None):
    """Update the carried field across one interface (the rotate-in → apply → rotate-out
    sequence, vectorized).

    E     : (K, M, 3) complex field for K input states over M rays.
    d_in  : (M, 3) incoming unit directions.
    d_out : (M, 3) outgoing unit directions (refracted or reflected).
    N     : (M, 3) unit surface normals, oriented so ``cos_i = -(d_in·N) > 0``.
    n1, n2: real media indices (refraction). Reflection keeps the medium.
    metal_ri : optional complex index of a metallic mirror (real reflectance + phase);
               ``None`` at a mirror → ideal ``r = -1`` (100%).
    coating : optional :class:`Coating` on a refracting surface (tier 2) → its characteristic-matrix
              R/T replaces bare Fresnel; ``wl`` [nm] is the ray wavelength it's evaluated at.
    jones : optional :class:`JonesElement` (polarizer / waveplate / general 2×2) — an ideal component
            that applies its fixed lab-frame 2×2 to the field and skips Fresnel (tier 3).
    Returns the outgoing (K, M, 3) field.
    """
    if jones is not None:                                   # ideal Jones element: full 2×2 in the lab frame
        e1, e2 = _lab_basis(d_out)
        J = jones.jones()
        a1 = np.sum(E * e1[None, :, :], axis=-1)            # (K,M) field in the lab basis
        a2 = np.sum(E * e2[None, :, :], axis=-1)
        b1 = J[0, 0] * a1 + J[0, 1] * a2
        b2 = J[1, 0] * a1 + J[1, 1] * a2
        return b1[:, :, None] * e1[None, :, :] + b2[:, :, None] * e2[None, :, :]

    cos_i = -np.sum(d_in * N, axis=1)                       # (M,), ≥ 0
    s = _sp_axes(d_in, N)                                   # (M,3)
    p_in = np.cross(d_in, s)                                # (M,3), unit ⊥ d_in
    p_out = np.cross(d_out, s)                              # (M,3), unit ⊥ d_out

    if is_mirror:
        if coating is not None and coating.layers:          # dielectric HR (on ambient) or on a metal
            sub = metal_ri if metal_ri is not None else n1
            cs, cp, *_ = coating.coefficients(n1, sub, cos_i, wl)   # stack REFLECTANCE (r_s, r_p)
            if metal_ri is None and float(np.mean(np.abs(cs) ** 2)) < 0.8:
                warnings.warn(                              # weak stack, or an HR used off its band
                    "Coating on a mirror with no metal= reflects <80% at this wavelength — its substrate "
                    "is the ambient, so all the reflection comes from the stack. Make sure it is a "
                    "high-reflection stack across the wavelengths you trace, or set metal=... for a "
                    "reflective backing.",
                    stacklevel=2)
        elif metal_ri is not None:
            r_s, r_p, *_ = fresnel(n1, metal_ri, cos_i)     # bare metal
            cs, cp = r_s, r_p
        else:
            cs = cp = np.full(cos_i.shape, -1.0 + 0j)       # ideal mirror
    else:
        r_s, r_p, t_s, t_p, cos_t = fresnel(n1, n2, cos_i)  # bare case (and gives cos_t for the flux)
        if coating is not None and coating.layers:          # tier 2: layer-stack R/T
            r_s, r_p, t_s, t_p = coating.coefficients(n1, n2, cos_i, wl)
        flux = np.sqrt((n2 * cos_t) / (n1 * cos_i))         # common s/p factor → |E|² = power
        cs, cp = flux * t_s, flux * t_p

    Es = np.sum(E * s[None, :, :], axis=-1)                 # (K,M) complex
    Ep = np.sum(E * p_in[None, :, :], axis=-1)
    Es = cs[None, :] * Es
    Ep = cp[None, :] * Ep
    return Es[:, :, None] * s[None, :, :] + Ep[:, :, None] * p_out[None, :, :]


def initial_field(d, polarization):
    """Build the launch field ``E0`` (K, M, 3) for M ray directions ``d`` (M,3).

    ``polarization`` :
      * ``None`` → returns ``None`` (polarization off; scalar trace, no energy).
      * ``"unpolarized"`` → K=2 orthogonal fully-polarized states (average intensities
        at readout).
      * ``"x"`` / ``"y"`` → linear along the ray's transverse x/y axis.
      * a number → linear at that angle [deg] in the transverse plane.
      * ``"circular"`` / ``"lcp"`` / ``"rcp"`` → circular.

    A per-ray transverse basis ``(e1, e2)`` is built from ``d`` and a fixed global
    reference, so every ray carries the same state *relative to its own propagation*
    (not a naive projection of a global vector).
    """
    if polarization is None:
        return None
    d = d / np.linalg.norm(d, axis=1, keepdims=True)
    up = np.array([0.0, 1.0, 0.0])                          # reference; e1≈x̂, e2≈ŷ for axial rays
    a = np.tile(up, (len(d), 1))
    bad = np.abs(d @ up) > 0.999                            # ray ∥ reference → swap axis
    a[bad] = np.array([0.0, 0.0, 1.0])
    e1 = np.cross(a, d); e1 /= np.linalg.norm(e1, axis=1, keepdims=True)
    e2 = np.cross(d, e1)                                    # unit ⊥ d, e1

    def lin(theta):
        return (np.cos(theta) * e1 + np.sin(theta) * e2).astype(complex)

    p = polarization
    if isinstance(p, (int, float)):
        E0 = lin(np.deg2rad(float(p)))[None]
    elif p == "unpolarized":
        E0 = np.stack([e1.astype(complex), e2.astype(complex)])   # K=2
    elif p == "x":
        E0 = lin(0.0)[None]
    elif p == "y":
        E0 = lin(np.pi / 2)[None]
    elif p in ("circular", "rcp", "lcp"):
        sgn = -1.0 if p == "lcp" else 1.0
        E0 = ((e1 + sgn * 1j * e2) / np.sqrt(2.0)).astype(complex)[None]
    else:
        raise ValueError(f"unknown polarization {p!r}")
    return E0
