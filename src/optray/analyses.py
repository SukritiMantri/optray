"""Geometric analyses: spot (+ Airy), wavefront, layout, through-focus.

Each analysis plots by default and returns a small data object (good both
interactively and in scripts).
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import matplotlib.pyplot as plt

_CHIEF_MISS_TOL = 0.05        # chief within 5% of the stop radius -> trust it; else use centroid
_NAVY = "#2A3C73"
_ORANGE = "#E8743B"


@dataclass
class Spot:
    """Spot-diagram result (positions in µm relative to the centroid; mrad for an afocal system)."""
    rms_um: float
    geo_um: float
    airy_um: float
    x: np.ndarray
    y: np.ndarray
    cx: float = 0.0             # image-centroid x on the image plane [mm]
    cy: float = 0.0             # image-centroid y on the image plane [mm]
    units: str = "µm"          # "µm" (focal spot) or "mrad" (afocal, angular spot)

    @property
    def diffraction_limited(self) -> bool:
        """True when the geometric spot fits inside the Airy disk."""
        return self.geo_um <= self.airy_um

    def plot(self, airy=True):
        return _plot_spot(self, airy)


@dataclass
class Wavefront:
    """Exit-pupil wavefront (OPD) result at best focus."""
    rms_waves: float
    opd: np.ndarray     # waves, per pupil sample
    x: np.ndarray       # pupil coords [mm]
    y: np.ndarray

    def plot(self):
        return _plot_wavefront(self)


def spot(result, airy=True, plot=True, plane=None) -> Spot:
    """Spot diagram + RMS/GEO radius, with an optional Airy-disk reference.

    ``plane`` : evaluate the spot at this axial plane ``z`` [mm] instead of the field's own best focus
    (``None``, the default). Use ``system.image_plane_z`` for the spot on the common flat sensor — e.g.
    the defocus a curved field actually shows, or to match a convention that reports at a fixed plane.
    Ignored for an afocal (angular) spot.

    For an **afocal** system (``system.afocal``) the output is collimated, so the spot is **angular**:
    ray angles about the mean output direction, in **mrad**, with the angular Airy radius
    ``1.22·λ/D`` (D = output beam diameter) as the diffraction reference."""
    if getattr(result, "afocal", False):
        _, tx, ty = result._angular_spot()                            # ray angles about the mean [rad]
        xr, yr = tx * 1e3, ty * 1e3                                   # mrad
        rms = float(np.sqrt(np.mean(xr ** 2 + yr ** 2)))
        geo = float(np.sqrt(xr ** 2 + yr ** 2).max())
        D = result.output_diameter()                                  # exit beam diameter [mm]
        lam_mm = result.wavelength_nm * 1e-6
        airy = float(1.22 * lam_mm / D * 1e3) if D > 0 else float("inf")   # angular Airy radius [mrad]
        sp = Spot(rms, geo, airy, xr, yr, 0.0, 0.0, units="mrad")
        if plot:
            _plot_spot(sp, True)
        return sp
    zf = result.best_focus if plane is None else float(plane)
    Pl, dl = result.P[result.alive], result.d[result.alive]
    t = (zf - Pl[:, 2]) / dl[:, 2]
    xf, yf = Pl[:, 0] + dl[:, 0] * t, Pl[:, 1] + dl[:, 1] * t
    cx, cy = float(xf.mean()), float(yf.mean())                       # image centroid [mm]
    xr, yr = (xf - cx) * 1e3, (yf - cy) * 1e3                          # µm (relative to centroid)
    rms = float(np.sqrt(np.mean(xr ** 2 + yr ** 2)))
    geo = float(np.sqrt(xr ** 2 + yr ** 2).max())
    na = result.image_na()
    lam_um = result.wavelength_nm * 1e-3
    airy_um = float(0.61 * lam_um / na) if na > 0 else float("inf")
    sp = Spot(rms, geo, airy_um, xr, yr, cx, cy)
    if plot:
        _plot_spot(sp, airy)
    return sp


def _plot_spot(sp: Spot, airy=True):
    fig, ax = plt.subplots(figsize=(4.4, 4.4))
    ax.scatter(sp.x, sp.y, s=2, color=_NAVY, alpha=0.45)
    u = getattr(sp, "units", "µm")
    if airy and np.isfinite(sp.airy_um):
        th = np.linspace(0, 2 * np.pi, 200)
        ax.plot(sp.airy_um * np.cos(th), sp.airy_um * np.sin(th),
                color=_ORANGE, lw=1.4, label=f"Airy disk = {sp.airy_um:.2f} {u}")
    # centroid marker (the spot is drawn relative to it, so it sits at the origin)
    ax.plot(0, 0, marker="+", color="#C0392B", ms=13, mew=2.0,
            label=f"centroid @ ({sp.cx:.3f}, {sp.cy:.3f}) mm")
    ax.axhline(0, color="0.7", lw=0.5, zorder=0); ax.axvline(0, color="0.7", lw=0.5, zorder=0)
    ax.legend(fontsize=8, loc="upper right")
    ax.set_aspect("equal")
    ax.set_xlabel(f"x ({u})"); ax.set_ylabel(f"y ({u})")
    dl = "  ✓ diffraction-limited" if sp.diffraction_limited else ""
    where = "angular (afocal)" if u == "mrad" else "@ best focus"
    ax.set_title(f"Spot {where} — RMS {sp.rms_um:.2f} {u}{dl}")
    plt.tight_layout(); plt.show()
    return fig


def wavefront(result, plot=True) -> Wavefront:
    """Exit-pupil OPD map + RMS wavefront error in waves (piston + tilt removed)."""
    xp, yp, Wl = result._opd_waves()                                 # off-axis-correct
    wf = Wavefront(float(np.std(Wl)), Wl, xp, yp)
    if plot:
        _plot_wavefront(wf)
    return wf


@dataclass
class Interferogram:
    """Synthetic two-beam interferogram (fringe map) of the exit-pupil wavefront."""
    intensity: np.ndarray   # 2-D fringe image over the unit pupil (NaN outside)
    extent: tuple           # (xmin, xmax, ymin, ymax) = (-1, 1, -1, 1)
    pv_waves: float         # peak-to-valley wavefront error [waves]
    rms_waves: float        # RMS wavefront error [waves]
    tilt_waves: float       # x-tilt added to form the fringes [waves]

    def plot(self):
        return _plot_interferogram(self)


def interferogram(result, tilt=0.0, n=240, plot=True) -> Interferogram:
    """Synthetic interferogram — the exit-pupil wavefront rendered as two-beam
    interference fringes, as an interferometer (Fizeau / Twyman–Green) would show it.

    Bright fringes trace contours where the optical path differs by whole waves,
    the fringe intensity being ``0.5*(1 + cos(2π·W))`` for wavefront ``W`` in waves.

    tilt : waves of x-tilt added across the pupil. ``0`` → *nulled* fringes that are
           contours of constant OPD (defocus → rings, astigmatism → a saddle, coma →
           offset curves); a few waves → nominally straight fringes bent by the
           aberration (the classic bench view).
    """
    from scipy.interpolate import griddata
    xp, yp, W = result._opd_waves()                     # off-axis-correct OPD [waves]
    r = np.hypot(xp, yp); rmax = r.max() or 1.0
    xn, yn = xp / rmax, yp / rmax
    pv, rms = float(W.max() - W.min()), float(np.std(W))
    Wt = W + float(tilt) * xn
    g = np.linspace(-1.0, 1.0, n)
    GX, GY = np.meshgrid(g, g)
    Wg = griddata((xn, yn), Wt, (GX, GY), method="cubic")
    inten = 0.5 * (1.0 + np.cos(2.0 * np.pi * Wg))
    inten[GX ** 2 + GY ** 2 > 1.0] = np.nan             # mask outside the pupil
    obj = Interferogram(inten, (-1.0, 1.0, -1.0, 1.0), pv, rms, float(tilt))
    if plot:
        _plot_interferogram(obj)
    return obj


def _plot_interferogram(ig: Interferogram):
    fig, ax = plt.subplots(figsize=(4.6, 4.6))
    ax.imshow(ig.intensity, extent=ig.extent, origin="lower", cmap="gray", vmin=0, vmax=1)
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    ttl = f"Interferogram — PV {ig.pv_waves:.2f}λ, RMS {ig.rms_waves:.3f}λ"
    if ig.tilt_waves:
        ttl += f"  (+{ig.tilt_waves:.0f}λ tilt)"
    ax.set_title(ttl, fontsize=10)
    plt.tight_layout(); plt.show()
    return fig


def _plot_wavefront(wf: Wavefront):
    fig, ax = plt.subplots(figsize=(4.8, 4.0))
    sc = ax.scatter(wf.x, wf.y, c=wf.opd, s=8, cmap="RdBu_r")
    plt.colorbar(sc, ax=ax, label="W (waves)")
    ax.set_aspect("equal")
    ax.set_xlabel("pupil x (mm)"); ax.set_ylabel("pupil y (mm)")
    ax.set_title(f"Wavefront — RMS {wf.rms_waves:.3f} waves")
    plt.tight_layout(); plt.show()
    return fig


_ZERNIKE_NAMES = [
    "piston", "tilt_x", "tilt_y", "defocus", "astig_45", "astig_0",
    "coma_y", "coma_x", "trefoil_y", "trefoil_x", "spherical",
    "sec_astig_0", "sec_astig_45", "tetrafoil_x", "tetrafoil_y",
]


def _zernike_basis(rho, th):
    """Noll-ordered, RMS-normalized Zernike terms Z1..Z15 as columns."""
    import numpy as np
    r2, r3, r4 = rho ** 2, rho ** 3, rho ** 4
    s = np.sqrt
    return np.column_stack([
        np.ones_like(rho),                          # 1 piston
        2 * rho * np.cos(th),                       # 2 tilt x
        2 * rho * np.sin(th),                       # 3 tilt y
        s(3) * (2 * r2 - 1),                        # 4 defocus
        s(6) * r2 * np.sin(2 * th),                 # 5 astigmatism 45
        s(6) * r2 * np.cos(2 * th),                 # 6 astigmatism 0/90
        s(8) * (3 * r3 - 2 * rho) * np.sin(th),     # 7 coma y
        s(8) * (3 * r3 - 2 * rho) * np.cos(th),     # 8 coma x
        s(8) * r3 * np.sin(3 * th),                 # 9 trefoil y
        s(8) * r3 * np.cos(3 * th),                 # 10 trefoil x
        s(5) * (6 * r4 - 6 * r2 + 1),               # 11 primary spherical
        s(10) * (4 * r4 - 3 * r2) * np.cos(2 * th), # 12 secondary astig 0
        s(10) * (4 * r4 - 3 * r2) * np.sin(2 * th), # 13 secondary astig 45
        s(10) * r4 * np.cos(4 * th),                # 14 tetrafoil x
        s(10) * r4 * np.sin(4 * th),                # 15 tetrafoil y
    ])


@dataclass
class Zernike:
    """Zernike decomposition of the exit-pupil wavefront (coefficients in waves)."""
    coeffs: dict            # name -> coefficient [waves] (Noll-normalized RMS)
    residual_rms: float     # RMS of the un-modeled residual [waves]

    def dominant(self, n=6):
        """The n largest-magnitude terms (excluding piston), as (name, coeff)."""
        items = [(k, v) for k, v in self.coeffs.items() if k != "piston"]
        return sorted(items, key=lambda kv: -abs(kv[1]))[:n]


def zernike(result, plot=True) -> Zernike:
    """Fit the exit-pupil wavefront to standard (Noll) Zernike polynomials.

    Piston and tilt are near zero (removed as image shift); the meaningful terms
    are defocus, astigmatism, coma, spherical, etc. RMS-normalized, so
    ``sqrt(sum(coeff**2))`` over the non-piston terms ~ the RMS wavefront error.
    """
    xp, yp, Wl = result._opd_waves()
    r = np.hypot(xp, yp)
    rmax = r.max() if r.max() > 0 else 1.0
    rho, th = r / rmax, np.arctan2(yp, xp)
    Z = _zernike_basis(rho, th)
    coef, *_ = np.linalg.lstsq(Z, Wl, rcond=None)
    resid = Wl - Z @ coef
    obj = Zernike(dict(zip(_ZERNIKE_NAMES, coef.tolist())), float(np.std(resid)))
    if plot:
        _plot_zernike(obj)
    return obj


def _plot_zernike(z: Zernike):
    names = [n for n in _ZERNIKE_NAMES if n != "piston"]
    vals = [z.coeffs[n] for n in names]
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    ax.bar(range(len(names)), vals, color=_NAVY)
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xticks(range(len(names))); ax.set_xticklabels(names, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("coefficient (waves)")
    ax.set_title(f"Zernike terms — residual RMS {z.residual_rms:.3f} waves")
    plt.tight_layout(); plt.show()
    return fig


def through_focus(result, plot=True):
    """RMS spot radius vs axial defocus about best focus."""
    zf = result.best_focus
    span = max(2.0, 0.05 * abs(zf))
    zs = np.linspace(zf - span, zf + span, 41)
    rms = np.array([result._spot_rms_at(z)[0] for z in zs]) * 1e3     # µm
    if plot:
        fig, ax = plt.subplots(figsize=(5.0, 3.6))
        ax.plot((zs - zf) * 1e3, rms, "-", color=_NAVY)
        ax.set_xlabel("defocus (µm)"); ax.set_ylabel("RMS spot (µm)")
        ax.set_title("Through-focus"); ax.grid(alpha=0.3)
        plt.tight_layout(); plt.show()
    return (zs - zf) * 1e3, rms


@dataclass
class RayFan:
    """Transverse ray aberration and OPD along the meridional (y) and sagittal (x) pupil axes."""
    py: np.ndarray      # meridional pupil coord (normalized)
    ey: np.ndarray      # transverse y error [µm]
    opd_y: np.ndarray   # OPD along meridional [waves]
    px: np.ndarray      # sagittal pupil coord (normalized)
    ex: np.ndarray      # transverse x error [µm]
    opd_x: np.ndarray   # OPD along sagittal [waves]


def ray_fan(result, plot=True, band=0.06):
    """Ray-aberration & OPD fans: transverse error and wavefront vs pupil coordinate,
    sampled along the meridional (x~0) and sagittal (y~0) axes of the **exit pupil**
    (consistent with the wavefront/Zernike/interferogram reference)."""
    zf = result.best_focus
    al = result.alive
    Pl, dl = result.P[al], result.d[al]
    xp, yp, _ = result._pupil_coords(al)            # exit-pupil coord (consistent with the OPD)
    t = (zf - Pl[:, 2]) / dl[:, 2]
    xf, yf = Pl[:, 0] + dl[:, 0] * t, Pl[:, 1] + dl[:, 1] * t
    xc, yc = xf.mean(), yf.mean()
    rmax = np.hypot(xp, yp).max() or 1.0
    _, _, Wl = result._opd_waves(zf)

    mer = np.abs(xp) < band * rmax
    sag = np.abs(yp) < band * rmax
    oy = np.argsort(yp[mer]); ox = np.argsort(xp[sag])
    fan = RayFan(
        yp[mer][oy] / rmax, (yf[mer][oy] - yc) * 1e3, Wl[mer][oy],
        xp[sag][ox] / rmax, (xf[sag][ox] - xc) * 1e3, Wl[sag][ox],
    )
    if plot:
        _plot_ray_fan(fan)
    return fan


def _plot_ray_fan(fan: RayFan):
    fig, ax = plt.subplots(1, 2, figsize=(8.4, 3.4))
    ax[0].plot(fan.py, fan.ey, "-", color=_NAVY, label="meridional (y)")
    ax[0].plot(fan.px, fan.ex, "--", color=_ORANGE, label="sagittal (x)")
    ax[0].set_xlabel("pupil (normalized)"); ax[0].set_ylabel("transverse error (µm)")
    ax[0].set_title("Ray fan"); ax[0].axhline(0, color="k", lw=0.5); ax[0].legend(fontsize=8)
    ax[1].plot(fan.py, fan.opd_y, "-", color=_NAVY, label="meridional")
    ax[1].plot(fan.px, fan.opd_x, "--", color=_ORANGE, label="sagittal")
    ax[1].set_xlabel("pupil (normalized)"); ax[1].set_ylabel("OPD (waves)")
    ax[1].set_title("OPD fan"); ax[1].axhline(0, color="k", lw=0.5); ax[1].legend(fontsize=8)
    for a in ax:
        a.grid(alpha=0.3)
    plt.tight_layout(); plt.show()
    return fig


# ======================================================================
# Polychromatic analyses (operate on a SpectralResult: one field, many λ)
# ======================================================================

def _wavelength_rgb(nm):
    """Approximate visible-spectrum RGB for a wavelength [nm] (for plot colours)."""
    w = float(nm)
    w = min(max(w, 380.0), 750.0)
    if w < 440:   R, G, B = -(w - 440) / 60.0, 0.0, 1.0
    elif w < 490: R, G, B = 0.0, (w - 440) / 50.0, 1.0
    elif w < 510: R, G, B = 0.0, 1.0, -(w - 510) / 20.0
    elif w < 580: R, G, B = (w - 510) / 70.0, 1.0, 0.0
    elif w < 645: R, G, B = 1.0, -(w - 645) / 65.0, 0.0
    else:         R, G, B = 1.0, 0.0, 0.0
    return (R, G, B)


def _centroid_at(result, zf):
    """(x, y) centroid [mm] of a result's surviving rays projected to plane z=zf."""
    Pl, dl = result.P[result.alive], result.d[result.alive]
    t = (zf - Pl[:, 2]) / dl[:, 2]
    xf, yf = Pl[:, 0] + dl[:, 0] * t, Pl[:, 1] + dl[:, 1] * t
    return float(xf.mean()), float(yf.mean()), xf, yf


@dataclass
class ChromaticFocalShift:
    """Paraxial focus vs wavelength (axial / longitudinal chromatic aberration)."""
    wavelengths: np.ndarray     # [nm]
    focus_mm: np.ndarray        # each colour's paraxial focal plane [mm, absolute z]
    shift_um: np.ndarray        # focus relative to the primary wavelength [µm]
    primary_nm: float

    @property
    def span_um(self) -> float:
        """Total focal spread across the band [µm] (the achromat figure of merit).

        For a crown/flint achromat the residual is the *secondary spectrum* (the
        d-line sits a little off the shared F/C focus)."""
        return float(self.focus_mm.max() - self.focus_mm.min()) * 1e3

    def plot(self):
        return _plot_focal_shift(self)


def chromatic_focal_shift(system, plot=True) -> ChromaticFocalShift:
    """Paraxial focal-plane position of each wavelength — pure axial colour.

    This is the standard chromatic-focal-shift analysis (back focal distance vs
    wavelength): a **first-order property of the system** (no rays), so it lives on
    ``System`` alongside ``efl``/``bfd`` and always reflects the current prescription.
    A singlet gives a monotonic curve (blue short, red long); a corrected achromat
    brings F and C to a common focus, leaving only the small secondary-spectrum fold."""
    from .paraxial import paraxial
    wls = np.array(system.wavelengths, float)
    z_last = sum(s.thickness for s in system.surfaces[:-1])   # last-surface vertex z
    foci = np.array([z_last + paraxial(system, wl=w).bfd for w in wls], float)
    ref = foci[system.primary]
    obj = ChromaticFocalShift(wls, foci, (foci - ref) * 1e3, float(system.wavelength_nm))
    if plot:
        _plot_focal_shift(obj)
    return obj


def _plot_focal_shift(c: ChromaticFocalShift):
    fig, ax = plt.subplots(figsize=(5.0, 3.8))
    ax.plot(c.shift_um, c.wavelengths, "-", color=_NAVY, zorder=1)
    ax.scatter(c.shift_um, c.wavelengths,
               c=[_wavelength_rgb(w) for w in c.wavelengths], s=55, zorder=2, edgecolor="k", lw=0.4)
    ax.axvline(0, color="#1E8449", ls="--", lw=1.0, label=f"primary {c.primary_nm:.0f} nm")
    ax.set_xlabel("focus shift vs primary (µm)"); ax.set_ylabel("wavelength (nm)")
    ax.set_title(f"Chromatic focal shift — span {c.span_um:.1f} µm")
    ax.grid(alpha=0.3); ax.legend(fontsize=8)
    plt.tight_layout(); plt.show()
    return fig


@dataclass
class AxialColor:
    """Real-ray best-focus plane vs wavelength — the *actual* axial colour."""
    wavelengths: np.ndarray     # [nm]
    focus_mm: np.ndarray        # each colour's real-ray best-focus plane [mm]
    shift_um: np.ndarray        # focus relative to the primary wavelength [µm]
    primary_nm: float

    @property
    def span_um(self) -> float:
        """Total real-ray focal spread across the band [µm]."""
        return float(self.focus_mm.max() - self.focus_mm.min()) * 1e3

    def plot(self):
        return _plot_axial_color(self)


def axial_color(spec, plot=True) -> AxialColor:
    """Real-ray best-focus plane of each wavelength — the axial colour that actually
    occurs at this aperture, **including spherochromatism**.

    This is the real-ray complement to the paraxial ``System.chromatic_focal_shift``:
    it uses each colour's traced ``best_focus`` (min-RMS-spot plane), so it can diverge
    from the first-order value when spherical aberration varies with wavelength. Because
    it needs the traced rays it lives on the result, not on ``System``."""
    wls = np.array(spec.wavelengths, float)
    foci = np.array([r.best_focus for r in spec.results], float)
    ref = foci[spec.system.primary]
    obj = AxialColor(wls, foci, (foci - ref) * 1e3, float(spec.system.wavelength_nm))
    if plot:
        _plot_axial_color(obj)
    return obj


def _plot_axial_color(c: AxialColor):
    fig, ax = plt.subplots(figsize=(5.0, 3.8))
    ax.plot(c.shift_um, c.wavelengths, "-", color=_NAVY, zorder=1)
    ax.scatter(c.shift_um, c.wavelengths,
               c=[_wavelength_rgb(w) for w in c.wavelengths], s=55, zorder=2, edgecolor="k", lw=0.4)
    ax.axvline(0, color="#1E8449", ls="--", lw=1.0, label=f"primary {c.primary_nm:.0f} nm")
    ax.set_xlabel("real best-focus shift vs primary (µm)"); ax.set_ylabel("wavelength (nm)")
    ax.set_title(f"Axial colour (real-ray) — span {c.span_um:.1f} µm")
    ax.grid(alpha=0.3); ax.legend(fontsize=8)
    plt.tight_layout(); plt.show()
    return fig


@dataclass
class LateralColor:
    """Image height vs wavelength at the reference plane (transverse chromatic aberration)."""
    wavelengths: np.ndarray     # [nm]
    cx_um: np.ndarray           # centroid x at the reference plane, rel. to primary [µm]
    cy_um: np.ndarray           # centroid y at the reference plane, rel. to primary [µm]
    radial_um: np.ndarray       # radial displacement from the primary centroid [µm]
    primary_nm: float

    @property
    def span_um(self) -> float:
        """Peak lateral-colour separation across the band [µm]."""
        return float(self.radial_um.max())

    def plot(self):
        return _plot_lateral_color(self)


def lateral_color(spec, plot=True) -> LateralColor:
    """Per-wavelength image-point (centroid) at the shared reference plane, relative to
    the primary colour — transverse chromatic aberration. Near zero on-axis; grows with field."""
    zf = spec.reference_focus
    cs = np.array([_centroid_at(r, zf)[:2] for r in spec.results], float)   # (Nwl, 2)
    ref = cs[spec.system.primary]
    dxy = (cs - ref) * 1e3                                                   # µm
    radial = np.hypot(dxy[:, 0], dxy[:, 1])
    obj = LateralColor(np.array(spec.wavelengths, float), dxy[:, 0], dxy[:, 1],
                       radial, float(spec.system.wavelength_nm))
    if plot:
        _plot_lateral_color(obj)
    return obj


def _plot_lateral_color(lc: LateralColor):
    fig, ax = plt.subplots(figsize=(5.0, 3.8))
    ax.plot(lc.wavelengths, lc.radial_um, "-", color=_NAVY, zorder=1)
    ax.scatter(lc.wavelengths, lc.radial_um,
               c=[_wavelength_rgb(w) for w in lc.wavelengths], s=55, zorder=2, edgecolor="k", lw=0.4)
    ax.set_xlabel("wavelength (nm)"); ax.set_ylabel("lateral shift vs primary (µm)")
    ax.set_title(f"Lateral colour — span {lc.span_um:.2f} µm")
    ax.grid(alpha=0.3)
    plt.tight_layout(); plt.show()
    return fig


@dataclass
class PolychromaticSpot:
    """Weighted overlay of the per-wavelength spots at the shared reference plane."""
    wavelengths: np.ndarray     # [nm]
    weights: np.ndarray
    xs: list                    # list of per-λ x arrays [µm] about the combined centroid
    ys: list                    # list of per-λ y arrays [µm]
    rms_um: float               # weighted RMS radius [µm]
    airy_um: float = float("inf")   # primary-λ Airy radius [µm]; inf → not drawn

    def plot(self):
        return _plot_poly_spot(self)


def polychromatic_spot(spec, airy=True, plot=True) -> PolychromaticSpot:
    """Overlay every wavelength's spot at the reference (primary-focus) plane, weighted.

    This is what a white point source looks like on the detector: the combined RMS
    folds in both geometric aberration and chromatic blur. ``airy=True`` records the
    primary-wavelength Airy radius so the plot can draw the diffraction-disk reference."""
    zf = spec.reference_focus
    w = np.array(spec.weights, float)
    pts = [_centroid_at(r, zf)[2:] for r in spec.results]                   # [(xf,yf), ...]
    means = np.array([[xf.mean(), yf.mean()] for xf, yf in pts])            # per-λ centroids
    xc, yc = (w[:, None] * means).sum(0) / w.sum()                          # weighted centroid
    xs = [(xf - xc) * 1e3 for xf, yf in pts]
    ys = [(yf - yc) * 1e3 for xf, yf in pts]
    num = sum(wi * float(np.mean(xi ** 2 + yi ** 2)) for wi, xi, yi in zip(w, xs, ys))
    rms = float(np.sqrt(num / w.sum()))
    airy_um = spot(spec.primary, plot=False).airy_um if airy else float("inf")
    obj = PolychromaticSpot(np.array(spec.wavelengths, float), w, xs, ys, rms, airy_um)
    if plot:
        _plot_poly_spot(obj)
    return obj


def _plot_poly_spot(ps: PolychromaticSpot):
    fig, ax = plt.subplots(figsize=(4.6, 4.6))
    for wl, xi, yi in zip(ps.wavelengths, ps.xs, ps.ys):
        ax.scatter(xi, yi, s=2, color=_wavelength_rgb(wl), alpha=0.5, label=f"{wl:.0f} nm")
    if np.isfinite(ps.airy_um):
        th = np.linspace(0, 2 * np.pi, 200)
        ax.plot(ps.airy_um * np.cos(th), ps.airy_um * np.sin(th),
                color=_ORANGE, lw=1.4, label=f"Airy disk = {ps.airy_um:.2f} µm")
    ax.set_aspect("equal")
    ax.set_xlabel("x (µm)"); ax.set_ylabel("y (µm)")
    ax.set_title(f"Polychromatic spot — weighted RMS {ps.rms_um:.2f} µm")
    ax.legend(fontsize=8, loc="upper right", markerscale=3)
    plt.tight_layout(); plt.show()
    return fig


@dataclass
class Distortion:
    """Real chief-ray image height vs the ideal (undistorted) height, per field."""
    field: np.ndarray       # field angle [deg] (object at inf) or object height [mm]
    percent: np.ndarray     # distortion [%] = (h_real - h_ideal)/h_ideal * 100
    mode: str               # 'angle' or 'height'

    @property
    def max_abs(self) -> float:
        v = self.percent[np.isfinite(self.percent)]
        return float(np.max(np.abs(v))) if len(v) else float("nan")

    def plot(self):
        return _plot_distortion(self)


def distortion(result, plot=True) -> Distortion:
    """Distortion per field: the **chief-ray** image height vs the ideal (undistorted)
    height. Uses the explicit chief ray (through the stop centre). The ideal is
    ``f·tanθ`` for an object at infinity, else ``|magnification|·(object height)``.
    Positive → pincushion, negative → barrel; zero on-axis."""
    sys = result.system
    infinite = sys.object_at_infinity
    efl = sys.efl
    mag = None if infinite else abs(sys.magnification())
    fld, pct = [], []
    for i, f in enumerate(result.fields):
        tr = result[i]                                      # TraceResult, or delegates to primary
        m = float(np.hypot(f[0], f[1]))
        if m < 1e-9:                                        # on-axis: distortion is 0 by definition
            fld.append(0.0); pct.append(0.0); continue
        if getattr(tr, "chief_P", None) is None:
            fld.append(m); pct.append(float("nan")); continue
        zf = tr.best_focus
        cP = np.asarray(tr.chief_P, float); cd = np.asarray(tr.chief_dir, float)
        t = (zf - cP[2]) / cd[2]
        h_real = float(np.hypot(cP[0] + cd[0] * t, cP[1] + cd[1] * t))
        h_ideal = efl * np.tan(np.radians(m)) if infinite else mag * m
        fld.append(m); pct.append((h_real - h_ideal) / h_ideal * 100.0)
    obj = Distortion(np.array(fld), np.array(pct), "angle" if infinite else "height")
    if plot:
        _plot_distortion(obj)
    return obj


def _plot_distortion(dst: Distortion):
    fig, ax = plt.subplots(figsize=(5.0, 3.6))
    ax.plot(dst.field, dst.percent, "o-", color=_NAVY)
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xlabel("field angle (deg)" if dst.mode == "angle" else "object height (mm)")
    ax.set_ylabel("distortion (%)")
    ax.set_title(f"Distortion — max |{dst.max_abs:.2f}| %")
    ax.grid(alpha=0.3); plt.tight_layout(); plt.show()
    return fig


@dataclass
class Telecentricity:
    """Telecentricity error per field — the real **chief-ray angle** measured from the
    optical (z) axis, on **both** sides of the system. Zero = perfectly telecentric.

    Image space (``cra_*``): chief-ray angle at the image; zero ⟺ exit pupil at infinity
    (uniform sensor CRA, flat-field illumination). Object space (``cra_obj_*``): chief-ray
    launch angle in object space; zero ⟺ entrance pupil at infinity (magnification constant
    with object distance — the machine-vision/metrology condition). Object space is **only
    meaningful for a finite object**; for an object at infinity it is N/A (``NaN``).

    ``*_deg`` is the magnitude (≥0); ``*_signed_deg`` carries the direction: **+ diverging**
    (chief ray tilts away from the axis, pupil on the far side) / **− converging** (toward the
    axis). A sign flip across the field is the fingerprint of a stop near — but not at — the
    focal point. ``is_bitelecentric`` is true when *both* sides are telecentric."""
    field: np.ndarray               # field angle [deg] (object at inf) or object height [mm]
    cra_deg: np.ndarray             # |image-space chief-ray angle| [deg]
    cra_signed_deg: np.ndarray      # signed image-space angle [deg]: + diverging / - converging
    exit_pupil_z: float             # paraxial exit-pupil distance from last vertex [mm]; inf = telecentric
    cra_obj_deg: np.ndarray         # |object-space chief-ray angle| [deg] (NaN if object at infinity)
    cra_obj_signed_deg: np.ndarray  # signed object-space angle [deg]
    entrance_pupil_z: float         # paraxial entrance-pupil distance from first vertex [mm]; inf = telecentric
    object_applicable: bool         # False when the object is at infinity (object space N/A)
    mode: str                       # 'angle' or 'height'

    # --- image space -----------------------------------------------------
    @property
    def cra_mrad(self) -> np.ndarray:
        """|Image-space chief-ray angle| per field [mrad]."""
        return np.radians(self.cra_deg) * 1e3

    @property
    def cra_signed_mrad(self) -> np.ndarray:
        """Signed image-space chief-ray angle per field [mrad] (+ diverging / - converging)."""
        return np.radians(self.cra_signed_deg) * 1e3

    @property
    def max_abs_deg(self) -> float:
        """Worst-case |image-space chief-ray angle| across the field [deg]."""
        v = self.cra_deg[np.isfinite(self.cra_deg)]
        return float(np.max(np.abs(v))) if len(v) else float("nan")

    @property
    def is_telecentric(self) -> bool:
        """Image-space telecentric: worst-case image-space chief-ray angle below ~1 mrad."""
        return self.max_abs_deg < np.degrees(1e-3)

    # --- object space ----------------------------------------------------
    @property
    def cra_obj_mrad(self) -> np.ndarray:
        """|Object-space chief-ray angle| per field [mrad] (NaN if object at infinity)."""
        return np.radians(self.cra_obj_deg) * 1e3

    @property
    def cra_obj_signed_mrad(self) -> np.ndarray:
        """Signed object-space chief-ray angle per field [mrad]."""
        return np.radians(self.cra_obj_signed_deg) * 1e3

    @property
    def max_abs_obj_deg(self) -> float:
        """Worst-case |object-space chief-ray angle| across the field [deg] (NaN if N/A)."""
        if not self.object_applicable:
            return float("nan")
        v = self.cra_obj_deg[np.isfinite(self.cra_obj_deg)]
        return float(np.max(np.abs(v))) if len(v) else float("nan")

    @property
    def is_telecentric_object(self) -> bool:
        """Object-space telecentric: worst-case object-space chief-ray angle below ~1 mrad
        (always False when the object is at infinity)."""
        return self.object_applicable and self.max_abs_obj_deg < np.degrees(1e-3)

    # --- both ------------------------------------------------------------
    @property
    def is_bitelecentric(self) -> bool:
        """True when the system is telecentric in **both** object and image space."""
        return self.is_telecentric and self.is_telecentric_object

    def plot(self):
        return _plot_telecentricity(self)


def _chief_cra(cd, ref_xy):
    """(magnitude, signed) chief-ray angle [deg] from direction ``cd`` (3-vector), with the
    sign set by whether the transverse direction points outward along ``ref_xy`` (+ diverging)
    or inward (− converging). Returns (nan, nan) if ``cd`` is None."""
    if cd is None:
        return float("nan"), float("nan")
    cd = np.asarray(cd, float)
    ang = float(np.degrees(np.arctan2(np.hypot(cd[0], cd[1]), abs(cd[2]))))
    sign = 1.0
    if ref_xy is not None:
        rx, ry = ref_xy
        if np.hypot(rx, ry) > 1e-9:
            sign = 1.0 if (cd[0] * rx + cd[1] * ry) >= 0 else -1.0
    return ang, sign * ang


def telecentricity(result, plot=True) -> Telecentricity:
    """Telecentricity error per field, in **object and image space**, from the real chief ray.
    By default the chief is the exact ray through the stop centre (aperture-independent); where
    the pupil is too aberrated for that ray to reach the stop centre, it falls back to the robust
    **bundle-centroid** direction (the mean of the stop-filling bundle). Either way it folds in
    pupil aberration.

    Image space: chief-ray angle at the image (zero ⟺ exit pupil at infinity — uniform sensor
    CRA). Object space: chief-ray launch angle (zero ⟺ entrance pupil at infinity — constant
    magnification; the machine-vision condition), reported only for a finite object. Each side
    also reports its paraxial pupil distance as the first-order check, and ``is_bitelecentric``
    flags both-sided telecentricity.

    This mirrors how a telecentric design is scored in Zemax (the chief-ray ``RANG`` operand
    targeted to zero, on whichever side; pupil-at-infinity is the paraxial check)."""
    sys = result.system
    infinite = sys.object_at_infinity
    fld, cra, cra_s, crao, crao_s = [], [], [], [], []
    for i, f in enumerate(result.fields):
        tr = getattr(result[i], "primary", result[i])       # TraceResult (poly -> primary)
        m = float(np.hypot(f[0], f[1]))
        fld.append(m)
        if m < 1e-9:                                         # on-axis chief IS the axis -> exactly 0
            cra.append(0.0); cra_s.append(0.0)
            crao.append(float("nan") if infinite else 0.0)
            crao_s.append(float("nan") if infinite else 0.0)
            continue
        # Default: the exact chief ray through the stop centre (aperture-independent). Fall back to
        # the robust bundle-centroid only when the chief can't reach the centre (pupil too aberrated).
        miss = getattr(tr, "chief_miss", None)
        reliable = (miss is not None) and np.isfinite(miss) and (miss < _CHIEF_MISS_TOL)
        img_dir = tr.chief_dir if reliable else tr.mean_chief_dir("image")
        obj_dir = tr.chief_dir0 if reliable else tr.mean_chief_dir("object")
        # image-space sign reference: the bundle's mean landing at the image plane
        ref = None
        al = getattr(tr, "alive", None)
        if al is not None and np.any(al):
            P = tr.P[al]; d = tr.d[al]
            t = (tr.best_focus - P[:, 2]) / d[:, 2]
            ref = (float((P[:, 0] + d[:, 0] * t).mean()), float((P[:, 1] + d[:, 1] * t).mean()))
        a, s = _chief_cra(None if img_dir is None else np.asarray(img_dir, float), ref)
        cra.append(a); cra_s.append(s)
        # object space (sign referenced to the object-height direction = the field)
        if infinite:
            crao.append(float("nan")); crao_s.append(float("nan"))
        else:
            a0, s0 = _chief_cra(None if obj_dir is None else np.asarray(obj_dir, float), (f[0], f[1]))
            crao.append(a0); crao_s.append(s0)
    try:
        from .paraxial import exit_pupil
        zxp = float(exit_pupil(sys).z)
    except Exception:
        zxp = float("nan")
    try:
        from .paraxial import entrance_pupil
        zep = float(entrance_pupil(sys).z)
    except Exception:
        zep = float("nan")
    obj = Telecentricity(np.array(fld), np.array(cra), np.array(cra_s), zxp,
                         np.array(crao), np.array(crao_s), zep,
                         not infinite, "angle" if infinite else "height")
    if plot:
        _plot_telecentricity(obj)
    return obj


def _plot_telecentricity(tc: Telecentricity):
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    ax.plot(tc.field, tc.cra_signed_mrad, "o-", color=_NAVY, label="image space")
    if tc.object_applicable:
        ax.plot(tc.field, tc.cra_obj_signed_mrad, "s--", color=_ORANGE, label="object space")
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xlabel("field angle (deg)" if tc.mode == "angle" else "object height (mm)")
    ax.set_ylabel("chief-ray angle (mrad)   + diverging / − converging")
    xp = "∞" if not np.isfinite(tc.exit_pupil_z) else f"{tc.exit_pupil_z:.0f} mm"
    bits = f"image max {tc.max_abs_deg:.3f}°  (exit pupil {xp})"
    if tc.object_applicable:
        ep = "∞" if not np.isfinite(tc.entrance_pupil_z) else f"{tc.entrance_pupil_z:.0f} mm"
        bits += f"\nobject max {tc.max_abs_obj_deg:.3f}°  (entrance pupil {ep})"
    ax.set_title("Telecentricity error — " + bits, fontsize=9)
    ax.legend(fontsize=8); ax.grid(alpha=0.3); plt.tight_layout(); plt.show()
    return fig


def layout(result, plot=True, n_show=15):
    """2-D layout: surface cross-sections + a subset of meridional rays."""
    sys = result.system
    zf = result.best_focus
    # choose ~meridional rays (small |x|), evenly across the y-fan
    al = np.where(result.alive)[0]
    x0 = result.path[0][al, 0]
    y0 = result.path[0][al, 1]
    mer = al[np.abs(x0) < (np.abs(x0).max() * 0.15 + 1e-9)]
    if len(mer) > n_show:
        order = np.argsort(result.path[0][mer, 1])
        mer = mer[order[np.linspace(0, len(mer) - 1, n_show).astype(int)]]
    if plot:
        fig, ax = plt.subplots(figsize=(8.5, 3.6))
        # surface profiles (y–z)
        for i, surf in enumerate(sys.surfaces):
            h = surf.semi_dia if surf.semi_dia > 0 else 0.0
            if h <= 0:
                continue
            y = np.linspace(-h, h, 80)
            zc = result.zvals[i] + surf.sag(np.zeros_like(y), y)
            ax.plot(zc, y, color=_NAVY, lw=1.4)
        # rays: through each surface, then converge to best focus
        for r in mer:
            zs = [p[r, 2] for p in result.path] + [zf]
            ys = [p[r, 1] for p in result.path]
            # last segment to focus (on-axis)
            ys = ys + [0.0]
            ax.plot(zs, ys, color=_ORANGE, lw=0.8, alpha=0.8)
        ax.axvline(zf, color="#1E8449", ls="--", lw=1.0)
        ax.set_xlabel("z (mm)"); ax.set_ylabel("y (mm)")
        ax.set_title("Layout (fast/meridional view)")
        plt.tight_layout(); plt.show()
    return mer
