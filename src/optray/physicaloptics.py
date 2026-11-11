"""Physical optics: PSF + Strehl, and a generic mode-overlap coupling.

The PSF is a general analysis (not application-specific): diffract the
exit-pupil field (imposed amplitude x exp(i k W)) to the focal plane. The
coupling utility is generic — the overlap of that focal field with ANY target
mode field.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import matplotlib.pyplot as plt


@dataclass
class PSF:
    """Physical-optics point-spread function at best focus."""
    intensity: np.ndarray   # normalized focal-plane intensity (peak = 1), indexed [x, y]
    axis_um: np.ndarray     # focal-plane coordinate [µm]
    strehl: float

    def plot(self):
        return _plot_psf(self)


@dataclass
class GaussianMode:
    """A Gaussian target mode for coupling (1/e^2 field radius `waist_um`, in µm).

    Generic: any object exposing ``field(x_um, y_um)`` can be used as a target
    mode; this is just the common Gaussian case.
    """
    waist_um: float

    def field(self, x_um, y_um):
        """Complex mode amplitude on the focal grid (Gaussian, 1/e^2 radius = waist_um)."""
        return np.exp(-((x_um ** 2 + y_um ** 2) / self.waist_um ** 2))


def _focal_field(result, Nf=201, window_factor=16, plane=None):
    """Direct-Fraunhofer focal field from the ray-traced exit-pupil wavefront.

    Amplitude is imposed as a Gaussian on the ray footprint (rays carry phase,
    not amplitude); phase is exp(i k W). Returns (E, E0, f):
    aberrated field, diffraction-limited field (W=0), and the focal axis [m].

    ``plane`` — evaluate at this axial z [mm] instead of the field's own best focus;
    the wavefront then carries the defocus to that plane (e.g. a flat sensor off the
    curved field), so the PSF/MTF reflect what that plane actually sees.
    """
    al = result.alive
    zf = result.best_focus if plane is None else float(plane)
    # Wavefront referenced to THIS field's image point (centroid), piston+tilt removed,
    # on exit-pupil coordinates — so the PSF re-centers correctly on- AND off-axis.
    xp, yp, Wwaves = result._opd_waves(zf)
    _, _, z_pupil = result._pupil_coords(al)                          # exit-pupil plane z
    lam = result.wavelength_nm * 1e-9
    x, y, Wt = xp * 1e-3, yp * 1e-3, Wwaves * lam                     # m (waves -> metres)
    wcx = max(np.abs(x).max(), 1e-9)
    wcy = max(np.abs(y).max(), 1e-9)
    A = np.exp(-(x ** 2 / wcx ** 2 + y ** 2 / wcy ** 2))              # imposed (soft-edge) apodization
    if getattr(result, "E", None) is not None:                       # v0.4: Fresnel/coating apodization
        Ei = result.E[:, al, :]                                      # (K, n_alive, 3) carried field
        amp = np.sqrt(np.mean(np.sum(np.abs(Ei) ** 2, axis=-1), axis=0))   # per-ray amplitude √power
        if amp.max() > 0:
            A = A * (amp / amp.max())                                # dim edge/high-AOI rays
    R = (zf - z_pupil) * 1e-3                                         # exit pupil -> focus [m]
    k = 2 * np.pi / lam
    na = max(result.image_na(), 1e-6)
    fwin = window_factor * (0.61 * lam / na)                         # ~ several Airy radii
    f = (np.arange(Nf) - Nf // 2) * (fwin / Nf)                      # focal coord [m]
    Mx = np.exp(-1j * k * np.outer(f, x) / R)
    My = np.exp(-1j * k * np.outer(f, y) / R)
    E = (Mx * (A * np.exp(1j * k * Wt))) @ My.T                      # aberrated
    E0 = (Mx * A) @ My.T                                             # diffraction-limited
    return E, E0, f


def psf(result, plot=True, Nf=201, plane=None) -> PSF:
    """Diffract the exit-pupil field to focus → PSF (+ Strehl ratio). ``plane`` (z in mm)
    evaluates off the field's best focus, e.g. at a flat sensor (includes the defocus)."""
    E, E0, f = _focal_field(result, Nf, plane=plane)
    I = np.abs(E) ** 2
    strehl = float(I.max() / (np.abs(E0) ** 2).max())
    obj = PSF(I / I.max(), f * 1e6, strehl)
    if plot:
        _plot_psf(obj)
    return obj


def _plot_psf(p: PSF):
    fig, ax = plt.subplots(figsize=(4.6, 4.0))
    lo, hi = float(p.axis_um.min()), float(p.axis_um.max())
    im = ax.imshow(p.intensity.T, extent=[lo, hi, lo, hi], origin="lower", cmap="inferno")
    plt.colorbar(im, ax=ax, label="norm. intensity")
    ax.set_xlabel("x (µm)"); ax.set_ylabel("y (µm)")
    ax.set_title(f"PSF — Strehl {p.strehl:.3f}")
    plt.tight_layout(); plt.show()
    return fig


@dataclass
class VectorPSF:
    """Polarization-resolved (vector) PSF at best focus: the total focal intensity plus the two
    transverse-component PSFs, and a Strehl referenced to the unaberrated, uniformly-polarized ideal."""
    intensity: np.ndarray   # total normalized focal intensity (peak = 1), [x, y]
    ix: np.ndarray          # |Ex|² contribution (normalized to the total peak)
    iy: np.ndarray          # |Ey|² contribution
    axis_um: np.ndarray
    strehl: float           # includes both wavefront AND polarization aberration

    def plot(self):
        return _plot_vector_psf(self)


def _vector_focal(result, Nf=201, window_factor=16):
    """Vector focal field: diffract the transverse field components (Ex, Ey) separately and sum
    intensities (incoherently over input states). Returns (I_total, Ix, Iy, peak_ref, f)."""
    if result.E is None:
        raise RuntimeError("vector_psf needs a polarization trace (polarization=... on the source)")
    al = result.alive
    zf = result.best_focus
    xp, yp, Wwaves = result._opd_waves(zf)
    _, _, z_pupil = result._pupil_coords(al)
    lam = result.wavelength_nm * 1e-9
    x, y, Wt = xp * 1e-3, yp * 1e-3, Wwaves * lam
    wcx = max(np.abs(x).max(), 1e-9); wcy = max(np.abs(y).max(), 1e-9)
    window = np.exp(-(x ** 2 / wcx ** 2 + y ** 2 / wcy ** 2))
    R = (zf - z_pupil) * 1e-3
    k = 2 * np.pi / lam
    na = max(result.image_na(), 1e-6)
    fwin = window_factor * (0.61 * lam / na)
    f = (np.arange(Nf) - Nf // 2) * (fwin / Nf)
    Mx = np.exp(-1j * k * np.outer(f, x) / R)
    My = np.exp(-1j * k * np.outer(f, y) / R)
    ph = window * np.exp(1j * k * Wt)                                # window + geometric OPD (per ray)
    Ef = result.E[:, al, :]                                         # (K, n, 3)
    K = Ef.shape[0]
    Ix = np.zeros((Nf, Nf)); Iy = np.zeros((Nf, Nf))
    for kk in range(K):
        Ix += np.abs((Mx * (ph * Ef[kk, :, 0])) @ My.T) ** 2        # x-component focal intensity
        Iy += np.abs((Mx * (ph * Ef[kk, :, 1])) @ My.T) ** 2        # y-component
    Ix /= K; Iy /= K
    amp = np.sqrt(np.mean(np.sum(np.abs(Ef) ** 2, axis=-1), axis=0))   # per-ray field magnitude
    E0 = (Mx * (window * amp)) @ My.T                              # unaberrated, uniformly-polarized ideal
    peak_ref = float((np.abs(E0) ** 2).max())
    return Ix + Iy, Ix, Iy, peak_ref, f


def vector_psf(result, plot=True, Nf=201) -> VectorPSF:
    """Polarization-resolved (vector) PSF — diffract each transverse field component and sum, so
    polarization variation across the pupil (polarization aberration) affects the focal spot. Needs a
    polarization trace. Strehl is referenced to the unaberrated, uniformly-polarized ideal (so it
    includes both wavefront and polarization aberration)."""
    I, Ix, Iy, peak_ref, f = _vector_focal(result, Nf)
    strehl = float(I.max() / peak_ref) if peak_ref > 0 else 0.0
    pk = I.max() if I.max() > 0 else 1.0
    obj = VectorPSF(I / pk, Ix / pk, Iy / pk, f * 1e6, strehl)
    if plot:
        _plot_vector_psf(obj)
    return obj


def _plot_vector_psf(p: VectorPSF):
    fig, ax = plt.subplots(1, 3, figsize=(11.0, 3.6))
    lo, hi = float(p.axis_um.min()), float(p.axis_um.max())
    for a, img, title in ((ax[0], p.intensity, f"total — Strehl {p.strehl:.3f}"),
                          (ax[1], p.ix, "|Ex|²"), (ax[2], p.iy, "|Ey|²")):
        im = a.imshow(img.T, extent=[lo, hi, lo, hi], origin="lower", cmap="inferno")
        plt.colorbar(im, ax=a, shrink=0.8)
        a.set_xlabel("x (µm)"); a.set_ylabel("y (µm)"); a.set_title(title)
    plt.tight_layout(); plt.show()
    return fig


@dataclass
class MTF:
    """Modulation transfer function (sagittal + tangential) vs spatial frequency."""
    freq: np.ndarray        # spatial frequency [cycles/mm]
    sagittal: np.ndarray    # MTF along x (0..1)
    tangential: np.ndarray  # MTF along y (0..1)
    cutoff: float           # incoherent diffraction cutoff = 2*NA/lambda [cycles/mm]

    def plot(self):
        return _plot_mtf(self)


def mtf(result, plot=True, Nf=256, plane=None) -> MTF:
    """Modulation transfer function from the physical-optics PSF (|FFT(PSF)|).

    The OTF is the Fourier transform of the PSF; the MTF is its normalized
    magnitude. Sagittal/tangential cuts are taken through DC. A near-perfect
    system approaches the diffraction-limited curve (0 at 2*NA/lambda).
    ``plane`` (z in mm) evaluates off the field's best focus, e.g. the MTF a flat
    sensor actually sees on a curved field (includes the defocus)."""
    E, _, f = _focal_field(result, Nf, plane=plane)
    I = np.abs(E) ** 2
    df = float(f[1] - f[0])                                  # focal sample spacing [m]
    otf = np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(I)))
    m = np.abs(otf)
    m /= m[Nf // 2, Nf // 2]                                 # normalize OTF(0) = 1
    freq = np.fft.fftshift(np.fft.fftfreq(Nf, d=df)) * 1e-3  # cycles/mm
    pos = freq >= 0
    na = max(result.image_na(), 1e-6)
    cutoff = 2.0 * na / (result.wavelength_nm * 1e-6)
    obj = MTF(freq[pos], m[pos, Nf // 2], m[Nf // 2, pos], float(cutoff))
    if plot:
        _plot_mtf(obj)
    return obj


def _plot_mtf(mt: MTF):
    keep = mt.freq <= 1.15 * mt.cutoff
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    ax.plot(mt.freq[keep], mt.sagittal[keep], "-", color="#2A3C73", label="sagittal")
    ax.plot(mt.freq[keep], mt.tangential[keep], "--", color="#E8743B", label="tangential")
    ax.axvline(mt.cutoff, color="#1E8449", ls=":", lw=1.0, label=f"cutoff {mt.cutoff:.0f} c/mm")
    ax.set_xlabel("spatial frequency (cycles/mm)"); ax.set_ylabel("MTF")
    ax.set_ylim(0, 1.02); ax.set_title("MTF"); ax.legend(fontsize=8); ax.grid(alpha=0.3)
    plt.tight_layout(); plt.show()
    return fig


@dataclass
class EncircledEnergy:
    """Cumulative PSF energy fraction within a radius of the focal centroid."""
    radius_um: np.ndarray   # radius [µm]
    fraction: np.ndarray    # enclosed energy fraction (0..1)
    r80: float              # radius containing 80% of the energy [µm]

    def plot(self):
        return _plot_encircled(self)


def encircled_energy(result, plot=True, Nf=201, plane=None) -> EncircledEnergy:
    """Fraction of PSF energy within a radius (centered on the focal centroid).
    ``plane`` (z in mm) evaluates off the field's best focus (e.g. a flat sensor)."""
    E, _, f = _focal_field(result, Nf, plane=plane)
    I = np.abs(E) ** 2
    fx = f * 1e6                                             # µm
    X, Y = np.meshgrid(fx, fx, indexing="ij")
    tot = I.sum()
    xc = (X * I).sum() / tot
    yc = (Y * I).sum() / tot
    r = np.hypot(X - xc, Y - yc).ravel()
    order = np.argsort(r)
    rr = r[order]
    cum = np.cumsum(I.ravel()[order]) / tot
    r80 = float(rr[np.searchsorted(cum, 0.8)])
    obj = EncircledEnergy(rr, cum, r80)
    if plot:
        _plot_encircled(obj)
    return obj


def _plot_encircled(ee: EncircledEnergy):
    fig, ax = plt.subplots(figsize=(4.8, 3.6))
    ax.plot(ee.radius_um, ee.fraction, "-", color="#2A3C73")
    ax.axhline(0.8, color="#888", ls=":", lw=0.8)
    ax.axvline(ee.r80, color="#E8743B", ls="--", lw=1.0, label=f"80% @ {ee.r80:.2f} µm")
    ax.set_xlabel("radius (µm)"); ax.set_ylabel("enclosed energy")
    ax.set_ylim(0, 1.02); ax.set_xlim(0, min(ee.radius_um.max(), 6 * ee.r80 + 1e-9))
    ax.set_title("Encircled energy"); ax.legend(fontsize=8); ax.grid(alpha=0.3)
    plt.tight_layout(); plt.show()
    return fig


def coupling(result, mode, Nf=201) -> float:
    """Power overlap (0..1) of the focal field with `mode` (any target field).

    eta = |<E_focus | E_mode>|^2 / (<E_focus|E_focus> <E_mode|E_mode>)
    """
    E, _, f = _focal_field(result, Nf)
    fx_um = f * 1e6
    X, Y = np.meshgrid(fx_um, fx_um, indexing="ij")
    Em = mode.field(X, Y)
    num = np.abs(np.sum(E * np.conj(Em))) ** 2
    den = np.sum(np.abs(E) ** 2) * np.sum(np.abs(Em) ** 2)
    return float(num / den)
