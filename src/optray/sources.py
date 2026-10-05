"""Light sources and the ray bundle they emit (on-axis for v0.1).

Convention: the first surface's vertex is at z = 0. A `PointSource` sits on
axis at z = -object_distance; a `Collimated` beam starts on a plane just before
the first surface travelling +z.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np


@dataclass
class RayBundle:
    """Ray state as it propagates through the system (mostly internal).

    pos   : (N, 3) positions [mm]
    dir   : (N, 3) unit direction cosines
    opl   : (N,)   accumulated optical path length [mm]
    alive : (N,)   bool mask (rays vignetted / TIR'd are set False)
    """
    pos: np.ndarray
    dir: np.ndarray
    opl: np.ndarray
    alive: np.ndarray
    wavelength_nm: float


def _sunflower(n: int):
    """Equal-area unit-disk sampling (rho in [0,1]); returns (x, y) in the disk."""
    i = np.arange(n)
    ga = np.pi * (3.0 - np.sqrt(5.0))
    rho = np.sqrt((i + 0.5) / n)
    ph = i * ga
    return rho * np.cos(ph), rho * np.sin(ph)


class Source:
    """Base class for input sources (on-axis in v0.1)."""

    def rays(self, system) -> RayBundle:
        """Emit the starting ray bundle for this source (implemented by subclasses)."""
        raise NotImplementedError


@dataclass
class Pupil:
    """Pupil-sampling spec for a v0.2 field-aware trace.

    Unlike ``Collimated``/``PointSource`` (which carry the whole beam), this holds
    *only* the sampling — how many rays and the pattern. ``system.trace(Pupil(...))``
    reads the system's ``fields``, ``stop`` and ``object_distance``, ray-aims each
    field's bundle onto the stop, and returns a ``MultiFieldResult`` (one traced
    result per field).

    n_rays  : rays across the pupil.
    pattern : sampling pattern ('sunflower').
    polarization : input polarization state to carry (v0.4). ``None`` (default) →
             polarization OFF (scalar trace, no energy). ``"unpolarized"``,
             ``"x"``/``"y"``, a linear angle [deg], or ``"circular"``/``"lcp"``/``"rcp"``.
    """
    n_rays: int = 1000
    pattern: str = "sunflower"
    polarization: object = None


@dataclass
class PointSource(Source):
    """On-axis diverging point source at a finite object distance.

    na              : numerical aperture of the emitted cone (half-angle = asin NA).
    object_distance : axial distance [mm] from the point to the first surface.
    """
    na: float
    object_distance: float
    n_rays: int = 1000
    pattern: str = "sunflower"
    polarization: object = None

    def rays(self, system) -> RayBundle:
        """Seed a diverging cone (half-angle asin(na)) from the on-axis object point."""
        ux, uy = _sunflower(self.n_rays)
        theta = np.arcsin(self.na)                 # cone half-angle
        ex, ey = np.tan(theta * ux), np.tan(theta * uy)
        d = np.stack([ex, ey, np.ones_like(ex)], axis=1)
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        z0 = -float(self.object_distance)
        P = np.column_stack([np.zeros(self.n_rays), np.zeros(self.n_rays),
                             np.full(self.n_rays, z0)])
        return RayBundle(P, d, np.zeros(self.n_rays),
                         np.ones(self.n_rays, bool), system.wavelength_nm)


@dataclass
class Collimated(Source):
    """On-axis collimated bundle (object at infinity).

    diameter : beam diameter [mm].
    """
    diameter: float
    n_rays: int = 1000
    pattern: str = "sunflower"
    polarization: object = None

    def rays(self, system) -> RayBundle:
        """Seed a parallel (collimated) bundle filling `diameter`, travelling +z."""
        ux, uy = _sunflower(self.n_rays)
        r = self.diameter / 2.0
        x, y = r * ux, r * uy
        z0 = -max(5.0, r)                          # start just before surface 1
        P = np.column_stack([x, y, np.full(self.n_rays, z0)])
        d = np.tile([0.0, 0.0, 1.0], (self.n_rays, 1))
        return RayBundle(P, d, np.zeros(self.n_rays),
                         np.ones(self.n_rays, bool), system.wavelength_nm)
