"""Optical surfaces — geometry only (shape + the medium that follows)."""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import List
import numpy as np


@dataclass
class Surface:
    """One optical surface plus the space that follows it (a lens-data row).

    Geometry
        radius   : vertex radius of curvature [mm] (float('inf') = flat).
        conic    : conic constant k (0 = sphere, -1 = paraboloid, ...).
        asph     : even aspheric coefficients [A4, A6, A8, ...] on r^4, r^6, ...
        kind     : 'sphere' | 'cylinder-x' | 'cylinder-y' | 'flat'.
        semi_dia : clear semi-aperture [mm] (rays outside are vignetted; 0 = no limit).

    Following space (lens-data convention)
        thickness : axial distance to the NEXT surface [mm].
        glass     : medium entered AFTER this surface ('air' or a catalog name).

    Sag model (rotationally symmetric or cylindrical):
        z(u) = c*u / (1 + sqrt(1 - (1+k) c^2 u)) + sum_i A_i u^(i+2)
        with u = x^2+y^2 (sphere), x^2 (cylinder-x) or y^2 (cylinder-y), c = 1/radius.
    """
    radius: float
    thickness: float
    glass: str = "air"
    semi_dia: float = 0.0
    conic: float = 0.0
    asph: List[float] = field(default_factory=list)
    kind: str = "sphere"
    name: str = ""
    dn: float = 0.0        # refractive-index offset Δn added to the catalog value (melt/index tolerance)
    metal: str = ""        # for a mirror: metal name in coatings.METALS → real reflectance ('' = ideal 100%)
    coating: object = None # optional coatings.Coating (thin-film stack) on a refracting surface (v0.4 tier 2)
    jones: object = None   # optional coatings.JonesElement (polarizer/waveplate/2x2) — ideal element (v0.4 tier 3)

    @property
    def is_mirror(self) -> bool:
        """True if this is a reflective surface (``glass="mirror"``) — the ray reflects instead of
        refracting and the medium is unchanged (propagation reverses)."""
        return isinstance(self.glass, str) and self.glass.strip().lower() in ("mirror", "mir")

    @property
    def c(self) -> float:
        """Vertex curvature 1/radius (0 for a flat surface)."""
        r = self.radius
        return 0.0 if (r == 0 or np.isinf(r)) else 1.0 / r

    def _u(self, x, y):
        if self.kind == "cylinder-x":
            return x * x
        if self.kind == "cylinder-y":
            return y * y
        return x * x + y * y

    def sag_grad(self, x, y):
        """Vectorized sag z(x, y) and transverse gradients dz/dx, dz/dy.

        Returns (sag, gx, gy, valid); `valid` is False where the conic radicand
        goes negative (ray outside the surface's real region).
        """
        x = np.asarray(x, float); y = np.asarray(y, float)
        c, k = self.c, self.conic
        u = self._u(x, y)
        rad = 1.0 - (1.0 + k) * c * c * u
        valid = rad > 1e-12
        w = np.sqrt(np.where(valid, rad, 1.0))
        D = 1.0 + w
        base = c * u / D
        dD = -(1.0 + k) * c * c / (2.0 * w)
        dbase = c / D - c * u * dD / (D * D)                 # d(base)/du
        asum = np.zeros_like(u); dasum = np.zeros_like(u)
        for i, a in enumerate(self.asph):
            asum = asum + a * u ** (i + 2)
            dasum = dasum + a * (i + 2) * u ** (i + 1)
        sag = base + asum
        ds = dbase + dasum                                   # d(sag)/du
        if self.kind == "cylinder-x":
            gx, gy = ds * 2.0 * x, np.zeros_like(y)
        elif self.kind == "cylinder-y":
            gx, gy = np.zeros_like(x), ds * 2.0 * y
        else:
            gx, gy = ds * 2.0 * x, ds * 2.0 * y
        return sag, gx, gy, valid

    def sag(self, x, y):
        """Surface height z(x, y) [mm] (0 outside the real region)."""
        s, _, _, valid = self.sag_grad(x, y)
        return np.where(valid, s, 0.0)

    def normal(self, x, y):
        """Unit surface normal(s) at (x, y), +z hemisphere."""
        _, gx, gy, _ = self.sag_grad(x, y)
        n = np.stack([-gx, -gy, np.ones_like(gx)], axis=-1)
        return n / np.linalg.norm(n, axis=-1, keepdims=True)

    def intersect(self, P, d, z0=0.0, iters=16):
        """Newton ray-surface intersection with the vertex at z=`z0`.

        P, d : (N,3) ray origins and unit directions. Returns (Q, valid, t):
        hit points, a validity mask, and the ray parameter (= path length, since
        `d` is unit).
        """
        P = np.asarray(P, float); d = np.asarray(d, float)
        t = (z0 - P[:, 2]) / d[:, 2]
        for _ in range(iters):
            Q = P + t[:, None] * d
            sg, gx, gy, val = self.sag_grad(Q[:, 0], Q[:, 1])
            F = Q[:, 2] - z0 - sg
            Fp = d[:, 2] - (gx * d[:, 0] + gy * d[:, 1])
            t = t - np.where(val, F / Fp, 0.0)
        Q = P + t[:, None] * d
        _, _, _, val = self.sag_grad(Q[:, 0], Q[:, 1])
        return Q, val, t
