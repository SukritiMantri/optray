"""Ghost (reflection-path stray light) analysis — v0.5.

A **ghost** is light that reaches the image after an *even* number of reflections (v0.5: exactly two —
a "double bounce"): it transmits forward to surface ``j``, reflects, travels back to an earlier surface
``i`` (i<j), reflects again, then transmits forward to the image. It focuses at the wrong place, so it
lands as an out-of-focus blob / veiling glare. Its **relative brightness** is the product of the two
interface reflectances and the transmittances along the path — exactly the scalar power channel
(``interface_RT``) accumulated along the ghost's reflection schedule.

Sequential only (no non-sequential engine): each ghost is one ordinary ordered trace with a modified
reflect/transmit schedule. ``order=2`` (double bounce) for v0.5; higher orders deferred. Scope: refracting
(lens) systems — a mirror in the ghost path is out of scope for v0.5.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import List, Optional, Tuple
import numpy as np

from .materials import index
from .coatings import interface_RT, initial_field


def _n_space(system, k, wl):
    """Refractive index of the space immediately AFTER surface ``k`` (``k=-1`` → object-space air)."""
    if k < 0:
        return 1.0
    g = system.surfaces[k].glass
    return 1.0 if g in ("air", "") else float(index(g, wl))


def _ghost_schedule(i: int, j: int, last: int):
    """Ordered steps for a double-bounce ghost reflecting at surfaces ``i`` then ``j`` (i<j).

    Each step is ``(surface_index, action, forward)`` with ``action`` in ``{'T','R'}`` and ``forward``
    the incident travel direction (+z forward). Visit order: forward-transmit 0..j-1, reflect j,
    backward-transmit j-1..i+1, reflect i, forward-transmit i+1..last."""
    steps = [(s, "T", True) for s in range(0, j)]
    steps.append((j, "R", True))
    steps += [(s, "T", False) for s in range(j - 1, i, -1)]
    steps.append((i, "R", False))
    steps += [(s, "T", True) for s in range(i + 1, last + 1)]
    return steps


def _trace_ghost(system, P0, d0, opl0, alive0, i, j, wl):
    """Trace one double-bounce ghost path (reflect at ``i`` and ``j``). Returns a dict with the final
    ray state at the last surface plus the accumulated scalar ``weight``."""
    surfs = system.surfaces
    last = len(surfs) - 1
    z, zvals = 0.0, []                                  # v0.5 ghosts: refracting stack, pdir=+1
    for s in surfs:
        zvals.append(z)
        z += s.thickness
    P, d, opl, alive = P0.copy(), d0.copy(), opl0.copy(), alive0.copy()
    w = np.ones(len(P))
    n_cur = 1.0                                         # object-space air
    xp = yp = None
    for (s, act, fwd) in _ghost_schedule(i, j, last):
        surf = surfs[s]
        Q, val, t = surf.intersect(P, d, z0=zvals[s])
        alive = alive & val
        opl = opl + np.real(n_cur) * t
        _, gx, gy, _ = surf.sag_grad(Q[:, 0], Q[:, 1])
        N = np.stack([-gx, -gy, np.ones_like(gx)], axis=1)
        N /= np.linalg.norm(N, axis=1, keepdims=True)
        N *= -np.sign(np.sum(d * N, axis=1))[:, None]
        n_far = _n_space(system, s if fwd else s - 1, wl)
        R_i, T_i = interface_RT(d, N, n_cur, n_far, False, coating=surf.coating, wl=wl)
        if act == "T":                                  # refract (vector Snell + TIR)
            mu = n_cur / n_far
            cosi = -np.sum(d * N, axis=1)
            s2 = mu * mu * (1.0 - cosi * cosi)
            alive = alive & (s2 <= 1.0)
            cost = np.sqrt(np.clip(1.0 - s2, 0.0, None))
            dd = mu * d + (mu * cosi - cost)[:, None] * N
            w = w * T_i
            n_cur = n_far
        else:                                           # reflect off the (partially reflecting) surface
            dd = d - 2.0 * np.sum(d * N, axis=1)[:, None] * N
            w = w * R_i                                 # medium unchanged
        dd /= np.linalg.norm(dd, axis=1, keepdims=True)
        if surf.semi_dia > 0:
            alive = alive & (np.hypot(Q[:, 0], Q[:, 1]) <= surf.semi_dia + 1e-9)
        if s == last:
            xp, yp = Q[:, 0].copy(), Q[:, 1].copy()
        P, d = Q, dd
    return dict(P=P, d=d, opl=opl, alive=alive, weight=w, xp=xp, yp=yp, zvals=zvals)


@dataclass
class Ghost:
    """One double-bounce ghost path."""
    surfaces: Tuple[int, int]      # (i, j) 1-indexed reflecting surfaces
    brightness: float              # fraction of input power reaching the image via this path
    x: np.ndarray                  # image-plane landing coords [mm] of surviving rays
    y: np.ndarray
    rms_um: float                  # RMS radius of the ghost blob at the image plane [µm]
    cx: float                      # ghost centroid on the image plane [mm]
    cy: float
    n_alive: int

    def __repr__(self):
        return (f"Ghost(surfaces=s{self.surfaces[0]}+s{self.surfaces[1]}, "
                f"brightness={self.brightness:.2e}, blob_rms={self.rms_um:.1f}um)")


@dataclass
class GhostResult:
    """All double-bounce ghosts for a system + source (v0.5), ranked by brightness."""
    ghosts: List[Ghost]
    image_z: float
    n_rays: int

    @property
    def ranked(self):
        """Ghosts sorted brightest-first."""
        return sorted(self.ghosts, key=lambda g: g.brightness, reverse=True)

    def report(self, n=10):
        """Print the brightest ``n`` ghosts: surface pair, brightness, and image-plane blob size."""
        print(f"{'rank':>4}  {'surfaces':>10}  {'brightness':>11}  {'blob RMS (um)':>13}  {'at (mm)':>14}")
        for k, g in enumerate(self.ranked[:n], 1):
            print(f"{k:>4}  {'s%d+s%d' % g.surfaces:>10}  {g.brightness:>11.3e}  "
                  f"{g.rms_um:>13.1f}  ({g.cx:+.2f},{g.cy:+.2f})")
        return self

    def plot(self, n=8):
        """Scatter the brightest ``n`` ghost blobs on the image plane (brightness → point alpha)."""
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(5.2, 5.0))
        top = self.ranked[:n]
        bmax = max((g.brightness for g in top), default=1.0)
        for g in top:
            a = 0.25 + 0.75 * (g.brightness / bmax)
            ax.scatter(g.x, g.y, s=4, alpha=min(a, 1.0),
                       label=f"s{g.surfaces[0]}+s{g.surfaces[1]} ({g.brightness:.1e})")
        ax.set_aspect("equal"); ax.set_xlabel("x (mm)"); ax.set_ylabel("y (mm)")
        ax.set_title(f"Ghost footprints at image plane (top {len(top)})")
        ax.legend(fontsize=7, markerscale=2, loc="best"); plt.tight_layout(); plt.show()
        return fig

    def __repr__(self):
        return f"GhostResult(n_ghosts={len(self.ghosts)}, n_rays={self.n_rays})"


def ghosts(system, source, order=2, surfaces=None):
    """Enumerate and trace double-bounce ghosts (v0.5).

    ``source`` : a ``Collimated`` / ``PointSource`` (an on-axis whole-beam source). ``order`` must be 2
    (double bounce) for v0.5. ``surfaces`` : 1-indexed surfaces allowed to reflect (``None`` → all
    refracting surfaces); also the way to include a detector/stop surface. Returns a :class:`GhostResult`.

    Each ghost's **brightness** is the mean, over all launched rays, of the accumulated scalar power
    (``interface_RT`` products), so it folds in both the two reflectances and any vignetting. The blob is
    reported at the system image plane (where the ghost actually lands on the detector)."""
    import copy
    from .sources import Pupil
    if order != 2:
        raise ValueError("v0.5 supports order=2 (double-bounce) ghosts only")
    if isinstance(source, Pupil):
        raise TypeError("ghosts() takes a whole-beam source (Collimated/PointSource); "
                        "Pupil (field-aware) ghost tracing is future work")
    system = copy.deepcopy(system)
    wl = system.wavelength_nm
    nsurf = len(system.surfaces)
    if any(s.is_mirror for s in system.surfaces):
        raise NotImplementedError("v0.5 ghosts support refracting (lens) systems only (no mirror in path)")

    # candidate reflecting surfaces (0-indexed internally; API is 1-indexed)
    if surfaces is None:
        cand = [k for k in range(nsurf)]
    else:
        cand = sorted(int(s) - 1 for s in surfaces)
    pairs = [(i, j) for a, i in enumerate(cand) for j in cand[a + 1:]]   # i<j

    b = source.rays(system)
    d0 = b.dir / np.linalg.norm(b.dir, axis=1, keepdims=True)
    N = len(b.pos)
    image_z = system.image_plane_z

    out = []
    for (i, j) in pairs:
        g = _trace_ghost(system, b.pos, d0, b.opl, b.alive, i, j, wl)
        al = g["alive"]
        brightness = float((g["weight"] * al).sum() / N)                # mean over all launched rays
        if al.any():
            P, d = g["P"][al], g["d"][al]
            t = (image_z - P[:, 2]) / d[:, 2]
            xf = P[:, 0] + d[:, 0] * t
            yf = P[:, 1] + d[:, 1] * t
            cx, cy = float(xf.mean()), float(yf.mean())
            rms = float(np.sqrt(np.mean((xf - cx) ** 2 + (yf - cy) ** 2)) * 1e3)
        else:
            xf = yf = np.empty(0); cx = cy = 0.0; rms = float("inf")
        out.append(Ghost((i + 1, j + 1), brightness, xf, yf, rms, cx, cy, int(al.sum())))
    return GhostResult(out, float(image_z), N)
