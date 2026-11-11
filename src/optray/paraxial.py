"""Paraxial (first-order) properties via a y-nu marginal-ray trace.

Gives the quantities Zemax lists in Prescription Data — EFL and back focal
distance — from an object at infinity. Uses the reduced-angle (omega = n*u)
convention so the transfer step is index-correct.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from .materials import index


class ABCD:
    """Element **ABCD ray-transfer matrices** — each method returns a 2×2 numpy array.

    Textbook real-angle ``(y, u)`` convention (height [mm], slope [rad]): free space is index-free
    ``[[1,t],[0,1]]`` and a refraction carries the index step. At air boundaries (n=1) this equals the
    reduced (y, n·u) convention optray uses internally, so a full air→air system matrix is identical
    either way — and is the matrix Gaussian-beam ``q`` propagation uses. Compose with ``@`` (rightmost
    element first, i.e. the one the ray reaches first): ``M = ABCD.refraction(...) @ ABCD.free_space(...)``.
    For a whole built system use :meth:`System.abcd`."""

    @staticmethod
    def free_space(t: float) -> np.ndarray:
        """Propagation over axial distance ``t`` [mm]:  ``[[1, t], [0, 1]]`` (any medium)."""
        return np.array([[1.0, float(t)], [0.0, 1.0]])

    @staticmethod
    def thin_lens(f: float) -> np.ndarray:
        """Thin lens of focal length ``f`` [mm]:  ``[[1, 0], [-1/f, 1]]``."""
        return np.array([[1.0, 0.0], [-1.0 / float(f), 1.0]])

    @staticmethod
    def refraction(R, n1: float, n2: float) -> np.ndarray:
        """Refraction at a surface of radius ``R`` [mm], medium ``n1`` -> ``n2``:
        ``[[1, 0], [-(n2-n1)/(n2·R), n1/n2]]``. ``R=inf`` or ``0`` -> flat (no power)."""
        c = 0.0 if (R == 0 or np.isinf(R)) else 1.0 / float(R)
        return np.array([[1.0, 0.0], [-(n2 - n1) * c / n2, n1 / n2]])


def abcd(system, wl=None, first: int = 1, last=None) -> np.ndarray:
    """System ABCD matrix (textbook real-angle ``(y, u)`` convention), per wavelength.

    Built from the **real thick surfaces**: refraction at each surface × free-space through each
    internal gap/thickness, from just before surface ``first`` to just after surface ``last``
    (1-indexed), **excluding** the gap after ``last`` (add ``free_space`` for the output/object
    spaces yourself). Default is the whole system (``first=1``, ``last=N``). For object & image in
    air this is the standard ABCD that drives Gaussian-beam ``q`` propagation, and EFL = −1/C.
    Refracting systems only (no mirror) in this version."""
    surfaces = system.surfaces
    wl = system.wavelength_nm if wl is None else wl
    N = len(surfaces)
    last = N if last is None else int(last)
    if any(getattr(s, "is_mirror", False) for s in surfaces[first - 1:last]):
        raise NotImplementedError("abcd() supports refracting systems only (no mirror) in this version")
    M = np.eye(2)
    n_before = 1.0 if first == 1 else (index(surfaces[first - 2].glass, wl) + surfaces[first - 2].dn)
    for i in range(first - 1, last):                 # 0-indexed surfaces
        s = surfaces[i]
        n_after = index(s.glass, wl) + s.dn
        M = np.array([[1.0, 0.0], [-(n_after - n_before) * s.c / n_after, n_before / n_after]]) @ M
        if i < last - 1:                             # propagate to the next surface (skip gap after `last`)
            M = ABCD.free_space(s.thickness) @ M
        n_before = n_after
    return M


def _n_after_seq(surfaces, wl):
    """Signed index AFTER each surface for the y-nu trace. A **mirror** flips a running sign
    (the ``n' = -n`` unfolding for reflective systems): the medium magnitude is unchanged but every
    index after the mirror is negated until the next mirror, which is what makes the reduced
    transfer ``t/n`` carry the ray backward. Returns a list aligned with ``surfaces``."""
    seq, n_before, msign = [], 1.0, 1.0
    for s in surfaces:
        if s.is_mirror:
            msign = -msign
            n_after = msign * abs(n_before)
        else:
            n_after = msign * (index(s.glass, wl) + s.dn)
        seq.append(n_after)
        n_before = n_after
    return seq


@dataclass
class Paraxial:
    efl: float          # effective focal length [mm]
    bfd: float          # back focal distance: last vertex -> rear focus [mm]
    image_distance: float  # paraxial image distance for object at infinity [mm] (== bfd)


def paraxial(system, wl=None) -> Paraxial:
    surfaces = system.surfaces
    wl = system.wavelength_nm if wl is None else wl

    n_before = 1.0                      # object space
    nseq = _n_after_seq(surfaces, wl)   # signed indices (mirror-aware)
    y, w = 1.0, 0.0                     # marginal ray from infinity: height 1, angle 0
    y_last = None
    for i, s in enumerate(surfaces):
        n_after = nseq[i]
        phi = (n_after - n_before) * s.c        # surface power (c = 1/R, 0 if flat)
        w = w - y * phi                          # refraction (reduced angle)
        y_last = y
        if i < len(surfaces) - 1:                # transfer to next surface
            y = y + (w / abs(n_after)) * s.thickness
        n_before = n_after

    u_final = w / n_before                       # real angle in image space (n_image)
    efl = -1.0 / u_final
    bfd = -y_last / u_final
    return Paraxial(efl=efl, bfd=bfd, image_distance=bfd)


@dataclass
class EntrancePupil:
    """The aperture stop imaged into object space (what off-axis bundles aim at).

    z             : axial position [mm] from the first-surface vertex (may be
                    virtual, i.e. positive/behind, or in front with negative z).
    radius        : entrance-pupil radius [mm].
    magnification : stop -> entrance-pupil lateral magnification.
    """
    z: float
    radius: float
    magnification: float


def entrance_pupil(system, wl=None) -> EntrancePupil:
    """Image the aperture stop back through the front elements into object space.

    First-order (reduced y-nu ABCD) imaging of the stop by the surfaces ahead of
    it. If the stop is the first surface the entrance pupil *is* the stop.

    ``wl`` selects the wavelength [nm] (the pupil is weakly dispersive); defaults
    to the system's primary wavelength.
    """
    if wl is None:
        wl = system.wavelength_nm
    k = system._resolved_stop()                     # 1-indexed stop surface
    r_stop = float(system.stop_surface.semi_dia)
    if k == 1:                                       # nothing in front → EP is the stop
        return EntrancePupil(z=0.0, radius=r_stop, magnification=1.0)

    # Front-group matrix M = [[A,B],[C,D]] mapping (y, w=n*u) at the object-space
    # reference (surface-1 vertex, z=0) to the stop plane. Built with plain scalars.
    A, B, C, D = 1.0, 0.0, 0.0, 1.0
    n_prev = 1.0
    for i in range(1, k):                            # surfaces 1 .. k-1
        surf = system.s(i)
        n_after = -n_prev if surf.is_mirror else index(surf.glass, wl) + surf.dn
        phi = (n_after - n_prev) * surf.c            # refraction: row2 -= phi*row1
        C -= phi * A
        D -= phi * B
        tn = surf.thickness / abs(n_after)           # transfer t/n: row1 += tn*row2
        A += tn * C
        B += tn * D
        n_prev = n_after

    if abs(A) < 1e-12:                               # telecentric → pupil at infinity
        return EntrancePupil(z=float("inf"), radius=float("inf"), magnification=float("inf"))
    return EntrancePupil(z=B / A, radius=r_stop / abs(A), magnification=1.0 / A)


def object_na(system, wl=None) -> float:
    """Object-space numerical aperture set by the aperture stop.

    The stop imaged into object space is the entrance pupil; this is the sine of the
    half-angle it subtends from the on-axis object point — i.e. the NA a source must
    fill to exactly match the stop (the ``Pupil`` source does this automatically).
    Returns ``0.0`` for an object at infinity (there the aperture is the entrance-pupil
    *diameter*, not an NA)."""
    import math
    if system.object_at_infinity:
        return 0.0
    ep = entrance_pupil(system, wl=wl)
    if not math.isfinite(ep.radius):
        return 0.0
    dist = float(system.object_distance) + ep.z      # object -> entrance pupil [mm]
    return math.sin(math.atan2(ep.radius, dist))


def magnification(system, wl=None) -> float:
    """Paraxial transverse magnification for a finite object.

    First-order result: trace a marginal ray from the on-axis object point and
    take the ratio of its reduced angles (w = n*u) in object vs image space,
    ``m = w_object / w_image`` — equivalently ``m = h_image / h_object``. Negative
    means an inverted image. Returns ``0.0`` for an object at infinity (a point at
    infinity images to zero size) and ``inf`` for an afocal/telecentric image.

    (Alternative, real-ray version: trace a finite-height field and read
    ``result.image_point`` / object height — that one includes distortion.)
    """
    if wl is None:
        wl = system.wavelength_nm
    if system.object_at_infinity:
        return 0.0
    y, w = 0.0, 1.0                                  # axial object point, unit reduced angle
    y += w * float(system.object_distance)           # transfer object -> surface 1 (air, n=1)
    n_before = 1.0
    nseq = _n_after_seq(system.surfaces, wl)         # signed indices (mirror-aware)
    n_surf = len(system.surfaces)
    for i, s in enumerate(system.surfaces):
        n_after = nseq[i]
        phi = (n_after - n_before) * s.c             # refraction: w -= y*phi
        w = w - y * phi
        if i < n_surf - 1:                           # transfer to the next surface
            y = y + (w / abs(n_after)) * s.thickness
        n_before = n_after
    if abs(w) < 1e-12:
        return float("inf")
    return 1.0 / w                                   # w_object = 1


@dataclass
class ExitPupil:
    """The aperture stop imaged into image space (the wavefront reference pupil).

    z             : axial position [mm] from the **last**-surface vertex (positive =
                    behind, in image space; negative = a virtual pupil in front).
    radius        : exit-pupil radius [mm].
    magnification : stop -> exit-pupil lateral magnification.
    """
    z: float
    radius: float
    magnification: float


def exit_pupil(system, wl=None) -> ExitPupil:
    """Image the aperture stop forward through the rear elements into image space.

    First-order (reduced y-nu ABCD) imaging of the stop by the surfaces *after* it —
    the mirror of :func:`entrance_pupil`. This is the pupil the wavefront should be
    referenced to. If the stop is the last surface the exit pupil *is* the stop.

    ``wl`` selects the wavelength [nm]; defaults to the primary wavelength.
    """
    if wl is None:
        wl = system.wavelength_nm
    k = system._resolved_stop()                     # 1-indexed stop surface
    N = len(system.surfaces)
    r_stop = float(system.stop_surface.semi_dia)
    if k == N:                                       # nothing behind → XP is the stop
        return ExitPupil(z=0.0, radius=r_stop, magnification=1.0)

    # Rear-group matrix M = [[A,B],[C,D]] mapping (y, w=n*u) at the stop plane to the
    # last-surface vertex: transfer over the stop's following space, then refract/
    # transfer through surfaces k+1 .. N.
    A, B, C, D = 1.0, 0.0, 0.0, 1.0
    n_prev = index(system.s(k).glass, wl) + system.s(k).dn   # medium just after the stop
    tn = system.s(k).thickness / n_prev             # first transfer (stop -> surface k+1)
    A += tn * C
    B += tn * D
    for i in range(k + 1, N + 1):                   # surfaces k+1 .. N
        surf = system.s(i)
        n_after = -n_prev if surf.is_mirror else index(surf.glass, wl) + surf.dn
        phi = (n_after - n_prev) * surf.c            # refraction
        C -= phi * A
        D -= phi * B
        if i < N:                                    # transfer to the next surface
            tn = surf.thickness / n_after
            A += tn * C
            B += tn * D
        n_prev = n_after

    n_img = n_prev                                   # image-space index
    if abs(D) < 1e-12:                               # telecentric in image space → at infinity
        return ExitPupil(z=float("inf"), radius=float("inf"), magnification=float("inf"))
    z_xp = -n_img * B / D                            # chief ray (y=0) crosses axis here
    m = A + (z_xp / n_img) * C                       # stop-edge (y=r_stop) height / r_stop
    return ExitPupil(z=z_xp, radius=abs(r_stop * m), magnification=m)


def image_distance(system, wl=None) -> float:
    """Signed paraxial image distance from the **last surface vertex** [mm].

    **Positive = real** image (behind the last surface); **negative = virtual** image
    (in front) — e.g. a magnifier/eyepiece with the object inside the focal length —
    matching the Zemax sign convention. This generalises :attr:`Paraxial.bfd` (which
    is this quantity for an object at infinity) to any object distance.

    Method: trace the paraxial marginal ray from the actual object (finite or
    infinite) and return its axial crossing ``-y_last / u_image``. Returns ``inf`` for
    an afocal/telecentric image space (marginal ray parallel to the axis).
    """
    wl = system.wavelength_nm if wl is None else wl
    surfaces = system.surfaces
    N = len(surfaces)
    if system.object_at_infinity:
        y, w = 1.0, 0.0                              # parallel marginal ray
    else:
        y, w = 0.0, 1.0                              # axial object point, unit angle
        y += w * float(system.object_distance)        # transfer object -> surface 1 (n=1)
    n_before = 1.0
    nseq = _n_after_seq(surfaces, wl)                 # signed indices (mirror-aware)
    y_last = None
    for i, s in enumerate(surfaces):
        n_after = nseq[i]
        phi = (n_after - n_before) * s.c
        w = w - y * phi                               # refraction
        y_last = y
        if i < N - 1:                                 # transfer to next surface
            y = y + (w / abs(n_after)) * s.thickness
        n_before = n_after
    u_img = w / n_before
    if abs(u_img) < 1e-12:
        return float("inf")
    return -y_last / u_img


def _yw_trace(system, y1, w1, wl):
    """Paraxial y-nu trace starting AT surface 1 with state ``(y1, w1=n*u)``.

    Returns ``[(y, w)]`` at each surface (post-refraction). Shared plumbing for the
    two-ray Lagrange invariant."""
    surfaces = system.surfaces
    N = len(surfaces)
    y, w = float(y1), float(w1)
    n_before = 1.0
    nseq = _n_after_seq(surfaces, wl)                 # signed indices (mirror-aware)
    out = []
    for i, s in enumerate(surfaces):
        n_after = nseq[i]
        phi = (n_after - n_before) * s.c
        w = w - y * phi
        out.append((y, w))
        if i < N - 1:
            y = y + (w / abs(n_after)) * s.thickness
        n_before = n_after
    return out


def lagrange_invariant(system, wl=None) -> float:
    """Paraxial (Smith–Helmholtz) optical invariant ``H = w̄·y − w·ȳ`` (``w = n·u``).

    Built from two paraxial rays at the **maximum field**: the **marginal** ray
    (from the axis, scaled to fill the aperture stop) and the **chief** ray (shot
    through the stop centre). ``H`` is conserved through every surface — refraction
    and transfer both preserve it — so it is read off any surface. It equals
    ``n·u·h`` at the object and ``n'·u'·h'`` at the image: the paraxial **étendue**
    linking aperture and field (the quantity behind the FOV × pupil trade-off).

    Requires a defined stop and at least one non-zero field. Works for a finite
    object (height field) or an object at infinity (angle field).
    """
    import math
    wl = system.wavelength_nm if wl is None else wl
    k = system._resolved_stop() - 1                  # 0-indexed stop surface
    r_stop = float(system.stop_surface.semi_dia)
    inf = system.object_at_infinity
    fmax = system.field_max()

    # marginal ray: launch, then rescale so it fills the stop (y = r_stop at the stop)
    if inf:
        y1_m, w1_m = 1.0, 0.0                        # parallel, unit height
    else:
        L = float(system.object_distance)
        y1_m, w1_m = L, 1.0                          # axial object, unit angle (y=u*L at surf 1)
    y_stop = _yw_trace(system, y1_m, w1_m, wl)[k][0]
    sm = r_stop / y_stop if abs(y_stop) > 1e-12 else 1.0
    marg = _yw_trace(system, y1_m * sm, w1_m * sm, wl)

    # chief ray: shoot through the stop centre (y = 0 at the stop) at the max field
    if inf:
        theta = math.tan(math.radians(fmax))         # field angle -> object-space slope
        y0 = _yw_trace(system, 0.0, theta, wl)[k][0]
        y1 = _yw_trace(system, 1.0, theta, wl)[k][0]
        yc = -y0 / (y1 - y0)                          # entrance height giving y=0 at stop
        chief = _yw_trace(system, yc, theta, wl)
    else:
        L = float(system.object_distance)
        h = fmax                                     # object height
        s0 = _yw_trace(system, h, 0.0, wl)[k][0]      # chief y1 = h + w1*L ; try w1=0,1
        s1 = _yw_trace(system, h + L, 1.0, wl)[k][0]
        wc = -s0 / (s1 - s0)                          # launch angle giving y=0 at stop
        chief = _yw_trace(system, h + wc * L, wc, wl)

    ym, wm = marg[0]
    yb, wb = chief[0]
    return wb * ym - wm * yb                          # invariant; read at surface 1
