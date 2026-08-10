"""Paraxial (first-order) properties via a y-nu marginal-ray trace.

Gives the quantities Zemax lists in Prescription Data — EFL and back focal
distance — from an object at infinity. Uses the reduced-angle (omega = n*u)
convention so the transfer step is index-correct.
"""
from __future__ import annotations
from dataclasses import dataclass
from .materials import index


@dataclass
class Paraxial:
    efl: float          # effective focal length [mm]
    bfd: float          # back focal distance: last vertex -> rear focus [mm]
    image_distance: float  # paraxial image distance for object at infinity [mm] (== bfd)


def paraxial(system, wl=None) -> Paraxial:
    surfaces = system.surfaces
    wl = system.wavelength_nm if wl is None else wl

    n_before = 1.0                      # object space
    y, w = 1.0, 0.0                     # marginal ray from infinity: height 1, angle 0
    y_last = None
    for i, s in enumerate(surfaces):
        n_after = index(s.glass, wl)
        phi = (n_after - n_before) * s.c        # surface power (c = 1/R, 0 if flat)
        w = w - y * phi                          # refraction (reduced angle)
        y_last = y
        if i < len(surfaces) - 1:                # transfer to next surface
            y = y + (w / n_after) * s.thickness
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
        n_after = index(surf.glass, wl)
        phi = (n_after - n_prev) * surf.c            # refraction: row2 -= phi*row1
        C -= phi * A
        D -= phi * B
        tn = surf.thickness / n_after                # transfer t/n: row1 += tn*row2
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
    n_surf = len(system.surfaces)
    for i, s in enumerate(system.surfaces):
        n_after = index(s.glass, wl)
        phi = (n_after - n_before) * s.c             # refraction: w -= y*phi
        w = w - y * phi
        if i < n_surf - 1:                           # transfer to the next surface
            y = y + (w / n_after) * s.thickness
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
    n_prev = index(system.s(k).glass, wl)            # medium just after the stop
    tn = system.s(k).thickness / n_prev             # first transfer (stop -> surface k+1)
    A += tn * C
    B += tn * D
    for i in range(k + 1, N + 1):                   # surfaces k+1 .. N
        surf = system.s(i)
        n_after = index(surf.glass, wl)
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
