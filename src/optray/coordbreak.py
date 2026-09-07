"""Coordinate-break transforms for element tilt/decenter (rigid-body perturbations).

An element (a contiguous range of surfaces) can be tilted/decentered as a rigid body
about a common pivot. During the trace, each element surface is refracted in the
element's *local* frame (rays transformed in, intersect/refract unchanged, transformed
back out) — which is provably identical to refracting off the physically tilted surface,
and leaves all downstream surfaces on the nominal axis. This is the "decenter-and-return"
element mode used for tolerancing (Zemax's TEDX/TETX element tilt/decenter).

Deliberately scoped to tolerancing: this covers element/surface tilt/decenter/despace *with
return*, which is all tolerancing needs. It does NOT implement a *propagating* coordinate
break — a real CB surface that bends the axis and keeps it bent for downstream surfaces.
That is required for folded / mirror / off-axis systems (and for round-tripping Zemax .zmx
files) and is planned for the reflective-surfaces work; the intended end-state is a CB
surface primitive with these element helpers layered on top.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np


def _R(ax, ay, az):
    """Rotation matrix, tilts applied in Zemax order X → Y → Z (angles in radians)."""
    cx, sx = np.cos(ax), np.sin(ax)
    cy, sy = np.cos(ay), np.sin(ay)
    cz, sz = np.cos(az), np.sin(az)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def into_element(P, d, dec, R, pivot_z):
    """Express global rays (P, d) in the element's local (untilted) frame.

    Element is tilted by ``R`` and decentered by ``dec=(dx,dy,dz)`` about the pivot
    ``(0,0,pivot_z)``."""
    p = np.array([0.0, 0.0, float(pivot_z)])
    dec = np.asarray(dec, float)
    Pl = (R.T @ (P - dec - p).T).T + p
    dl = (R.T @ d.T).T
    return Pl, dl


def out_element(Pl, dl, dec, R, pivot_z):
    """Inverse of :func:`into_element` — back to the global frame (exact inverse)."""
    p = np.array([0.0, 0.0, float(pivot_z)])
    dec = np.asarray(dec, float)
    P = (R @ (Pl - p).T).T + p + dec
    d = (R @ dl.T).T
    return P, d


@dataclass
class ElementPerturbation:
    """A rigid tilt/decenter applied to surfaces ``first..last`` (1-indexed, inclusive).

    Decenters ``dx, dy, dz`` in mm; tilts ``tx, ty, tz`` in **degrees** (about the
    element's first-surface vertex). Update in place via :meth:`set` — a tolerancing
    loop resets these each iteration and re-traces."""
    first: int
    last: int
    dx: float = 0.0
    dy: float = 0.0
    dz: float = 0.0
    tx: float = 0.0
    ty: float = 0.0
    tz: float = 0.0

    def set(self, **kw):
        for k, v in kw.items():
            if not hasattr(self, k):
                raise AttributeError(f"ElementPerturbation has no field {k!r}")
            setattr(self, k, float(v))
        return self

    @property
    def dec(self):
        return (self.dx, self.dy, self.dz)

    def matrix(self):
        return _R(np.radians(self.tx), np.radians(self.ty), np.radians(self.tz))

    def covers(self, i0):
        """True if 0-indexed surface ``i0`` is inside this element's range."""
        return (self.first - 1) <= i0 <= (self.last - 1)
