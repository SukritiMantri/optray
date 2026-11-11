"""Ray aiming for off-axis fields.

Launch a field's bundle aimed at the entrance pupil, then Newton-correct every
ray so it lands on its intended target on the aperture stop (correcting pupil
aberration). One shared 2x2 Jacobian (chief ray + two probes) drives the whole
bundle; a few passes reach sub-micron miss. The same machinery aims a single
**chief ray** at the stop centre (:func:`aim_chief`).
"""
from __future__ import annotations
import math
import numpy as np


def _sunflower(n: int) -> np.ndarray:
    """Equal-area unit-disk sampling → (n, 2) array of (u_x, u_y) pupil fractions."""
    i = np.arange(n)
    ga = np.pi * (3.0 - np.sqrt(5.0))
    rho = np.sqrt((i + 0.5) / n)
    ph = i * ga
    return np.stack([rho * np.cos(ph), rho * np.sin(ph)], axis=1)


def _aim_setup(system, field, wl):
    """Shared launch geometry for a field: returns (rays_from, opl0_for, g, r_ep, r_stop),
    where g(a) is the stop-plane landing of rays launched through pupil crossings `a`."""
    from .paraxial import entrance_pupil
    from .trace import _forward

    ep = entrance_pupil(system, wl=wl)
    z_ep, r_ep = ep.z, ep.radius
    k = system._resolved_stop()
    r_stop = float(system.stop_surface.semi_dia)
    fx, fy = float(field[0]), float(field[1])

    if system.object_at_infinity:                   # ANGLE field (degrees)
        z0 = -max(10.0, abs(z_ep) + 5.0)            # launch plane, before everything
        d0 = np.array([math.tan(math.radians(fx)), math.tan(math.radians(fy)), 1.0])
        d0 = d0 / np.linalg.norm(d0)

        def rays_from(a):
            a = np.atleast_2d(a)
            pup = np.column_stack([a[:, 0], a[:, 1], np.full(len(a), z_ep)])
            d = np.tile(d0, (len(a), 1))
            t = (z0 - z_ep) / d0[2]
            return pup + d * t, d

        def opl0_for(P):
            return P @ d0

        aim_scale = r_ep                            # Newton step/guess scale = pupil radius
    else:                                           # HEIGHT field (mm), finite object
        # Aim by OBJECT-SPACE DIRECTION, not by a crossing on the entrance-pupil plane.
        # The direction ``a = (tan ax, tan ay)`` is independent of where the entrance pupil
        # sits, so this also works when the pupil is at infinity (object-space telecentric) —
        # the plane-crossing method would place the pupil point at z = inf and give nan rays.
        O = np.array([fx, fy, -float(system.object_distance)])

        def rays_from(a):
            a = np.atleast_2d(a)
            d = np.column_stack([a[:, 0], a[:, 1], np.ones(len(a))])     # tan(angle) in x, y; toward +z
            d = d / np.linalg.norm(d, axis=1, keepdims=True)
            return np.tile(O, (len(a), 1)), d

        def opl0_for(P):
            return np.zeros(len(P))

        # Newton init/step scale = object-space marginal-ray angle (finite even when the
        # entrance pupil is at infinity). Fall back to a geometric estimate if unavailable.
        try:
            from .paraxial import object_na
            aim_scale = float(object_na(system, wl))
        except Exception:
            aim_scale = 0.0
        if not np.isfinite(aim_scale) or aim_scale <= 0.0:
            aim_scale = max(r_stop / abs(float(system.object_distance)), 1e-3)

    def g(a):
        P, d = rays_from(a)
        Q, _, _ = _forward(system, P, d, k, vignette=False, wl=wl)
        return Q[:, :2]

    return rays_from, opl0_for, g, aim_scale, r_stop


def _newton(g, targets, a0, scale, iters, tol):
    """Newton-solve the aim parameters so g(a) hits `targets` (shared 2x2 Jacobian).
    ``scale`` sets the finite-difference step (pupil radius for an object at infinity,
    object-space marginal angle for a finite object)."""
    delta = 1e-3 * max(scale, 1.0)
    g0 = g(np.array([[0.0, 0.0]]))[0]
    gxp = g(np.array([[delta, 0.0]]))[0]
    gyp = g(np.array([[0.0, delta]]))[0]
    J = np.array([[(gxp[0] - g0[0]) / delta, (gyp[0] - g0[0]) / delta],
                  [(gxp[1] - g0[1]) / delta, (gyp[1] - g0[1]) / delta]])
    try:
        Jinv = np.linalg.inv(J)
    except np.linalg.LinAlgError:
        Jinv = np.eye(2)
    # Damped Newton: clamp each step to a trust region and never step into non-finite
    # values. Near a focal-plane stop (telecentric) the pupil map is weakly sensitive in
    # the field direction, so an undamped step can fling a ray off the optics into nan;
    # clamping keeps it on the elements and converges to the closest-approach chief ray.
    cap = 5.0 * max(scale, 1e-3)
    a = np.array(a0, float)
    best = a.copy()
    best_miss = np.full(len(a), np.inf)
    for _ in range(iters):
        miss = g(a) - targets
        mag = np.linalg.norm(np.where(np.isfinite(miss), miss, np.inf), axis=1)
        upd = mag < best_miss
        best[upd], best_miss[upd] = a[upd], mag[upd]
        if np.nanmax(mag) < tol:
            break
        step = miss @ Jinv.T
        nrm = np.linalg.norm(step, axis=1, keepdims=True)
        step = step * np.minimum(1.0, cap / np.maximum(nrm, 1e-30))
        a_try = a - step
        a = np.where(np.isfinite(a_try), a_try, a)          # don't move into nan
    miss = g(a) - targets                                    # record the final point too
    mag = np.linalg.norm(np.where(np.isfinite(miss), miss, np.inf), axis=1)
    upd = mag < best_miss
    best[upd], best_miss[upd] = a[upd], mag[upd]
    return best


def aim_bundle(system, field, n_rays, pattern="sunflower", iters=6, tol=1e-8, wl=None):
    """Build and aim the ray bundle for one `field`.

    Returns ``(P, d, opl0)`` — launch positions, unit directions, and the initial
    optical path (encoding the incoming wavefront tilt) — ready for a full trace.
    ``wl`` selects the wavelength [nm]; defaults to the primary.
    """
    rays_from, opl0_for, g, aim_scale, r_stop = _aim_setup(system, field, wl)
    uv = _sunflower(n_rays)
    targets = r_stop * uv                           # where each ray must hit the stop
    a = _newton(g, targets, aim_scale * uv.copy(), aim_scale, iters, tol)
    P, d = rays_from(a)
    return P, d, opl0_for(P)


def aim_chief(system, field, wl=None, iters=6, tol=1e-8):
    """Aim the **chief ray** of a field: the single real ray through the **stop centre**.

    Returns ``(P, d, opl0)`` for that one ray (position, unit direction, initial OPL),
    ready to trace. This is the standard reference ray for image location, distortion,
    the wavefront reference sphere, and the NA cone axis.
    """
    rays_from, opl0_for, g, aim_scale, _ = _aim_setup(system, field, wl)
    a = _newton(g, np.zeros((1, 2)), np.zeros((1, 2)), aim_scale, iters, tol)
    P, d = rays_from(a)
    return P[0], d[0], float(np.atleast_1d(opl0_for(P))[0])
