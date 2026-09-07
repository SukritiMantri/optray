"""Minimal optimization: vary named parameters, minimize a scalar metric."""
from __future__ import annotations
from dataclasses import dataclass
from typing import List
import re
import numpy as np


# Metrics evaluated at a given image plane zf, so all wavelengths of a field can be
# scored at ONE shared plane (which is what makes axial colour visible to the merit).
# Evaluated at a result's own best focus, these reproduce r.rms_waves / r.rms_spot_um.
_METRICS = {
    "rms_wavefront": lambda r, zf: r.rms_waves_at(zf),
    "rms_waves":     lambda r, zf: r.rms_waves_at(zf),
    "rms_spot":      lambda r, zf: float(r._spot_rms_at(zf)[0] * 1e3),
    "rms_spot_um":   lambda r, zf: float(r._spot_rms_at(zf)[0] * 1e3),
}

_HANDLE = re.compile(r"^s(\d+)\.(radius|conic|thickness|asph)(?:\[(\d+)\])?$")


def _collect_traces(r):
    """Reduce any trace result to ``(TraceResult, weight, image_plane_zf)`` triples.

    The metric is scored at ``zf``. For a polychromatic field every wavelength shares
    the **primary's best-focus plane**, so axial colour is penalised (each colour is
    measured at the common image plane rather than being refocused away).

    - a single ``TraceResult`` (Collimated/PointSource) → itself, at its own best focus;
    - a ``MultiFieldResult`` (mono ``Pupil``) → one per field, at its own best focus,
      equal weight;
    - a ``PolyFieldResult`` (poly ``Pupil``) → every (field, wavelength) at the field's
      primary best-focus plane, weighted by the system's per-wavelength ``weights``.
    """
    from .trace import TraceResult, MultiFieldResult, PolyFieldResult
    if isinstance(r, TraceResult):
        return [(r, 1.0, r.best_focus)]
    if isinstance(r, MultiFieldResult):
        return [(r[i], 1.0, r[i].best_focus) for i in range(len(r))]
    if isinstance(r, PolyFieldResult):
        w = r.system.weights
        out = []
        for i in range(len(r)):
            spec = r[i]
            zf = spec.primary.best_focus                 # shared image plane for this field
            for j, tr in enumerate(spec.results):
                out.append((tr, float(w[j]), zf))
        return out
    return [(r, 1.0, r.best_focus)]


@dataclass
class OptResult:
    """Summary of an optimization run."""
    success: bool
    vary: List[str]
    x0: np.ndarray
    x: np.ndarray
    cost0: float
    cost: float
    nfev: int

    def __repr__(self):
        pairs = ", ".join(f"{k}={v:.4g}" for k, v in zip(self.vary, self.x))
        return (f"OptResult({self.cost0:.4g} -> {self.cost:.4g}, "
                f"nfev={self.nfev}, {pairs})")


def _accessors(system, handle):
    """Return (get, set) closures for a parameter handle like 's1.radius'."""
    m = _HANDLE.match(handle)
    if not m:
        raise ValueError(f"bad parameter handle: {handle!r} "
                         "(expected 's<i>.radius|conic|thickness|asph[k]')")
    i, attr, k = int(m.group(1)), m.group(2), m.group(3)
    surf = system.s(i)
    if attr == "asph":
        k = int(k) if k is not None else 0
        def get():
            return surf.asph[k] if k < len(surf.asph) else 0.0
        def set(v):
            while len(surf.asph) <= k:
                surf.asph.append(0.0)
            surf.asph[k] = float(v)
    else:
        def get():
            return float(getattr(surf, attr))
        def set(v):
            setattr(surf, attr, float(v))
    return get, set


def optimize(system, vary: List[str], minimize: str = "rms_wavefront",
             source=None, method: str = "Powell", maxiter: int = 300,
             target_efl=None, efl_tol: float = 1e-3, bounds=None):
    """Adjust the parameters named in `vary` to minimize `minimize`.

    Parameters
    ----------
    vary : list of parameter handles, e.g. ["s1.radius", "s1.conic", "s1.asph[0]"].
           ('s<i>' is 1-indexed; attribute is radius | conic | thickness | asph[k].)
    minimize : scalar metric to reduce: 'rms_wavefront' (default) or 'rms_spot'.
    bounds : optional per-variable **hard limits** (physical units), as a dict mapping a
             handle to ``(lo, hi)`` — e.g. ``bounds={"s1.thickness": (1, 15)}``. Use ``None``
             on either side for one-sided (``(1, None)``). Unlisted variables are unbounded.
             Keeps a thickness/radius from running away (Zemax's boundary-operand role).
    source : the ray source to trace on each iteration (required). May be a
             single-result source (``Collimated``/``PointSource``) **or** a
             ``Pupil`` — with ``Pupil`` the aperture comes from the stop and the
             metric is a **weighted RMS over all fields and wavelengths**, each
             wavelength scored at the field's shared (primary) image plane so
             chromatic aberration is included. Per-wavelength ``system.weights`` apply.
    target_efl : hold the effective focal length while optimizing (a constraint).
             ``None`` → unconstrained; a **float** → target that EFL [mm]; ``"keep"``
             → hold the current EFL. Enforced with an auto-scaled quadratic penalty
             (added to the merit), so aberration is corrected *at fixed focal length*.
    efl_tol : fractional EFL tolerance controlling how tightly it's held (default 1e-3
             = 0.1%): a fractional error of ``efl_tol`` costs about one starting-merit.

    Uses SciPy under the hood, mutates `system` in place, and returns an
    :class:`OptResult`. On failure the system is restored to its start state.
    """
    from scipy.optimize import minimize as _min
    if source is None:
        raise ValueError("optimize needs a `source=` to trace (Collimated/PointSource/Pupil)")
    if minimize not in _METRICS:
        raise ValueError(f"unknown metric {minimize!r}; choose from {list(_METRICS)}")
    metric = _METRICS[minimize]

    gets, sets = zip(*[_accessors(system, h) for h in vary])
    x0 = np.array([g() for g in gets], float)
    scale = np.where(np.abs(x0) > 1e-9, np.abs(x0), 1.0)      # condition the search

    sci_bounds = None                                        # per-variable hard limits (scaled)
    if bounds:
        sci_bounds = []
        for k, (h, sc) in enumerate(zip(vary, scale)):
            lo, hi = bounds.get(h, (None, None))
            los = lo / sc if lo is not None else None
            his = hi / sc if hi is not None else None
            sci_bounds.append((los, his))
            if los is not None and x0[k] / sc < los:         # clip the start into range
                x0[k] = los * sc
            if his is not None and x0[k] / sc > his:
                x0[k] = his * sc

    def apply(xn):
        for s, v in zip(sets, xn * scale):
            s(v)

    def merit(xn):
        apply(xn)
        try:
            triples = _collect_traces(system.trace(source))
            if min(t.n_alive for t, _, _ in triples) < 8:
                return 1e6
            vals = np.array([float(metric(t, zf)) for t, _, zf in triples])
            wts = np.array([w for _, w, _ in triples], float)
            val = float(np.sqrt(np.sum(wts * vals ** 2) / np.sum(wts)))   # weighted RMS
        except Exception:
            return 1e6
        return val if np.isfinite(val) else 1e6

    # resolve the EFL constraint and auto-scale its penalty to the metric
    apply(x0 / scale)
    if target_efl in ("keep", True):
        target_efl = float(system.efl)
    merit0 = merit(x0 / scale)
    efl_gain = (max(merit0, 1e-9) / (efl_tol ** 2)) if target_efl is not None else 0.0

    def cost(xn):
        m = merit(xn)
        if target_efl is None or m >= 1e6:
            return m
        try:
            e = system.efl / float(target_efl) - 1.0             # fractional EFL error
            if not np.isfinite(e):
                return 1e6
        except Exception:
            return 1e6
        return m + efl_gain * e * e                              # quadratic penalty

    cost0 = cost(x0 / scale)
    if method.lower() == "nelder-mead":
        opts = {"maxiter": maxiter, "xatol": 1e-6, "fatol": 1e-9}
    else:                                                    # Powell et al.
        opts = {"maxiter": maxiter, "xtol": 1e-6, "ftol": 1e-9}
    res = _min(cost, x0 / scale, method=method, options=opts, bounds=sci_bounds)

    if res.fun <= cost0:
        apply(res.x)
        xbest, cbest, ok = res.x * scale, float(res.fun), bool(res.success)
    else:                                                    # no improvement: restore
        apply(x0 / scale)
        xbest, cbest, ok = x0, cost0, False

    return OptResult(ok, list(vary), x0, np.asarray(xbest, float),
                     float(cost0), cbest, int(res.nfev))
