"""Tolerancing — alignment sensitivity analysis and Monte-Carlo yield.

Perturbs element alignment DOFs — tilt ``tx``/``ty`` [deg], decenter ``dx``/``dy`` [mm],
despace ``dz`` [mm] — and evaluates three criteria:

    * RMS wavefront  [waves]
    * RMS spot       [µm]
    * boresight      [µm]  (image-centroid shift from nominal)

Both analyses keep **every field** (not just the worst), so you can inspect a specific
field or the worst-across-field default. Yield can be measured against an **absolute**
spec or a **delta** spec (``value <= nominal + spec``; a degradation budget, which also
works for boresight since its nominal is ~0). Built on :meth:`System.tilt_decenter`.

Every criterion is evaluated at **one fixed detector plane** — the nominal system's image
plane (placed by Quick-Focus, ``focus=`` argument) — held constant across all perturbations,
so a misalignment cannot be masked by silently refocusing each field (that would be a
built-in compensator). This is the physical single-detector behaviour Zemax tolerances at.
"""
from __future__ import annotations
from dataclasses import dataclass, field as _field
from typing import List, Tuple, Optional
import copy
import numpy as np
from scipy.optimize import minimize, minimize_scalar

DEFAULT_TOLERANCES = {"tx": 0.1, "ty": 0.1, "dx": 0.02, "dy": 0.02, "dz": 0.02}
_DOFS = ["tx", "ty", "dx", "dy", "dz"]
_CRIT = {"rms_waves": "d_rms_waves", "rms_spot": "d_rms_spot_um",
         "divergence": "d_divergence", "boresight": "boresight_um"}

# Fabrication (manufacturing) tolerances — perturb the PRESCRIPTION itself (not alignment):
#   radius    : ΔR   [mm]  on curved surfaces
#   thickness : Δt   [mm]  on every internal gap (glass centre thickness + air gaps)
#   index     : Δn   [-]   on glass surfaces (melt / index tolerance, via Surface.dn)
DEFAULT_FAB_TOLERANCES = {"radius": 0.1, "thickness": 0.05, "index": 0.0005}
_FAB_DOFS = ["radius", "thickness", "index"]


def _apply(system, first, last, dof, v):
    kw = {"tx": dict(tilt=(v, 0, 0)), "ty": dict(tilt=(0, v, 0)),
          "dx": dict(dx=v), "dy": dict(dy=v), "dz": dict(dz=v)}[dof]
    system.tilt_decenter(first, last, **kw)


def _fab_surfaces(system, dof):
    """0-indexed surfaces where a fabrication ``dof`` is meaningful: ``radius`` → curved
    surfaces; ``index`` → glass (non-air) surfaces; ``thickness`` → every gap except the last
    (the final thickness is the back-focus / image gap, handled by focus / the compensator)."""
    surfs = system.surfaces
    n = len(surfs)
    out = []
    for i, s in enumerate(surfs):
        if dof == "radius" and np.isfinite(s.radius) and s.radius != 0:
            out.append(i)
        elif dof == "index" and s.glass and s.glass.lower() not in ("air", "mirror", "mir"):
            out.append(i)                            # index melt: real glass only (not air/mirror)
        elif dof == "thickness" and i < n - 1:
            out.append(i)
    return out


def _apply_fab(system, i, dof, v):
    """Perturb one fabrication ``dof`` on 0-indexed surface ``i`` of ``system``, in place."""
    s = system.surfaces[i]
    if dof == "radius":
        s.radius = s.radius + v
    elif dof == "thickness":
        s.thickness = s.thickness + v
    elif dof == "index":
        s.dn = s.dn + v
    else:
        raise ValueError(f"unknown fab dof {dof!r}")


# ───────────────────────── tolerance spec ─────────────────────────

# A single realistic default tolerance set — mapped from a five-element collimator example
# (a lens-design textbook, Table 3.3) onto optray's DOFs. Alignment tilt/decenter/despace plus
# fabrication radius (as a % of |R|, the test-plate way), thickness, and glass melt Δn.
DEFAULT_SPEC = {
    "tx": 0.3, "ty": 0.3,      # individual lens tilt [deg]
    "dx": 0.05, "dy": 0.05,    # individual lens decenter [mm]
    "dz": 0.05,                # despace [mm]
    "thickness": 0.05,         # lens/spacer thickness [mm]
    "index": 0.001,            # glass melt Δn_d
    "radius_pct": 0.2,         # radius via test plates [% of |R|]
}


@dataclass
class ToleranceSpec:
    """Per-surface / per-element / per-DOF tolerances, set three ways:

    1. **Uniform per-DOF** — one value per DOF applies everywhere:
       ``ToleranceSpec(tx=0.1, dx=0.02, radius=0.1, thickness=0.05, index=0.0005)``.
    2. **Stored defaults** — ``ToleranceSpec.defaults()`` uses the built-in realistic set
       (`DEFAULT_SPEC`); `sensitivity`/`montecarlo` print what was used.
    3. **Per-target overrides** — ``spec.override(surface=1, radius=0.05)`` or
       ``spec.override(element=(3, 4), tx=0.05)`` on top of either.

    Radius may be given absolute (``radius`` = ΔR in mm) **or** fractional (``radius_pct`` =
    % of |R|, the test-plate convention → a per-surface ΔR). Alignment tilt (tx/ty [deg]),
    decenter (dx/dy [mm]) and despace (dz [mm]) apply per element; fabrication radius/thickness
    (mm) and index (Δn) apply per surface.
    """
    tx: float = 0.0
    ty: float = 0.0
    dx: float = 0.0
    dy: float = 0.0
    dz: float = 0.0
    thickness: float = 0.0
    index: float = 0.0
    radius: float = 0.0          # absolute ΔR [mm]
    radius_pct: float = 0.0      # OR radius as % of |R| (test plates)
    surf: dict = _field(default_factory=dict)   # {(surface_1indexed, dof): value}
    elem: dict = _field(default_factory=dict)   # {((first, last), dof): value}
    from_defaults: bool = False

    @classmethod
    def defaults(cls):
        """The built-in realistic tolerance set (`DEFAULT_SPEC`)."""
        d = DEFAULT_SPEC
        s = cls(tx=d["tx"], ty=d["ty"], dx=d["dx"], dy=d["dy"], dz=d["dz"],
                thickness=d["thickness"], index=d["index"], radius_pct=d["radius_pct"])
        s.from_defaults = True
        return s

    def override(self, surface=None, element=None, **kw):
        """Per-surface (fabrication DOF) or per-element (alignment DOF) override; returns self.
        With neither, sets the uniform value."""
        for k, v in kw.items():
            if surface is not None:
                self.surf[(int(surface), k)] = float(v)
            elif element is not None:
                self.elem[(tuple(element), k)] = float(v)
            else:
                setattr(self, k, float(v))
        return self

    # --- resolvers used by the tolerancing loops ---
    def align(self, dof, first, last):
        return float(self.elem.get(((first, last), dof), getattr(self, dof)))

    def fab(self, dof, surf1, radius):
        if (surf1, dof) in self.surf:
            return float(self.surf[(surf1, dof)])
        if dof == "radius":
            return abs(radius) * self.radius_pct / 100.0 if self.radius_pct else float(self.radius)
        return float(getattr(self, dof))

    def has_align(self):
        return (any(getattr(self, d) for d in _DOFS)
                or any(d in _DOFS for (_, d) in self.elem))

    def has_fab(self):
        return (bool(self.radius or self.radius_pct or self.thickness or self.index)
                or any(d in _FAB_DOFS for (_, d) in self.surf))

    def describe(self, system=None):
        """Print (and return) the effective tolerances — 'what was used'. If ``system`` is given
        and radius is fractional, the per-surface ΔR values are listed."""
        L = ["ToleranceSpec — tolerances used:",
             "  alignment (per element):  tx=%g deg  ty=%g deg  dx=%g mm  dy=%g mm  dz=%g mm"
             % (self.tx, self.ty, self.dx, self.dy, self.dz)]
        if self.radius_pct:
            L.append("  fabrication:  radius=%g%% of |R| (test-plate)  thickness=%g mm  index Dn=%g"
                     % (self.radius_pct, self.thickness, self.index))
            if system is not None:
                for i, s in enumerate(system.surfaces):
                    r = s.radius
                    if np.isfinite(r) and r != 0:
                        L.append("      surf %d  R=%.3f -> dR=%.4f mm"
                                 % (i + 1, r, abs(r) * self.radius_pct / 100.0))
        else:
            L.append("  fabrication:  radius dR=%g mm  thickness=%g mm  index Dn=%g"
                     % (self.radius, self.thickness, self.index))
        if self.surf or self.elem:
            L.append("  overrides: %d surface, %d element" % (len(self.surf), len(self.elem)))
        if self.from_defaults:
            L.append("  (source: built-in DEFAULT_SPEC - five-element collimator example)")
        txt = "\n".join(L)
        print(txt)
        return txt


def _coerce_spec(spec, tolerances, fab_tolerances):
    """Return a ToleranceSpec from any of: an explicit spec, ``"default"``/``True`` (built-ins),
    or the legacy ``tolerances``/``fab_tolerances`` dicts (uniform, backward-compatible)."""
    if isinstance(spec, ToleranceSpec):
        return spec
    if spec == "default" or spec is True:
        return ToleranceSpec.defaults()
    s = ToleranceSpec()
    t = dict(DEFAULT_TOLERANCES)
    if tolerances:
        t.update(tolerances)
    s.tx, s.ty, s.dx, s.dy, s.dz = t["tx"], t["ty"], t["dx"], t["dy"], t["dz"]
    if fab_tolerances is not None:
        ft = dict(DEFAULT_FAB_TOLERANCES)
        ft.update(fab_tolerances)
        s.radius, s.thickness, s.index = ft["radius"], ft["thickness"], ft["index"]
    return s


def _per_field(system, n_rays, z_det):
    """Per-field ``(rms_waves, spot, divergence_mrad, x, y)`` at the **fixed detector plane** ``z_det``
    (one physical image plane for all fields, not per-field best focus). ``spot`` is the **angular**
    RMS spot [mrad] for an **afocal** system (there is no focus, so the positional spot is just the
    beam footprint) and the positional RMS spot [µm] otherwise."""
    from .sources import Pupil
    afocal = bool(getattr(system, "afocal", False))
    res = system.trace(Pupil(n_rays=n_rays))
    out = []
    for i in range(len(res)):
        r = res[i]
        r = r.primary if hasattr(r, "primary") else r
        spot_pos, xf, yf = r._spot_rms_at(z_det)
        spot = r.rms_spot_mrad if afocal else float(spot_pos * 1e3)
        out.append((r.rms_waves_at(z_det), float(spot), float(r.divergence_mrad()),
                    float(xf.mean()), float(yf.mean())))
    return out


def _focused_base(system, focus):
    """A deep-copied nominal system with the detector plane placed, plus that plane's z.
    ``focus`` = 'rms_spot'/'rms_waves' (Quick-Focus the copy) or None (use current plane)."""
    base = copy.deepcopy(system)
    if focus:
        base.focus(focus)
    return base, base.image_plane_z


def _parse_compensators(compensate):
    """Normalize the ``compensate=`` argument to a list of handles.
    ``None`` → []; ``"focus"`` or a single handle string → ``["focus"]``/``[handle]``;
    a list/tuple → as given. 'focus' means Quick-Focus the detector plane; any other entry is a
    parameter handle like ``'s3.thickness'`` (an air-gap shim / element despace)."""
    if compensate is None:
        return []
    if isinstance(compensate, str):
        return [compensate]
    return list(compensate)


def _compensate(s, handles, bounds, comp_crit, z_det, comp_rays):
    """Adjust the compensator DOFs on a perturbed system ``s`` to minimize ``comp_crit`` at the fixed
    detector plane ``z_det`` (Zemax-style: re-optimize compensators per perturbed case), then score.

    ``handles`` : list of parameter handles (e.g. ``'s3.thickness'``) and/or ``'focus'``.
    ``bounds``  : ``{handle: (lo, hi)}`` mechanical travel limits (optional per handle).
    Method ladder (kept lightweight — this runs every trial): a single non-focus handle → 1-D
    ``minimize_scalar``; ≥2 → a short ``Nelder-Mead``; ``'focus'`` → the fast analytic ``focus()``
    Quick-Focus, applied **last**. All at coarse ``comp_rays``; the caller scores at full rays.
    Returns ``(z_eval, travel)`` — the detector plane after compensation and a ``{handle: Δ}`` map of
    the adjustment applied to each compensator (signed, from its pre-compensation value)."""
    from .optimize import _accessors
    idx = {"rms_waves": 0, "rms_spot": 1, "divergence": 2}.get(comp_crit, 1)
    knobs = [h for h in handles if h != "focus"]
    travel = {}

    def worst():                                           # worst-field criterion at the fixed plane
        return max(p[idx] for p in _per_field(s, comp_rays, z_det))

    if knobs:
        gets, sets = zip(*[_accessors(s, h) for h in knobs])
        x0 = [g() for g in gets]

        def brk(h, v):                                     # finite search bracket for handle h
            lo, hi = bounds.get(h, (None, None))
            D = 5 * abs(v) + 20.0
            lo = max(0.0, v - D) if lo is None else lo     # thickness can't go negative
            hi = v + D if hi is None else hi
            return lo, hi

        if len(knobs) == 1:
            lo, hi = brk(knobs[0], x0[0])
            r = minimize_scalar(lambda v: (sets[0](v), worst())[1],
                                bounds=(lo, hi), method="bounded")
            sets[0](float(r.x))
        else:
            bb = [brk(h, v) for h, v in zip(knobs, x0)]
            def f(x):
                for st, xi in zip(sets, x):
                    st(float(xi))
                return worst()
            r = minimize(f, np.array(x0, float), method="Nelder-Mead", bounds=bb,
                         options={"xatol": 1e-4, "fatol": 1e-6, "maxiter": 60})
            for st, xi in zip(sets, r.x):
                st(float(xi))
        for h, g, v0 in zip(knobs, gets, x0):
            travel[h] = float(g() - v0)

    # The detector stays at the fixed plane z_det (shimming an internal gap moves the lenses, not the
    # detector) — UNLESS 'focus' is a compensator, which slides the detector to best focus.
    z_eval = z_det
    if "focus" in handles:
        if not getattr(s, "afocal", False):                # afocal has no focus plane → no-op
            s.focus(comp_crit if comp_crit in ("rms_spot", "rms_waves") else "rms_spot",
                    n_rays=comp_rays)
            z_eval = s.image_plane_z
        travel["focus"] = float(z_eval - z_det)
    return z_eval, travel


def _reduce(arr2d, field):
    """Reduce a (n_trials, n_fields) array to (n_trials,): worst-field (max) or one field."""
    a = np.asarray(arr2d, float)
    if field == "worst":
        return a.max(axis=1)
    return a[:, int(field)]


# ───────────────────────── sensitivity ─────────────────────────

@dataclass
class SensitivityRow:
    """Change in each criterion for one element DOF at ±tolerance.

    The scalar fields are the **worst-across-field** change; the ``*_by_field`` tuples give
    the change at each field (same order as ``system.fields``)."""
    element: Tuple[int, int]
    dof: str
    tol: float
    d_rms_waves: float
    d_rms_spot_um: float          # [µm] positional, or [mrad] angular for an afocal system
    d_divergence: float           # [mrad] change in output divergence
    boresight_um: float
    d_rms_waves_by_field: tuple = ()
    d_rms_spot_um_by_field: tuple = ()
    d_divergence_by_field: tuple = ()
    boresight_um_by_field: tuple = ()


@dataclass
class SensitivityResult:
    nominal: list                       # per-field (rms_waves, spot, divergence, x, y)
    rows: List[SensitivityRow]
    tolerances: dict
    afocal: bool = False                # spot column is mrad (angular) when afocal, else µm

    def sorted_by(self, criterion="boresight", field="worst"):
        """Rows sorted by a criterion (largest first). ``field`` = "worst" (default) or an
        index selects which field's change to sort on."""
        attr = _CRIT.get(criterion, criterion)
        by = attr + "_by_field"

        def key(r):
            if field == "worst":
                return getattr(r, attr)
            return getattr(r, by)[int(field)]
        return sorted(self.rows, key=lambda r: -key(r))

    def __repr__(self):
        su = "mrad" if self.afocal else "um"
        w = ["SensitivityResult — worst-field change per DOF at ±tolerance:",
             "  %-9s %-10s %-8s %-11s %-14s %-13s %-12s"
             % ("elem", "dof", "tol", "dRMSwave", "dRMSspot[%s]" % su, "dDiverg[mrad]", "boresight[um]")]
        for r in self.rows:
            w.append("  %-9s %-10s %-8.3g %-11.4f %-14.4f %-13.4f %-12.2f"
                     % (str(r.element), r.dof, r.tol, r.d_rms_waves,
                        r.d_rms_spot_um, r.d_divergence, r.boresight_um))
        return "\n".join(w)

    def tornado(self, criterion="boresight", field="worst", ax=None):
        """Horizontal bar chart of the sensitivity, ranked by `criterion` (worst field or one field)."""
        import matplotlib.pyplot as plt
        attr = _CRIT[criterion]
        rows = self.sorted_by(criterion, field)
        get = (lambda r: getattr(r, attr)) if field == "worst" \
            else (lambda r: getattr(r, attr + "_by_field")[int(field)])
        labels = [f"{r.element} {r.dof}" for r in rows]
        vals = [get(r) for r in rows]
        if ax is None:
            _, ax = plt.subplots(figsize=(6, 0.4 * len(rows) + 1))
        ax.barh(labels[::-1], vals[::-1], color="#1f77b4")
        ax.set_xlabel(criterion)
        ax.set_title(f"Alignment sensitivity ({'worst field' if field=='worst' else f'field {field}'})")
        return ax


def _sens_row(base, perturb, tolval, n_rays, z_det, handles, bounds, comp_crit, comp_rays,
              nominal, nf, element, dof):
    """Perturb ±tolval (via ``perturb(system, value)``), score vs nominal at the fixed plane
    (or after re-optimizing the compensators), and build one :class:`SensitivityRow`."""
    dW = np.zeros(nf); dS = np.zeros(nf); dD = np.zeros(nf); dB = np.zeros(nf)
    for sgn in (+1, -1):
        s = copy.deepcopy(base)
        perturb(s, sgn * tolval)
        if handles:
            z_eval, _ = _compensate(s, handles, bounds, comp_crit, z_det, comp_rays)
        else:
            z_eval = z_det
        for i, ((rw0, rs0, dv0, x0, y0), (rw, rs, dv, x, y)) in enumerate(zip(nominal, _per_field(s, n_rays, z_eval))):
            dW[i] = max(dW[i], abs(rw - rw0))
            dS[i] = max(dS[i], abs(rs - rs0))
            dD[i] = max(dD[i], abs(dv - dv0))
            dB[i] = max(dB[i], float(np.hypot(x - x0, y - y0) * 1e3))
    return SensitivityRow(element, dof, tolval,
                          float(dW.max()), float(dS.max()), float(dD.max()), float(dB.max()),
                          tuple(dW), tuple(dS), tuple(dD), tuple(dB))


def _spec_summary(spec):
    return {"tx": spec.tx, "ty": spec.ty, "dx": spec.dx, "dy": spec.dy, "dz": spec.dz,
            "radius": spec.radius, "radius_pct": spec.radius_pct,
            "thickness": spec.thickness, "index": spec.index}


def sensitivity(system, elements=None, tolerances: Optional[dict] = None, n_rays: int = 2000,
                focus: Optional[str] = "rms_spot", compensate=None,
                comp_bounds: Optional[dict] = None, comp_rays: int = 200,
                fab_tolerances: Optional[dict] = None, spec=None, print_spec=None):
    """Sensitivity table for `system` (keeps every field).

    Perturbs each **alignment** DOF of every element in ``elements`` (list of ``(first, last)``
    ranges) to ±tolerance, and each applicable **fabrication** DOF (radius/thickness/index) of
    every surface, recording the change in RMS wavefront / RMS spot / boresight (worst-field and
    per field). Fab rows use ``element=(surface, surface)`` and ``dof`` in {"radius","thickness","index"}.

    Tolerances come from ``spec`` (a :class:`ToleranceSpec` — per-surface/element/DOF), or from the
    legacy uniform dicts ``tolerances`` / ``fab_tolerances`` (fab active only if given), or from the
    built-ins via ``spec="default"``. When a default spec is used it is **printed** (override with
    ``print_spec``). All criteria are evaluated at **one fixed detector plane** (``focus``
    Quick-Focuses it, ``None`` uses the current plane); ``compensate="focus"`` re-focuses each
    perturbed case first. Returns a :class:`SensitivityResult`.
    """
    handles = _parse_compensators(compensate)
    comp_bounds = comp_bounds or {}
    elements = elements or []
    spec = _coerce_spec(spec, tolerances, fab_tolerances)
    if print_spec or (print_spec is None and spec.from_defaults):
        spec.describe(system)
    comp_crit = focus or "rms_spot"
    base, z_det = _focused_base(system, focus)
    nominal = _per_field(base, n_rays, z_det)
    nf = len(nominal)
    rows = []
    for (f, l) in elements:                                         # alignment DOFs (per element)
        for dof in _DOFS:
            rows.append(_sens_row(base, lambda s, v, f=f, l=l, dof=dof: _apply(s, f, l, dof, v),
                                  spec.align(dof, f, l), n_rays, z_det, handles, comp_bounds,
                                  comp_crit, comp_rays, nominal, nf, (f, l), dof))
    if spec.has_fab():                                              # fabrication DOFs (per surface)
        for dof in _FAB_DOFS:
            for i in _fab_surfaces(base, dof):
                tv = spec.fab(dof, i + 1, base.surfaces[i].radius)
                rows.append(_sens_row(base, lambda s, v, i=i, dof=dof: _apply_fab(s, i, dof, v),
                                      tv, n_rays, z_det, handles, comp_bounds,
                                      comp_crit, comp_rays, nominal, nf, (i + 1, i + 1), dof))
    return SensitivityResult(nominal, rows, _spec_summary(spec), bool(getattr(system, "afocal", False)))


# ───────────────────────── Monte-Carlo ─────────────────────────

def _sample(rng, t, distribution):
    if t == 0:
        return 0.0
    if distribution == "normal":
        return float(np.clip(rng.normal(0.0, t / 2.0), -t, t))   # tolerance = 2σ, clipped
    if distribution == "uniform":
        return float(rng.uniform(-t, t))
    if distribution == "endpoint":
        return float(rng.choice([-t, t]))
    raise ValueError(f"unknown distribution {distribution!r} (normal|uniform|endpoint)")


@dataclass
class Criterion:
    """One acceptance criterion for a tolerancing yield — a named metric + pass/fail limit.

    ``metric``  : "rms_waves" | "rms_spot" | "divergence" | "boresight". (For an afocal system
                  ``rms_spot`` is the **angular** RMS spot [mrad]; ``divergence`` is the output
                  collimation error [mrad].)
    ``limit``   : the threshold a build must meet (``<=`` limit to pass).
    ``mode``    : "absolute" (value ≤ limit) or "delta" (value − nominal ≤ limit, a degradation budget).
    ``field``   : "worst" (across all fields) or a field index.
    A list of these is a *spec sheet*; see :meth:`MonteCarloResult.yield_against`.
    """
    name: str
    metric: str
    limit: float
    mode: str = "absolute"
    field: object = "worst"


@dataclass
class MonteCarloResult:
    """N-trial Monte-Carlo yield. The three criterion arrays are **(n_trials, n_fields)** —
    per field — so you can view the worst field (default) or a specific one."""
    nominal: list                       # per-field (rms_waves, spot, divergence, x, y)
    rms_waves: np.ndarray               # (n_trials, n_fields)
    rms_spot_um: np.ndarray             # [µm], or [mrad] angular spot when afocal
    divergence: np.ndarray              # [mrad] output divergence
    boresight_um: np.ndarray
    n_trials: int
    distribution: str
    tolerances: dict
    compensate: object = None           # None, "focus", a handle, or a list of handles
    compensator: Optional[np.ndarray] = None   # (n_trials,) back-focus shift [mm] (back-compat)
    fab_tolerances: Optional[dict] = None      # fabrication tolerances used (None if alignment-only)
    afocal: bool = False                       # spot/criteria angular (mrad) when afocal
    comp_handles: Optional[list] = None        # compensator handles used (incl. 'focus')
    comp_travel: Optional[dict] = None         # {handle: (n_trials,) per-trial adjustment [mm]}

    def compensator_travel(self, handle=None):
        """Per-compensator travel across trials [mm] — ``min``/``max``/``rms``/``p98_abs``
        (98th-pct of |adjustment|, the practical required range). Pass a ``handle`` for one
        compensator, or ``None`` for ``{handle: stats}`` over all. ``None`` if no compensators were
        used. A large travel means the adjustment, though it improves yield, may be mechanically
        impractical."""
        if not self.comp_travel:
            return None

        def stats(c):
            c = np.asarray(c, float)
            return dict(min=float(c.min()), max=float(c.max()),
                        rms=float(np.sqrt(np.mean(c ** 2))),
                        p98_abs=float(np.percentile(np.abs(c), 98)))
        if handle is not None:
            return stats(self.comp_travel[handle])
        return {h: stats(v) for h, v in self.comp_travel.items()}

    def focus_travel(self):
        """Back-focus compensator travel across trials [mm] — ``min``, ``max``, ``rms`` and
        ``p98_abs`` (98th-pct of |shift|, the practical required range). Only meaningful when
        the run used ``compensate="focus"``; returns ``None`` otherwise. A large travel means
        the focus compensator, though it improves yield, may be mechanically impractical."""
        if self.compensator is None or len(self.compensator) == 0:
            return None
        c = np.asarray(self.compensator, float)
        return dict(min=float(c.min()), max=float(c.max()),
                    rms=float(np.sqrt(np.mean(c ** 2))),
                    p98_abs=float(np.percentile(np.abs(c), 98)))

    def _arr2d(self, criterion):
        return {"rms_waves": self.rms_waves, "rms_spot": self.rms_spot_um,
                "divergence": self.divergence, "boresight": self.boresight_um}[criterion]

    def _nominal_of(self, criterion):
        idx = {"rms_waves": 0, "rms_spot": 1, "divergence": 2}.get(criterion)
        if idx is None:
            return np.zeros(len(self.nominal))      # boresight nominal is 0 (shift from nominal)
        return np.array([n[idx] for n in self.nominal])

    def _metric(self, criterion, field="worst", mode="absolute"):
        """Per-trial (n_trials,) values: absolute, or delta = value - nominal (degradation),
        reduced over fields (worst) or at one field."""
        a = self._arr2d(criterion)
        if mode == "delta":
            a = a - self._nominal_of(criterion)[None, :]
        elif mode != "absolute":
            raise ValueError(f"mode must be 'absolute' or 'delta', got {mode!r}")
        return _reduce(a, field)

    def summary(self, criterion="rms_waves", field="worst", mode="absolute"):
        """Distribution stats (mean, std, 50/90/98th percentiles, worst) for a criterion."""
        m = self._metric(criterion, field, mode)
        return dict(mean=float(m.mean()), std=float(m.std()),
                    p50=float(np.percentile(m, 50)), p90=float(np.percentile(m, 90)),
                    p98=float(np.percentile(m, 98)), worst=float(m.max()))

    def yield_fraction(self, criterion, spec, field="worst", mode="absolute"):
        """Fraction of trials meeting the spec. mode='absolute': value <= spec;
        mode='delta': value <= nominal + spec (a degradation budget)."""
        return float((self._metric(criterion, field, mode) <= spec).mean())

    def yield_against(self, criteria):
        """Yield against a **spec sheet** (a :class:`Criterion` or a list of them).

        Returns ``{"per_criterion": {name: yield}, "combined": yield}`` where each per-criterion
        yield is the fraction of trials meeting *that* criterion, and **combined** is the fraction
        meeting **all** of them at once (per-trial AND — it accounts for correlations, so it is
        *not* the product of the individual yields). A build "passes" only if it meets every spec."""
        if isinstance(criteria, Criterion):
            criteria = [criteria]
        masks = {}
        for c in criteria:
            m = self._metric(c.metric, c.field, c.mode)
            masks[c.name] = (m <= c.limit)
        per = {name: float(mask.mean()) for name, mask in masks.items()}
        combined = (float(np.all(np.stack(list(masks.values())), axis=0).mean())
                    if masks else 1.0)
        return {"per_criterion": per, "combined": combined}

    def report(self, criteria):
        """Print (and return) a yield table for a spec sheet — per-criterion + combined."""
        if isinstance(criteria, Criterion):
            criteria = [criteria]
        y = self.yield_against(criteria)
        comp_note = (", +comp[%s]" % ",".join(self.comp_handles)) if self.comp_handles else ""
        L = ["Tolerancing yield (%d trials%s):" % (self.n_trials, comp_note)]
        for c in criteria:
            fld = "worst" if c.field == "worst" else f"f{c.field}"
            L.append("  %-14s %-10s %-8s limit=%-8g [%s]  yield %5.1f%%"
                     % (c.name, c.metric, c.mode, c.limit, fld, 100 * y["per_criterion"][c.name]))
        L.append("  %-14s %s  COMBINED (pass all)      yield %5.1f%%"
                 % ("", " " * 28, 100 * y["combined"]))
        txt = "\n".join(L)
        print(txt)
        return txt

    def histogram(self, criterion="rms_waves", spec=None, field="worst", mode="absolute", ax=None):
        import matplotlib.pyplot as plt
        m = self._metric(criterion, field, mode)
        if ax is None:
            _, ax = plt.subplots(figsize=(6, 3.6))
        ax.hist(m, bins=30, color="#1f77b4", alpha=0.85)
        if spec is not None:
            y = self.yield_fraction(criterion, spec, field, mode)
            ax.axvline(spec, color="#d62728", ls="--", label=f"spec={spec:g} ({mode})  yield {y*100:.0f}%")
            ax.legend()
        lab = criterion + ("  (Δ from nominal)" if mode == "delta" else "")
        ax.set_xlabel(lab)
        ax.set_ylabel("trials")
        ax.set_title(f"Monte-Carlo — {self.n_trials} trials, {self.distribution}, "
                     f"{'worst field' if field=='worst' else f'field {field}'}")
        return ax

    def __repr__(self):
        s = self.summary("rms_waves")
        comp = ""
        if self.comp_handles:
            comp = "; +comp[" + ",".join(self.comp_handles) + "]"
        return (f"MonteCarloResult({self.n_trials} trials, {self.distribution}{comp}; worst-field "
                f"rms_waves mean={s['mean']:.3f} p90={s['p90']:.3f} worst={s['worst']:.3f})")


def montecarlo(system, elements=None, tolerances: Optional[dict] = None, n_trials: int = 200,
               distribution: str = "normal", n_rays: int = 1500, seed=None,
               focus: Optional[str] = "rms_spot", compensate=None,
               comp_bounds: Optional[dict] = None, comp_rays: int = 200,
               fab_tolerances: Optional[dict] = None, spec=None, print_spec=None):
    """Monte-Carlo tolerancing: sample **all** DOFs jointly from their tolerances, build/trace
    `n_trials` perturbed systems, and collect **per-field** criteria.

    Alignment DOFs are sampled per element in ``elements`` (list of ``(first, last)`` ranges);
    fabrication DOFs (radius/thickness/index) of every applicable surface are sampled jointly if
    the tolerance set includes them. Tolerances come from ``spec`` (a :class:`ToleranceSpec`), the
    legacy uniform dicts ``tolerances`` / ``fab_tolerances``, or the built-ins via ``spec="default"``
    (printed unless ``print_spec=False``). All criteria are evaluated at **one fixed detector plane**
    (``focus`` Quick-Focuses it, or ``None`` uses the current plane).

    **Compensators** (``compensate=``): the DOFs you are allowed to adjust at assembly to recover
    performance — each perturbed trial re-optimizes them (against ``comp_crit`` = the ``focus``
    criterion) before scoring, Zemax-style. Accepts ``"focus"`` (back-focus refocus — the detector
    plane), a parameter handle like ``'s3.thickness'`` (an air-gap shim / element despace), or a
    **list** mixing them (``['s3.thickness', 'focus']``). ``comp_bounds={handle: (lo, hi)}`` sets
    mechanical travel limits; ``comp_rays`` (default 200) is the coarse ray count for the compensator
    search (scoring still uses ``n_rays``). Per-compensator travel is recorded — see
    :meth:`MonteCarloResult.compensator_travel` (and :meth:`focus_travel` for the back-focus case).
    Returns a :class:`MonteCarloResult` — use ``.summary`` / ``.yield_fraction`` / ``.histogram``
    with ``field=`` ("worst" or an index) and ``mode=`` ("absolute" or "delta").
    """
    handles = _parse_compensators(compensate)
    comp_bounds = comp_bounds or {}
    elements = elements or []
    spec = _coerce_spec(spec, tolerances, fab_tolerances)
    if print_spec or (print_spec is None and spec.from_defaults):
        spec.describe(system)
    fab_on = spec.has_fab()
    comp_crit = focus or "rms_spot"                    # criterion the compensator refocuses on
    rng = np.random.default_rng(seed)
    base, z_det = _focused_base(system, focus)
    nominal = _per_field(base, n_rays, z_det)
    nom_x = np.array([n[3] for n in nominal])
    nom_y = np.array([n[4] for n in nominal])
    RW, RS, DV, BS = [], [], [], []
    COMP_T = {h: [] for h in handles}                   # per-compensator travel across trials
    for _ in range(n_trials):
        s = copy.deepcopy(base)
        for (f, l) in elements:                         # alignment perturbations (per element)
            s.tilt_decenter(f, l,
                            dx=_sample(rng, spec.align("dx", f, l), distribution),
                            dy=_sample(rng, spec.align("dy", f, l), distribution),
                            dz=_sample(rng, spec.align("dz", f, l), distribution),
                            tilt=(_sample(rng, spec.align("tx", f, l), distribution),
                                  _sample(rng, spec.align("ty", f, l), distribution), 0.0))
        if fab_on:                                      # fabrication perturbations (per surface)
            for dof in _FAB_DOFS:
                for i in _fab_surfaces(s, dof):
                    tv = spec.fab(dof, i + 1, s.surfaces[i].radius)
                    _apply_fab(s, i, dof, _sample(rng, tv, distribution))
        if handles:                                     # re-optimize the compensators (Zemax-style)
            z_eval, travel = _compensate(s, handles, comp_bounds, comp_crit, z_det, comp_rays)
            for h in handles:
                COMP_T[h].append(travel.get(h, 0.0))
        else:
            z_eval = z_det
        pert = _per_field(s, n_rays, z_eval)
        RW.append([p[0] for p in pert])
        RS.append([p[1] for p in pert])
        DV.append([p[2] for p in pert])
        BS.append([float(np.hypot(p[3] - nx, p[4] - ny) * 1e3)
                   for p, nx, ny in zip(pert, nom_x, nom_y)])
    comp_travel = {h: np.array(v, float) for h, v in COMP_T.items()} if handles else None
    comp_arr = comp_travel.get("focus") if comp_travel else None   # back-compat focus-shift array
    fab_summary = ({"radius": spec.radius, "radius_pct": spec.radius_pct,
                    "thickness": spec.thickness, "index": spec.index} if fab_on else None)
    return MonteCarloResult(nominal, np.array(RW), np.array(RS), np.array(DV), np.array(BS),
                            n_trials, distribution, _spec_summary(spec), compensate, comp_arr, fab_summary,
                            bool(getattr(system, "afocal", False)),
                            comp_handles=(handles or None), comp_travel=comp_travel)


# ───────────────────────── inverse sensitivity ─────────────────────────

def _agg_criterion(perfield, nominal, criterion, field, mode):
    """Aggregate a per-field trace to one scalar for a criterion + field, in absolute or delta mode."""
    if criterion == "boresight":
        vals = [float(np.hypot(p[3] - n[3], p[4] - n[4]) * 1e3) for p, n in zip(perfield, nominal)]
    elif criterion in ("rms_waves", "rms_spot", "divergence"):
        idx = {"rms_waves": 0, "rms_spot": 1, "divergence": 2}[criterion]
        vals = [float(p[idx]) for p in perfield]
        if mode == "delta":
            vals = [v - float(n[idx]) for v, n in zip(vals, nominal)]
    else:
        raise ValueError("criterion must be 'rms_waves', 'rms_spot', 'divergence' or 'boresight'")
    vals = np.asarray(vals, float)
    return float(vals.max()) if field == "worst" else float(vals[int(field)])


def _find_tol(g, limit, nom_abs, ref):
    """Root-find the perturbation magnitude at which ``g(v)`` (worst of ±v) reaches ``limit``.
    Returns (allowed_tol, unconstrained). ``nom_abs`` is the nominal value for absolute mode."""
    from scipy.optimize import brentq
    f0 = (nom_abs if nom_abs is not None else 0.0) - limit
    if f0 >= 0:
        return 0.0, False                                  # already at/over the limit with zero error
    hi = ref if (ref and ref > 0) else 1.0
    for _ in range(40):
        if g(hi) - limit > 0:
            return float(brentq(lambda v: g(v) - limit, 0.0, hi)), False
        hi *= 2.0
    return float(hi), True                                  # never reaches the limit → unconstrained


@dataclass
class InverseSensitivityRow:
    element: tuple
    dof: str
    allowed_tol: float
    unconstrained: bool = False


@dataclass
class InverseSensitivityResult:
    """Loosest tolerance each DOF can carry before it alone drives ``criterion`` to ``limit``."""
    criterion: str
    limit: float
    mode: str
    field: object
    rows: list

    def sorted_by_tightest(self):
        """Constrained DOFs first (tightest allowed tolerance first); unconstrained last."""
        return sorted(self.rows, key=lambda r: (r.unconstrained, r.allowed_tol))

    def __repr__(self):
        head = ("worst field" if self.field == "worst" else f"field {self.field}")
        word = "change" if self.mode == "delta" else "max"
        L = [f"InverseSensitivity — {self.criterion} {word}={self.limit:g} ({head}); allowed tolerance per DOF:"]
        for r in self.sorted_by_tightest():
            if r.unconstrained:
                L.append("  %-9s %-9s  (unconstrained)" % (str(r.element), r.dof))
            else:
                L.append("  %-9s %-9s  %.4g" % (str(r.element), r.dof, r.allowed_tol))
        return "\n".join(L)

    def report(self):
        print(repr(self))
        return repr(self)


def inverse_sensitivity(system, elements=None, criterion="rms_waves", limit=0.05, mode="delta",
                        field="worst", spec=None, tolerances=None, fab_tolerances=None,
                        focus: Optional[str] = "rms_spot", n_rays: int = 1200):
    """Inverse sensitivity / tolerance allocation: for each **alignment** DOF (per element) and each
    **fabrication** DOF (per surface), root-find the **loosest tolerance** at which that DOF *alone*
    drives ``criterion`` to ``limit`` — the tolerance budget. ``mode="delta"`` = allowed *change*
    (degradation budget); ``mode="absolute"`` = a max *value*. Criterion/field as elsewhere
    (rms_waves/rms_spot/boresight, worst or an index), on the single fixed image plane. A DOF whose
    criterion never reaches the limit is reported **unconstrained**. Returns an
    :class:`InverseSensitivityResult`. (Compute-heavy: a bracketed root-find, several traces per DOF.)"""
    if mode not in ("delta", "absolute"):
        raise ValueError("mode must be 'delta' or 'absolute'")
    elements = elements or []
    spec = _coerce_spec(spec, tolerances, fab_tolerances)
    base, z_det = _focused_base(system, focus)
    nominal = _per_field(base, n_rays, z_det)
    nom_abs = _agg_criterion(nominal, nominal, criterion, field, "absolute")
    nom_arg = nom_abs if mode == "absolute" else None

    def make_g(perturb):
        def g(v):
            worst = 0.0
            for sgn in (+1, -1):
                s = copy.deepcopy(base)
                perturb(s, sgn * v)
                worst = max(worst, _agg_criterion(_per_field(s, n_rays, z_det),
                                                  nominal, criterion, field, mode))
            return worst
        return g

    rows = []
    for (f, l) in elements:                                # alignment DOFs
        for dof in _DOFS:
            g = make_g(lambda s, v, f=f, l=l, dof=dof: _apply(s, f, l, dof, v))
            tol, unc = _find_tol(g, limit, nom_arg, spec.align(dof, f, l))
            rows.append(InverseSensitivityRow((f, l), dof, tol, unc))
    if spec.has_fab():                                     # fabrication DOFs (per surface)
        for dof in _FAB_DOFS:
            for i in _fab_surfaces(base, dof):
                g = make_g(lambda s, v, i=i, dof=dof: _apply_fab(s, i, dof, v))
                tol, unc = _find_tol(g, limit, nom_arg, spec.fab(dof, i + 1, base.surfaces[i].radius))
                rows.append(InverseSensitivityRow((i + 1, i + 1), dof, tol, unc))
    return InverseSensitivityResult(criterion, limit, mode, field, rows)
