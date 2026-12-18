"""The optical system — an ordered stack of surfaces + a wavelength.

v0.2 adds the off-axis *input model*: an aperture **stop**, a list of **fields**,
and an **object distance** that sets whether fields are angles or heights.
"""
from __future__ import annotations
import math
from typing import List, Optional, Tuple
from .surface import Surface


class System:
    """A sequential optical system (object -> surfaces -> image).

    Build it like a lens-data editor with ``.add(...)``; the ``thickness`` and
    ``glass`` on a surface describe the space *after* it. Surfaces are referenced
    1-indexed as ``'s1'``, ``'s2'``, ... (e.g. ``'s1.radius'`` in ``optimize``).

    Off-axis inputs (v0.2):
      * ``stop`` — the 1-indexed aperture-stop surface (single source of truth).
      * ``object_distance`` — ``inf`` (default) → fields are **angles [deg]**; a
        finite value → fields are **heights [mm]**.
      * fields — declared with ``add_field`` / ``set_fields`` as 2-D ``(x, y)``
        points (scalar ``add_field(5)`` means ``(0, 5)``); default is one on-axis
        field ``(0, 0)`` when none are declared.

    Polychromatic (v0.2):
      * ``wavelength_nm`` may be a scalar (one wavelength) **or** a list (several).
        A one-wavelength system behaves exactly as before; declaring more makes it
        polychromatic. Each wavelength has a **weight** (relative spectral power,
        used only when *combining* colours) and one is the **primary** — the
        reference wavelength that governs the shared image plane, first-order
        numbers, OPD normalization, and the diffraction scale.
      * Manage with ``set_wavelengths`` / ``add_wavelength`` / ``set_primary``.
        ``wavelength_nm`` reads back the primary wavelength (a scalar), so all
        single-wavelength code is unchanged.
    """

    def __init__(self, wavelength_nm,
                 object_distance: float = float("inf"),
                 field_type: Optional[str] = None,
                 weights=None, afocal: bool = False):
        if isinstance(wavelength_nm, (list, tuple)):
            self._wavelengths: List[float] = [float(x) for x in wavelength_nm]
        else:
            self._wavelengths = [float(wavelength_nm)]
        if weights is None:
            self._weights: List[float] = [1.0] * len(self._wavelengths)
        else:
            self._weights = [float(w) for w in weights]
            if len(self._weights) != len(self._wavelengths):
                raise ValueError("weights must match the number of wavelengths")
        self._primary: int = 0
        self.surfaces: List[Surface] = []
        self.perturbations: list = []                   # element tilt/decenter (tolerancing)
        self.stop: Optional[int] = None                 # 1-indexed; None → resolved default
        self.object_distance: float = float(object_distance)
        # afocal image-space mode (Zemax-style): output is a collimated beam, so image-space
        # metrics are angular — the "spot" is the RMS ray-angle spread [mrad] and the wavefront
        # is referenced to a plane wave (not a focus). Set explicitly; never auto-detected.
        self.afocal: bool = bool(afocal)
        self._fields: List[Tuple[float, float]] = []    # empty → default on-axis (0,0)
        self.max_field: Optional[float] = None          # override for normalization

        if not math.isinf(self.object_distance) and self.object_distance <= 0:
            raise ValueError("object_distance must be positive (finite) or float('inf')")
        if field_type is not None:
            if field_type not in ("angle", "height"):
                raise ValueError("field_type must be 'angle', 'height', or None")
            wants_inf = field_type == "angle"
            if wants_inf != math.isinf(self.object_distance):
                raise ValueError(
                    f"field_type={field_type!r} is inconsistent with object_distance="
                    f"{self.object_distance} (angle requires infinity, height requires finite)")

    # --- building ---------------------------------------------------------
    def add(self, radius, thickness, glass="air", semi_dia=0.0,
            conic=0.0, asph=None, kind="sphere", name="", stop=False, metal="", coating=None,
            jones=None) -> "System":
        """Append a surface. Returns self so calls can be chained.

        Pass ``stop=True`` to mark this surface as the aperture stop (sets the
        single ``System.stop`` index; last one wins). ``metal`` (for a
        ``glass="mirror"`` surface) names a metal in ``coatings.METALS`` to give
        real reflectance + phase; the default ``""`` is an ideal 100% mirror.
        ``coating`` is an optional :class:`~optray.coatings.Coating` (thin-film stack) on a
        refracting surface (v0.4 tier 2); ``None`` = bare Fresnel.
        """
        self.surfaces.append(
            Surface(radius, thickness, glass, semi_dia, conic, asph or [], kind, name,
                    metal=metal, coating=coating, jones=jones)
        )
        if stop:
            self.stop = len(self.surfaces)              # this surface's 1-index
        return self

    def s(self, i: int) -> Surface:
        """1-indexed surface access: ``s(1)`` is the first surface."""
        return self.surfaces[i - 1]

    # --- aperture stop ----------------------------------------------------
    def set_stop(self, i: int) -> "System":
        """Designate surface ``i`` (1-indexed) as the aperture stop. Returns self."""
        self.stop = int(i)
        return self

    def _resolved_stop(self) -> int:
        """The effective stop index: the set stop, else the first apertured surface."""
        if self.stop is not None:
            return self.stop
        for i, s in enumerate(self.surfaces, 1):
            if s.semi_dia > 0:
                return i
        return 1

    @property
    def stop_surface(self) -> Surface:
        """The aperture-stop :class:`Surface` (resolved default if unset)."""
        return self.s(self._resolved_stop())

    # --- fields -----------------------------------------------------------
    @property
    def object_at_infinity(self) -> bool:
        """True when the object is at infinity (fields are angles)."""
        return math.isinf(self.object_distance)

    @property
    def field_mode(self) -> str:
        """'angle' (object at infinity → deg) or 'height' (finite object → mm)."""
        return "angle" if self.object_at_infinity else "height"

    @property
    def fields(self) -> List[Tuple[float, float]]:
        """The list of field points [(x, y), ...]; one on-axis (0,0) if none set."""
        return list(self._fields) if self._fields else [(0.0, 0.0)]

    def add_field(self, x_or_y: float, y: Optional[float] = None) -> "System":
        """Add a field point. ``add_field(5)`` → (0, 5); ``add_field(2, 5)`` → (2, 5)."""
        if y is None:
            fx, fy = 0.0, float(x_or_y)
        else:
            fx, fy = float(x_or_y), float(y)
        self._fields.append((fx, fy))
        return self

    def set_fields(self, fields) -> "System":
        """Replace all fields. Items may be scalars (y-only) or (x, y) pairs."""
        self._fields = []
        for f in fields:
            if isinstance(f, (int, float)):
                self.add_field(f)
            else:
                self.add_field(f[0], f[1])
        return self

    def field_max(self) -> float:
        """Reference field magnitude for normalization (``max_field`` or the largest field)."""
        if self.max_field is not None:
            return float(self.max_field)
        m = max((math.hypot(fx, fy) for fx, fy in self.fields), default=0.0)
        return m if m > 0 else 1.0                       # avoid /0 when all on-axis

    @property
    def normalized_fields(self) -> List[Tuple[float, float]]:
        """Fields as fractions (Hx, Hy) of :meth:`field_max` (Zemax-style)."""
        m = self.field_max()
        return [(fx / m, fy / m) for fx, fy in self.fields]

    # --- wavelengths ------------------------------------------------------
    @property
    def wavelength_nm(self) -> float:
        """The primary (reference) wavelength [nm] — a scalar, even when polychromatic."""
        return self._wavelengths[self._primary]

    @wavelength_nm.setter
    def wavelength_nm(self, value: float) -> None:
        self._wavelengths[self._primary] = float(value)

    @property
    def wavelengths(self) -> List[float]:
        """All wavelengths [nm] (length 1 for a monochromatic system)."""
        return list(self._wavelengths)

    @property
    def weights(self) -> List[float]:
        """Per-wavelength relative weights (used only when combining colours)."""
        return list(self._weights)

    @property
    def primary(self) -> int:
        """Index (0-based) of the primary/reference wavelength in :attr:`wavelengths`."""
        return self._primary

    @property
    def is_polychromatic(self) -> bool:
        """True when more than one wavelength is declared."""
        return len(self._wavelengths) > 1

    def set_wavelengths(self, wavelengths, weights=None, primary: int = 0) -> "System":
        """Replace all wavelengths [nm]. ``weights`` defaults to equal; ``primary``
        is the 0-based index of the reference wavelength."""
        self._wavelengths = [float(x) for x in wavelengths]
        if weights is None:
            self._weights = [1.0] * len(self._wavelengths)
        else:
            self._weights = [float(w) for w in weights]
            if len(self._weights) != len(self._wavelengths):
                raise ValueError("weights must match the number of wavelengths")
        return self.set_primary(primary)

    def add_wavelength(self, nm: float, weight: float = 1.0) -> "System":
        """Append one wavelength [nm] with an optional relative ``weight``."""
        self._wavelengths.append(float(nm))
        self._weights.append(float(weight))
        return self

    def set_primary(self, i: int) -> "System":
        """Designate wavelength ``i`` (0-based index into :attr:`wavelengths`) as primary."""
        if not 0 <= int(i) < len(self._wavelengths):
            raise ValueError(f"primary index {i} out of range for {len(self._wavelengths)} wavelengths")
        self._primary = int(i)
        return self

    # --- trace / optimize -------------------------------------------------
    def trace(self, source):
        """Trace ``source`` through the system → :class:`~optray.trace.TraceResult`."""
        from .trace import trace
        return trace(self, source)

    def optimize(self, vary, minimize: str = "rms_wavefront", **kw):
        """Vary the named parameters to minimize a metric (see optray.optimize)."""
        from .optimize import optimize
        return optimize(self, vary, minimize, **kw)

    def optimize_dls(self, vary, operands=None, source=None, **kw):
        """Damped-least-squares (Levenberg–Marquardt) optimization over a multi-operand,
        plane-aware merit (v0.5; see optray.dls / optray.merit). Pass ``operands=`` (a list of
        :class:`~optray.merit.Operand`) for full control or ``targets={...}`` for the friendly
        form; pass ``source=`` when any ray operand is present."""
        from .dls import optimize_dls
        return optimize_dls(self, vary, operands, source=source, **kw)

    def ghosts(self, source, order: int = 2, surfaces=None):
        """Double-bounce **ghost** (reflection-path stray light) analysis → :class:`~optray.ghosts.GhostResult`
        (v0.5). ``source`` is a whole-beam ``Collimated``/``PointSource``; ``surfaces`` (1-indexed) restricts
        the reflecting surfaces (``None`` → all refracting). See optray.ghosts."""
        from .ghosts import ghosts
        return ghosts(self, source, order=order, surfaces=surfaces)

    # --- paraxial readouts (y-nu marginal-ray trace, object at infinity) ---
    def paraxial(self):
        """First-order properties (see optray.paraxial.Paraxial)."""
        from .paraxial import paraxial
        return paraxial(self)

    def abcd(self, wl=None, first: int = 1, last=None):
        """System ABCD ray-transfer matrix (textbook (y, u) convention), per wavelength — from
        just before surface ``first`` to just after surface ``last`` (1-indexed; default whole
        system), excluding the gap after ``last``. For object & image in air, EFL = −1/C and this
        is the matrix Gaussian-beam ``q`` propagation uses. See optray.paraxial.abcd."""
        from .paraxial import abcd
        return abcd(self, wl=wl, first=first, last=last)

    def entrance_pupil(self):
        """Entrance pupil (image of the stop in object space); see optray.paraxial."""
        from .paraxial import entrance_pupil
        return entrance_pupil(self)

    def exit_pupil(self):
        """Exit pupil (image of the stop in image space); see optray.paraxial."""
        from .paraxial import exit_pupil
        return exit_pupil(self)

    def magnification(self):
        """Paraxial transverse magnification (finite object; 0 for object at infinity)."""
        from .paraxial import magnification
        return magnification(self)

    def object_na(self):
        """Object-space NA set by the aperture stop (0 for object at infinity)."""
        from .paraxial import object_na
        return object_na(self)

    def epd(self) -> float:
        """Entrance-pupil diameter [mm] — the aperture readout for an object at infinity
        (the sibling of :meth:`object_na`, which is the finite-object readout)."""
        return 2.0 * self.entrance_pupil().radius

    @property
    def efl(self) -> float:
        """Effective focal length [mm] (first-order, object at infinity)."""
        return self.paraxial().efl

    @property
    def bfd(self) -> float:
        """Back focal distance [mm]: last surface vertex to the rear focal point."""
        return self.paraxial().bfd

    def image_distance(self) -> float:
        """Signed paraxial image distance from the last vertex [mm]: **positive = real**
        (behind), **negative = virtual** (in front, e.g. a magnifier/eyepiece). Generalises
        :attr:`bfd` to any object distance; see optray.paraxial.image_distance."""
        from .paraxial import image_distance
        return image_distance(self)

    @property
    def image_plane_z(self) -> float:
        """Absolute z of the image plane (the detector) [mm] — the signed cumulative of the surface
        thicknesses, where a mirror flips the propagation sign (so post-mirror thicknesses count
        backward). This is the single plane analyses evaluate at; place it with :meth:`focus`."""
        z, pdir = 0.0, 1.0
        for s in self.surfaces:
            if s.is_mirror:
                pdir = -pdir
            z += pdir * s.thickness
        return float(z)

    def focus(self, criterion: str = "rms_spot", n_rays: int = 1500, margin=None):
        """Quick-Focus — set the last surface's thickness so the **image plane** sits at the
        field-averaged best focus (like Zemax's Quick Focus).

        Paraxial-seeded (``image_distance()`` — computed from the lens, not the current
        thickness) then **real-ray refined** by minimizing the field-weighted-RMS of
        ``criterion`` (``"rms_spot"`` default, or ``"rms_waves"``) over all fields. Robust
        regardless of the starting thickness. Mutates the last thickness; returns ``self``.
        """
        import numpy as np
        from scipy.optimize import minimize_scalar
        from .sources import Pupil
        if self.afocal:                                          # afocal: no finite focus to set
            return self
        if criterion not in ("rms_spot", "rms_waves"):
            raise ValueError("criterion must be 'rms_spot' or 'rms_waves'")
        res = self.trace(Pupil(n_rays=n_rays))
        rs = [(r.primary if hasattr(r, "primary") else r) for r in [res[i] for i in range(len(res))]]
        last_vertex = rs[0].zvals[-1]
        z0 = last_vertex + self.image_distance()                 # paraxial seed (from the lens)
        if margin is None:
            margin = max(5.0, 0.15 * abs(self.image_distance()))

        def merit(z):
            if criterion == "rms_spot":
                vals = [r._spot_rms_at(z)[0] * 1e3 for r in rs]
            else:
                vals = [r.rms_waves_at(z) for r in rs]
            return float(np.sqrt(np.mean(np.square(vals))))       # field-weighted (equal) RMS

        zbest = float(minimize_scalar(merit, bounds=(z0 - margin, z0 + margin),
                                      method="bounded").x)
        pdir = 1.0                                                # last gap's propagation sign
        for s in self.surfaces:
            if s.is_mirror:
                pdir = -pdir
        self.surfaces[-1].thickness = (zbest - last_vertex) / pdir
        return self

    @property
    def fnumber(self) -> float:
        """Focal ratio (f/#) = |EFL| / entrance-pupil diameter (object at infinity). Always
        positive (the magnitude), so it is meaningful for reflective systems where EFL is signed."""
        return abs(self.efl) / self.epd()

    def lagrange_invariant(self) -> float:
        """Paraxial Smith–Helmholtz / optical (Lagrange) invariant at the max field —
        the étendue linking aperture and field; see optray.paraxial.lagrange_invariant."""
        from .paraxial import lagrange_invariant
        return lagrange_invariant(self)

    def tilt_decenter(self, first, last, dx=0.0, dy=0.0, dz=0.0, tilt=(0.0, 0.0, 0.0)):
        """Tilt/decenter an element (surfaces ``first..last``, 1-indexed inclusive) as a
        rigid body about its first-surface vertex, returning to the nominal axis afterward
        (the "decenter-and-return" mode used for tolerancing).

        ``dx, dy, dz`` in mm; ``tilt=(tx, ty, tz)`` in **degrees** (applied X→Y→Z).
        Returns an :class:`~optray.coordbreak.ElementPerturbation` handle you can update
        in place (``.set(tx=…)``) and re-trace — the basis of sensitivity / Monte-Carlo
        tolerancing. Downstream surfaces are unaffected.

        Calling this again on the **same element** (same ``first, last``) **merges** — the
        element accumulates *both* perturbations (e.g. a tilt then a decenter give an element
        that is both tilted and decentered). Use :meth:`clear_perturbations` to reset.
        """
        from .coordbreak import ElementPerturbation
        tx, ty, tz = tilt
        first, last = int(first), int(last)
        for p in self.perturbations:                    # merge onto the same element
            if p.first == first and p.last == last:
                p.set(dx=p.dx + dx, dy=p.dy + dy, dz=p.dz + dz,
                      tx=p.tx + tx, ty=p.ty + ty, tz=p.tz + tz)
                return p
        p = ElementPerturbation(first, last, dx, dy, dz, tx, ty, tz)
        self.perturbations.append(p)
        return p

    def clear_perturbations(self):
        """Remove all element tilt/decenter perturbations, returning the system to nominal
        alignment (the surface prescription is untouched). Returns ``self`` so you can reuse
        the same lens object for a fresh perturbation experiment."""
        self.perturbations.clear()
        return self

    def clear_surfaces(self):
        """Remove **all surfaces** (plus the stop and any tilt/decenter perturbations, which
        reference surface indices), so you can rebuild a brand-new lens on the *same* System
        object via :meth:`add`. The environment set on the constructor — wavelength, object
        distance, field_type — and the fields are **kept**; reassign ``ot.System(...)`` if you
        want to change those too. Returns ``self`` so calls can be chained."""
        self.surfaces.clear()
        self.stop = None
        self.perturbations.clear()
        return self

    def sensitivity(self, elements=None, tolerances=None, n_rays=2000, focus="rms_spot",
                    compensate=None, comp_bounds=None, comp_rays=200,
                    fab_tolerances=None, spec=None, print_spec=None):
        """Sensitivity table: perturb each element **alignment** DOF and each surface's
        **fabrication** DOF (radius/thickness/index) to ±tolerance, recording the worst-across-field
        change in RMS wavefront / RMS spot / boresight, all at **one fixed detector plane**
        (``focus`` Quick-Focuses it; ``None`` uses the current plane). Tolerances come from ``spec``
        (a :class:`~optray.tolerance.ToleranceSpec` — per-surface/element/DOF), the legacy uniform
        dicts ``tolerances``/``fab_tolerances``, or ``spec="default"`` (the built-in set, printed).
        ``compensate=`` re-optimizes a compensator per perturbed case — ``"focus"`` (back-focus),
        a handle like ``'s3.thickness'`` (air-gap shim), or a list; ``comp_bounds={handle:(lo,hi)}``,
        ``comp_rays`` = coarse rays for the search. See optray.tolerance."""
        from .tolerance import sensitivity
        return sensitivity(self, elements, tolerances=tolerances, n_rays=n_rays,
                           focus=focus, compensate=compensate, comp_bounds=comp_bounds,
                           comp_rays=comp_rays, fab_tolerances=fab_tolerances,
                           spec=spec, print_spec=print_spec)

    def montecarlo(self, elements=None, tolerances=None, n_trials=200, distribution="normal",
                   n_rays=1500, seed=None, focus="rms_spot", compensate=None,
                   comp_bounds=None, comp_rays=200, fab_tolerances=None,
                   spec=None, print_spec=None):
        """Monte-Carlo tolerancing: sample all **alignment** DOFs (from ``elements``) and all
        applicable **fabrication** DOFs jointly; build/trace `n_trials` perturbed systems and collect
        worst-field criteria at **one fixed detector plane**. Tolerances come from ``spec`` (a
        :class:`~optray.tolerance.ToleranceSpec`), the legacy uniform dicts, or ``spec="default"``.
        ``compensate=`` adds per-trial compensators — ``"focus"`` (back-focus refocus), a parameter
        handle like ``'s3.thickness'`` (air-gap shim / element despace), or a list mixing them;
        ``comp_bounds={handle:(lo,hi)}`` limits travel, ``comp_rays`` is the coarse search ray count.
        Check ``result.compensator_travel()`` (or ``focus_travel()``) for the required range. Returns
        a MonteCarloResult. See optray.tolerance.montecarlo."""
        from .tolerance import montecarlo
        return montecarlo(self, elements, tolerances=tolerances, n_trials=n_trials,
                          distribution=distribution, n_rays=n_rays, seed=seed,
                          focus=focus, compensate=compensate, comp_bounds=comp_bounds,
                          comp_rays=comp_rays, fab_tolerances=fab_tolerances,
                          spec=spec, print_spec=print_spec)

    def inverse_sensitivity(self, elements=None, criterion="rms_waves", limit=0.05, mode="delta",
                            field="worst", spec=None, tolerances=None, fab_tolerances=None,
                            focus="rms_spot", n_rays=1200):
        """Inverse sensitivity / tolerance allocation: for each alignment DOF (per element) and
        fabrication DOF (per surface), root-find the **loosest tolerance** at which that DOF alone
        drives `criterion` to `limit` (``mode="delta"`` = allowed change, ``"absolute"`` = max value),
        evaluated at the single fixed image plane. Returns an InverseSensitivityResult (sortable
        tightest-first, with `.report()`). See optray.tolerance.inverse_sensitivity."""
        from .tolerance import inverse_sensitivity
        return inverse_sensitivity(self, elements, criterion=criterion, limit=limit, mode=mode,
                                   field=field, spec=spec, tolerances=tolerances,
                                   fab_tolerances=fab_tolerances, focus=focus, n_rays=n_rays)

    def chromatic_focal_shift(self, plot=True):
        """Paraxial focal plane vs wavelength — axial colour (a first-order property,
        like :attr:`efl`/:attr:`bfd`; see optray.analyses.chromatic_focal_shift)."""
        from .analyses import chromatic_focal_shift
        return chromatic_focal_shift(self, plot)

    # --- persistence ---
    @classmethod
    def load(cls, path: str) -> "System":
        """Load a prescription from YAML/JSON.  TODO."""
        raise NotImplementedError

    def save(self, path: str) -> None:
        """Save the prescription to YAML/JSON.  TODO."""
        raise NotImplementedError

    def __repr__(self) -> str:
        obj = "inf" if self.object_at_infinity else f"{self.object_distance:g}mm"
        if self.is_polychromatic:
            wl = f"wavelengths={self._wavelengths} (primary={self.wavelength_nm:g})"
        else:
            wl = f"wavelength_nm={self.wavelength_nm:g}"
        return (f"System({wl}, n_surfaces={len(self.surfaces)}, "
                f"stop=s{self._resolved_stop()}, object={obj}, n_fields={len(self.fields)})")
