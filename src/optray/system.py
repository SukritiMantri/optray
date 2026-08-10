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
                 weights=None):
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
        self.stop: Optional[int] = None                 # 1-indexed; None → resolved default
        self.object_distance: float = float(object_distance)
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
            conic=0.0, asph=None, kind="sphere", name="", stop=False) -> "System":
        """Append a surface. Returns self so calls can be chained.

        Pass ``stop=True`` to mark this surface as the aperture stop (sets the
        single ``System.stop`` index; last one wins).
        """
        self.surfaces.append(
            Surface(radius, thickness, glass, semi_dia, conic, asph or [], kind, name)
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

    # --- paraxial readouts (y-nu marginal-ray trace, object at infinity) ---
    def paraxial(self):
        """First-order properties (see optray.paraxial.Paraxial)."""
        from .paraxial import paraxial
        return paraxial(self)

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
