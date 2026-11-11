"""Merit operands for the damped-least-squares optimizer (v0.5).

An :class:`Operand` is one target or control in the merit. The optimizer minimizes ``||r||^2`` where
``r`` is the **residual vector** — the concatenation of every operand's residuals. DLS wants many small
residuals, so ray operands (``spot``, ``wavefront``) expand to **one residual per (field, wavelength)**;
first-order (``efl``, ``fnumber``, ``magnification``) and geometry (``thickness``) give a single residual; ``field_curvature``,
``telecentricity``, ``telecentricity_object``, ``distortion`` and ``divergence`` give one residual per field
(the best-focus shift from on-axis, the real chief-ray angle in image / object space, the fractional
chief-ray height error vs. the undistorted height, and the RMS output-bundle angular spread, respectively).

Every ray operand is **plane-aware** (``plane='sensor'`` → the common on-axis best-focus plane, the fix
for field-curvature-blind optimization; ``plane='own'`` → each field/wavelength at its own best focus; or
a fixed ``z`` in mm). Residual sign conventions: ``op='='`` → ``w*(value-target)``; ``op='<'`` →
``w*max(0, value-target)`` (penalize only when above); ``op='>'`` → ``w*max(0, target-value)``.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Optional, Union
import numpy as np

_RAY_KINDS = ("spot", "wavefront", "field_curvature", "distortion")
# chief-ray operands (need a trace, not a plane): image-space and object-space telecentricity
_CHIEF_KINDS = ("telecentricity", "telecentricity_object")
# beam operands (need a trace, not a plane; use the whole output bundle): output collimation
_BEAM_KINDS = ("divergence",)
_FIRST_ORDER = ("efl", "fnumber", "magnification")


@dataclass
class Operand:
    """One merit target/control. See module docstring for semantics.

    kind       : 'efl' | 'fnumber' | 'magnification' | 'spot' | 'wavefront' | 'field_curvature' |
                 'telecentricity' | 'telecentricity_object' | 'distortion' | 'divergence' | 'thickness'.
                 ``magnification`` is first-order (ABCD-based, no trace): for an **afocal** system it is the
                 beam/angular ratio ``|A|`` of the system matrix (e.g. a 5× beam expander → 5); for a
                 **finite-conjugate** system it is the transverse magnification ``System.magnification()``.
    target     : desired value (for ``op='='``) or the bound (for '<' / '>'). ``spot``/``wavefront``/
                 ``field_curvature``/``telecentricity``/``telecentricity_object``/``distortion``/
                 ``divergence`` default to target 0 (minimize). The ``telecentricity`` value is the real
                 chief-ray angle at the **image** in radians; ``telecentricity_object`` is the chief-ray
                 angle in **object** space (use both together for bi-telecentric; object-space needs a
                 finite object). ``distortion`` is the signed **fraction** ``(h_real - h_ideal)/h_ideal`` of
                 the chief-ray height at ``plane`` (positive → pincushion, negative → barrel); plane-aware,
                 since the chief ray lands at a different height on each candidate image plane. ``divergence``
                 is the **RMS angular spread of the output bundle in radians** (0 ⟺ perfectly collimated) —
                 the collimation / afocal operand for telescopes, beam expanders and collimators; one residual
                 per field, plane-independent (an angle).
    weight     : residual weight (relative importance).
    op         : '=' (equality/target), '<' (upper bound), '>' (lower bound).
    field      : field selector for ray operands — int, list of ints, or 'all'.
    wavelength : wavelength selector — int, list, 'all', or 'primary'.
    plane      : 'sensor' (common on-axis best focus), 'own' (per field/λ best focus), or z [mm].
    surf       : 1-indexed surface (for 'thickness').
    """
    kind: str
    target: float = 0.0
    weight: float = 1.0
    op: str = "="
    field: Union[int, list, str] = "all"
    wavelength: Union[int, list, str] = "all"
    plane: Union[str, float] = "sensor"
    surf: Optional[int] = None

    def __post_init__(self):
        if self.kind not in _RAY_KINDS + _CHIEF_KINDS + _BEAM_KINDS + _FIRST_ORDER + ("thickness",):
            raise ValueError(f"unknown operand kind {self.kind!r}")
        if self.op not in ("=", "<", ">"):
            raise ValueError(f"operand op must be '=', '<' or '>', got {self.op!r}")
        if self.kind == "thickness" and self.surf is None:
            raise ValueError("thickness operand needs surf=<1-indexed surface>")

    # --- residual math ---------------------------------------------------
    def _res(self, value: float) -> float:
        d = value - self.target
        if self.op == "=":
            r = d
        elif self.op == "<":
            r = max(0.0, d)
        else:                                   # '>'
            r = max(0.0, -d)
        return self.weight * r

    def _fields(self, system):
        n = len(system.fields)
        if self.field == "all":
            return list(range(n))
        return [self.field] if isinstance(self.field, int) else list(self.field)

    def _wls(self, system):
        n = len(system.wavelengths)
        if self.wavelength == "all":
            return list(range(n))
        if self.wavelength == "primary":
            return [_primary_index(system)]
        return [self.wavelength] if isinstance(self.wavelength, int) else list(self.wavelength)

    def _plane_for(self, tr, z_sensor):
        if self.plane == "sensor":
            return z_sensor
        if self.plane == "own":
            return tr.best_focus
        return float(self.plane)                # explicit z [mm]

    def residuals(self, system, res, z_sensor):
        """Return this operand's residuals as a list of floats."""
        k = self.kind
        if k == "efl":
            return [self._res(float(system.efl))]
        if k == "fnumber":
            return [self._res(float(system.fnumber))]
        if k == "magnification":
            # first-order, ABCD-based. Afocal: beam/angular ratio = |A| of the system matrix (collimated
            # in -> y'=A·y). Finite conjugate: the object→image transverse magnification (System.magnification,
            # i.e. the A of the object→image matrix where B=0) — NOT the raw vertex-to-vertex system A.
            if getattr(system, "afocal", False):
                A = float(system.abcd()[0, 0])
                return [self._res(abs(A))]
            return [self._res(float(system.magnification()))]
        if k == "thickness":
            return [self._res(float(system.s(self.surf).thickness))]
        if k == "field_curvature":
            z0 = _primary_tr(res, 0).best_focus     # on-axis reference
            return [self._res(_primary_tr(res, fi).best_focus - z0) for fi in self._fields(system)]
        if k in ("telecentricity", "telecentricity_object"):
            space = "image" if k == "telecentricity" else "object"
            exact = "chief_dir" if space == "image" else "chief_dir0"
            out = []
            for fi in self._fields(system):
                tr = _primary_tr(res, fi)
                # exact chief through the stop centre when it's reliable; else bundle-centroid
                miss = getattr(tr, "chief_miss", None)
                if miss is not None and np.isfinite(miss) and miss < 0.05:
                    cd = getattr(tr, exact, None)
                else:
                    cd = tr.mean_chief_dir(space)
                if cd is None:
                    out.append(self._res(0.0)); continue
                cd = np.asarray(cd, float)
                ang = float(np.arctan2(np.hypot(cd[0], cd[1]), abs(cd[2])))   # chief-ray angle [rad]
                out.append(self._res(ang))
            return out
        if k == "divergence":
            # RMS angular spread of the output bundle [rad], per field. 0 ⟺ collimated (afocal output).
            out = []
            for fi in self._fields(system):
                tr = _primary_tr(res, fi)
                out.append(self._res(float(tr.divergence_mrad()) * 1e-3))   # mrad → rad
            return out
        if k == "distortion":
            # fractional chief-ray height error vs. the undistorted height, at `plane`.
            infinite = system.object_at_infinity
            efl = float(system.efl)
            mag = None if infinite else abs(float(system.magnification()))
            out = []
            for fi in self._fields(system):
                tr = _primary_tr(res, fi)
                f = system.fields[fi]
                m = float(np.hypot(f[0], f[1]))
                cP = getattr(tr, "chief_P", None)
                cd = getattr(tr, "chief_dir", None)
                if m < 1e-9 or cP is None or cd is None:
                    out.append(self._res(0.0)); continue        # on-axis distortion is 0 by definition
                cP = np.asarray(cP, float); cd = np.asarray(cd, float)
                z = self._plane_for(tr, z_sensor)
                t = (z - cP[2]) / cd[2]
                h_real = float(np.hypot(cP[0] + cd[0] * t, cP[1] + cd[1] * t))
                h_ideal = efl * np.tan(np.radians(m)) if infinite else mag * m
                out.append(self._res((h_real - h_ideal) / h_ideal))
            return out
        if k == "spot":
            out = []
            for fi in self._fields(system):
                for j in self._wls(system):
                    tr = _wl_tr(res, fi, j)
                    out.append(self._res(tr._spot_rms_at(self._plane_for(tr, z_sensor))[0]))
            return out
        if k == "wavefront":
            out = []
            for fi in self._fields(system):
                for j in self._wls(system):
                    tr = _wl_tr(res, fi, j)
                    out.append(self._res(tr.rms_waves_at(self._plane_for(tr, z_sensor))))
            return out
        raise ValueError(k)                     # unreachable


def _primary_tr(res, fi):
    """The primary-wavelength TraceResult for field ``fi`` (poly → SpectralResult.primary; mono → itself)."""
    fr = res[fi]
    return getattr(fr, "primary", fr)


def _wl_tr(res, fi, j):
    """The TraceResult for (field fi, wavelength j). Mono results ignore j."""
    fr = res[fi]
    return fr[j] if hasattr(fr, "primary") else fr


def _primary_index(system) -> int:
    """0-based primary-wavelength index (via the public primary wavelength)."""
    wls = list(system.wavelengths)
    pw = system.wavelength_nm
    return int(min(range(len(wls)), key=lambda i: abs(wls[i] - pw)))


def evaluate(system, operands, source=None) -> np.ndarray:
    """Trace once (if needed) and return the full residual vector for ``operands``."""
    needs_trace = any(o.kind in _RAY_KINDS + _CHIEF_KINDS + _BEAM_KINDS for o in operands)
    res, z_sensor = None, None
    if needs_trace:
        if source is None:
            raise ValueError("ray operands (spot/wavefront/field_curvature/distortion/telecentricity/"
                             "divergence) need a source= to trace")
        res = system.trace(source)
        z_sensor = _primary_tr(res, 0).best_focus   # common sensor plane = on-axis best focus
    r = []
    for o in operands:
        r.extend(o.residuals(system, res, z_sensor))
    return np.asarray(r, float)


def merit_value(system, operands, source=None) -> float:
    """Scalar merit Φ = sqrt(mean(r²)) [in the residuals' own units] — for reporting."""
    r = evaluate(system, operands, source)
    return float(np.sqrt(np.mean(r ** 2))) if len(r) else 0.0


# default operand weights for the friendly `targets={}` wrapper: first-order "controls" are
# weighted heavily (we really want them held), minimized image-quality terms are weight 1.
_DEFAULT_WEIGHTS = {"efl": 10.0, "fnumber": 10.0, "magnification": 10.0,
                    "spot": 1.0, "wavefront": 1.0, "field_curvature": 1.0, "distortion": 1.0,
                    "telecentricity": 1.0, "telecentricity_object": 1.0, "divergence": 1.0}
_RAY = _RAY_KINDS


def targets_to_operands(targets: dict, plane="sensor") -> list:
    """Compile a friendly ``targets={}`` dict into a list of :class:`Operand`.

    Value forms per entry:
      * number        → equality target  (``'efl': 49.45``)
      * ``'min'``      → minimize         (``'spot': 'min'``; target 0)
      * ``(op, v)``    → bound/target     (``'distortion': ('<', 2.0)``; op in '=','<','>')
    Ray kinds (spot/wavefront/field_curvature) inherit ``plane``. For geometry limits
    (thickness bounds) use the optimizer's ``bounds={}`` argument instead."""
    ops = []
    for kind, spec in targets.items():
        w = _DEFAULT_WEIGHTS.get(kind, 1.0)
        extra = {"plane": plane} if kind in _RAY else {}
        if spec == "min":
            ops.append(Operand(kind, target=0.0, op="=", weight=w, **extra))
        elif isinstance(spec, (int, float)):
            ops.append(Operand(kind, target=float(spec), op="=", weight=w, **extra))
        elif isinstance(spec, (tuple, list)) and len(spec) == 2:
            op, val = spec
            ops.append(Operand(kind, target=float(val), op=str(op), weight=w, **extra))
        else:
            raise ValueError(f"bad target spec for {kind!r}: {spec!r} "
                             "(use a number, 'min', or (op, value))")
    return ops
