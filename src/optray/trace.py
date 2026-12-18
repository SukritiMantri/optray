"""Sequential ray-trace core (intersection + exact Snell) and TraceResult."""
from __future__ import annotations
import copy
import numpy as np
from .materials import index
from .coatings import initial_field, apply_surface, interface_RT, METALS


def trace(system, source):
    """Trace `source` through `system`.

    - A v0.1 source (:class:`~optray.sources.Collimated` / ``PointSource``) →
      a single :class:`TraceResult` (on-axis, no ray aiming), exactly as before.
    - A :class:`~optray.sources.Pupil` → aim and trace **every** field in
      ``system.fields`` (off-axis, v0.2), returning a :class:`MultiFieldResult`.

    Exact vector Snell's law at each surface (no paraxial approximation),
    total-internal-reflection aware, accumulating optical path length.

    The prescription is **snapshotted** (deep-copied) into the result, so a result
    is an immutable record of the lens *as traced* — later edits to the live system
    (or ``optimize``) never change an existing result. Re-trace to see new values.
    """
    from .sources import Pupil
    system = copy.deepcopy(system)                  # freeze the prescription into the result(s)
    if isinstance(source, Pupil):
        return _trace_pupil(system, source)
    b = source.rays(system)
    d = b.dir / np.linalg.norm(b.dir, axis=1, keepdims=True)
    E0 = initial_field(d, getattr(source, "polarization", None))   # None → polarization off
    return _trace_bundle(system, b.pos.copy(), d, b.opl.copy(), b.alive.copy(), E=E0)


def _trace_bundle(system, P, d, opl, alive, wl=None, E=None):
    """Core sequential trace of an explicit ray bundle → :class:`TraceResult`.

    ``wl`` selects the wavelength [nm] to trace at (dispersion); defaults to the
    system's primary wavelength. ``E`` is the optional carried polarization field
    (K, N, 3) complex (v0.4); ``None`` → polarization off (scalar trace, unchanged)."""
    if wl is None:
        wl = system.wavelength_nm
    zvals, z, pdir = [], 0.0, 1.0                   # pdir flips at each mirror (auto-fold, +z→−z)
    for surf in system.surfaces:
        zvals.append(z)
        if surf.is_mirror:
            pdir = -pdir
        z += pdir * surf.thickness

    from .coordbreak import into_element, out_element
    perts = getattr(system, "perturbations", None) or []
    if E is not None and perts:                     # polarization + element perturbation: tier-1 gap
        raise NotImplementedError(
            "polarization tracing with element tilt/decenter is not supported yet")
    n_prev = 1.0
    xp = yp = None
    last = len(system.surfaces) - 1
    path = [P.copy()]                               # ray positions at each surface (for layout)
    w = np.ones(len(P))                             # v0.5 scalar power/weight: ×T transmit, ×R reflect
    for i, surf in enumerate(system.surfaces):
        mirror = surf.is_mirror
        n_next = n_prev if mirror else (index(surf.glass, wl) + surf.dn)   # mirror keeps the medium
        # tilt/decenter: refract this surface in its element's LOCAL frame
        pert = next((p for p in perts if p.covers(i)), None)
        if pert is not None:
            Rm, piv = pert.matrix(), zvals[pert.first - 1]
            P, d = into_element(P, d, pert.dec, Rm, piv)
        Q, val, t = surf.intersect(P, d, z0=zvals[i])
        alive = alive & val
        opl = opl + n_prev * t
        _, gx, gy, _ = surf.sag_grad(Q[:, 0], Q[:, 1])
        N = np.stack([-gx, -gy, np.ones_like(gx)], axis=1)
        N /= np.linalg.norm(N, axis=1, keepdims=True)
        N *= -np.sign(np.sum(d * N, axis=1))[:, None]
        if mirror:                                   # reflect: d' = d − 2(d·N)N
            dd = d - 2.0 * np.sum(d * N, axis=1)[:, None] * N
        else:                                        # refract (vector Snell + TIR)
            mu = n_prev / n_next
            cosi = -np.sum(d * N, axis=1)
            s2 = mu * mu * (1.0 - cosi * cosi)
            alive = alive & (s2 <= 1.0)
            cost = np.sqrt(np.clip(1.0 - s2, 0.0, None))
            dd = mu * d + (mu * cosi - cost)[:, None] * N
        dd /= np.linalg.norm(dd, axis=1, keepdims=True)
        metal_ri = METALS.get(surf.metal) if (mirror and surf.metal) else None
        if surf.jones is None:                       # v0.5 scalar power: R (mirror) or T (refract)
            R_i, T_i = interface_RT(d, N, n_prev, n_next, mirror, metal_ri,
                                    coating=surf.coating, wl=wl)
            w = w * (R_i if mirror else T_i)
        if E is not None:                            # carry the polarization field across this surface
            E = apply_surface(E, d, dd, N, n_prev, n_next, mirror, metal_ri,
                              coating=surf.coating, wl=wl, jones=surf.jones)
        if surf.semi_dia > 0:                        # aperture is in the element's own frame
            alive = alive & (np.hypot(Q[:, 0], Q[:, 1]) <= surf.semi_dia + 1e-9)
        if i == last:
            xp, yp = Q[:, 0].copy(), Q[:, 1].copy()
        P, d, n_prev = Q, dd, n_next
        if pert is not None:                         # back out to the global (nominal) frame
            P, d = out_element(P, d, pert.dec, Rm, piv)
        path.append(P.copy())

    return TraceResult(system, P, d, opl, alive, xp, yp, zvals, path, wl, E=E, weight=w, n_image=n_prev)


def _forward(system, P, d, upto, vignette=False, wl=None):
    """Partial trace of (P, d) through surfaces 1..`upto`; returns (Q, d, alive)
    at surface `upto`. Used by ray aiming (trace-to-stop); no OPL/path recorded.

    ``wl`` selects the wavelength [nm]; defaults to the primary wavelength."""
    if wl is None:
        wl = system.wavelength_nm
    P = np.asarray(P, float).copy()
    d = d / np.linalg.norm(d, axis=1, keepdims=True)
    alive = np.ones(len(P), bool)
    z, zvals, pdir = 0.0, [], 1.0
    for surf in system.surfaces:
        zvals.append(z)
        if surf.is_mirror:
            pdir = -pdir
        z += pdir * surf.thickness
    n_prev = 1.0
    for i in range(upto):
        surf = system.surfaces[i]
        mirror = surf.is_mirror
        n_next = n_prev if mirror else (index(surf.glass, wl) + surf.dn)
        Q, val, t = surf.intersect(P, d, z0=zvals[i])
        alive = alive & val
        _, gx, gy, _ = surf.sag_grad(Q[:, 0], Q[:, 1])
        N = np.stack([-gx, -gy, np.ones_like(gx)], axis=1)
        N /= np.linalg.norm(N, axis=1, keepdims=True)
        N *= -np.sign(np.sum(d * N, axis=1))[:, None]
        if mirror:
            dd = d - 2.0 * np.sum(d * N, axis=1)[:, None] * N
        else:
            mu = n_prev / n_next
            cosi = -np.sum(d * N, axis=1)
            s2 = mu * mu * (1.0 - cosi * cosi)
            cost = np.sqrt(np.clip(1.0 - s2, 0.0, None))
            dd = mu * d + (mu * cosi - cost)[:, None] * N
        dd /= np.linalg.norm(dd, axis=1, keepdims=True)
        if vignette and surf.semi_dia > 0:
            alive = alive & (np.hypot(Q[:, 0], Q[:, 1]) <= surf.semi_dia + 1e-9)
        P, d, n_prev = Q, dd, n_next
    return P, d, alive


def _trace_pupil(system, pupil):
    """Aim + full-trace every field in ``system.fields``.

    - Monochromatic system → :class:`MultiFieldResult` (one TraceResult per field),
      exactly as before (single-wavelength collapses to today's object).
    - Polychromatic system → :class:`PolyFieldResult`: a field × wavelength grid, with
      each ray bundle **re-aimed per wavelength** (dispersion shifts the launch).
    """
    from . import aim
    wls = system.wavelengths
    if len(wls) == 1:                               # backward-compatible single-wavelength path
        results = []
        for field in system.fields:
            P, d, opl0 = aim.aim_bundle(system, field, pupil.n_rays, pupil.pattern)
            E0 = initial_field(d, getattr(pupil, "polarization", None))
            res = _trace_bundle(system, P, d, opl0, np.ones(len(P), bool), E=E0)
            _attach_chief(system, res, field, None)
            results.append((tuple(field), res))
        return MultiFieldResult(system, results)

    field_results = []                             # polychromatic: field × wavelength grid
    for field in system.fields:
        per_wl = []
        for wl in wls:
            P, d, opl0 = aim.aim_bundle(system, field, pupil.n_rays, pupil.pattern, wl=wl)
            E0 = initial_field(d, getattr(pupil, "polarization", None))
            res = _trace_bundle(system, P, d, opl0, np.ones(len(P), bool), wl=wl, E=E0)
            _attach_chief(system, res, field, wl)
            per_wl.append(res)
        field_results.append((tuple(field), SpectralResult(system, tuple(field), per_wl)))
    return PolyFieldResult(system, field_results)


def _attach_chief(system, res, field, wl):
    """Aim + trace the field's chief ray (through the stop centre) and store its
    direction and position at the last surface on the result. Silent no-op on failure."""
    from . import aim
    try:
        cP, cd, _ = aim.aim_chief(system, field, wl=wl)
        Q, do, alive = _forward(system, cP[None, :], cd[None, :], len(system.surfaces), wl=wl)
        if bool(alive[0]):
            res.chief_P = Q[0]
            res.chief_dir = do[0]            # image-space direction (at the last surface)
            res.chief_dir0 = cd              # object-space launch direction (for object telecentricity)
            # how close the solved chief actually got to the stop centre, as a fraction of the stop
            # radius: ~0 means the chief is valid; large means the pupil is too aberrated to reach the
            # centre (telecentricity then falls back to the robust bundle-centroid).
            try:
                ks = system._resolved_stop()
                Qs, _, _ = _forward(system, cP[None, :], cd[None, :], ks, wl=wl)
                rs = float(system.stop_surface.semi_dia)
                res.chief_miss = float(np.hypot(Qs[0, 0], Qs[0, 1]) / rs) if rs > 0 else 0.0
            except Exception:
                res.chief_miss = None
    except Exception:
        pass


class MultiFieldResult:
    """Per-field trace results from tracing a :class:`~optray.sources.Pupil`.

    Index it to get a field's :class:`TraceResult` (``mfr[0]``); iterate for
    ``(field, result)`` pairs. Every result is a full TraceResult, so all the
    usual analyses (``spot``, ``wavefront``, ``psf`` ...) work per field.
    """
    def __init__(self, system, results):
        self.system = system
        self.results = results                      # list of (field, TraceResult)

    def __len__(self):
        return len(self.results)

    def __iter__(self):
        return iter(self.results)

    def __getitem__(self, i):
        return self.results[i][1]

    def field(self, i):
        return self.results[i][0]

    @property
    def fields(self):
        return [f for f, _ in self.results]

    def distortion(self, plot=True):
        """Chief-ray distortion vs field (see optray.analyses.distortion)."""
        from . import analyses; return analyses.distortion(self, plot)

    def telecentricity(self, plot=True):
        """Image-space telecentricity error (real chief-ray angle) vs field
        (see optray.analyses.telecentricity)."""
        from . import analyses; return analyses.telecentricity(self, plot)

    def transmission(self):
        """Per-field transmission (a value per field). Needs a polarization trace."""
        return [self[i].transmission() for i in range(len(self))]

    def relative_illumination(self):
        """Per-field transmission normalized to the first (on-axis) field — the off-axis
        dimming from Fresnel/coating losses. Needs a polarization trace
        (``Pupil(..., polarization=...)``)."""
        import numpy as np
        T = np.array(self.transmission())
        return T / T[0]

    def polarization(self, i=0, plot=True):
        """Diattenuation + retardance pupil maps for field ``i`` (default on-axis). Needs an
        unpolarized trace (``Pupil(..., polarization="unpolarized")``). See
        :meth:`TraceResult.polarization`."""
        return self[i].polarization(plot)

    def vector_psf(self, i=0, plot=True, Nf=201):
        """Vector (polarization-resolved) PSF for field ``i`` (default on-axis). Needs a polarization
        trace. See :meth:`TraceResult.vector_psf`."""
        return self[i].vector_psf(plot, Nf)

    def __repr__(self):
        return f"MultiFieldResult(n_fields={len(self.results)})"


class SpectralResult:
    """Per-wavelength trace results for **one field** (a polychromatic point).

    Holds one full :class:`TraceResult` per wavelength (aligned with
    ``system.wavelengths``). Index by wavelength position (``sr[0]``), iterate for
    ``(wavelength, result)`` pairs, or grab the reference via ``sr.primary``.
    Attribute access falls through to the primary-wavelength result, so
    ``sr.rms_spot_um`` reads the reference colour.

    Ray-based polychromatic analyses live here: :meth:`lateral_color`,
    :meth:`polychromatic_spot`. (Axial colour is paraxial, so it lives on
    ``System.chromatic_focal_shift`` alongside ``efl``/``bfd``.)
    """
    def __init__(self, system, field, results):
        self.system = system
        self.field = field
        self.results = list(results)                # one TraceResult per wavelength

    @property
    def wavelengths(self):
        return self.system.wavelengths

    @property
    def weights(self):
        return self.system.weights

    @property
    def primary(self):
        """The :class:`TraceResult` at the primary/reference wavelength."""
        return self.results[self.system.primary]

    @property
    def reference_focus(self):
        """The shared image plane [mm] — the primary wavelength's best focus."""
        return self.primary.best_focus

    def at(self, wl):
        """The result at the wavelength nearest ``wl`` [nm]."""
        j = min(range(len(self.results)),
                key=lambda k: abs(self.wavelengths[k] - wl))
        return self.results[j]

    def __len__(self):
        return len(self.results)

    def __getitem__(self, i):
        return self.results[i]

    def __iter__(self):
        return iter(zip(self.wavelengths, self.results))

    def __getattr__(self, name):                    # delegate to the primary colour
        # only reached if `name` isn't a real attribute/property above
        prim = self.__dict__["results"][self.__dict__["system"].primary]
        return getattr(prim, name)

    def axial_color(self, plot=True):
        """Real-ray best focus vs wavelength — actual axial colour incl. spherochromatism
        (the real-ray complement to System.chromatic_focal_shift). See optray.analyses."""
        from . import analyses; return analyses.axial_color(self, plot)

    def lateral_color(self, plot=True):
        """Image height vs wavelength at the reference plane (lateral colour)."""
        from . import analyses; return analyses.lateral_color(self, plot)

    def polychromatic_spot(self, airy=True, plot=True):
        """Weighted overlay of the per-wavelength spots at the reference plane."""
        from . import analyses; return analyses.polychromatic_spot(self, airy=airy, plot=plot)

    def __repr__(self):
        return f"SpectralResult(field={self.field}, n_wavelengths={len(self.results)})"


class PolyFieldResult:
    """A field × wavelength grid from tracing a :class:`~optray.sources.Pupil`
    through a polychromatic system.

    Index by field (``pfr[0]`` → :class:`SpectralResult`); iterate for
    ``(field, SpectralResult)`` pairs. Convenience methods default to the first
    field for the common single-field case.
    """
    def __init__(self, system, results):
        self.system = system
        self.results = results                      # list of (field, SpectralResult)

    def __len__(self):
        return len(self.results)

    def __iter__(self):
        return iter(self.results)

    def __getitem__(self, i):
        return self.results[i][1]

    def field(self, i):
        return self.results[i][0]

    @property
    def fields(self):
        return [f for f, _ in self.results]

    @property
    def wavelengths(self):
        return self.system.wavelengths

    @property
    def weights(self):
        return self.system.weights

    def axial_color(self, i=0, plot=True):
        """Real-ray axial colour for field ``i`` (default on-axis)."""
        return self[i].axial_color(plot)

    def lateral_color(self, i=0, plot=True):
        """Lateral colour for field ``i``."""
        return self[i].lateral_color(plot)

    def polychromatic_spot(self, i=0, airy=True, plot=True):
        """Polychromatic spot for field ``i`` (default on-axis)."""
        return self[i].polychromatic_spot(airy=airy, plot=plot)

    def distortion(self, plot=True):
        """Chief-ray distortion vs field (primary wavelength; see optray.analyses.distortion)."""
        from . import analyses; return analyses.distortion(self, plot)

    def telecentricity(self, plot=True):
        """Image-space telecentricity error (real chief-ray angle) vs field, primary
        wavelength (see optray.analyses.telecentricity)."""
        from . import analyses; return analyses.telecentricity(self, plot)

    def __repr__(self):
        return (f"PolyFieldResult(n_fields={len(self.results)}, "
                f"n_wavelengths={len(self.system.wavelengths)})")


class TraceResult:
    """Output of a trace, and the hub every analysis hangs off."""

    def __init__(self, system, P, d, opl, alive, xp, yp, zvals, path, wavelength_nm=None, E=None,
                 weight=None, n_image=1.0):
        self.system = system                        # frozen snapshot of the prescription as traced
        self.wavelength_nm = float(wavelength_nm) if wavelength_nm is not None else system.wavelength_nm
        self.n_image = float(n_image)               # refractive index of the image-space medium (OPD seg)
        self.afocal = bool(getattr(system, "afocal", False))   # afocal image space: angular spot, plane wavefront
        self.P, self.d, self.opl, self.alive = P, d, opl, alive
        self.xp, self.yp = xp, yp
        self.zvals = zvals
        self.path = path                            # list of (N,3) positions, one per surface (+start)
        self.chief_dir = None                       # chief-ray direction at the last surface (set by _trace_pupil)
        self.chief_P = None                         # chief-ray position at the last surface
        self.chief_dir0 = None                      # chief-ray launch direction in object space
        self.chief_miss = None                      # chief-ray stop-centre miss / stop radius (reliability)
        self.E = E                                  # carried polarization field (K,N,3) complex, or None (v0.4)
        self.weight = (weight if weight is not None   # v0.5 scalar power per ray (∏ T transmit, ∏ R reflect)
                       else np.ones(len(P)))

    def power(self):
        """Mean surviving ray **power** (v0.5): the scalar fraction of input power reaching the image,
        from the Fresnel/coating transmittances along the path — like :meth:`transmission` but works
        **without** a polarization trace (uses the carried scalar weight). ``0`` if all rays are lost."""
        al = self.alive
        return float(self.weight[al].mean()) if al.any() else 0.0

    @property
    def n_alive(self):
        """Number of surviving rays (not vignetted or lost to TIR)."""
        return int(self.alive.sum())

    def mean_chief_dir(self, space="image"):
        """Bundle-**centroid** ray direction [unit 3-vector] — a robust chief-ray proxy for
        telecentricity. Averages the surviving stop-filling bundle (symmetric about the stop
        centre by construction), so it stays well-defined where the single ray through the exact
        stop centre is numerically ill-posed (large pupil aberration). ``space='image'`` uses the
        exit directions at the last surface; ``space='object'`` uses the launch directions
        (``path[1]-path[0]``). Returns ``None`` if unavailable."""
        al = self.alive
        if not np.any(al):
            return None
        if space == "image":
            v = self.d[al]
        else:
            if self.path is None or len(self.path) < 2:
                return None
            v = np.asarray(self.path[1], float)[al] - np.asarray(self.path[0], float)[al]
        nrm = np.linalg.norm(v, axis=1, keepdims=True)
        v = v / np.where(nrm == 0.0, 1.0, nrm)
        m = v.mean(axis=0)
        n = float(np.linalg.norm(m))
        return m / n if n > 0 else None

    def transmission(self):
        """Fraction of input power that reaches the image (Fresnel / coating losses),
        averaged over the surviving pupil rays — a value in ``[0, 1]``.

        Requires a **polarization** trace (pass ``polarization=`` on the source, e.g.
        ``Collimated(..., polarization="unpolarized")``); each ray is launched with unit
        input power, so ``|E|²`` at the image *is* the transmitted fraction. For an
        unpolarized trace the two orthogonal input states are averaged."""
        if self.E is None:
            raise RuntimeError(
                "no polarization field carried — trace with a source polarization, e.g. "
                "Collimated(..., polarization='unpolarized')")
        al = self.alive
        if not al.any():
            return 0.0
        power = np.sum(np.abs(self.E[:, al, :]) ** 2, axis=-1)   # (K, n_alive): |E|² per state per ray
        return float(power.mean())                               # average over input states + pupil

    def throughput(self):
        """Alias for :meth:`transmission` — the fraction of input power reaching the image. Clearer for
        reflective / mixed systems, where the surviving power at a mirror is reflectance, not transmittance."""
        return self.transmission()

    def reflectance(self):
        """Alias for :meth:`transmission` for a pure-mirror system: the surviving power *is* the reflectivity."""
        return self.transmission()

    def polarization(self, plot=True):
        """Polarization pupil maps — **diattenuation** and **retardance** across the pupil, from each
        ray's 2×2 Jones matrix. Needs an unpolarized trace (``polarization="unpolarized"``): the two
        orthogonal input states give the Jones matrix. Returns an
        :class:`~optray.polarization.PolarizationPupil` (``.diattenuation`` / ``.retardance`` per-ray
        arrays, ``.max_*`` / ``.mean_*`` summaries)."""
        from .polarization import polarization_pupil, _plot_polarization
        p = polarization_pupil(self)
        if plot:
            _plot_polarization(p)
        return p

    def vector_psf(self, plot=True, Nf=201):
        """Polarization-resolved (vector) PSF — each transverse field component diffracted separately
        and summed, so polarization aberration affects the focal spot. Needs a polarization trace. See
        :class:`~optray.physicaloptics.VectorPSF`."""
        from . import physicaloptics as po
        return po.vector_psf(self, plot, Nf)

    def _spot_rms_at(self, zf):
        Pl, dl = self.P[self.alive], self.d[self.alive]
        if len(Pl) == 0:                                         # no surviving rays → undefined spot
            e = np.empty(0)
            return np.inf, e, e
        t = (zf - Pl[:, 2]) / dl[:, 2]
        xf = Pl[:, 0] + dl[:, 0] * t
        yf = Pl[:, 1] + dl[:, 1] * t
        return np.sqrt(np.var(xf) + np.var(yf)), xf, yf

    @property
    def best_focus(self):
        """Axial plane [mm] minimizing the RMS spot — **closed form**.

        Each ray is a straight line, so its intercept x(z) = (dx/dz)·z + const is *linear* in the
        image-plane z. Hence the spot variance Var(x)+Var(y) is **exactly** a parabola
        ``A·z² + B·z + C`` with ``A = Var(ax)+Var(ay)``, ``B = 2[Cov(ax,bx)+Cov(ay,by)]`` (ax=dx/dz,
        bx = Px − ax·Pz). The minimum is the vertex ``z* = −B/(2A)``: exact, continuous
        (differentiable in the lens variables — needed for optimization) and scan-free (~400× the old
        grid scan). Falls back to the paraxial image plane for a degenerate beam (no rays, or a
        collimated/afocal output where A ≤ 0 → no finite focus)."""
        al = self.alive
        P = self.P[al]; d = self.d[al]
        c = float(self.system.image_plane_z)                 # signed detector plane (mirror-aware)
        if len(P) < 2:                                       # no spread → no defined focus
            return c
        ax = d[:, 0] / d[:, 2]; ay = d[:, 1] / d[:, 2]        # ray slopes dx/dz, dy/dz
        bx = P[:, 0] - ax * P[:, 2]; by = P[:, 1] - ay * P[:, 2]
        A = float(np.var(ax) + np.var(ay))                    # curvature of the variance parabola
        if A <= 0:                                            # collimated / afocal → no finite focus
            return c
        covx = float(np.mean(ax * bx) - ax.mean() * bx.mean())
        covy = float(np.mean(ay * by) - ay.mean() * by.mean())
        return -(covx + covy) / A                             # vertex z* = −B/(2A), B = 2(covx+covy)

    @property
    def rms_spot_um(self):
        """RMS spot radius at best focus [µm]. (For an afocal/collimated output there is no focus,
        so this is the beam footprint, not a blur — use :attr:`rms_spot_mrad` instead.)"""
        r, _, _ = self._spot_rms_at(self.best_focus)
        return float(r * 1e3)

    def _angular_spot(self):
        """(rms, θx, θy) of the output ray angles about the mean direction [rad]. The afocal analog of
        the spot: for a collimated output the 'spot' is angular, not a position at a focus."""
        d = self.d[self.alive]
        if len(d) == 0:
            e = np.empty(0); return np.inf, e, e
        tx = np.arctan2(d[:, 0], d[:, 2]); ty = np.arctan2(d[:, 1], d[:, 2])
        tx = tx - tx.mean(); ty = ty - ty.mean()            # about the mean (chief) direction
        return float(np.sqrt(np.var(tx) + np.var(ty))), tx, ty

    @property
    def rms_spot_mrad(self):
        """RMS **angular** spot radius [mrad] — the afocal-mode spot (ray-angle spread about the mean
        output direction). 0 ⟺ a perfect plane-wave (collimated) output. The angular analog of
        :attr:`rms_spot_um` for afocal systems (beam expanders, collimators)."""
        return float(self._angular_spot()[0] * 1e3)

    @property
    def image_point(self):
        """(x, y) location of the image centroid at best focus [mm].

        This is where the field lands on the image plane (the centroid the spot
        diagram is drawn relative to). On-axis it's ~(0, 0); off-axis it moves to
        the field's imaged position."""
        _, xf, yf = self._spot_rms_at(self.best_focus)
        return float(xf.mean()), float(yf.mean())

    @property
    def image_height(self):
        """Radial distance of the image centroid from the axis at best focus [mm]."""
        xc, yc = self.image_point
        return float(np.hypot(xc, yc))

    def _pupil_coords(self, al):
        """(x, y) of the alive rays in the **exit-pupil plane** [mm], plus that plane's
        absolute z. Projects each ray from the last surface to the exit pupil (the
        first-order image of the stop in image space) so the wavefront is referenced to
        the true pupil. Falls back to the last-surface coordinates if the exit pupil is
        at infinity (telecentric) or the projection is degenerate."""
        from .paraxial import exit_pupil
        z_last = self.zvals[-1]
        xp0, yp0 = self.xp[al], self.yp[al]
        try:
            zxp = exit_pupil(self.system).z
        except Exception:
            return xp0, yp0, z_last
        if not np.isfinite(zxp):
            return xp0, yp0, z_last
        z_abs = z_last + zxp
        Pl, dl = self.P[al], self.d[al]
        if np.any(np.abs(dl[:, 2]) < 1e-12):
            return xp0, yp0, z_last
        t = (z_abs - Pl[:, 2]) / dl[:, 2]
        return Pl[:, 0] + dl[:, 0] * t, Pl[:, 1] + dl[:, 1] * t, z_abs

    def _opd_waves(self, zf=None):
        """Exit-pupil OPD [waves] with (xp, yp), referenced to the field's image
        point (spot centroid) and with **piston + tilt removed**.

        Pupil coordinates are taken in the **exit-pupil plane** (see
        :meth:`_pupil_coords`). The OPD *values* are the total **optical** path to the
        image point — the accumulated OPL through the system plus the final
        surface→image segment scaled by the image-space index ``n_image`` (so it is a
        true optical path, not geometric distance, when the image forms in a medium
        other than air); intrinsic to each ray, so independent of the pupil plane; the
        exit pupil sets the coordinate the wavefront is plotted against. Removing the
        best-fit plane makes this valid off-axis (the chief-ray tilt is an image
        *shift*, not an aberration). Returns (xp, yp, W_waves).

        **Afocal mode** (``system.afocal``): the ideal output is a *plane wave*, not a sphere to a
        focus — so the OPD is the accumulated OPL across the pupil referenced to a **plane** (piston +
        tilt removed, no focus-point projection). This avoids the spurious defocus a finite reference
        point would inject into a collimated beam, and ``zf`` is ignored."""
        al = self.alive
        Pl, dl, ob = self.P[al], self.d[al], self.opl[al]
        xp, yp, _ = self._pupil_coords(al)
        if getattr(self, "afocal", False):
            # plane-wave reference: advance every ray along its direction to a common exit plane (the
            # last-surface vertex), adding the image-space optical path, THEN remove piston+tilt. The
            # advance is essential when the exit surface is curved — otherwise the surface sag leaks in
            # as a spurious defocus. For a perfect collimated output this is flat → 0.
            z_ref = float(self.zvals[-1])
            t = (z_ref - Pl[:, 2]) / dl[:, 2]
            W = ob + getattr(self, "n_image", 1.0) * t
        else:
            if zf is None:
                zf = self.best_focus
            t = (zf - Pl[:, 2]) / dl[:, 2]
            xc = float((Pl[:, 0] + dl[:, 0] * t).mean())    # centroid image point
            yc = float((Pl[:, 1] + dl[:, 1] * t).mean())
            seg = np.sqrt((xc - Pl[:, 0]) ** 2 + (yc - Pl[:, 1]) ** 2 + (zf - Pl[:, 2]) ** 2)
            # the final surface->image segment is physical distance; scale by the image-space index
            # (captured at trace time, mirror-aware) so the OPD is a true optical path when the image
            # forms in a medium other than air (immersion). Defaults to 1.0 for results built without it.
            W = ob + getattr(self, "n_image", 1.0) * seg
        A = np.column_stack([np.ones_like(xp), xp, yp])     # piston + x/y tilt
        coef, *_ = np.linalg.lstsq(A, W, rcond=None)
        W = W - A @ coef
        return xp, yp, W / (self.wavelength_nm * 1e-6)

    def rms_waves_at(self, zf):
        """RMS wavefront error [waves] at plane z (piston + tilt removed)."""
        _, _, Wl = self._opd_waves(zf)
        return float(np.std(Wl))

    @property
    def rms_waves(self):
        """RMS wavefront error at best focus [waves of the system wavelength]."""
        return self.rms_waves_at(self.best_focus)

    def image_na(self):
        """Image-space numerical aperture: the half-angle of the converging cone,
        measured **about the chief (mean) ray**, not the optical axis.

        Off-axis the whole cone is tilted, so measuring against the axis would fold
        the field angle into the NA (inflating the Airy disk, MTF cutoff and PSF
        window). Referencing the mean ray direction keeps it the true aperture cone,
        which is field-independent; on-axis (mean ≈ z) it's unchanged."""
        dl = self.d[self.alive]
        dl = dl / np.linalg.norm(dl, axis=1, keepdims=True)
        if self.chief_dir is not None:                      # explicit chief ray (aimed at stop centre)
            axis = np.asarray(self.chief_dir, float)
        else:                                               # fallback: bundle mean direction
            axis = dl.mean(axis=0)
        axis = axis / np.linalg.norm(axis)
        ang = np.arccos(np.clip(dl @ axis, -1.0, 1.0))
        return float(np.sin(ang.max()))

    def output_diameter(self):
        """Diameter [mm] of the output beam at the last surface (2 x max exit-ray height).

        For an afocal system (telescope / beam expander) the ratio of input to
        output diameter is the angular magnification.
        """
        al = self.alive
        return float(2.0 * np.hypot(self.xp[al], self.yp[al]).max())

    def divergence_mrad(self):
        """RMS angular spread [mrad] of the output rays about the axis.

        The collimation-quality metric, complementary to ``rms_spot``: 0 means a
        perfectly parallel (collimated) output beam. Meaningful for afocal /
        collimating systems (telescopes, beam expanders, collimators); for a
        *focusing* system this is just the convergence cone, not an error.
        """
        d = self.d[self.alive]
        ang = np.arctan2(np.hypot(d[:, 0], d[:, 1]), d[:, 2])   # each ray's tilt off-axis
        return float(np.std(ang) * 1000.0)

    # --- analyses (implemented in analyses.py / physicaloptics.py) ---
    def layout(self, plot=True):
        """2-D layout of surfaces + rays (see optray.analyses.layout)."""
        from . import analyses; return analyses.layout(self, plot)

    def spot(self, airy=True, plot=True, plane=None):
        """Spot diagram + RMS/GEO radius + Airy disk (see optray.analyses.spot). ``plane`` evaluates at
        a given z [mm] instead of best focus (e.g. ``system.image_plane_z`` for the flat sensor)."""
        from . import analyses; return analyses.spot(self, airy, plot, plane=plane)

    def wavefront(self, plot=True):
        """Exit-pupil OPD map + RMS wavefront (see optray.analyses.wavefront)."""
        from . import analyses; return analyses.wavefront(self, plot)

    def zernike(self, plot=True):
        """Zernike decomposition of the wavefront (see optray.analyses.zernike)."""
        from . import analyses; return analyses.zernike(self, plot)

    def interferogram(self, tilt=0.0, plot=True):
        """Synthetic interferogram (fringe map) of the wavefront (see optray.analyses)."""
        from . import analyses; return analyses.interferogram(self, tilt, plot=plot)

    def through_focus(self, plot=True):
        """RMS spot vs axial defocus (see optray.analyses.through_focus)."""
        from . import analyses; return analyses.through_focus(self, plot)

    def ray_fan(self, plot=True):
        """Ray-aberration & OPD fans (see optray.analyses.ray_fan)."""
        from . import analyses; return analyses.ray_fan(self, plot)

    def encircled_energy(self, plot=True, plane=None):
        """Encircled-energy curve (see optray.physicaloptics.encircled_energy). ``plane`` [mm] evaluates off best focus."""
        from . import physicaloptics as po; return po.encircled_energy(self, plot, plane=plane)

    def psf(self, plot=True, plane=None):
        """Physical-optics PSF + Strehl (see optray.physicaloptics.psf). ``plane`` [mm] evaluates off best focus."""
        from . import physicaloptics as po; return po.psf(self, plot, plane=plane)

    def mtf(self, plot=True, plane=None):
        """Modulation transfer function (see optray.physicaloptics.mtf). ``plane`` [mm] evaluates off best
        focus — e.g. the MTF a flat sensor sees on a curved field (includes the defocus)."""
        from . import physicaloptics as po; return po.mtf(self, plot, plane=plane)

    def coupling(self, mode) -> float:
        """Power overlap (0..1) with a target mode (see optray.physicaloptics.coupling)."""
        from . import physicaloptics as po; return po.coupling(self, mode)
