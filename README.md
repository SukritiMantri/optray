# optray

**An exact, thick-lens, non-paraxial sequential optical ray tracer — with off-axis field analysis, polychromatic tracing, a physical-optics PSF/MTF, Zernike decomposition, constrained optimization, a full tolerancing stack (sensitivity + Monte-Carlo yield), and thin-film coatings + polarization ray tracing — written from scratch in Python.**

> **Status: v0.4 (pre-1.0, in active development).** The physics engine is validated against Zemax on reference designs; the analysis, optimization, tolerancing, and coatings + polarization layers are complete and tested (**164 passing tests**). The API is still settling.

`optray` traces real, thick lenses with **exact vector Snell refraction** (no paraxial approximation) on **general surfaces** (spherical, conic, even-asphere, cylindrical, flat), across **field and wavelength**, and turns the result into the analyses an optical designer actually uses — spot diagrams, ray/OPD fans, wavefront maps, Zernike coefficients, physical-optics PSF + Strehl, MTF, distortion — plus **constrained optimization**, a **manufacturing tolerancing** suite (alignment + fabrication sensitivity and Monte-Carlo yield with compensators), and an energy/polarization layer with **multilayer coatings** (Fresnel + transfer-matrix R/T) and **polarization ray tracing** (Jones elements, diattenuation/retardance, vector PSF). Built from first principles: the point is to *understand* the physics end-to-end, not just operate a commercial tool.

## Quickstart

**Single wavelength, on-axis — a cemented achromat:**

```python
import optray as ot

lens = ot.System(wavelength_nm=587.6)                       # d-line
lens.add(radius=61.47,  thickness=6.0,  glass="N-BK7", semi_dia=12)
lens.add(radius=-43.16, thickness=2.5,  glass="N-SF2", semi_dia=12)   # cemented
lens.add(radius=-543.3, thickness=95.0, glass="air",   semi_dia=12)

res = lens.trace(ot.Collimated(diameter=10, n_rays=2000))   # f/15 at EFL 151 mm
res.spot(airy=True)          # spot diagram + Airy-disk reference
res.wavefront()              # OPD map + RMS in waves
print(res.rms_waves, res.psf().strehl)                      # ~0.03 waves, Strehl ~0.97

lens.optimize(vary=["s1.radius", "s3.radius"], minimize="rms_wavefront")
```

**Off-axis + polychromatic — a Cooke triplet across three fields and three colours:**

```python
import optray as ot

lens = ot.System(wavelength_nm=[486.1, 587.6, 656.3])       # F, d, C
lens.set_primary(1)                                         # d-line is primary
lens.add(radius=40.1,   thickness=6.0,  glass="N-SK16", semi_dia=15)
lens.add(radius=-537.0, thickness=10.0, glass="air",    semi_dia=15)
lens.add(radius=-47.0,  thickness=1.0,  glass="F2",     semi_dia=10)
lens.add(radius=40.0,   thickness=10.8, glass="air",    semi_dia=4.7, stop=True)
lens.add(radius=234.5,  thickness=6.0,  glass="N-SK16", semi_dia=12.5)
lens.add(radius=-37.9,  thickness=70.0, glass="air",    semi_dia=12.5)
lens.set_fields([(0, 0), (0, 14), (0, 20)])                # on-axis, mid, edge

lens.focus()                 # place the single image plane (Zemax-style Quick Focus)
res = lens.trace(ot.Pupil(n_rays=2000))
res[2].primary.spot()        # edge-field spot diagram
res[2].primary.mtf()         # MTF at the edge field
res.distortion()             # chief-ray distortion vs field
```

**Tolerancing — how sensitive is the build, and what's the yield?**

```python
# elements are (first, last) surface ranges; fab tolerances hit radius/thickness/index per surface
ELEMS = [(1, 2), (3, 4), (5, 6)]
FAB   = {"radius": 0.1, "thickness": 0.05, "index": 0.0005}

# 1) sensitivity — rank every alignment + fabrication DOF
sens = lens.sensitivity(ELEMS, fab_tolerances=FAB)
# or use per-surface/per-element tolerances, or the built-in realistic defaults (printed when used):
#   sens = lens.sensitivity(ELEMS, spec="default")
#   sens = lens.sensitivity(ELEMS, spec=ot.ToleranceSpec.defaults().override(surface=1, radius=0.02))
print(sens)                                          # worst-field change per DOF
sens.tornado("rms_waves")                            # which tolerance hurts most?

# 2) Monte-Carlo yield, with a back-focus (refocus) compensator
mc = lens.montecarlo(ELEMS, fab_tolerances=FAB,
                     n_trials=200, seed=0, compensate="focus")
print(mc.yield_fraction("rms_waves", 0.1, mode="delta"))   # yield vs a degradation budget
print(mc.focus_travel())                                   # is the refocus mechanically feasible?

# 3) yield against a spec sheet — each criterion + the combined all-pass yield
mc.report([ot.Criterion("wavefront", "rms_waves", 0.1, "delta"),
           ot.Criterion("pointing",  "boresight", 50,  "absolute")])
```

**Coatings + polarization — energy throughput, R/T spectra, and polarization state:**

```python
import optray as ot

# AR-coat a singlet and read system transmission (needs an energy/polarization trace)
ar   = ot.Coating([("MgF2", 0.25)], design_nm=550.0)        # quarter-wave MgF2 AR
lens = ot.System(wavelength_nm=587.6)
lens.add(radius=60,  thickness=4,  glass="N-BK7", semi_dia=10, stop=True, coating=ar)
lens.add(radius=-60, thickness=95, glass="air",   semi_dia=10, coating=ar)
lens.add_field(0)

res = lens.trace(ot.Pupil(n_rays=1000, polarization="unpolarized"))
print(res[0].transmission())        # throughput incl. Fresnel/coating losses (~0.97)

ar.spectrum(n_sub=1.5168).plot()    # R/T of the coating vs wavelength (the AR dip)

# polarization elements + per-ray pupil analysis
wp = ot.System(587.6)
wp.add(radius=float("inf"), thickness=2,  glass="air", semi_dia=10, stop=True,
       jones=ot.Waveplate(0.25, 45))                        # quarter-wave plate at 45°
wp.add(radius=float("inf"), thickness=10, glass="air", semi_dia=10)
wp.add_field(0)
r = wp.trace(ot.Pupil(n_rays=400, polarization="unpolarized"))
r[0].polarization()                 # diattenuation + retardance pupil maps
r[0].vector_psf()                   # polarization-resolved (vector) PSF
```

## Features (v0.4)

- **Exact non-paraxial** sequential ray trace (vector Snell + TIR), 3-D, multi-element.
- **General surfaces:** sphere / conic / even-asphere (A₄/A₆/A₈) / cylinder / flat.
- **Reflective surfaces** (`glass="mirror"`) → **mirror / catadioptric systems** (Newtonian, Cassegrain): exact reflection with automatic axis-fold, and a mirror-aware paraxial layer (`n'=−n`), so EFL / focus / analysis / tolerancing all work for reflective systems.
- **Paraxial layer:** y–nu / ABCD with real thickness — entrance & exit pupils, stop, object at finite or infinite conjugate, EFL, magnification, object/image NA, **signed image distance** (handles virtual images), **f-number**, and the **Lagrange invariant**.
- **Off-axis fields** with ray aiming (fills the stop) and an explicit **chief ray**.
- **Polychromatic:** multi-wavelength systems with per-wavelength weights and a primary line; a **Sellmeier glass catalog** (13 glasses, V_d ≈ 25–95) plus `dispersion()` curves and a `glass_map()` Abbe diagram.
- **Analyses:** layout, spot (+ Airy disk), ray/OPD fans, wavefront + RMS, **Zernike** decomposition, through-focus / best-focus, physical-optics **PSF + Strehl**, **MTF**, encircled energy, field curvature, **distortion**, lateral colour, axial colour, chromatic focal shift, interferogram.
- **System image plane + Quick-Focus:** a single physical detector plane placed by `focus()` (paraxial-seeded, real-ray refined — like Zemax's Quick Focus), so multi-field analysis is evaluated where the sensor actually sits.
- **Optimization** (SciPy) against RMS wavefront or RMS spot, weighted over all fields and wavelengths, with an optional **fixed-EFL constraint** and **per-variable bounds** (`bounds={"s1.thickness": (1, 15)}`).
- **Tilt / decenter** (coordinate-break element perturbations) → the basis for tolerancing; perturbations merge per element and clear cleanly.
- **Tolerancing suite:**
  - **Sensitivity** — perturb every **alignment** DOF (tilt/decenter/despace) and **fabrication** DOF (radius / thickness / index melt, auto-scoped per surface) to ±tolerance; ranked, per-field, worst-field, with a tornado chart.
  - **Monte-Carlo yield** — sample all DOFs jointly, with **absolute** or **degradation-budget** spec modes, per-field distributions, and a **back-focus refocus compensator** that reports the required focus travel.
  - **`ToleranceSpec`** — per-surface / per-element / per-DOF tolerances (not one global value): uniform, built-in realistic defaults (printed when used), or targeted overrides. Radius as an absolute ΔR **or** a % of \|R\| (test-plate) → per-surface ΔR.
  - **Acceptance criteria + yield** — a spec sheet of named `Criterion`s (metric + limit + absolute/degradation mode); `yield_against` reports each criterion's yield **and** the combined all-pass yield (computed per-trial, so correlated failures are handled).
  - **Inverse sensitivity** — the tolerance *budget*: for each DOF, the loosest tolerance before it alone hits your degradation limit (`mode="delta"` / `"absolute"`), found by per-DOF root-find and ranked tightest-first.
- **Coatings + polarization** (opt-in — pass `polarization=` on the source; off by default, so geometry is unchanged):
  - **Energy / throughput** — each ray carries a flux-normalized 3-D **E-field**, so `transmission()` / `reflectance()` / `throughput()` report real system efficiency and the PSF is Fresnel-apodized; `relative_illumination()` gives off-axis dimming.
  - **Multilayer coatings** — `ot.Coating(layers, design_nm)` with a transfer-matrix (characteristic-matrix) R/T computation on refracting surfaces **and** mirrors: AR coatings, dielectric **HR** stacks, beamsplitters; `Coating.spectrum()` / `spectrum_vs_angle()` plot R/T vs wavelength and angle. Real **metal mirrors** (`metal="Al"/"Ag"/"Au"`) with complex-index reflectance.
  - **Polarization ray tracing** — idealized **Jones elements** (`ot.Polarizer`, `ot.Waveplate`, `ot.JonesElement`), per-ray **diattenuation / retardance** pupil maps (`res.polarization()`), and a polarization-resolved **vector PSF** (`res.vector_psf()`).
- Immutable, self-contained trace **results** (each carries its own system snapshot and wavelength).

## Roadmap (v0.5+)

**Ghost / double-bounce** stray-light analysis (enumerated reflection paths weighted by the coating reflectance); a **propagating coordinate break** (tilted / folded / off-axis systems, building on the mirror support); general multi-DOF compensators and an MTF tolerancing criterion; a damped-least-squares optimizer with an operand/merit-function system; dispersive coating `n(λ)`; Zemax `.zmx` import; YAML/JSON save-load; a larger glass catalog. (Longer term: a non-sequential engine for illumination and scatter-based stray light.)

## Install

```bash
pip install optray
```

or, from a clone, an editable install with the dev extras:

```bash
pip install -e ".[dev]"
```

## Running the tests

```bash
PYTHONPATH=src python -m pytest -q
# quick check (skips the slow optimization test file):
PYTHONPATH=src python -m pytest -q --ignore=tests/test_v02_optimize_pupil.py
```

## License

MIT © Sukriti Mantri
