# optray

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25366020.svg)](https://doi.org/10.5281/zenodo.25366020)

**A thick-lens, non-paraxial sequential optical ray tracer and lens-design toolkit — off-axis and polychromatic analysis, physical-optics PSF/MTF, Zernike decomposition, damped-least-squares optimization, a tolerancing stack (sensitivity + Monte-Carlo yield), thin-film coatings + polarization ray tracing, and double-bounce ghost analysis — written in Python.**

> **Status: v0.6 (pre-1.0, in active development).** The analysis, optimization (scalar **and** damped-least-squares), tolerancing (now with **general multi-DOF compensators**), coatings + polarization, and ghost layers are implemented and tested (**237 passing tests**). The API is still settling.

`optray` traces real, thick lenses with **vector Snell refraction** (no paraxial approximation) on **general surfaces** (spherical, conic, even-asphere, cylindrical, flat), across **field and wavelength**, and turns the result into common optical-design analyses — spot diagrams, ray/OPD fans, wavefront maps, Zernike coefficients, physical-optics PSF + Strehl, MTF, distortion — plus **optimization** (a scalar-metric optimizer *and* a **damped-least-squares** engine with a multi-operand, flat-sensor-aware merit), a **manufacturing tolerancing** suite (alignment + fabrication sensitivity and Monte-Carlo yield with compensators), an energy/polarization layer with **multilayer coatings** (Fresnel + transfer-matrix R/T) and **polarization ray tracing** (Jones elements, diattenuation/retardance, vector PSF), and **ghost analysis** (double-bounce reflection-path stray light). Built from first principles, to understand the physics end-to-end.

## Quickstart

**Single wavelength, on-axis — a cemented achromat:**

```python
import optray as ot

lens = ot.System(wavelength_nm=587.6)                        # d-line
lens.add(radius=61.47,  thickness=6.0,  glass="N-BK7", semi_dia=5, stop=True)  # stop -> EPD 10, f/15
lens.add(radius=-43.16, thickness=2.5,  glass="N-SF2", semi_dia=12)            # cemented
lens.add(radius=-543.3, thickness=95.0, glass="air",   semi_dia=12)
lens.add_field(0)                                            # on-axis field

res = lens.trace(ot.Pupil(n_rays=2000))                      # f/15 at EFL 151 mm
res[0].spot(airy=True)       # spot diagram + Airy-disk reference
res[0].wavefront()           # OPD map + RMS in waves
print(res[0].rms_waves, res[0].psf().strehl)                 # ~0.03 waves, Strehl ~0.97

lens.optimize(vary=["s1.radius", "s3.radius"], minimize="rms_wavefront",
              target_efl="keep",                             # hold the 151 mm focal length
              source=ot.Pupil(n_rays=1000))
```

**Damped-least-squares optimization — aspherize a fast singlet to diffraction-limited:**

```python
import numpy as np, optray as ot

lens = ot.System(wavelength_nm=587.6)
lens.add(radius=np.inf, thickness=4.0,  glass="N-BK7", semi_dia=12.5, stop=True)  # flat front
lens.add(radius=-51.5,  thickness=95.0, glass="air",   semi_dia=12.5)             # f/4, EFL 100
lens.add_field(0); lens.focus()
print(lens.trace(ot.Pupil(n_rays=1500))[0].rms_waves)        # ~6 waves — strong spherical aberration

lens.s(1).radius = 150.0        # seed a finite front curvature (optray varies radius)
lens.s(1).asph   = [0.0]        # add one even-asphere coefficient to optimize
lens.optimize_dls(
    vary=["s1.radius", "s2.radius", "s1.asph[0]"],
    operands=[ot.Operand("efl", 100.0, weight=50),           # hold the focal length at 100 mm
              ot.Operand("wavefront", 0.0, weight=1)],        # minimize the RMS wavefront
    source=ot.Pupil(n_rays=1500))
lens.focus()
print(lens.trace(ot.Pupil(n_rays=1500))[0].rms_waves)        # ~0.005 waves — diffraction-limited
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
res[2].primary.mtf()         # MTF at the edge field (its own best focus)
res[2].primary.mtf(plane=res[0].primary.best_focus)   # ...or on the flat sensor (field-curvature defocus)
res.distortion()             # chief-ray distortion vs field
```

> `telecentricity()` is also available (object- and image-space chief-ray angle, signed, with a
> bi-telecentric check) — meaningful for telecentric designs such as the machine-vision lenses, where
> it reads ≈0. A fast camera triplet like the one above is deliberately **not** telecentric, so it is
> omitted here.

**Tolerancing — how sensitive is the build, and what's the yield?**

```python
# elements are (first, last) surface ranges; fab tolerances hit radius/thickness/index per surface
ELEMS = [(1, 2), (3, 4), (5, 6)]
FAB   = {"radius": 0.1, "thickness": 0.05, "index": 0.0005}

# 1) sensitivity — rank every alignment + fabrication DOF.
#    NOTE: fabrication DOFs are OPT-IN. Pass fab_tolerances= (or spec="default") or you get
#    ALIGNMENT ONLY (tx/ty/dx/dy/dz) — no radius/thickness/index rows.
sens = lens.sensitivity(ELEMS, fab_tolerances=FAB)
#   sens = lens.sensitivity(ELEMS, spec="default")   # built-in realistic fab+align set (printed when used)
#   sens = lens.sensitivity(ELEMS)                    # alignment-only (no fab rows)
print(sens)                                          # worst-field change per DOF
sens.tornado("rms_waves")                            # which tolerance hurts most?

# 2) Monte-Carlo yield, with compensators re-optimized per trial (Zemax-style).
#    compensate= can be "focus" (back-focus refocus), an air-gap shim / despace handle
#    ('s2.thickness' = the air space between elements 1 and 2), or a list mixing them;
#    comp_bounds limits each compensator's travel.
mc = lens.montecarlo(ELEMS, fab_tolerances=FAB, n_trials=200, seed=0,
                     compensate=["s2.thickness", "focus"],
                     comp_bounds={"s2.thickness": (-1.0, 1.0)})   # mechanical range of the shim
print(mc.yield_fraction("rms_waves", 0.1, mode="delta"))   # yield vs a degradation budget
print(mc.compensator_travel())                             # per-compensator travel — feasible?

# 3) yield against a spec sheet — each criterion + the combined all-pass yield
mc.report([ot.Criterion("wavefront", "rms_waves", 0.1, "delta"),
           ot.Criterion("pointing",  "boresight", 50,  "absolute")])

# AFOCAL systems (beam expanders, collimators): the spot criterion is the ANGULAR RMS spot [mrad],
# and `divergence` tolerances the output collimation — both afocal-correct automatically. The built-in
# `compensate="focus"` is a no-op here (no focus plane), so compensate with a lens gap instead.
#   mc = expander.montecarlo(ELEMS, fab_tolerances=FAB, n_trials=300, focus=None)
#   mc.report([ot.Criterion("wavefront",  "rms_waves",  0.07),   # Marechal lambda/14 (diffraction-limited)
#              ot.Criterion("divergence", "divergence", 0.20)])  # a few x the Gaussian floor lambda/(pi*w)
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

## Features

- **Non-paraxial** sequential ray trace (vector Snell + TIR), 3-D, multi-element.
- **General surfaces:** sphere / conic / even-asphere (A₄/A₆/A₈) / cylinder / flat.
- **Reflective surfaces** (`glass="mirror"`) → **mirror / catadioptric systems** (Newtonian, Cassegrain): reflection with automatic axis-fold, and a mirror-aware paraxial layer (`n'=−n`), so EFL / focus / analysis / tolerancing work for reflective systems.
- **Paraxial layer:** y–nu / ABCD with real thickness — entrance & exit pupils, stop, object at finite or infinite conjugate, EFL, magnification, object/image NA, **signed image distance** (handles virtual images), **f-number**, and the **Lagrange invariant**. The full **system ABCD matrix** is exposed via `System.abcd()` (built from the real thick surfaces), plus an `ABCD` namespace of element matrices — `ABCD.free_space` / `thin_lens` / `refraction` — the matrix for Gaussian-beam `q` propagation and afocal/telescope design.
- **Off-axis fields** with ray aiming (fills the stop) and an explicit **chief ray**.
- **Polychromatic:** multi-wavelength systems with per-wavelength weights and a primary line; a **Sellmeier glass catalog** (13 glasses, V_d ≈ 25–95) plus `dispersion()` curves and a `glass_map()` Abbe diagram.
- **Analyses:** layout, spot (+ Airy disk), ray/OPD fans, wavefront + RMS, **Zernike** decomposition, through-focus / best-focus, physical-optics **PSF + Strehl**, **MTF**, encircled energy (spot, PSF, MTF and encircled energy each take an optional `plane=` to evaluate off the field's best focus — e.g. the spot/MTF a **flat sensor** actually sees on a curved field, or a fixed image plane, defocus included), field curvature, **distortion**, **telecentricity** (object- and image-space chief-ray angle, with a bi-telecentric check), lateral colour, axial colour, chromatic focal shift, interferogram.
- **System image plane + Quick-Focus:** a single physical detector plane placed by `focus()` (paraxial-seeded, real-ray refined — like Zemax's Quick Focus), so multi-field analysis is evaluated where the sensor actually sits.
- **Afocal image space** (`System(..., afocal=True)`, like Zemax's checkbox): for collimated-output systems (beam expanders, collimators, telescopes) the image-space metrics become **angular** — the spot is the RMS ray-angle spread in **mrad** (`spot()` / `rms_spot_mrad`, with an angular Airy radius `1.22·λ/D`) and the wavefront is referenced to a **plane wave** instead of a focus (`wavefront()` / `rms_waves`), avoiding the spurious defocus a finite focus reference would inject. `focus()` is a no-op and EFL / image distance are `inf`. Collimation quality also reads directly from `divergence_mrad()`.
- **Optimization — two engines:**
  - **Scalar metric** (SciPy Powell/Nelder-Mead) against RMS wavefront or RMS spot, weighted over all fields and wavelengths, with an optional **fixed-EFL constraint** and **per-variable bounds** (`bounds={"s1.thickness": (1, 15)}`).
  - **Damped least squares** (Levenberg–Marquardt) over a **multi-operand merit** (`System.optimize_dls`): `Operand`s for EFL, f/#, **magnification** (ABCD-based — transverse for finite conjugates, beam/angular ratio for afocal), spot, wavefront, field curvature, **distortion**, **telecentricity** (object- and image-space), **divergence** (output collimation / afocal) and thickness, each **plane-aware** (minimize on a **common flat sensor** or per-field focus) with `=`/`<`/`>` targets and weights — or a friendly `targets={'efl':49.45,'spot':'min'}` shortcut. Succeeds on field-curvature-limited designs where the scalar optimizer stalls. (`best_focus` is now closed-form, so the merit is smooth and fast.)
- **Tilt / decenter** (coordinate-break element perturbations) → the basis for tolerancing; perturbations merge per element and clear cleanly.
- **Tolerancing suite:**
  - **Sensitivity** — perturb every **alignment** DOF (tilt/decenter/despace) and **fabrication** DOF (radius / thickness / index melt, auto-scoped per surface) to ±tolerance; ranked, per-field, worst-field, with a tornado chart.
  - **Monte-Carlo yield** — sample all DOFs jointly, with **absolute** or **degradation-budget** spec modes, per-field distributions, and **general compensators** (`compensate=`): each perturbed trial re-optimizes the designated DOFs to recover performance (Zemax-style) — the back-focus refocus (`"focus"`), an air-gap shim / element despace (a parameter handle like `'s3.thickness'`), or a list mixing them — with mechanical travel limits (`comp_bounds`) and per-compensator travel reporting (`result.compensator_travel()`).
  - **`ToleranceSpec`** — per-surface / per-element / per-DOF tolerances (not one global value): uniform, built-in realistic defaults (printed when used), or targeted overrides. Radius as an absolute ΔR **or** a % of \|R\| (test-plate) → per-surface ΔR.
  - **Acceptance criteria + yield** — a spec sheet of named `Criterion`s (metric `rms_waves` / `rms_spot` / `divergence` / `boresight`, + limit + absolute/degradation mode); `yield_against` reports each criterion's yield **and** the combined all-pass yield (computed per-trial, so correlated failures are handled). For an **afocal** system the spot criterion is the **angular** RMS spot [mrad] and `divergence` tolerances the output collimation — both afocal-correct automatically.
  - **Inverse sensitivity** — the tolerance *budget*: for each DOF, the loosest tolerance before it alone hits your degradation limit (`mode="delta"` / `"absolute"`), found by per-DOF root-find and ranked tightest-first.
- **Coatings + polarization** (opt-in — pass `polarization=` on the source; off by default, so geometry is unchanged):
  - **Energy / throughput** — each ray carries a flux-normalized 3-D **E-field**, so `transmission()` / `reflectance()` / `throughput()` report real system efficiency and the PSF is Fresnel-apodized; `relative_illumination()` gives off-axis dimming.
  - **Multilayer coatings** — `ot.Coating(layers, design_nm)` with a transfer-matrix (characteristic-matrix) R/T computation on refracting surfaces **and** mirrors: AR coatings, dielectric **HR** stacks, beamsplitters; `Coating.spectrum()` / `spectrum_vs_angle()` plot R/T vs wavelength and angle. Real **metal mirrors** (`metal="Al"/"Ag"/"Au"`) with complex-index reflectance.
  - **Polarization ray tracing** — idealized **Jones elements** (`ot.Polarizer`, `ot.Waveplate`, `ot.JonesElement`), per-ray **diattenuation / retardance** pupil maps (`res.polarization()`), and a polarization-resolved **vector PSF** (`res.vector_psf()`).
- **Ghosts** (v0.5) — double-bounce **reflection-path stray light**: `System.ghosts()` enumerates every two-surface reflection path, traces each as a sequential path, and weights brightness by the Fresnel/coating reflectance (AR coatings suppress ghosts ~9×).
- Immutable, self-contained trace **results** (each carries its own system snapshot and wavelength).

## Roadmap (v0.6+)

**Near term:** an MTF tolerancing criterion; next-tier DLS operands (lateral/axial colour, edge-thickness — distortion and divergence done); dispersive coating `n(λ)`; a larger glass catalog.

**The major next direction — a non-sequential (NSQ) engine.** A second engine that casts rays into a 3-D scene, finds the nearest object hit (no fixed surface order), and **splits** each hit into power-carrying children (reflected + transmitted) that land on detectors — for illumination, light-guide / TIR, beamsplitters, and scatter-based **stray-light** analysis. This is future work and **not part of this release**.

## Updates

- **General multi-DOF tolerancing compensators (v0.6, 2026-11-13).** `montecarlo` /
  `sensitivity` `compensate=` now accepts, besides `"focus"` (back-focus refocus), any **parameter
  handle** (`'s3.thickness'` — an air-gap shim / element despace) or a **list** mixing them. Each
  perturbed case re-optimizes the designated compensators to recover performance before scoring
  (Zemax-style): Quick-Focus for `focus`, a 1-D search for one gap, Nelder–Mead for ≥2 — run at a coarse
  `comp_rays` with the trial scored at full `n_rays`. Mechanical limits via `comp_bounds={handle:(lo,hi)}`;
  per-compensator travel via `result.compensator_travel()` (`focus_travel()` still works). The detector is
  held fixed unless `focus` is a compensator (shimming an internal gap moves the lenses, not the sensor).

- **`spot()` takes an optional `plane=` (v0.6).** Like `mtf` / `psf` / `encircled_energy`, the spot
  diagram can now be evaluated at any axial plane — `spot(plane=system.image_plane_z)` gives the spot on
  the common flat sensor (defocus included) rather than each field's own best focus (`plane=None`, the
  unchanged default).

## Corrections / fixes

- **Polychromatic spot can overlay the Airy disk (2026-11-11).** `polychromatic_spot(airy=True)` (the new
  default) records the primary-wavelength Airy radius and draws it as a dashed reference ring on the spot
  plot, matching the monochromatic `spot(airy=True)`. Pass `airy=False` to omit the ring; `plot=False` still
  returns the data (now carrying `.airy_um`).

- **Wavefront OPD now includes the image-space refractive index (2026-11-05).** The RMS wavefront error
  measures each ray's optical path to the image point as `OPL_through_system + n_image · (final segment)`.
  The final surface→image segment used to be counted as geometric distance (an implicit `n = 1`), which was
  exact for an image in air but wrong when the image forms in another medium (immersion / oil objective,
  image inside glass). It is now scaled by the image-space index, captured at trace time (so it is
  mirror-aware) and exposed as `TraceResult.n_image`. Air-space results are unchanged (`n_image = 1.0`).

## Install

```bash
# from GitHub (not yet on PyPI):
pip install git+https://github.com/SukritiMantri/optray.git
```

or clone and install editable, with the dev extras:

```bash
git clone https://github.com/SukritiMantri/optray.git
cd optray
pip install -e ".[dev]"
```

## Examples

Worked, runnable notebooks are in [`Examples_github/`](Examples_github/) — a singlet end-to-end, bending
vs aspherizing, a tolerancing study, and an achromatic doublet.
Each has its plots saved (so GitHub renders them inline); see the folder's README to run them yourself.

## Running the tests

```bash
PYTHONPATH=src python -m pytest -q
# quick check (skips the slow optimization test file):
PYTHONPATH=src python -m pytest -q --ignore=tests/test_v02_optimize_pupil.py
```

## Feedback

Bug reports and suggestions are welcome — please [open an issue](https://github.com/SukritiMantri/optray/issues). This is a solo, pre-1.0 project, so the API is still changing and responses may take a while, but ideas and fixes are appreciated.

## About

`optray` is a personal project by **Sukriti Mantri**, built from first principles to explore optical design, ray tracing, and the analysis / optimization / tolerancing tools a lens designer uses. I'm a **computational scientist** (computational materials background), and I'm **open to opportunities in photonics, optics, computational materials, and scientific software** — reach me on [LinkedIn](https://www.linkedin.com/in/sukriti-mantri-3901311b1/).

## Citation

If you use `optray` in your work, please cite it via its DOI:

> Mantri, S. *optray* (v0.6.0). Zenodo. https://doi.org/10.5281/zenodo.25366020

A machine-readable [`CITATION.cff`](CITATION.cff) is included, so GitHub's **"Cite this repository"** button generates the citation for you. The DOI above is the *concept* DOI and always resolves to the latest release.

## License

MIT © Sukriti Mantri
