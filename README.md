# optray

**An exact, thick-lens, non-paraxial sequential optical ray tracer — with off-axis field analysis, polychromatic tracing, a physical-optics PSF/MTF, Zernike decomposition, and constrained optimization — written from scratch in Python.**

> **Status: v0.2 (in development).** The physics engine is validated against Zemax on reference cases; the analysis and optimization layers are complete and tested (65 passing tests). The API is still settling (pre-1.0).

`optray` traces real, thick lenses with **exact vector Snell refraction** (no paraxial approximation) on **general surfaces** (spherical, conic, even-asphere, cylindrical, flat), across **field and wavelength**, and turns the result into the analyses an optical designer actually uses: spot diagrams, ray/OPD fans, wavefront maps, Zernike coefficients, a physical-optics PSF + Strehl, MTF, distortion, and RMS-wavefront/spot optimization at a **constrained focal length**.

## Quickstart

**Single wavelength, on-axis — a cemented achromat:**

```python
import optray as ot

lens = ot.System(wavelength_nm=587.6)                       # d-line
lens.add(radius=61.47,  thickness=6.0,  glass="N-BK7", semi_dia=12)
lens.add(radius=-43.16, thickness=2.5,  glass="N-SF2", semi_dia=12)   # cemented
lens.add(radius=-543.3, thickness=95.0, glass="air",   semi_dia=12)

res = lens.trace(ot.PointSource(na=0.10, n_rays=2000))
res.spot(airy=True)          # spot diagram + Airy-disk reference
res.wavefront()              # OPD map + RMS in waves
print(res.rms_waves, res.psf().strehl)

lens.optimize(vary=["s1.radius", "s3.radius", "s1.conic"], minimize="rms_wavefront")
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

res = lens.trace(ot.Pupil(n_rays=2000))
res[2].primary.spot()        # edge-field spot diagram
res[2].primary.mtf()         # MTF at the edge field
res.distortion()             # chief-ray distortion vs field

# recover/optimize while holding the focal length fixed
efl0 = lens.efl
lens.optimize(vary=["s1.radius", "s2.radius", "s5.radius", "s6.radius"],
              minimize="rms_spot", source=ot.Pupil(n_rays=400), target_efl=efl0)
```

## Features (v0.2)

- **Exact non-paraxial** sequential ray trace (vector Snell + TIR), 3-D, multi-element.
- **General surfaces:** sphere / conic / even-asphere (A₄/A₆/A₈) / cylinder / flat.
- **Paraxial layer:** y–nu / ABCD with real thickness — entrance & exit pupils, stop, object at finite or infinite conjugate, EFL, magnification, object/image NA.
- **Off-axis fields** with ray aiming (fills the stop) and an explicit **chief ray**.
- **Polychromatic:** multi-wavelength systems with per-wavelength weights and a primary line; a **Sellmeier glass catalog** (13 glasses, V_d ≈ 25–95) plus `dispersion()` curves and a `glass_map()` Abbe diagram.
- **Analyses:** layout, spot (+ Airy disk), ray/OPD fans, wavefront + RMS, **Zernike** decomposition, through-focus / best-focus, physical-optics **PSF + Strehl**, **MTF**, encircled energy, field curvature, **distortion**, lateral colour, axial colour, chromatic focal shift, interferogram.
- **Optimization** (SciPy) against RMS wavefront or RMS spot, weighted over all fields and wavelengths, with an optional **fixed-EFL constraint**.
- Immutable, self-contained trace **results** (each carries its own system snapshot and wavelength).
- Optional generic **mode-overlap** coupling (fiber/waveguide into any target field).

## Roadmap (v0.3+)

Tilts / decenters (coordinate breaks) → folded and mirror systems; tolerancing + Monte-Carlo yield; optical coatings (thin-film transmission/reflectance); polarization ray tracing; non-sequential / stray-light tracing; a damped-least-squares optimizer with an operand/merit system; Zemax `.zmx` import; YAML/JSON save-load; a larger glass catalog.

## Install

```bash
pip install -e ".[dev]"
```

## Running the tests

```bash
PYTHONPATH=src python -m pytest -q
# quick check (skips the slow optimization tests):
PYTHONPATH=src python -m pytest -q --ignore=tests/test_v02_optimize_pupil.py
```

## License

MIT © Sukriti Mantri
