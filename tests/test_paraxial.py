"""Regression tests — glass catalog and paraxial focus of a known singlet."""
import numpy as np
import optray as ot
from optray import materials


def test_glass_index_air():
    assert materials.index("air", 587.6) == 1.0


def test_glass_index_nbk7_dline():
    # N-BK7 at the d-line (587.6 nm) is ~1.5168.
    assert abs(materials.index("N-BK7", 587.6) - 1.5168) < 2e-3


def _equiconvex_singlet(R=50.0, t=0.5):
    n = materials.index("N-BK7", 587.6)
    f_thin = R / (2 * (n - 1))
    lens = ot.System(wavelength_nm=587.6)
    lens.add(radius=R,  thickness=t,      glass="N-BK7", semi_dia=6)
    lens.add(radius=-R, thickness=f_thin, glass="air",   semi_dia=6)
    return lens, f_thin, t


def test_singlet_paraxial_focus():
    """A near-paraxial collimated beam focuses at ~ the thin-lens focal length,
    to a diffraction-scale spot with a near-flat wavefront."""
    lens, f_thin, t = _equiconvex_singlet()
    res = lens.trace(ot.Collimated(diameter=2.0, n_rays=2000))
    assert res.n_alive == 2000
    assert abs(res.best_focus - (t + f_thin)) < 0.5     # within 0.5 mm of paraxial
    assert res.rms_spot_um < 1.0                        # ~ diffraction scale
    assert res.rms_waves < 0.02                         # essentially flat


def test_paraxial_efl_matches_thick_lensmaker():
    """The y-nu paraxial EFL must match the thick-lens lensmaker equation."""
    n = materials.index("N-BK7", 587.5618)
    R1, R2, t = 50.0, -50.0, 5.0
    f_thick = 1.0 / ((n - 1) * (1 / R1 - 1 / R2 + (n - 1) * t / (n * R1 * R2)))
    lens = ot.System(wavelength_nm=587.5618)
    lens.add(radius=R1, thickness=t,    glass="N-BK7", semi_dia=6)
    lens.add(radius=R2, thickness=47.0, glass="air",   semi_dia=6)
    assert abs(lens.efl - f_thick) < 1e-3
    assert lens.bfd < lens.efl                      # thick lens: BFD < EFL


def test_spherical_aberration_grows_with_aperture():
    """Opening the aperture must increase the RMS spot (spherical aberration)."""
    lens, _, _ = _equiconvex_singlet()
    narrow = lens.trace(ot.Collimated(diameter=2.0,  n_rays=2000)).rms_spot_um
    wide   = lens.trace(ot.Collimated(diameter=20.0, n_rays=3000)).rms_spot_um
    assert wide > 20 * narrow
