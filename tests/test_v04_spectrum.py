"""v0.4 — Coating.spectrum() / spectrum_vs_angle() R/T sweeps."""
import numpy as np
import pytest
from optray.coatings import Coating, CoatingSpectrum


def test_bare_energy_conserved_and_normal_incidence():
    """Bare air->glass interface: R+T=1 everywhere, R at normal = Fresnel value."""
    s = Coating(layers=[]).spectrum(n0=1.0, n_sub=1.52, aoi_deg=0.0)
    assert isinstance(s, CoatingSpectrum)
    assert np.allclose(s.R + s.T, 1.0, atol=1e-12)
    assert np.allclose(s.A, 0.0, atol=1e-12)
    assert s.R[0] == pytest.approx(((1 - 1.52) / (1 + 1.52)) ** 2, abs=1e-9)


def test_ar_dip_at_design_wavelength():
    """A quarter-wave MgF2 AR bottoms out at its 550 nm design point (R ~ 0.013)."""
    ar = Coating(layers=[("MgF2", 0.25)], design_nm=550.0)
    s = ar.spectrum(n0=1.0, n_sub=1.52, wavelengths=np.linspace(400, 750, 351))
    imin = int(np.argmin(s.R))
    assert s.x[imin] == pytest.approx(550.0, abs=1.0)
    assert s.R[imin] < 0.02
    assert np.allclose(s.R + s.T, 1.0, atol=1e-12)


def test_hr_stopband_high_reflectance():
    """A (TiO2/SiO2) quarter-wave stack reflects >99% at its design wavelength."""
    hr = Coating(layers=[("TiO2", 0.25), ("SiO2", 0.25)] * 8, design_nm=550.0)
    s = hr.spectrum(n0=1.0, n_sub=1.52, wavelengths=np.linspace(400, 750, 351))
    assert s.R.max() > 0.99
    assert s.x[int(np.argmax(s.R))] == pytest.approx(550.0, abs=2.0)


def test_absorbing_metal_film_has_positive_absorptance():
    """A thin (absorbing) Al film splits into R, T and a positive absorptance A."""
    s = Coating(layers=[("Al", 15.0, "nm")]).spectrum(
        n0=1.0, n_sub=1.52, wavelengths=np.array([550.0]))
    assert s.A[0] > 0.05
    assert s.R[0] + s.T[0] + s.A[0] == pytest.approx(1.0, abs=1e-9)


def test_angle_sweep_brewster_and_energy():
    """vs-angle sweep: p reflectance vanishes at Brewster, R+T=1 for the lossless case."""
    s = Coating(layers=[]).spectrum_vs_angle(
        n0=1.0, n_sub=1.52, wl=550.0, angles_deg=np.linspace(0, 80, 801))
    assert s.xlabel.startswith("angle")
    ib = int(np.argmin(s.R_p))
    assert s.x[ib] == pytest.approx(np.degrees(np.arctan(1.52)), abs=0.2)
    assert s.R_p[ib] < 1e-4
    assert np.allclose(s.R + s.T, 1.0, atol=1e-9)


def test_shapes_match_input_grid():
    n = 37
    s = Coating(layers=[("MgF2", 0.25)]).spectrum(
        wavelengths=np.linspace(450, 650, n))
    for arr in (s.x, s.R_s, s.R_p, s.T_s, s.T_p, s.R, s.T, s.A):
        assert arr.shape == (n,)
