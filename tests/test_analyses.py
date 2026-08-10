"""Tests for the wired analyses, physical optics, and the optimizer."""
import matplotlib
matplotlib.use("Agg")            # headless: never open a window
import numpy as np
import optray as ot
from optray import materials


def _singlet(semi_dia=12.0):
    n = materials.index("N-BK7", 587.6)
    f = 50.0 / (2 * (n - 1))
    s = ot.System(wavelength_nm=587.6)
    s.add(radius=50.0,  thickness=0.5, glass="N-BK7", semi_dia=semi_dia)
    s.add(radius=-50.0, thickness=f,   glass="air",   semi_dia=semi_dia)
    return s


def test_spot_diffraction_limited_when_narrow():
    """A tiny aperture is diffraction-limited (geo spot <= Airy); a fast one is not."""
    narrow = _singlet().trace(ot.Collimated(diameter=2.0, n_rays=1500)).spot(plot=False)
    wide = _singlet().trace(ot.Collimated(diameter=18.0, n_rays=1500)).spot(plot=False)
    assert narrow.airy_um > 0
    assert narrow.diffraction_limited
    assert not wide.diffraction_limited
    assert wide.rms_um > narrow.rms_um


def test_wavefront_rms_matches_result():
    """analyses.wavefront RMS agrees with TraceResult.rms_waves."""
    res = _singlet().trace(ot.Collimated(diameter=14.0, n_rays=1500))
    wf = res.wavefront(plot=False)
    assert abs(wf.rms_waves - res.rms_waves) < 1e-6
    assert wf.opd.shape == wf.x.shape == wf.y.shape


def test_psf_strehl_bounds_and_trend():
    """Strehl in (0, 1]; near-paraxial ~1, fast/aberrated much smaller."""
    good = _singlet().trace(ot.Collimated(diameter=2.0, n_rays=1500)).psf(plot=False)
    bad = _singlet().trace(ot.Collimated(diameter=18.0, n_rays=1500)).psf(plot=False)
    assert 0.0 < bad.strehl <= good.strehl <= 1.0 + 1e-9
    assert good.strehl > 0.8
    assert bad.strehl < 0.2


def test_coupling_is_a_valid_fraction():
    res = _singlet().trace(ot.Collimated(diameter=6.0, n_rays=1500))
    eta = res.coupling(ot.GaussianMode(waist_um=3.0))
    assert 0.0 <= eta <= 1.0


def test_through_focus_minimizes_at_best_focus():
    res = _singlet().trace(ot.Collimated(diameter=14.0, n_rays=1500))
    dz, rms = res.through_focus(plot=False)
    assert abs(dz[int(np.argmin(rms))]) <= abs(dz).max() * 0.25   # min near zero defocus


def test_window_preserves_collimation():
    """A plane-parallel plate must not change collimation or beam width."""
    w = ot.System(wavelength_nm=587.6)
    w.add(radius=float("inf"), thickness=5.0,  glass="N-BK7", semi_dia=15)
    w.add(radius=float("inf"), thickness=10.0, glass="air",   semi_dia=15)
    res = w.trace(ot.Collimated(diameter=20.0, n_rays=3000))
    assert res.divergence_mrad() < 1e-3           # still collimated
    assert abs(res.output_diameter() - 20.0) < 0.1


def test_telescope_is_afocal_and_magnifies():
    """A Keplerian telescope: collimated out (small divergence) and ~5x compression."""
    n = materials.index("N-BK7", 587.6)
    K = 2 * (n - 1)                               # |R| = K*f for a thin equi lens
    s = ot.System(wavelength_nm=587.6)
    s.add(radius=+K*200, thickness=1.5,   glass="N-BK7", semi_dia=12)
    s.add(radius=-K*200, thickness=240.0, glass="air",   semi_dia=12)
    s.add(radius=+K*40,  thickness=1.5,   glass="N-BK7", semi_dia=6)
    s.add(radius=-K*40,  thickness=25.0,  glass="air",   semi_dia=6)
    res = s.trace(ot.Collimated(diameter=20.0, n_rays=3000))
    assert res.divergence_mrad() < 1.5            # near-collimated output
    mag = 20.0 / res.output_diameter()
    assert 4.4 < mag < 5.2                        # ~ f_obj/f_eye = 5x


def test_optimizer_aspherizes_to_reduce_wavefront():
    """Varying a front-surface conic must strongly cut the wavefront error."""
    lens = _singlet()
    src = ot.Collimated(diameter=16.0, n_rays=1200)
    before = lens.trace(src).rms_waves
    out = lens.optimize(vary=["s1.conic"], minimize="rms_wavefront", source=src)
    after = lens.trace(src).rms_waves
    assert after < 0.3 * before          # near diffraction-limited from one conic
    assert out.cost < out.cost0
    assert lens.s(1).conic < -3.0
