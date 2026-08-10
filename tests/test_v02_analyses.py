"""v0.2 analyses: Zernike, MTF, ray/OPD fans, encircled energy, off-axis wavefront."""
import numpy as np
import optray as ot
from optray import materials
from optray.analyses import _zernike_basis, _ZERNIKE_NAMES


def _fast_singlet(stop_diam=12.0):
    s = ot.System(587.6)
    s.add(radius=50,  thickness=0.5,  glass="N-BK7", semi_dia=6, stop=True)
    s.add(radius=-50, thickness=48.4, glass="air",   semi_dia=6)
    return s, ot.Collimated(diameter=stop_diam, n_rays=3000)


def test_zernike_recovers_synthetic_exactly():
    rng = np.random.default_rng(0)
    r = np.sqrt(rng.random(4000)); th = rng.random(4000) * 2 * np.pi
    Z = _zernike_basis(r, th)
    true = np.zeros(15); true[3], true[5], true[7], true[10] = 0.5, 0.3, -0.4, 0.25
    coef, *_ = np.linalg.lstsq(Z, Z @ true, rcond=None)
    assert np.allclose(coef, true, atol=1e-6)


def test_zernike_parseval_and_dominant():
    s, src = _fast_singlet()
    res = s.trace(src)
    z = res.zernike(plot=False)
    ssq = np.sqrt(sum(v * v for k, v in z.coeffs.items() if k != "piston"))
    assert abs(ssq - res.rms_waves) < 0.03 * res.rms_waves          # Parseval
    assert "spherical" in [n for n, _ in z.dominant(2)]             # fast singlet → spherical


def test_offaxis_wavefront_and_zernike():
    s = ot.System(587.6)
    s.add(radius=50, thickness=6, glass="N-BK7", semi_dia=18)
    s.add(radius=-50, thickness=10, glass="air", semi_dia=18)
    s.add(radius=float("inf"), thickness=45, semi_dia=5, stop=True)
    s.set_fields([0, 6])
    mfr = s.trace(ot.Pupil(n_rays=2500))
    assert mfr[1].rms_waves > mfr[0].rms_waves                      # aberration grows off-axis
    dom = [n for n, _ in mfr[1].zernike(plot=False).dominant(3)]
    assert ("coma_y" in dom) or ("astig_0" in dom)                 # off-axis aberrations


def test_mtf_diffraction_limited_and_collapse():
    s, _ = _fast_singlet()
    good = s.trace(ot.Collimated(diameter=2.0, n_rays=3000)).mtf(plot=False)   # near perfect
    assert good.cutoff > 0
    assert good.sagittal[0] > 0.98                                  # MTF(0) = 1
    j90 = np.argmin(np.abs(good.freq - 0.9 * good.cutoff))
    assert good.sagittal[j90] < 0.2                                 # ~0 near cutoff
    bad = s.trace(ot.Collimated(diameter=16.0, n_rays=3000)).mtf(plot=False)   # aberrated
    j20 = np.argmin(np.abs(bad.freq - 0.2 * bad.cutoff))
    jg = np.argmin(np.abs(good.freq - 0.2 * good.cutoff))
    assert bad.sagittal[j20] < good.sagittal[jg]                    # aberration collapses MTF


def test_interferogram():
    s, src = _fast_singlet(stop_diam=20.0)                          # lots of spherical → fringes
    ig = s.trace(ot.Collimated(diameter=20.0, n_rays=4000)).interferogram(plot=False)
    fin = ig.intensity[np.isfinite(ig.intensity)]
    assert ig.intensity.shape == (240, 240)
    assert fin.min() >= -1e-9 and fin.max() <= 1.0 + 1e-9           # two-beam intensity in [0,1]
    assert ig.pv_waves > ig.rms_waves > 0                           # aberrated wavefront
    # corners (outside the unit pupil) are masked
    assert not np.isfinite(ig.intensity[0, 0])
    igt = s.trace(ot.Collimated(diameter=20.0, n_rays=4000)).interferogram(tilt=6, plot=False)
    assert igt.tilt_waves == 6


def test_ray_fan_and_encircled_energy():
    s, src = _fast_singlet()
    res = s.trace(src)
    fan = res.ray_fan(plot=False)
    assert len(fan.py) > 20 and len(fan.py) == len(fan.ey) == len(fan.opd_y)
    ee = res.encircled_energy(plot=False)
    assert np.all(np.diff(ee.fraction) >= -1e-9)                    # monotonic
    assert ee.fraction[-1] > 0.99 and ee.r80 > 0
