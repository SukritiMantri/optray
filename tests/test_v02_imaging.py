"""Image point, paraxial magnification, and off-axis PSF re-centering."""
import numpy as np
import optray as ot


def _finite_singlet(semi_dia=12.0):
    s = ot.System(587.6, object_distance=200.0, field_type="height")
    s.add(radius=50, thickness=4, glass="N-BK7", semi_dia=semi_dia, stop=True)
    s.add(radius=-50, thickness=95, glass="air", semi_dia=semi_dia)
    s.set_fields([(0, 0), (0, 5)])
    return s


def test_image_point_on_and_off_axis():
    res = _finite_singlet().trace(ot.Pupil(n_rays=1500))
    xc0, yc0 = res[0].image_point
    xc1, yc1 = res[1].image_point
    assert abs(xc0) < 1e-2 and abs(yc0) < 1e-2        # on-axis image ~ (0,0)
    assert yc1 < -0.5                                 # off-axis field images inverted (−y)
    assert res[1].image_height > 0.5


def test_paraxial_magnification_matches_real_ray():
    s = _finite_singlet()
    m = s.magnification()
    assert m < 0                                      # inverted (real image, finite conjugate)
    _, yc = s.trace(ot.Pupil(n_rays=1500))[1].image_point
    m_real = yc / 5.0
    assert abs(m - m_real) < 0.03                     # paraxial ≈ real-ray (distortion aside)


def test_magnification_zero_for_object_at_infinity():
    s = ot.System(587.6)
    s.add(radius=50, thickness=4, glass="N-BK7", semi_dia=12, stop=True)
    s.add(radius=-50, thickness=95, glass="air", semi_dia=12)
    assert s.magnification() == 0.0


def test_image_na_is_field_independent():
    # image_na is the cone half-angle about the CHIEF ray, not the axis, so it stays
    # ~constant across field (the f/# doesn't change) — a 20-deg field used to inflate it ~6x
    s = ot.System(587.6)
    s.add(radius=40.1, thickness=6.0, glass="N-SK16", semi_dia=15)
    s.add(radius=-537.0, thickness=10.0, glass="air", semi_dia=15)
    s.add(radius=-47.0, thickness=1.0, glass="F2", semi_dia=10)
    s.add(radius=40.0, thickness=10.8, glass="air", semi_dia=4.7, stop=True)
    s.add(radius=234.5, thickness=6.0, glass="N-SK16", semi_dia=12.5)
    s.add(radius=-37.9, thickness=70.0, glass="air", semi_dia=12.5)
    s.set_fields([(0, 0), (0, 20)])
    res = s.trace(ot.Pupil(n_rays=1200))
    na0, na1 = res[0].image_na(), res[1].image_na()
    assert na1 < 0.1                        # true aperture cone (not the ~0.38 to-axis value)
    assert abs(na1 / na0 - 1) < 0.1         # field-independent to ~10%


def _triplet(mono=True):
    wl = 587.6 if mono else [486.1, 587.6, 656.3]
    s = ot.System(wl)
    if not mono:
        s.set_primary(1)
    s.add(radius=40.1, thickness=6.0, glass="N-SK16", semi_dia=15)
    s.add(radius=-537.0, thickness=10.0, glass="air", semi_dia=15)
    s.add(radius=-47.0, thickness=1.0, glass="F2", semi_dia=10)
    s.add(radius=40.0, thickness=10.8, glass="air", semi_dia=4.7, stop=True)
    s.add(radius=234.5, thickness=6.0, glass="N-SK16", semi_dia=12.5)
    s.add(radius=-37.9, thickness=70.0, glass="air", semi_dia=12.5)
    s.set_fields([(0, 0), (0, 20)])
    return s


def test_chief_ray_stored_and_distortion():
    s = _triplet()
    res = s.trace(ot.Pupil(n_rays=1000))
    assert res[1].chief_dir is not None and res[1].chief_P is not None   # explicit chief ray
    # image_na references the chief axis → field-independent
    assert abs(res[1].image_na() / res[0].image_na() - 1) < 0.1
    # distortion: 0 on-axis, small barrel (<2%) at 20° for this corrected triplet
    d = res.distortion(plot=False)
    assert d.percent[0] == 0.0
    assert 0 < abs(d.percent[1]) < 2.0


def test_offaxis_psf_recenters():
    # near-diffraction-limited: on-axis and off-axis Strehl must both be high
    res = _finite_singlet(semi_dia=3.0).trace(ot.Pupil(n_rays=3000))
    s_on = res[0].psf(plot=False).strehl
    s_off = res[1].psf(plot=False).strehl
    assert s_on > 0.8
    assert s_off > 0.8                                # was ~0.003 before the re-centering fix


def test_mtf_plane_argument():
    """mtf(plane=z) evaluates off the field's best focus: equals the default at best focus,
    and degrades the MTF at a defocused plane (what a flat sensor sees on a curved field)."""
    res = _finite_singlet(semi_dia=3.0).trace(ot.Pupil(n_rays=3000))
    tr = res[1].primary if hasattr(res[1], "primary") else res[1]
    zf = tr.best_focus
    nyq = 80.0
    m_best = tr.mtf(plot=False)                        # default (own best focus)
    m_same = tr.mtf(plot=False, plane=zf)             # explicit best focus -> identical
    m_defoc = tr.mtf(plot=False, plane=zf + 0.5)      # 0.5 mm defocus -> worse
    at = lambda m: float(np.interp(nyq, m.freq, m.tangential))
    assert np.isclose(at(m_best), at(m_same), atol=1e-6)
    assert at(m_defoc) < at(m_best) - 1e-3
