"""Stop-derived object NA, and optimize accepting a stop-aware Pupil source."""
import numpy as np
import optray as ot


def _finite_singlet():
    s = ot.System(587.6, object_distance=200.0, field_type="height")
    s.add(radius=50, thickness=4, glass="N-BK7", semi_dia=12, stop=True)
    s.add(radius=-50, thickness=95, glass="air", semi_dia=12)
    return s


def test_object_na_matches_stop_and_fills_it():
    s = _finite_singlet()
    na = s.object_na()
    # equals the entrance-pupil-subtended NA
    ep = s.entrance_pupil()
    expect = np.sin(np.arctan2(ep.radius, s.object_distance + ep.z))
    assert abs(na - expect) < 1e-9
    # a PointSource at that NA fills the stop (almost no vignetting)
    r = s.trace(ot.PointSource(na=na, object_distance=200, n_rays=2000))
    assert r.n_alive > 0.9 * 2000


def test_object_na_zero_at_infinity():
    s = ot.System(587.6)
    s.add(radius=50, thickness=4, glass="N-BK7", semi_dia=12, stop=True)
    s.add(radius=-50, thickness=95, glass="air", semi_dia=12)
    assert s.object_na() == 0.0


def test_epd_is_entrance_pupil_diameter():
    s = ot.System(587.6)                              # object at infinity
    s.add(radius=50, thickness=4, glass="N-BK7", semi_dia=12, stop=True)  # stop at s1
    s.add(radius=-50, thickness=95, glass="air", semi_dia=12)
    assert abs(s.epd() - 24.0) < 1e-9                 # stop@s1 → EP diameter = 2*semi_dia
    assert abs(s.epd() - 2.0 * s.entrance_pupil().radius) < 1e-12


def test_optimize_accepts_pupil_source():
    # aperture comes from the stop; aspherize s1 to collapse spherical aberration
    s = _finite_singlet()
    s.set_fields([(0, 0)])
    before = s.trace(ot.Pupil(n_rays=1200))[0].rms_waves
    res = s.optimize(vary=["s1.conic"], minimize="rms_wavefront",
                     source=ot.Pupil(n_rays=1200))
    after = s.trace(ot.Pupil(n_rays=1200))[0].rms_waves
    assert res.cost < res.cost0                       # improved
    assert after < 0.3 * before                       # spherical largely removed


def test_optimize_polychromatic_merit_sees_color():
    # a polychromatic Pupil merit scores all wavelengths at the shared image plane,
    # so optimizing on rms_wavefront reduces axial colour (impossible primary-only)
    lens = ot.System([486.1, 587.6, 656.3]); lens.set_primary(1)
    lens.add(radius=50,  thickness=4.0, glass="N-BK7", semi_dia=12, stop=True)
    lens.add(radius=-50, thickness=2.5, glass="F2",    semi_dia=12)
    lens.add(radius=-733.9, thickness=95.0, glass="air", semi_dia=12)   # undercorrected
    lens.set_fields([(0, 0)])
    span0 = lens.chromatic_focal_shift(plot=False).span_um
    lens.optimize(vary=["s3.radius"], minimize="rms_wavefront", source=ot.Pupil(n_rays=1200))
    span1 = lens.chromatic_focal_shift(plot=False).span_um
    assert span1 < span0


def test_optimize_holds_efl():
    def singlet():
        s = ot.System(587.6)
        s.add(radius=60, thickness=4, glass="N-BK7", semi_dia=10, stop=True)
        s.add(radius=-60, thickness=95, glass="air", semi_dia=10)
        s.set_fields([(0, 0)]); return s
    efl0 = singlet().efl

    # unconstrained: varying both radii on rms_wavefront lets EFL run away
    su = singlet()
    su.optimize(vary=["s1.radius", "s2.radius"], minimize="rms_wavefront",
                source=ot.Pupil(n_rays=400), maxiter=60)
    assert abs(su.efl / efl0 - 1) > 0.10                # drifted a lot

    # target_efl='keep' pins it
    sc = singlet()
    sc.optimize(vary=["s1.radius", "s2.radius"], minimize="rms_wavefront",
                source=ot.Pupil(n_rays=400), maxiter=60, target_efl="keep")
    assert abs(sc.efl / efl0 - 1) < 0.02                # held to ~0.1%

    # numeric target
    st = singlet()
    st.optimize(vary=["s1.radius", "s2.radius"], minimize="rms_wavefront",
                source=ot.Pupil(n_rays=400), maxiter=60, target_efl=52.0)
    assert abs(st.efl - 52.0) < 1.0


def test_optimize_single_source_still_works():
    # backward compatibility: a PointSource path is unchanged
    s = _finite_singlet()
    res = s.optimize(vary=["s1.conic"], minimize="rms_wavefront",
                     source=ot.PointSource(na=s.object_na(), object_distance=200, n_rays=1200))
    assert res.cost < res.cost0
