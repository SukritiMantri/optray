"""v0.3 reflective surfaces (glass='mirror'): real-ray reflection + axis fold, and the
paraxial n'=-n treatment. Validated on a single mirror and a two-mirror Cassegrain."""
import numpy as np
import optray as ot


def _marginal_cross_z(res):
    """Absolute z where the outermost input ray crosses the axis (the real focus)."""
    P, d = res.P, res.d
    i = np.argmax(np.hypot(res.path[0][:, 0], res.path[0][:, 1]))
    return P[i, 2] + (-P[i, 0] / d[i, 0]) * d[i, 2]


def test_is_mirror_flag():
    s = ot.System(587.6)
    s.add(radius=-100.0, thickness=0.0, glass="mirror", semi_dia=8)
    s.add(radius=50.0, thickness=5.0, glass="N-BK7", semi_dia=8)
    assert s.surfaces[0].is_mirror and not s.surfaces[1].is_mirror


def test_single_concave_mirror_focuses_at_R_over_2():
    s = ot.System(587.6)
    s.add(radius=-100.0, thickness=0.0, glass="mirror", semi_dia=6)   # concave → f = |R|/2 = 50
    assert abs(abs(s.efl) - 50.0) < 1e-6
    assert abs(s.image_distance() - (-50.0)) < 1e-6                   # image 50 mm in front (−z)
    res = s.trace(ot.Collimated(diameter=1.0, n_rays=200))            # small aperture → paraxial
    assert abs(_marginal_cross_z(res) - (-50.0)) < 0.05


def test_image_plane_z_is_sign_folded():
    s = ot.System(587.6)
    s.add(radius=-100.0, thickness=50.0, glass="mirror", semi_dia=6)
    s.add(radius=float("inf"), thickness=0.0, glass="air", semi_dia=6)
    assert abs(s.image_plane_z - (-50.0)) < 1e-9                      # mirror flips the cumulative sign


def test_cassegrain_paraxial_matches_real_limit():
    def build():
        c = ot.System(587.6)
        c.add(radius=-200.0, thickness=80.0, glass="mirror", semi_dia=25)   # primary at z=0
        c.add(radius=-60.0,  thickness=0.0,  glass="mirror", semi_dia=6)    # secondary at z=-80
        return c
    idist = build().image_distance()                                 # paraxial, from the secondary
    res = build().trace(ot.Collimated(diameter=1.0, n_rays=200))     # near-paraxial real ray
    real_from_secondary = _marginal_cross_z(res) - (-80.0)
    assert abs(real_from_secondary - idist) < 0.1                    # real (limit) == paraxial


def test_focus_works_for_mirror_system():
    s = ot.System(587.6)
    s.add(radius=-100.0, thickness=40.0, glass="mirror", semi_dia=6)  # deliberately wrong back-focus
    s.add(radius=float("inf"), thickness=0.0, glass="air", semi_dia=6)
    s.set_fields([(0, 0)])
    s.focus("rms_spot")
    assert abs(s.image_plane_z - (-50.0)) < 1.0                       # Quick-Focus lands at the ~−50 focus


def test_mirror_spot_wavefront_finite_and_on_folded_side():
    # regression: best_focus must evaluate on the FOLDED side, not give garbage (this was the 15 mm bug).
    # a slow f/10 concave mirror is near diffraction-limited on-axis.
    s = ot.System(587.6)
    s.add(radius=-400.0, thickness=200.0, glass="mirror", semi_dia=10)   # f=200, f/10
    s.set_fields([(0, 0)])
    r = s.trace(ot.Pupil(n_rays=1000))[0]
    assert r.best_focus < 0 and abs(r.best_focus - (-200.0)) < 5.0       # folded side, near the −200 focus
    assert r.rms_spot_um < 50.0                                          # small + finite (bug gave ~15000)
    assert r.rms_waves < 0.1                                             # near diffraction-limited


def test_fnumber_positive_for_mirror():
    # regression: f/# must be the positive magnitude, not the mirror's signed EFL (bug gave −2).
    s = ot.System(587.6)
    s.add(radius=-200.0, thickness=100.0, glass="mirror", semi_dia=25)   # f=100, EPD=50 → f/2
    assert s.fnumber > 0
    assert abs(s.fnumber - 2.0) < 0.05
