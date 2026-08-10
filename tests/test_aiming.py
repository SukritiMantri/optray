"""v0.2 ray aiming: off-axis field launch, stop targeting, multi-field trace."""
import numpy as np
import optray as ot
from optray import aim
from optray.trace import _forward, MultiFieldResult


def _lens_with_buried_stop():
    """A lens with the aperture stop 10 mm behind it (real pupil aberration)."""
    s = ot.System(587.6)
    s.add(radius=50,  thickness=6,  glass="N-BK7", semi_dia=18)
    s.add(radius=-50, thickness=10, glass="air",   semi_dia=18)
    s.add(radius=float("inf"), thickness=45, semi_dia=5, stop=True)
    return s


def test_aim_bundle_lands_on_stop_targets():
    """After aiming, every ray hits its assigned target on the stop."""
    s = _lens_with_buried_stop()
    P, d, _ = aim.aim_bundle(s, (0.0, 5.0), n_rays=800)
    k = s._resolved_stop()
    Q, _, _ = _forward(s, P, d, k, vignette=False)
    r_stop = s.stop_surface.semi_dia
    uv = aim._sunflower(800)
    targets = r_stop * uv
    miss = np.abs(Q[:, :2] - targets).max()
    assert miss < 1e-5                              # sub-micron aiming
    assert np.hypot(Q[:, 0], Q[:, 1]).max() <= r_stop + 1e-6   # fills to the stop edge


def test_multifield_trace_is_off_axis_and_aberrates():
    s = _lens_with_buried_stop().set_fields([0, 5, 10])
    mfr = s.trace(ot.Pupil(n_rays=1200))
    assert isinstance(mfr, MultiFieldResult) and len(mfr) == 3

    def centroid_y_and_rms(res):
        al = res.alive
        zf = res.best_focus
        Pl, dl = res.P[al], res.d[al]
        t = (zf - Pl[:, 2]) / dl[:, 2]
        xf, yf = Pl[:, 0] + dl[:, 0] * t, Pl[:, 1] + dl[:, 1] * t
        return yf.mean(), np.sqrt(np.var(xf) + np.var(yf)) * 1e3

    y0, r0 = centroid_y_and_rms(mfr[0])
    y1, r1 = centroid_y_and_rms(mfr[1])
    y2, r2 = centroid_y_and_rms(mfr[2])
    assert abs(y0) < 1e-3                            # on-axis image centered
    assert y1 > 3.0 and y2 > y1                      # image height grows with field
    assert r0 < r1 < r2                              # aberration grows with field


def test_pupil_default_field_is_on_axis():
    s = _lens_with_buried_stop()                     # no fields declared
    mfr = s.trace(ot.Pupil(n_rays=500))
    assert len(mfr) == 1 and mfr.field(0) == (0.0, 0.0)
    assert mfr[0].n_alive == 500
