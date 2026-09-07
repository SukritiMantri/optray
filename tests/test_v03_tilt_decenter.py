"""v0.3 element tilt/decenter (coordinate-break, decenter-and-return) for tolerancing."""
import numpy as np
import optray as ot
from optray.coordbreak import _R, into_element, out_element


def _triplet():
    s = ot.System(587.6)
    s.add(radius=40.1,   thickness=6.0,  glass="N-SK16", semi_dia=15)
    s.add(radius=-537.0, thickness=10.0, glass="air",    semi_dia=15)
    s.add(radius=-47.0,  thickness=1.0,  glass="F2",     semi_dia=10)
    s.add(radius=40.0,   thickness=10.8, glass="air",    semi_dia=4.7, stop=True)
    s.add(radius=234.5,  thickness=6.0,  glass="N-SK16", semi_dia=12.5)
    s.add(radius=-37.9,  thickness=70.0, glass="air",    semi_dia=12.5)
    s.set_fields([(0, 0)])
    return s


def _prim(res):
    x = res[0]
    return x.primary if hasattr(x, "primary") else x


def test_into_out_element_round_trip():
    rng = np.random.default_rng(1)
    P = rng.normal(size=(6, 3)); d = rng.normal(size=(6, 3))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    R = _R(np.radians(3), np.radians(-2), np.radians(1.5))
    Pl, dl = into_element(P, d, (1.1, -0.6, 0.3), R, 12.0)
    P2, d2 = out_element(Pl, dl, (1.1, -0.6, 0.3), R, 12.0)
    assert np.allclose(P2, P, atol=1e-12) and np.allclose(d2, d, atol=1e-12)


def test_zero_perturbation_reproduces_baseline():
    b = _prim(_triplet().trace(ot.Pupil(n_rays=1200)))
    s = _triplet(); s.tilt_decenter(3, 4, tilt=(0, 0, 0))       # zero tilt
    z = _prim(s.trace(ot.Pupil(n_rays=1200)))
    assert abs(z.rms_spot_um - b.rms_spot_um) < 1e-9
    assert np.allclose(z.image_point, b.image_point, atol=1e-9)


def test_element_tilt_degrades_and_breaks_symmetry():
    b = _prim(_triplet().trace(ot.Pupil(n_rays=1200)))
    s = _triplet(); s.tilt_decenter(3, 4, tilt=(0.5, 0, 0))     # tilt middle flint about x
    t = _prim(s.trace(ot.Pupil(n_rays=1200)))
    assert t.rms_spot_um > b.rms_spot_um + 0.1                  # aberration appears
    assert abs(t.image_point[1]) > 1e-3                         # y-asymmetry from x-tilt


def test_element_decenter_shifts_image():
    s = _triplet(); s.tilt_decenter(3, 4, dy=0.2)               # decenter flint in y
    u = _prim(s.trace(ot.Pupil(n_rays=1200)))
    assert abs(u.image_point[1]) > 0.05                         # image steered in y


def test_perturbation_handle_updates_in_place():
    s = _triplet(); p = s.tilt_decenter(3, 4, tilt=(0.5, 0, 0))
    r1 = _prim(s.trace(ot.Pupil(n_rays=1200))).rms_spot_um
    p.set(tx=1.0)                                               # larger tilt
    r2 = _prim(s.trace(ot.Pupil(n_rays=1200))).rms_spot_um
    assert r2 > r1                                              # monotonically worse


def test_perturbation_is_frozen_into_result():
    # a traced result must not change when the live perturbation is later edited
    s = _triplet(); p = s.tilt_decenter(3, 4, tilt=(0.5, 0, 0))
    res = s.trace(ot.Pupil(n_rays=1200)); before = _prim(res).rms_spot_um
    p.set(tx=3.0)                                               # mutate live system
    assert abs(_prim(res).rms_spot_um - before) < 1e-9         # old result unchanged


def test_same_element_calls_merge():
    # two calls on the SAME element accumulate into one combined pose (both applied),
    # identical to specifying tilt+decenter in a single call
    a = _triplet()
    a.tilt_decenter(3, 4, tilt=(0.5, 0, 0))
    a.tilt_decenter(3, 4, dy=0.2)                              # merges onto the same element
    assert len(a.perturbations) == 1                          # merged, not appended
    ra = _prim(a.trace(ot.Pupil(n_rays=1500)))
    b = _triplet(); b.tilt_decenter(3, 4, dy=0.2, tilt=(0.5, 0, 0))   # one combined call
    rb = _prim(b.trace(ot.Pupil(n_rays=1500)))
    assert abs(ra.rms_spot_um - rb.rms_spot_um) < 1e-9
    assert np.allclose(ra.image_point, rb.image_point, atol=1e-9)


def test_clear_perturbations_restores_baseline():
    b = _prim(_triplet().trace(ot.Pupil(n_rays=1200)))
    s = _triplet()
    s.tilt_decenter(3, 4, tilt=(0.7, 0, 0), dy=0.3)
    s.clear_perturbations()
    assert s.perturbations == []
    z = _prim(s.trace(ot.Pupil(n_rays=1200)))
    assert abs(z.rms_spot_um - b.rms_spot_um) < 1e-9
    assert np.allclose(z.image_point, b.image_point, atol=1e-9)


def test_clear_surfaces_allows_rebuild_on_same_object():
    # wipe a built+perturbed lens and rebuild a different one on the SAME System object
    s = ot.System(587.6)
    s.add(radius=20.6, thickness=4.0, glass="N-BK7", semi_dia=5, stop=True)
    s.add(radius=-20.6, thickness=60.0, glass="air", semi_dia=5)
    s.set_fields([(0, 0)])
    s.tilt_decenter(1, 2, tilt=(0.5, 0, 0))
    s.clear_surfaces()
    assert s.surfaces == [] and s.stop is None and s.perturbations == []
    assert s.fields == [(0.0, 0.0)]                         # environment/fields kept
    for r, t, g, sd, st in [(40.1, 6, "N-SK16", 15, False), (-537.0, 10, "air", 15, False),
                            (-47.0, 1, "F2", 10, False), (40.0, 10.8, "air", 4.7, True),
                            (234.5, 6, "N-SK16", 12.5, False), (-37.9, 70, "air", 12.5, False)]:
        s.add(radius=r, thickness=t, glass=g, semi_dia=sd, stop=st)
    rebuilt = _prim(s.trace(ot.Pupil(n_rays=1200)))
    fresh = _triplet(); fresh.set_fields([(0, 0)])
    ref = _prim(fresh.trace(ot.Pupil(n_rays=1200)))
    assert abs(rebuilt.rms_spot_um - ref.rms_spot_um) < 1e-9      # rebuilt == freshly built
    assert abs(s.efl - fresh.efl) < 1e-9                          # same prescription/first-order
