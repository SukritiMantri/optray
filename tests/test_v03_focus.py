"""v0.3 Quick-Focus: System.focus() places the single image plane (paraxial-seeded,
real-ray-refined, robust to a wrong starting thickness)."""
import pytest
import optray as ot


def _triplet():
    s = ot.System(587.6)
    s.add(radius=40.1,   thickness=6.0,  glass="N-SK16", semi_dia=15)
    s.add(radius=-537.0, thickness=10.0, glass="air",    semi_dia=15)
    s.add(radius=-47.0,  thickness=1.0,  glass="F2",     semi_dia=10)
    s.add(radius=40.0,   thickness=10.8, glass="air",    semi_dia=4.7, stop=True)
    s.add(radius=234.5,  thickness=6.0,  glass="N-SK16", semi_dia=12.5)
    s.add(radius=-37.9,  thickness=70.0, glass="air",    semi_dia=12.5)
    s.set_fields([(0, 0), (0, 14), (0, 20)])
    return s


def test_image_plane_z_is_sum_of_thicknesses():
    s = _triplet()
    assert abs(s.image_plane_z - sum(x.thickness for x in s.surfaces)) < 1e-12


def test_focus_is_robust_to_starting_thickness():
    a = _triplet(); a.focus("rms_spot")
    b = _triplet(); b.surfaces[-1].thickness = 5.0        # wildly wrong start
    b.focus("rms_spot")
    assert abs(a.image_plane_z - b.image_plane_z) < 0.5   # same plane regardless of start


def test_focus_lands_near_per_field_best_focus():
    a = _triplet(); a.focus("rms_spot")
    res = a.trace(ot.Pupil(n_rays=800))
    bfs = [res[i].best_focus for i in range(len(res))]
    assert min(bfs) - 1.0 <= a.image_plane_z <= max(bfs) + 1.0   # the balanced plane sits among them


def test_focus_criterion_option_and_validation():
    a = _triplet(); a.focus("rms_spot")
    b = _triplet(); b.focus("rms_waves")
    assert abs(a.image_plane_z - b.image_plane_z) < 2.0   # spot & waves planes close for this lens
    with pytest.raises(ValueError):
        _triplet().focus("bogus")
