"""v0.2 input model: aperture stop, fields, object distance, entrance pupil."""
import math
import pytest
import optray as ot
from optray import materials


# --- aperture stop ----------------------------------------------------------
def test_stop_last_one_wins():
    s = ot.System(587.6)
    s.add(radius=50, thickness=5, glass="N-BK7", semi_dia=12)
    s.add(radius=float("inf"), thickness=2, semi_dia=5, stop=True)   # stop -> 2
    s.add(radius=-50, thickness=40, semi_dia=12, stop=True)          # stop -> 3 (wins)
    assert s.stop == 3
    s.set_stop(2)
    assert s.stop == 2 and s.stop_surface.semi_dia == 5


def test_stop_resolved_default():
    s = ot.System(587.6)
    s.add(radius=50, thickness=5, glass="N-BK7", semi_dia=8)         # first apertured
    s.add(radius=-50, thickness=40, semi_dia=8)
    assert s.stop is None                # unset
    assert s._resolved_stop() == 1       # defaults to first apertured surface


# --- fields -----------------------------------------------------------------
def test_field_default_and_shorthand():
    s = ot.System(587.6)
    assert s.fields == [(0.0, 0.0)]                 # default single on-axis
    s.add_field(5)                                  # scalar -> (0, 5)
    s.add_field(3, 4)                               # (x, y)
    assert s.fields == [(0.0, 5.0), (3.0, 4.0)]


def test_field_normalized_view():
    s = ot.System(587.6).set_fields([0, 3.5, 7])    # bulk, scalars
    assert s.fields == [(0.0, 0.0), (0.0, 3.5), (0.0, 7.0)]
    assert s.field_max() == pytest.approx(7.0)      # largest field
    hy = [round(b, 3) for _, b in s.normalized_fields]
    assert hy == [0.0, 0.5, 1.0]


def test_field_max_override():
    s = ot.System(587.6).set_fields([(3, 4)])       # magnitude 5
    s.max_field = 10.0
    assert s.normalized_fields == [(0.3, 0.4)]


# --- object distance / mode -------------------------------------------------
def test_object_mode_and_validation():
    assert ot.System(587.6).field_mode == "angle"                 # inf default
    assert ot.System(587.6, object_distance=200).field_mode == "height"
    with pytest.raises(ValueError):
        ot.System(587.6, object_distance=200, field_type="angle")  # mismatch
    with pytest.raises(ValueError):
        ot.System(587.6, object_distance=-5)                       # non-physical


# --- entrance pupil ---------------------------------------------------------
def test_entrance_pupil_is_stop_when_first_surface():
    s = ot.System(587.6)
    s.add(radius=float("inf"), thickness=3, semi_dia=5, stop=True)
    s.add(radius=-50, thickness=40, semi_dia=10)
    ep = s.entrance_pupil()
    assert ep.z == pytest.approx(0.0) and ep.radius == pytest.approx(5.0)
    assert ep.magnification == pytest.approx(1.0)


def test_entrance_pupil_images_stop_through_front_lens():
    """A thin f=100 lens with the stop 50 mm behind it: EP virtual at ~+100, 2x."""
    n = materials.index("N-BK7", 587.6)
    R = 2 * (n - 1) * 100.0                          # thin-lens radius for f = 100
    s = ot.System(587.6)
    s.add(radius=+R, thickness=0.4, glass="N-BK7", semi_dia=15)
    s.add(radius=-R, thickness=50.0, glass="air",   semi_dia=15)
    s.add(radius=float("inf"), thickness=20, semi_dia=6, stop=True)
    ep = s.entrance_pupil()
    assert ep.z == pytest.approx(100.0, abs=1.5)     # ~+100 (thickness offset)
    assert ep.radius == pytest.approx(12.0, abs=0.2) # 2 x r_stop
    assert ep.magnification == pytest.approx(2.0, abs=0.05)
