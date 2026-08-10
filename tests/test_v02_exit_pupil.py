"""Exit pupil (image of the stop in image space) — mirror of the entrance pupil."""
import optray as ot
from optray.paraxial import entrance_pupil, exit_pupil


def test_exit_pupil_is_stop_when_stop_is_last_surface():
    s = ot.System(587.6)
    s.add(radius=50, thickness=5, glass="N-BK7", semi_dia=12)
    s.add(radius=-50, thickness=95, glass="air", semi_dia=10, stop=True)   # stop = last
    xp = exit_pupil(s)
    assert abs(xp.z) < 1e-9
    assert abs(xp.radius - 10.0) < 1e-9
    assert abs(xp.magnification - 1.0) < 1e-9


def test_symmetric_system_has_symmetric_pupils():
    # symmetric lens about a central stop → entrance/exit pupils are mirror images
    s = ot.System(587.6)
    s.add(radius=50, thickness=5, glass="N-BK7", semi_dia=12)
    s.add(radius=-50, thickness=3, glass="air", semi_dia=12)
    s.add(radius=float("inf"), thickness=3, semi_dia=6, stop=True)
    s.add(radius=50, thickness=5, glass="N-BK7", semi_dia=12)
    s.add(radius=-50, thickness=90, glass="air", semi_dia=12)
    ep, xp = entrance_pupil(s), exit_pupil(s)
    assert abs(ep.z + xp.z) < 1e-6            # z_entrance (from front) == -z_exit (from back)
    assert abs(ep.radius - xp.radius) < 1e-6  # equal pupil radii


def test_exit_pupil_differs_from_last_surface_with_rear_group():
    # elements after the stop → exit pupil is not at the last surface
    s = ot.System(587.6)
    s.add(radius=80, thickness=5, glass="N-BK7", semi_dia=14)
    s.add(radius=-80, thickness=6, glass="air", semi_dia=14)
    s.add(radius=float("inf"), thickness=6, semi_dia=7, stop=True)
    s.add(radius=80, thickness=5, glass="N-BK7", semi_dia=14)
    s.add(radius=-80, thickness=120, glass="air", semi_dia=14)
    xp = exit_pupil(s)
    assert abs(xp.z) > 1.0 and xp.radius > 0


def test_ray_fan_uses_exit_pupil_axis():
    # ray/OPD fan pupil axis is the exit-pupil coordinate (normalized ~[-1, 1]) and aligned
    import numpy as np
    s = ot.System(587.6)
    s.add(radius=80, thickness=5, glass="N-BK7", semi_dia=14)
    s.add(radius=-80, thickness=6, glass="air", semi_dia=14)
    s.add(radius=float("inf"), thickness=6, semi_dia=7, stop=True)
    s.add(radius=80, thickness=5, glass="N-BK7", semi_dia=14)
    s.add(radius=-80, thickness=120, glass="air", semi_dia=14)
    fan = s.trace(ot.Collimated(diameter=10, n_rays=3000)).ray_fan(plot=False)
    assert len(fan.py) == len(fan.ey) == len(fan.opd_y) > 20
    assert -1.01 <= fan.py.min() and fan.py.max() <= 1.01
