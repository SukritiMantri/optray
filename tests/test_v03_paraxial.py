"""v0.3 paraxial additions: signed image distance, f/#, Lagrange invariant."""
import math
import optray as ot
from optray.paraxial import _yw_trace
from optray.materials import index


def _magnifier():
    # object INSIDE the focal length -> virtual, magnified image
    s = ot.System(587.6, object_distance=15.0, field_type="height")
    s.add(radius=20.6, thickness=4.0, glass="N-BK7", semi_dia=15, stop=True)
    s.add(radius=-20.6, thickness=0.0, glass="air", semi_dia=15)
    s.set_fields([(0, 0), (0, 3)])
    return s


def _real_singlet():
    s = ot.System(587.6, object_distance=200.0, field_type="height")
    s.add(radius=50, thickness=4, glass="N-BK7", semi_dia=12, stop=True)
    s.add(radius=-50, thickness=95, glass="air", semi_dia=12)
    s.set_fields([(0, 0), (0, 5)])
    return s


def _infinity_singlet():
    s = ot.System(587.6)
    s.add(radius=50, thickness=4, glass="N-BK7", semi_dia=12, stop=True)
    s.add(radius=-50, thickness=95, glass="air", semi_dia=12)
    s.set_fields([(0, 0), (0, 5)])
    return s


def test_image_distance_virtual_is_negative():
    s = _magnifier()
    assert s.image_distance() < 0            # virtual image, in front
    assert s.magnification() > 1             # upright & magnified -> consistent with virtual


def test_image_distance_real_is_positive():
    s = _real_singlet()
    assert s.image_distance() > 0            # real image, behind
    assert s.magnification() < 0             # inverted -> real


def test_image_distance_infinity_equals_bfd():
    s = _infinity_singlet()
    assert abs(s.image_distance() - s.bfd) < 1e-6   # generalises BFD


def test_fnumber_is_efl_over_epd():
    s = _infinity_singlet()
    assert abs(s.fnumber - s.efl / s.epd()) < 1e-9
    assert 1.5 < s.fnumber < 3.0            # ~f/2 for this fast singlet


def test_lagrange_invariant_matches_closed_form():
    # object-side closed form:  H = -n * u_marg * h,  u_marg = r_stop / object_distance
    s = _real_singlet()
    H = s.lagrange_invariant()
    assert abs(H - (-(12.0 / 200.0) * 5.0)) < 1e-6    # = -0.30
    assert abs(H) > 1e-9


def test_lagrange_invariant_is_conserved_across_surfaces():
    # trace the same marginal & chief rays and check H is identical at every surface
    s = _real_singlet()
    wl = s.wavelength_nm
    k = s._resolved_stop() - 1
    r_stop = float(s.stop_surface.semi_dia)
    L = float(s.object_distance)
    # marginal filling the stop
    y_stop = _yw_trace(s, L, 1.0, wl)[k][0]
    sm = r_stop / y_stop
    marg = _yw_trace(s, L * sm, sm, wl)
    # chief through stop centre at max field
    h = s.field_max()
    s0 = _yw_trace(s, h, 0.0, wl)[k][0]
    s1 = _yw_trace(s, h + L, 1.0, wl)[k][0]
    wc = -s0 / (s1 - s0)
    chief = _yw_trace(s, h + wc * L, wc, wl)
    Hs = [wb * ym - wm * yb for (ym, wm), (yb, wb) in zip(marg, chief)]
    assert max(Hs) - min(Hs) < 1e-9         # invariant


def test_lagrange_invariant_infinity_object():
    # angle-field / infinity object path also produces a finite, non-zero invariant
    s = _infinity_singlet()
    H = s.lagrange_invariant()
    assert math.isfinite(H) and abs(H) > 1e-9
