"""v0.5 optimizer groundwork — the Operand merit model and residual-vector evaluator."""
import numpy as np
import pytest
import optray as ot
from optray.merit import Operand as Op, evaluate, merit_value


def _triplet():
    """A roughly-tuned f/8-ish triplet at 3 fields x 3 wavelengths."""
    s = ot.System([486.1, 587.6, 656.3], object_distance=float("inf"), field_type="angle")
    s.add_field(0); s.add_field(10); s.add_field(20); s.set_primary(1)
    s.add(27.25,  2.73, glass="N-SK16", semi_dia=12)
    s.add(-559.1, 5.53, glass="air",    semi_dia=12)
    s.add(-45.18, 4.52, glass="F2",     semi_dia=12)
    s.add(45.18,  5.53, glass="air",    semi_dia=2.46, stop=True)
    s.add(559.1,  2.73, glass="N-SK16", semi_dia=12)
    s.add(-27.25, 50.0, glass="air",    semi_dia=12)
    s.focus()
    return s


def test_residual_counts():
    s = _triplet(); src = ot.Pupil(n_rays=400)
    assert len(evaluate(s, [Op("efl", target=50)], src)) == 1
    assert len(evaluate(s, [Op("fnumber", target=8)], src)) == 1
    assert len(evaluate(s, [Op("thickness", surf=3, target=0.5, op=">")], src)) == 1
    assert len(evaluate(s, [Op("spot")], src)) == 9            # 3 fields x 3 wl
    assert len(evaluate(s, [Op("field_curvature")], src)) == 3  # one per field
    assert len(evaluate(s, [Op("spot"), Op("efl", target=50), Op("field_curvature")], src)) == 13


def test_equality_residual_is_weighted_error():
    s = _triplet()
    efl = float(s.efl)
    r = evaluate(s, [Op("efl", target=efl - 2.0, weight=3.0)])[0]
    assert r == pytest.approx(3.0 * 2.0, rel=1e-6)            # w*(value-target) = 3*(efl-(efl-2))


def test_bound_residuals_one_sided():
    s = _triplet()
    t = float(s.s(3).thickness)                              # the flint thickness
    # '>' satisfied (bound below actual) -> 0; violated (bound above actual) -> positive
    assert evaluate(s, [Op("thickness", surf=3, target=t - 1, op=">")])[0] == 0.0
    assert evaluate(s, [Op("thickness", surf=3, target=t + 1, op=">")])[0] == pytest.approx(1.0, rel=1e-6)
    # '<' the mirror
    assert evaluate(s, [Op("thickness", surf=3, target=t + 1, op="<")])[0] == 0.0
    assert evaluate(s, [Op("thickness", surf=3, target=t - 1, op="<")])[0] == pytest.approx(1.0, rel=1e-6)


def test_plane_awareness_sensor_vs_own():
    """At a common sensor plane the off-axis spot is larger than at its own focus (field curvature)."""
    s = _triplet(); src = ot.Pupil(n_rays=800)
    sensor = evaluate(s, [Op("spot", plane="sensor")], src)
    own    = evaluate(s, [Op("spot", plane="own")], src)
    # residual order is field-major: index = field*n_wl + wl; primary wl is index 1 (486/587/656).
    # The sensor plane IS the primary's on-axis focus, so on-axis primary: sensor == own exactly.
    assert sensor[1] == pytest.approx(own[1], abs=1e-4)
    # at the corner (field 2) the sensor-plane spot is far larger (field-curvature defocus).
    assert sensor[7] > own[7] * 3                            # field 2, primary wl


def test_field_curvature_onaxis_is_zero():
    s = _triplet()
    fc = evaluate(s, [Op("field_curvature")], ot.Pupil(n_rays=600))
    assert fc[0] == pytest.approx(0.0, abs=1e-9)             # on-axis references itself
    assert abs(fc[-1]) > abs(fc[0])                          # grows with field


def test_merit_value_matches_rms_of_residuals():
    s = _triplet(); src = ot.Pupil(n_rays=500)
    ops = [Op("efl", target=49.45, weight=10), Op("spot", plane="sensor")]
    r = evaluate(s, ops, src)
    assert merit_value(s, ops, src) == pytest.approx(np.sqrt(np.mean(r ** 2)), rel=1e-6)
