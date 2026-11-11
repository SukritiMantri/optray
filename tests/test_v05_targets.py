"""v0.5 — the friendly targets={} wrapper compiling down to operands."""
import pytest
import optray as ot
from optray.merit import targets_to_operands, evaluate, Operand as Op


def _singlet():
    s = ot.System(587.6)
    s.add(radius=60.0, thickness=4.0, glass="N-BK7", semi_dia=10)
    s.add(radius=-60.0, thickness=95.0, glass="air", semi_dia=10)
    s.set_fields([(0, 0)])
    s.focus()
    return s


def test_compiler_maps_spec_forms():
    ops = targets_to_operands({
        "efl": 49.45,                 # number -> equality target
        "spot": "min",                # 'min'  -> minimize (target 0)
        "field_curvature": ("<", 0.1),  # tuple -> bound
    }, plane="sensor")
    by = {o.kind: o for o in ops}
    assert by["efl"].op == "=" and by["efl"].target == pytest.approx(49.45)
    assert by["spot"].op == "=" and by["spot"].target == 0.0 and by["spot"].plane == "sensor"
    assert by["field_curvature"].op == "<" and by["field_curvature"].target == pytest.approx(0.1)
    # first-order controls get the heavy default weight; minimized terms get 1
    assert by["efl"].weight > by["spot"].weight


def test_targets_equivalent_to_operands():
    """Optimizing via targets={} matches the equivalent explicit operand list."""
    a = _singlet()
    ra = a.optimize_dls(["s1.radius"], targets={"efl": 72.0}, maxiter=40)
    b = _singlet()
    rb = b.optimize_dls(["s1.radius"], operands=[Op("efl", target=72.0, weight=10)], maxiter=40)
    assert a.efl == pytest.approx(b.efl, rel=1e-4)
    assert abs(a.efl - 72.0) < 0.05


def test_targets_requires_something():
    s = _singlet()
    with pytest.raises(ValueError):
        s.optimize_dls(["s1.radius"])            # neither operands nor targets
