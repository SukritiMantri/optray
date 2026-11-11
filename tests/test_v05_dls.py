"""v0.5 — damped-least-squares optimizer (optray.dls.optimize_dls)."""
import numpy as np
import pytest
import optray as ot
from optray.merit import Operand as Op


def _singlet(r1=60.0, r2=-60.0):
    s = ot.System(587.6)
    s.add(radius=r1, thickness=4.0, glass="N-BK7", semi_dia=10)
    s.add(radius=r2, thickness=95.0, glass="air", semi_dia=10)
    s.set_fields([(0, 0)])
    s.focus()
    return s


def _triplet():
    s = ot.System([486.1, 587.6, 656.3], object_distance=float("inf"), field_type="angle")
    s.add_field(0); s.add_field(14); s.add_field(20); s.set_primary(1)
    s.add(27.25,  2.73, glass="N-SK16", semi_dia=12)
    s.add(-559.1, 5.53, glass="air",    semi_dia=12)
    s.add(-45.18, 4.52, glass="F2",     semi_dia=12)
    s.add(45.18,  5.53, glass="air",    semi_dia=2.46, stop=True)
    s.add(559.1,  2.73, glass="N-SK16", semi_dia=12)
    s.add(-27.25, 50.0, glass="air",    semi_dia=12)
    s.focus()
    return s


def test_hits_efl_target():
    """One variable, one first-order operand (no ray trace) — must drive EFL to target."""
    s = _singlet()
    assert abs(s.efl - 70.0) > 1.0                      # start off target
    res = s.optimize_dls(["s1.radius"], [Op("efl", target=70.0)], maxiter=40)
    assert abs(s.efl - 70.0) < 0.05
    assert res.success and res.merit < res.merit0


def test_reduces_sensor_spot_where_powell_stalls():
    """Least squares on the flat-sensor spot must actually lower the merit (and not worsen)."""
    s = _triplet()
    ops = [Op("efl", target=float(s.efl), weight=20), Op("spot", plane="sensor", weight=1)]
    res = s.optimize_dls(
        ["s1.radius", "s2.radius", "s3.radius", "s4.radius", "s5.radius", "s6.radius"],
        ops, source=ot.Pupil(n_rays=200), maxiter=12,
    )
    assert res.success
    # DLS strictly lowers the merit here — where scipy-Powell on this problem returned the seed
    # unchanged (merit0 == merit). A clear, deterministic improvement (pupil sampling is fixed).
    assert res.merit < 0.98 * res.merit0


def test_respects_bounds():
    """A thickness pushed toward 0 by an operand must stay at its lower bound."""
    s = _triplet()
    res = s.optimize_dls(
        ["s2.thickness"],
        [Op("thickness", surf=2, target=0.0, op="=")],   # wants s2 -> 0
        source=ot.Pupil(n_rays=150), maxiter=20,
        bounds={"s2.thickness": (1.0, 20.0)},
    )
    assert s.s(2).thickness >= 1.0 - 1e-6                # never crosses the bound


def test_no_improvement_restores_and_flags():
    """Starting at a near-optimum: it must not return a worse design."""
    s = _singlet()
    x0 = s.s(1).radius
    res = s.optimize_dls(["s1.radius"], [Op("efl", target=float(s.efl))], maxiter=10)
    assert res.merit <= res.merit0 + 1e-9
    assert abs(s.s(1).radius - x0) < 1e-3               # barely moved (already on target)
