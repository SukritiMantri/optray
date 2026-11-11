"""ABCD-based magnification merit operand — v0.5.

First-order (no trace): afocal -> |A| of the system ABCD (beam/angular ratio);
finite conjugate -> System.magnification() (object->image transverse magnification)."""
import numpy as np
import pytest
import optray as ot
from optray.materials import index
from optray.merit import Operand, evaluate


def _expander(afocal=True):
    wl = 1550.0; n = index("N-BK7", wl)
    f1, f2 = -15.0, 75.0
    R1b = (n - 1) * abs(f1); R2b = -(n - 1) * f2
    t1 = 0.1 * R1b; t2 = 0.1 * abs(R2b)
    L = ot.System(wl, object_distance=float("inf"), field_type="angle", afocal=afocal)
    L.add_field(0.0)
    L.add(np.inf, 2.0, glass="air", semi_dia=1.5, stop=True)
    L.add(np.inf, t1, glass="N-BK7", semi_dia=3.0)
    L.add(R1b, 57.24, glass="air", semi_dia=3.0)
    L.add(np.inf, t2, glass="N-BK7", semi_dia=15.0)
    L.add(R2b, 20.0, glass="air", semi_dia=15.0)
    return L


def _imager():
    wl = 587.6; R = 2 * (index("N-BK7", wl) - 1) * 50.0
    L = ot.System(wl, object_distance=150.0, field_type="height"); L.add_field(0.0)
    L.add(R, 4.0, glass="N-BK7", semi_dia=12.0, stop=True)
    L.add(-R, 10.0, glass="air", semi_dia=12.0)
    L.focus()
    return L


def test_magnification_needs_no_source():
    L = _expander()
    r = evaluate(L, [Operand("magnification")], source=None)   # first-order: no trace
    assert len(r) == 1


def test_afocal_magnification_is_abcd_A():
    L = _expander(afocal=True)
    r = evaluate(L, [Operand("magnification")], source=None)
    assert np.isclose(r[0], abs(float(L.abcd()[0, 0])), atol=1e-9)   # beam/angular ratio |A|
    assert 4.9 < r[0] < 5.1                                           # ~5x expander


def test_finite_magnification_is_transverse_mag():
    L = _imager()
    r = evaluate(L, [Operand("magnification")], source=None)
    assert np.isclose(r[0], float(L.magnification()), atol=1e-9)      # NOT the raw system-matrix A
    assert not np.isclose(r[0], float(L.abcd()[0, 0]), atol=1e-2)     # and they differ


def test_magnification_bound_only_penalizes():
    L = _expander()
    # expansion is ~5, well under a bound of 10 -> '<' gives zero penalty
    assert np.allclose(evaluate(L, [Operand("magnification", target=10.0, op="<")], source=None), 0.0)


def test_dls_holds_magnification_while_collimating():
    """Vary both lens radii + the gap; the magnification operand pins the 5x expansion while
    divergence + wavefront collimate and reduce aberration."""
    L = _expander()
    opt = L.optimize_dls(vary=["s3.radius", "s5.radius", "s3.thickness"],
                         targets={"magnification": 5.0, "divergence": "min", "wavefront": "min"},
                         source=ot.Pupil(n_rays=400), maxiter=120,
                         bounds={"s3.thickness": (40.0, 71.0)})
    assert abs(abs(L.abcd()[0, 0]) - 5.0) < 0.05          # expansion held at 5x
    tr = L.trace(ot.Collimated(diameter=3.0, n_rays=600))
    assert tr.divergence_mrad() < 0.2                     # collimated
    assert tr.rms_waves < 0.2                             # near diffraction-limited
