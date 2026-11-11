"""Divergence (collimation / afocal) merit operand — v0.5."""
import numpy as np
import pytest
import optray as ot
from optray.materials import index
from optray.merit import Operand, evaluate


def _afocal(gap):
    """A two-group afocal-ish system (collimated in → ~collimated out near gap ≈ f1+f2)."""
    wl = 550.0
    n = index("N-BK7", wl)
    R1 = 2 * (n - 1) * 100.0
    R2 = 2 * (n - 1) * 50.0
    L = ot.System(wl, object_distance=float("inf"), field_type="angle")
    L.add_field(0.0)
    L.add(R1, 4.0, glass="N-BK7", semi_dia=16.0, stop=True)
    L.add(-R1, gap, glass="air", semi_dia=16.0)
    L.add(R2, 4.0, glass="N-BK7", semi_dia=10.0)
    L.add(-R2, 40.0, glass="air", semi_dia=10.0)
    L.focus()
    return L


def test_divergence_residual_matches_divergence_mrad():
    L = _afocal(150.0)
    src = ot.Pupil(n_rays=300)
    r = evaluate(L, [Operand("divergence")], source=src)
    tr = L.trace(src)[0]
    tr = getattr(tr, "primary", tr)
    assert len(r) == len(L.fields)
    assert np.isclose(r[0], tr.divergence_mrad() * 1e-3, atol=1e-12)   # operand is in radians


def test_divergence_needs_a_source():
    L = _afocal(150.0)
    with pytest.raises(ValueError):
        evaluate(L, [Operand("divergence")], source=None)


def test_divergence_bound_only_penalizes_above():
    L = _afocal(150.0)
    src = ot.Pupil(n_rays=300)
    # a 1 rad bound is far above any real divergence -> '<' gives zero penalty
    assert np.allclose(evaluate(L, [Operand("divergence", target=1.0, op="<")], source=src), 0.0)


def test_dls_drives_toward_collimation():
    """Start off the afocal spacing; let DLS move it to collimate the output beam."""
    L = _afocal(150.0)
    src = ot.Pupil(n_rays=300)
    before = L.trace(src)[0]
    before = getattr(before, "primary", before).divergence_mrad()
    L.optimize_dls(vary=["s2.thickness"], targets={"divergence": "min"},
                   source=src, maxiter=40, bounds={"s2.thickness": (120.0, 180.0)})
    after = L.trace(src)[0]
    after = getattr(after, "primary", after).divergence_mrad()
    assert after < before * 0.5           # output beam substantially more collimated
