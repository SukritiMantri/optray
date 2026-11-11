"""Afocal tolerancing: divergence criterion + angular (mrad) spot — v0.5."""
import numpy as np
import optray as ot
from optray.materials import index
from optray.tolerance import Criterion


def _expander():
    wl = 1550.0; n = index("N-BK7", wl)
    R1, R2 = -(n - 1) * (-15.0), -(n - 1) * (75.0)
    t1, t2 = 0.1 * abs(R1), 0.1 * abs(R2)
    L = ot.System(wl, object_distance=float("inf"), field_type="angle", afocal=True)
    L.add_field(0.0)
    L.add(np.inf, 2.0, glass="air", semi_dia=1.5, stop=True)
    L.add(np.inf, t1, glass="N-BK7", semi_dia=3.0)
    L.add(R1, 58.5, glass="air", semi_dia=3.0)
    L.add(np.inf, t2, glass="N-BK7", semi_dia=15.0)
    L.add(R2, 20.0, glass="air", semi_dia=15.0)
    return L


def _imager():
    wl = 587.6; R = 2 * (index("N-BK7", wl) - 1) * 50.0
    L = ot.System(wl, object_distance=150.0, field_type="height"); L.add_field(0.0)
    L.add(R, 4.0, glass="N-BK7", semi_dia=12.0, stop=True)
    L.add(-R, 10.0, glass="air", semi_dia=12.0); L.focus()
    return L


def test_afocal_sensitivity_has_divergence_and_angular_spot():
    L = _expander()
    sens = L.sensitivity(elements=[(2, 3), (4, 5)], focus=None,
                         fab_tolerances={"radius": 0.1, "thickness": 0.05, "index": 0.0005})
    assert sens.afocal is True
    # every row carries a divergence sensitivity, and the spot is the angular (mrad) one
    for r in sens.rows:
        assert hasattr(r, "d_divergence")
    # a radius error should move both wavefront and divergence
    rad = [r for r in sens.rows if r.dof == "radius"]
    assert rad and max(r.d_divergence for r in rad) > 0.0
    assert "dRMSspot[mrad]" in repr(sens) and "dDiverg[mrad]" in repr(sens)


def test_afocal_montecarlo_divergence_criterion():
    L = _expander()
    mc = L.montecarlo(elements=[(2, 3), (4, 5)], n_trials=60, focus=None, seed=0,
                      fab_tolerances={"radius": 0.1, "thickness": 0.05, "index": 0.0005})
    assert mc.afocal is True
    assert mc.divergence.shape == (60, len(L.fields))
    # the divergence criterion runs and returns a valid fraction
    y = mc.yield_against(Criterion("div", metric="divergence", limit=0.5))
    assert 0.0 <= y["per_criterion"]["div"] <= 1.0
    # nominal spot is angular (mrad) for an afocal system: equals rms_spot_mrad, not the µm footprint
    base = L.trace(ot.Pupil(n_rays=1500))[0]
    assert np.isclose(mc.nominal[0][1], base.rms_spot_mrad, rtol=0.05)


def test_focal_spot_still_microns():
    L = _imager()
    sens = L.sensitivity(elements=[(1, 2)])
    assert sens.afocal is False
    assert "dRMSspot[um]" in repr(sens)
