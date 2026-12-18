"""General multi-DOF tolerancing compensators (v0.6): focus + air-gap/despace handles.

Each perturbed Monte-Carlo trial re-optimizes the designated compensator DOFs to minimize the
criterion before scoring (Zemax-style), with travel reporting and mechanical bounds. Kept small/
coarse so the per-trial optimization doesn't make the suite slow.
"""
import numpy as np
import optray as ot


def _triplet():
    s = ot.System(587.6, object_distance=float("inf"), field_type="angle")
    s.add(radius=40.1, thickness=6.0, glass="N-SK16", semi_dia=15)
    s.add(radius=-537.0, thickness=10.0, glass="air", semi_dia=15)
    s.add(radius=-47.0, thickness=1.0, glass="F2", semi_dia=10)
    s.add(radius=40.0, thickness=10.8, glass="air", semi_dia=4.7, stop=True)
    s.add(radius=234.5, thickness=6.0, glass="N-SK16", semi_dia=12.5)
    s.add(radius=-37.9, thickness=70.0, glass="air", semi_dia=12.5)
    s.set_fields([(0, 0)])
    s.focus()
    return s


_ELEMS = [(3, 4)]
_FAB = {"radius": 0.1, "thickness": 0.05}


def test_focus_compensator_backward_compatible():
    """compensate='focus' still works: records focus_travel, repr notes the compensator."""
    mc = _triplet().montecarlo(_ELEMS, fab_tolerances=_FAB, n_trials=8, seed=0,
                               compensate="focus", n_rays=300, comp_rays=60, print_spec=False)
    ft = mc.focus_travel()
    assert ft is not None and ft["p98_abs"] >= 0.0            # back-focus travel recorded
    assert mc.comp_handles == ["focus"]
    assert "focus" in repr(mc)
    # compensator_travel() also exposes it under the generic API
    assert "focus" in mc.compensator_travel()


def test_gap_compensator_recovers_yield():
    """An internal air-gap shim recovers yield vs no compensation, and reports its travel."""
    s = _triplet()
    y_none = s.montecarlo(_ELEMS, fab_tolerances=_FAB, n_trials=8, seed=1, compensate=None,
                          n_rays=300, print_spec=False).yield_fraction("rms_waves", 0.08, mode="delta")
    mc = s.montecarlo(_ELEMS, fab_tolerances=_FAB, n_trials=8, seed=1, compensate=["s2.thickness"],
                      comp_bounds={"s2.thickness": (2, 25)}, n_rays=300, comp_rays=60, print_spec=False)
    y_comp = mc.yield_fraction("rms_waves", 0.08, mode="delta")
    assert y_comp >= y_none                                   # compensation never hurts yield
    tr = mc.compensator_travel("s2.thickness")
    assert tr["p98_abs"] > 0.0 and tr["max"] >= tr["min"]     # the gap actually moved


def test_parse_and_mixed_compensators():
    """A bare handle string and a mixed [handle, 'focus'] list both work; travel has both keys."""
    s = _triplet()
    mc1 = s.montecarlo(_ELEMS, fab_tolerances=_FAB, n_trials=5, seed=2, compensate="s2.thickness",
                       n_rays=300, comp_rays=60, print_spec=False)
    assert mc1.comp_handles == ["s2.thickness"]               # single string -> one handle

    mc2 = s.montecarlo(_ELEMS, fab_tolerances=_FAB, n_trials=5, seed=2,
                       compensate=["s2.thickness", "focus"], n_rays=300, comp_rays=60, print_spec=False)
    tv = mc2.compensator_travel()
    assert set(tv.keys()) == {"s2.thickness", "focus"}        # both compensators tracked


def test_no_compensator_leaves_travel_none():
    mc = _triplet().montecarlo(_ELEMS, fab_tolerances=_FAB, n_trials=5, seed=0, compensate=None,
                               n_rays=300, print_spec=False)
    assert mc.comp_handles is None
    assert mc.compensator_travel() is None
    assert mc.focus_travel() is None


def test_sensitivity_accepts_compensator():
    """sensitivity() runs with a compensator and still produces per-DOF rows."""
    sens = _triplet().sensitivity([(3, 4)], fab_tolerances=_FAB, compensate=["s2.thickness"],
                                  comp_bounds={"s2.thickness": (2, 25)}, n_rays=400, comp_rays=60,
                                  print_spec=False)
    assert len(sens.rows) > 0
