"""v0.3 tolerancing: alignment sensitivity table + Monte-Carlo yield (per field)."""
import numpy as np
import optray as ot
from optray.tolerance import (sensitivity, SensitivityResult, DEFAULT_TOLERANCES,
                              DEFAULT_FAB_TOLERANCES, ToleranceSpec, DEFAULT_SPEC, Criterion)


def _triplet():
    s = ot.System(587.6)
    s.add(radius=40.1,   thickness=6.0,  glass="N-SK16", semi_dia=15)
    s.add(radius=-537.0, thickness=10.0, glass="air",    semi_dia=15)
    s.add(radius=-47.0,  thickness=1.0,  glass="F2",     semi_dia=10)
    s.add(radius=40.0,   thickness=10.8, glass="air",    semi_dia=4.7, stop=True)
    s.add(radius=234.5,  thickness=6.0,  glass="N-SK16", semi_dia=12.5)
    s.add(radius=-37.9,  thickness=70.0, glass="air",    semi_dia=12.5)
    s.set_fields([(0, 0), (0, 14)])
    return s


def test_sensitivity_shape_and_dofs():
    s = _triplet()
    res = s.sensitivity([(1, 2), (3, 4), (5, 6)], n_rays=800)
    assert isinstance(res, SensitivityResult)
    assert len(res.rows) == 3 * 5                      # 3 elements × 5 DOFs
    dofs = {r.dof for r in res.rows}
    assert dofs == {"tx", "ty", "dx", "dy", "dz"}


def test_zero_tolerance_gives_no_change():
    s = _triplet()
    res = s.sensitivity([(3, 4)], tolerances=dict(tx=0, ty=0, dx=0, dy=0, dz=0), n_rays=800)
    for r in res.rows:
        assert r.d_rms_waves < 1e-6
        assert r.d_rms_spot_um < 1e-3
        assert r.boresight_um < 1e-3                   # no perturbation → no change


def test_decenter_moves_boresight():
    s = _triplet()
    res = s.sensitivity([(3, 4)], tolerances=dict(dx=0.05, dy=0.05, tx=0, ty=0, dz=0), n_rays=800)
    dec = [r for r in res.rows if r.dof in ("dx", "dy")]
    assert all(r.boresight_um > 0.5 for r in dec)      # decenter -> real image shift


def test_sorted_by_and_defaults():
    s = _triplet()
    res = s.sensitivity([(3, 4)], n_rays=800)
    ranked = res.sorted_by("boresight")
    bs = [r.boresight_um for r in ranked]
    assert bs == sorted(bs, reverse=True)              # descending
    assert res.tolerances["tx"] == DEFAULT_TOLERANCES["tx"]


def test_sensitivity_keeps_per_field():
    s = _triplet()                                     # 2 fields
    res = s.sensitivity([(3, 4)], n_rays=800)
    r = res.rows[0]
    assert len(r.boresight_um_by_field) == 2           # one value per field
    assert len(r.d_rms_waves_by_field) == 2
    # the scalar is the worst (max) across fields
    assert abs(r.boresight_um - max(r.boresight_um_by_field)) < 1e-9
    assert abs(r.d_rms_waves - max(r.d_rms_waves_by_field)) < 1e-9


def test_montecarlo_shape_and_reproducible():
    s = _triplet()                                    # 2 fields
    mc = s.montecarlo([(1, 2), (3, 4), (5, 6)], n_trials=20, n_rays=600, seed=1)
    assert mc.rms_waves.shape == (20, 2)              # (n_trials, n_fields) — per field kept
    assert mc.boresight_um.shape == (20, 2)
    # reproducible with the same seed
    mc2 = s.montecarlo([(1, 2), (3, 4), (5, 6)], n_trials=20, n_rays=600, seed=1)
    assert np.array_equal(mc.boresight_um, mc2.boresight_um)


def test_montecarlo_per_field_and_delta_mode():
    import numpy as np
    s = _triplet()
    mc = s.montecarlo([(3, 4)], n_trials=25, n_rays=600, seed=0)
    # worst-field >= any single field, for rms_waves
    worst = mc.summary("rms_waves", field="worst")["mean"]
    f0 = mc.summary("rms_waves", field=0)["mean"]
    f1 = mc.summary("rms_waves", field=1)["mean"]
    assert worst >= max(f0, f1) - 1e-9
    # delta mode = degradation from nominal, so it's smaller than absolute for rms_waves
    y_abs = mc.yield_fraction("rms_waves", 0.5, mode="absolute")
    y_del = mc.yield_fraction("rms_waves", 0.5, mode="delta")
    assert y_del >= y_abs                              # delta is easier to pass (nominal subtracted)
    # for boresight (nominal ~0) delta ≈ absolute
    assert abs(mc.yield_fraction("boresight", 30, mode="delta")
               - mc.yield_fraction("boresight", 30, mode="absolute")) < 1e-9


def test_montecarlo_perturbs_and_yield():
    s = _triplet()
    mc = s.montecarlo([(3, 4)], n_trials=25, n_rays=600, seed=0)
    assert mc.boresight_um.max() > 0.0                 # some trials are perturbed
    # yield is a fraction in [0,1], monotone in the spec
    lo = mc.yield_fraction("boresight", spec=1.0)
    hi = mc.yield_fraction("boresight", spec=1e6)
    assert 0.0 <= lo <= hi == 1.0

    su = mc.summary("rms_waves")
    assert su["worst"] >= su["p90"] >= su["p50"]       # ordered percentiles


def test_montecarlo_zero_tol_is_nominal():
    s = _triplet()
    mc = s.montecarlo([(3, 4)], tolerances=dict(tx=0, ty=0, dx=0, dy=0, dz=0),
                      n_trials=5, n_rays=600, seed=0)
    assert mc.boresight_um.max() < 1e-6                # no perturbation → no shift


def test_montecarlo_focus_compensator_improves_and_reports_travel():
    s = _triplet()
    tol = dict(tx=0.1, ty=0.1, dx=0.02, dy=0.02, dz=0.1)      # despace → defocus to recover
    kw = dict(n_trials=30, n_rays=600, seed=0, tolerances=tol)
    a = s.montecarlo([(3, 4)], **kw)                          # no compensator
    b = s.montecarlo([(3, 4)], compensate="focus", **kw)      # refocus each trial
    # refocusing on rms_spot cannot make the field-averaged spot worse → mean degradation drops
    assert b.summary("rms_spot", mode="delta")["mean"] <= a.summary("rms_spot", mode="delta")["mean"]
    # compensator bookkeeping
    assert a.compensator is None and a.focus_travel() is None
    assert b.compensator.shape == (30,)
    ft = b.focus_travel()
    assert set(ft) == {"min", "max", "rms", "p98_abs"} and ft["p98_abs"] >= 0.0


def test_montecarlo_compensate_validation():
    import pytest
    with pytest.raises(ValueError):
        _triplet().montecarlo([(3, 4)], n_trials=3, n_rays=400, compensate="bogus")


# ───────────────────────── fabrication DOFs ─────────────────────────

def test_fab_sensitivity_autoscopes_dofs():
    s = _triplet()
    res = s.sensitivity(fab_tolerances={}, n_rays=600)          # fab-only (defaults), no alignment
    rad = sorted(r.element for r in res.rows if r.dof == "radius")
    idx = sorted(r.element for r in res.rows if r.dof == "index")
    thk = sorted(r.element for r in res.rows if r.dof == "thickness")
    assert rad == [(1, 1), (2, 2), (3, 3), (4, 4), (5, 5), (6, 6)]   # every curved surface
    assert idx == [(1, 1), (3, 3), (5, 5)]                           # glass surfaces only (not air)
    assert thk == [(1, 1), (2, 2), (3, 3), (4, 4), (5, 5)]           # all gaps but the image gap
    assert all(r.tol == DEFAULT_FAB_TOLERANCES[r.dof] for r in res.rows)


def test_fab_montecarlo_runs_and_stores():
    s = _triplet()
    mc = s.montecarlo(fab_tolerances={"radius": 0.1, "thickness": 0.05, "index": 0.0005},
                      n_trials=15, n_rays=500, seed=0)
    assert mc.fab_tolerances["radius"] == 0.1
    assert mc.rms_waves.shape == (15, len(s.fields))
    assert mc.rms_spot_um.std() > 0.0                          # fab perturbations actually move things


def test_surface_dn_shifts_index():
    s = _triplet()
    e0 = s.efl
    s.surfaces[0].dn = 0.001                                    # +Δn on the first crown
    assert s.efl < e0                                           # higher index → shorter efl
    s.surfaces[0].dn = 0.0
    assert abs(s.efl - e0) < 1e-9                               # inert at 0


# ───────────────────────── ToleranceSpec ─────────────────────────

def test_tolerancespec_defaults_and_resolvers():
    spec = ToleranceSpec.defaults()
    assert spec.from_defaults and spec.radius_pct == DEFAULT_SPEC["radius_pct"]
    assert spec.has_align() and spec.has_fab()
    assert abs(spec.fab("radius", 1, -100.0) - 100.0 * spec.radius_pct / 100.0) < 1e-12   # % → per-surface ΔR
    assert spec.fab("thickness", 1, 40.0) == DEFAULT_SPEC["thickness"]                    # uniform
    assert spec.align("tx", 1, 2) == DEFAULT_SPEC["tx"]                                   # uniform
    assert "DEFAULT_SPEC" in spec.describe()


def test_tolerancespec_overrides():
    spec = ToleranceSpec.defaults().override(surface=1, radius=0.02).override(element=(3, 4), tx=0.05)
    assert spec.fab("radius", 1, 40.0) == 0.02             # surface override (absolute ΔR)
    assert spec.fab("radius", 2, 40.0) != 0.02             # other surfaces still % of |R|
    assert spec.align("tx", 3, 4) == 0.05                  # element override
    assert spec.align("tx", 1, 2) == DEFAULT_SPEC["tx"]    # other elements default


def test_tolerancespec_uniform_absolute_radius():
    spec = ToleranceSpec(radius=0.1, thickness=0.05, index=0.0005)
    assert spec.fab("radius", 1, 500.0) == 0.1            # absolute, independent of R
    assert spec.has_fab() and not spec.has_align()        # only fab DOFs set


def test_sensitivity_default_spec_uses_per_surface_radius():
    s = _triplet()
    res = s.sensitivity([(3, 4)], spec="default", n_rays=500, print_spec=False)
    rad = {r.element: r.tol for r in res.rows if r.dof == "radius"}
    assert rad[(1, 1)] != rad[(2, 2)]                     # per-surface ΔR (from %)
    assert rad[(1, 1)] < rad[(2, 2)]                      # strong R=40 tighter than weak R=537


def test_montecarlo_with_spec_object():
    s = _triplet()
    spec = ToleranceSpec(tx=0.1, ty=0.1, dx=0.02, dy=0.02, dz=0.02,
                         radius=0.1, thickness=0.05, index=0.0005)
    mc = s.montecarlo([(3, 4)], spec=spec, n_trials=10, n_rays=400, seed=0)
    assert mc.rms_waves.shape == (10, len(s.fields))
    assert mc.fab_tolerances is not None


def test_criterion_yield_against_spec_sheet():
    s = _triplet()
    mc = s.montecarlo([(3, 4)], fab_tolerances={"radius": 0.1, "thickness": 0.05, "index": 0.0005},
                      n_trials=30, n_rays=400, seed=0)
    acc = [Criterion("w", "rms_waves", 0.1, "delta"),
           Criterion("b", "boresight", 50, "absolute"),
           Criterion("s", "rms_spot", 3.0, "delta")]
    y = mc.yield_against(acc)
    per, comb = y["per_criterion"], y["combined"]
    assert set(per) == {"w", "b", "s"}
    assert comb <= min(per.values()) + 1e-9                    # pass-all ⊆ pass-each
    assert 0.0 <= comb <= 1.0
    # a single criterion reduces to yield_fraction
    one = Criterion("w", "rms_waves", 0.1, "delta")
    assert abs(mc.yield_against(one)["combined"]
               - mc.yield_fraction("rms_waves", 0.1, mode="delta")) < 1e-12
    assert "COMBINED" in mc.report(acc)


# ───────────────────────── inverse sensitivity ─────────────────────────

def test_inverse_sensitivity_allocates_and_roundtrips():
    import copy
    from optray.tolerance import (_focused_base, _per_field, _apply, _agg_criterion,
                                  InverseSensitivityResult)
    s = _triplet()
    inv = s.inverse_sensitivity([(3, 4)], criterion="rms_waves", limit=0.03, mode="delta", n_rays=300)
    assert isinstance(inv, InverseSensitivityResult)
    order = inv.sorted_by_tightest()
    tols = [r.allowed_tol for r in order if not r.unconstrained]
    assert tols == sorted(tols) and len(tols) >= 1                    # tightest-first, ≥1 constrained
    # round-trip the tightest constrained DOF: ±allowed_tol reproduces the 0.03 budget
    base, z_det = _focused_base(s, "rms_spot")
    nominal = _per_field(base, 300, z_det)
    r = next(r for r in order if not r.unconstrained)
    worst = 0.0
    for sgn in (1, -1):
        sc = copy.deepcopy(base)
        _apply(sc, r.element[0], r.element[1], r.dof, sgn * r.allowed_tol)
        worst = max(worst, _agg_criterion(_per_field(sc, 300, z_det), nominal, "rms_waves", "worst", "delta"))
    assert abs(worst - 0.03) < 3e-3                                   # allocated tolerance hits the budget


def test_inverse_sensitivity_mode_validation():
    import pytest
    with pytest.raises(ValueError):
        _triplet().inverse_sensitivity([(3, 4)], mode="bogus", n_rays=200)
