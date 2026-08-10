"""v0.2 polychromatic: multi-wavelength System, field x wavelength trace grid,
and the three chromatic analyses (focal shift, lateral colour, poly spot)."""
import numpy as np
import optray as ot
from optray.materials import index
from optray.trace import TraceResult, MultiFieldResult, PolyFieldResult, SpectralResult


def _singlet(wavelengths, **kw):
    s = ot.System(wavelengths, **kw)
    s.add(radius=50, thickness=4, glass="N-BK7", semi_dia=10, stop=True)
    s.add(radius=-50, thickness=95, glass="air", semi_dia=10)
    return s


def test_dispersion_is_real():
    # index must genuinely fall from blue to red (normal dispersion)
    nF, nd, nC = (index("N-BK7", w) for w in (486.1, 587.6, 656.3))
    assert nF > nd > nC
    assert abs(nd - 1.5168) < 1e-3


def test_n_sk16_matches_catalog():
    # barium crown used in the Cooke triplet: n_d ≈ 1.6204, V_d ≈ 60.3
    nF, nd, nC = (index("N-SK16", w) for w in (486.1, 587.6, 656.3))
    assert abs(nd - 1.62041) < 1e-3
    assert abs((nd - 1) / (nF - nC) - 60.3) < 0.3


def test_expanded_catalog_matches_reference():
    # each new glass: verify n_d and V_d against published catalog values
    ref = {                       # glass: (n_d, V_d)
        "N-FK51A": (1.48656, 84.47),
        "CaF2":    (1.43385, 95.10),
        "N-BAK4":  (1.56883, 55.98),
        "N-LAK22": (1.65113, 55.89),
        "N-SF6":   (1.80518, 25.36),
        "N-SF5":   (1.67271, 32.25),
        "N-KZFS4": (1.61336, 44.49),
    }
    for g, (nd_ref, vd_ref) in ref.items():
        nF, nd, nC = (index(g, w) for w in (486.1, 587.6, 656.3))
        assert abs(nd - nd_ref) < 1e-3,        f"{g} n_d {nd:.5f} vs {nd_ref}"
        assert abs((nd - 1) / (nF - nC) - vd_ref) < 0.3, f"{g} V_d off"


def test_catalog_lists_new_glasses():
    from optray.materials import catalog
    names = catalog()
    for g in ("N-FK51A", "CaF2", "N-BAK4", "N-LAK22", "N-SF6", "N-SF5", "N-KZFS4"):
        assert g in names


def test_dispersion_curve_and_abbe():
    import matplotlib
    matplotlib.use("Agg")
    from optray.materials import dispersion, abbe
    d = dispersion("N-BK7", wl_range=(450, 650), num=50, plot=True)
    assert d.n[0] > d.n[-1]                       # normal dispersion: blue > red
    assert abs(d.n_d - 1.5168) < 1e-3
    assert abs(d.V_d - 64.17) < 0.2
    nd, Vd = abbe("N-SF6")
    assert abs(nd - 1.80518) < 1e-3 and abs(Vd - 25.36) < 0.3


def test_dispersion_pole_and_extrapolation_guards():
    import warnings
    from optray.materials import dispersion
    # crossing a Sellmeier pole (deep UV) must raise, not divide-by-zero
    try:
        dispersion("N-BK7", wl_range=(100, 200), plot=False)
        assert False, "expected ValueError at the pole"
    except ValueError:
        pass
    # beyond the nominal fit window → warn (but still return)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        dispersion("N-BK7", wl_range=(300, 3000), num=20, plot=False)
        assert any("extrapolated" in str(x.message) for x in w)


def test_glass_map_returns_all():
    import matplotlib
    matplotlib.use("Agg")
    from optray.materials import glass_map, catalog
    rows = glass_map(plot=True)
    assert len(rows) == len(catalog())
    names = {r[0] for r in rows}
    assert "CaF2" in names and "N-SF6" in names


def test_scalar_wavelength_backward_compatible():
    s = _singlet(587.6)
    assert not s.is_polychromatic
    assert s.wavelength_nm == 587.6 and s.wavelengths == [587.6]
    assert isinstance(s.trace(ot.Collimated(diameter=12, n_rays=800)), TraceResult)
    # a monochromatic Pupil trace still collapses to MultiFieldResult
    assert isinstance(s.trace(ot.Pupil(n_rays=400)), MultiFieldResult)


def test_wavelength_config_api():
    s = ot.System([486.1, 587.6, 656.3], weights=[1, 2, 1])
    assert s.is_polychromatic and s.weights == [1.0, 2.0, 1.0]
    assert s.wavelength_nm == 486.1                 # primary defaults to index 0
    s.set_primary(1)
    assert s.primary == 1 and s.wavelength_nm == 587.6
    s.add_wavelength(700.0, weight=0.5)
    assert s.wavelengths[-1] == 700.0 and s.weights[-1] == 0.5
    s.set_wavelengths([500, 600], weights=[1, 1], primary=1)
    assert s.wavelengths == [500.0, 600.0] and s.wavelength_nm == 600.0


def test_poly_trace_grid_shapes_and_delegation():
    s = _singlet([486.1, 587.6, 656.3])
    s.set_primary(1)
    pfr = s.trace(ot.Pupil(n_rays=1200))
    assert isinstance(pfr, PolyFieldResult)
    assert len(pfr) == 1 and len(pfr.wavelengths) == 3
    spec = pfr[0]
    assert isinstance(spec, SpectralResult) and len(spec) == 3
    assert all(isinstance(r, TraceResult) for r in spec.results)
    # attribute access delegates to the primary-wavelength result
    assert spec.rms_spot_um == spec.primary.rms_spot_um
    # .at(nm) picks the nearest wavelength
    assert spec.at(650) is spec.results[2]


def test_axial_color_real_ray_vs_paraxial():
    # real-ray axial colour = spread of per-wavelength best_focus; can diverge from paraxial
    s = ot.System([486.1, 587.6, 656.3]); s.set_primary(1)
    s.add(radius=50, thickness=4, glass="N-BK7", semi_dia=12, stop=True)
    s.add(radius=-50, thickness=2.5, glass="F2", semi_dia=12)
    s.add(radius=-1334.8, thickness=95, glass="air", semi_dia=12)   # nearly flat → spherochromatism
    s.set_fields([(0, 0)])
    res = s.trace(ot.Pupil(n_rays=1500))
    ac = res.axial_color(plot=False)
    manual = [res[0][j].best_focus for j in range(3)]
    assert abs(ac.span_um - (max(manual) - min(manual)) * 1e3) < 1e-6   # == best-focus spread
    assert ac.shift_um[1] == 0.0                                        # primary is the reference
    assert ac.span_um > s.chromatic_focal_shift(plot=False).span_um     # diverges from paraxial here


def test_chromatic_focal_shift_singlet_monotonic():
    s = _singlet([486.1, 587.6, 656.3]); s.set_primary(1)
    cfs = s.chromatic_focal_shift(plot=False)          # paraxial → on the System
    # a singlet: shorter wavelength -> higher index -> shorter focus (monotonic)
    assert np.all(np.diff(cfs.focus_mm) > 0)
    assert cfs.shift_um[1] == 0.0                   # primary is the reference
    assert cfs.span_um > 50.0                       # big uncorrected axial colour


def test_lateral_color_grows_off_axis():
    s = ot.System([486.1, 587.6, 656.3]); s.set_primary(1)
    s.add(radius=60, thickness=5, glass="N-BK7", semi_dia=16)
    s.add(radius=-60, thickness=8, glass="air", semi_dia=16)
    s.add(radius=float("inf"), thickness=95, semi_dia=6, stop=True)
    s.set_fields([0, 8])
    pfr = s.trace(ot.Pupil(n_rays=1500))
    on_axis = pfr.lateral_color(0, plot=False).span_um
    off_axis = pfr.lateral_color(1, plot=False).span_um
    assert on_axis < 1.0                            # ~0 on axis by symmetry
    assert off_axis > 3 * on_axis and off_axis > 1.0


def test_polychromatic_spot_and_weighting():
    s = ot.System([486.1, 587.6, 656.3]); s.set_primary(1)
    s.add(radius=60, thickness=5, glass="N-BK7", semi_dia=16)
    s.add(radius=-60, thickness=8, glass="air", semi_dia=16)
    s.add(radius=float("inf"), thickness=95, semi_dia=6, stop=True)
    s.set_fields([0, 8])
    ps = s.trace(ot.Pupil(n_rays=1500)).polychromatic_spot(1, plot=False)
    assert ps.rms_um > 0 and len(ps.xs) == 3 and len(ps.ys) == 3

    # heavy weight on the blue end pulls the combined centroid toward blue's centroid
    from optray.analyses import _centroid_at
    zf = s.trace(ot.Pupil(n_rays=1500))[1].reference_focus
    blue_cy = _centroid_at(s.trace(ot.Pupil(n_rays=1500))[1].results[0], zf)[1]
    s.set_wavelengths([486.1, 587.6, 656.3], weights=[100, 1, 1], primary=1)
    ps_blue = s.trace(ot.Pupil(n_rays=1500)).polychromatic_spot(1, plot=False)
    # blue points now sit near the combined centroid (small |y|)
    assert abs(np.mean(ps_blue.ys[0])) < abs(np.mean(ps_blue.ys[2]))


def test_per_wavelength_traces_differ():
    # re-aiming + tracing per wavelength really produces distinct results
    s = _singlet([486.1, 656.3]); s.set_primary(0)
    spec = s.trace(ot.Pupil(n_rays=1000))[0]
    assert abs(spec.results[0].best_focus - spec.results[1].best_focus) > 1e-3
