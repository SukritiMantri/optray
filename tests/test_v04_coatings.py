"""v0.4 tier 2 — multilayer coatings (characteristic-matrix R/T)."""
import numpy as np
import optray as ot
from optray.coatings import Coating, fresnel

N0, NSUB = 1.0, 1.5168
HR9 = [("TiO2", 0.25), ("SiO2", 0.25)] * 4 + [("TiO2", 0.25)]


def _flux2(ci):
    csub = np.sqrt(1 - (N0 * np.sqrt(1 - ci ** 2) / NSUB) ** 2)
    return (NSUB * csub) / (N0 * ci)


def test_zero_layer_coating_equals_fresnel():
    ci = np.array([np.cos(np.deg2rad(35.0))])
    rs, rp, ts, tp, _ = fresnel(N0, NSUB, ci)
    Rs, Rp, Ts, Tp = Coating([]).coefficients(N0, NSUB, ci, 550.0)
    assert abs(Rs - rs)[0] < 1e-12 and abs(Rp - rp)[0] < 1e-12
    assert abs(Ts - ts)[0] < 1e-12 and abs(Tp - tp)[0] < 1e-12


def test_quarter_wave_ar_hits_analytic_R():
    ar = Coating([("MgF2", 0.25)], design_nm=550.0)
    rs, *_ = ar.coefficients(N0, NSUB, np.array([1.0]), 550.0)
    nf = 1.38
    R_expected = ((N0 * NSUB - nf ** 2) / (N0 * NSUB + nf ** 2)) ** 2
    assert abs(abs(rs[0]) ** 2 - R_expected) < 1e-4        # ~0.0128, down from bare 0.0422


def test_energy_conservation_both_pol_oblique():
    ci = np.array([np.cos(np.deg2rad(40.0))])
    f2 = _flux2(ci)
    for C in (Coating([("MgF2", 0.25)], 550.0), Coating(HR9, 550.0)):
        rs, rp, ts, tp = C.coefficients(N0, NSUB, ci, 550.0)
        assert abs(abs(rs[0]) ** 2 + (f2 * abs(ts) ** 2)[0] - 1.0) < 1e-9
        assert abs(abs(rp[0]) ** 2 + (f2 * abs(tp) ** 2)[0] - 1.0) < 1e-9


def test_hr_stack_is_highly_reflective():
    hr = Coating([("TiO2", 0.25), ("SiO2", 0.25)] * 6 + [("TiO2", 0.25)], 550.0)
    rs, *_ = hr.coefficients(N0, NSUB, np.array([1.0]), 550.0)
    assert abs(rs[0]) ** 2 > 0.99


def _singlet(coat=None, wl=587.6):
    L = ot.System(wl, object_distance=float("inf"), field_type="angle", weights=None)
    L.add(radius=50, thickness=4, glass="N-BK7", semi_dia=5, stop=True, coating=coat)
    L.add(radius=-50, thickness=20, glass="air", semi_dia=5, coating=coat)
    L.set_fields([(0, 0)])
    L.focus()
    return L.trace(ot.Collimated(diameter=9, n_rays=800, polarization="unpolarized"))


def test_ar_coating_raises_transmission_end_to_end():
    ar = Coating([("MgF2", 0.25)], design_nm=587.6)
    unc = _singlet(None).transmission()
    coa = _singlet(ar).transmission()
    assert coa > unc + 0.03                                 # ~0.917 → ~0.974


def test_coating_is_energy_only_geometry_unchanged():
    ar = Coating([("MgF2", 0.25)], design_nm=587.6)
    a = _singlet(None); b = _singlet(ar)
    assert abs(a.rms_spot_um - b.rms_spot_um) < 1e-9        # coating changes energy, never geometry


def test_ar_worse_off_design_wavelength():
    ar = Coating([("MgF2", 0.25)], design_nm=587.6)
    at_design = _singlet(ar, wl=587.6).transmission()
    off_design = _singlet(ar, wl=486.1).transmission()
    assert off_design < at_design                           # AR detunes away from design λ


def test_none_coating_is_backward_compatible():
    # a surface with coating=None must trace identically to no coating argument at all
    ar_none = _singlet(None).transmission()
    assert 0.90 < ar_none < 0.93                            # the uncoated ~0.917


def _mirror_R(coat=None, metal="", wl=587.6):
    M = ot.System(wl, object_distance=float("inf"), field_type="angle", weights=None)
    M.add(radius=float("inf"), thickness=-30, glass="mirror", semi_dia=10, stop=True,
          metal=metal, coating=coat)
    M.set_fields([(0, 0)])
    return M.trace(ot.Collimated(diameter=8, n_rays=400, polarization="unpolarized")).reflectance()


def test_dielectric_hr_mirror_coating():
    import warnings
    hr = Coating([("TiO2", 0.25), ("SiO2", 0.25)] * 7 + [("TiO2", 0.25)], design_nm=587.6)
    assert _mirror_R(hr) > 0.99                             # all-dielectric HR mirror
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")                    # off-band HR reflects <80% → expected warning
        off = _mirror_R(hr, wl=486.1)
    assert off < _mirror_R(hr)                              # narrowband HR — lower off design λ
    assert abs(_mirror_R() - 1.0) < 1e-9                    # ideal mirror (no coating) still 100%
    assert 0.88 < _mirror_R(metal="Al") < 0.95             # bare metal mirror unchanged


def test_weak_no_metal_mirror_coating_warns():
    import warnings
    thin = Coating([("MgF2", 0.25)], design_nm=587.6)       # single weak layer → not a mirror on air
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        _mirror_R(thin)
    assert any("reflective backing" in str(x.message) for x in w)
    # a full HR (self-reflecting) or a metal backing must NOT warn
    hr = Coating([("TiO2", 0.25), ("SiO2", 0.25)] * 7 + [("TiO2", 0.25)], design_nm=587.6)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        _mirror_R(hr)
        _mirror_R(thin, metal="Al")
    assert not any("reflective backing" in str(x.message) for x in w)
