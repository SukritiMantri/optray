"""v0.4 tier 1 — carried E-field + bare Fresnel (coatings.py) and transmission."""
import numpy as np
import optray as ot
from optray.coatings import fresnel, METALS


N_BK7 = 1.5168        # ~ n(N-BK7) at 587.6 nm


def _singlet(pol=None):
    L = ot.System(587.6, object_distance=float("inf"), field_type="angle", weights=None)
    L.add(radius=50, thickness=4, glass="N-BK7", semi_dia=5, stop=True)
    L.add(radius=-50, thickness=20, glass="air", semi_dia=5)
    L.set_fields([(0, 0)])
    L.focus()
    src = ot.Collimated(diameter=9, n_rays=800, polarization=pol)
    return L, L.trace(src)


# ---- the Fresnel calculator -------------------------------------------------

def test_fresnel_normal_incidence_signs_and_magnitude():
    rs, rp, ts, tp, ct = fresnel(1.0, N_BK7, 1.0)
    assert abs(rs + rp) < 1e-12                       # r_s = -r_p at normal incidence
    assert abs(abs(rs) - (N_BK7 - 1) / (N_BK7 + 1)) < 1e-9


def test_fresnel_energy_conservation_both_pol():
    for deg in (0.0, 30.0, 55.0):
        ci = np.cos(np.deg2rad(deg))
        rs, rp, ts, tp, ct = fresnel(1.0, N_BK7, ci)
        f = (N_BK7 * ct.real) / (1.0 * ci)
        assert abs(abs(rs) ** 2 + f * abs(ts) ** 2 - 1.0) < 1e-9
        assert abs(abs(rp) ** 2 + f * abs(tp) ** 2 - 1.0) < 1e-9


def test_fresnel_brewster_rp_zero():
    ci = np.cos(np.arctan(N_BK7 / 1.0))
    _, rp, *_ = fresnel(1.0, N_BK7, ci)
    assert abs(rp) < 1e-9


def test_fresnel_tir_unit_reflectance():
    thc = np.arcsin(1.0 / N_BK7)
    ci = np.cos(thc + 0.1)                            # beyond critical angle, BK7 -> air
    rs, rp, *_ = fresnel(N_BK7, 1.0, ci)
    assert abs(abs(rs) - 1.0) < 1e-9 and abs(abs(rp) - 1.0) < 1e-9


def test_metal_reflectance_reasonable():
    ci = np.cos(np.deg2rad(5.0))
    rs, rp, *_ = fresnel(1.0, METALS["Al"], ci)
    assert 0.88 < abs(rs) ** 2 < 0.95                 # aluminium ~0.92 in the visible


# ---- carried field + transmission ------------------------------------------

def test_uncoated_singlet_transmission_matches_analytic():
    _, res = _singlet(pol="unpolarized")
    R = ((N_BK7 - 1) / (N_BK7 + 1)) ** 2
    assert abs(res.transmission() - (1 - R) ** 2) < 2e-3    # ~0.917


def test_polarization_off_is_backward_compatible():
    L, res_off = _singlet(pol=None)
    assert res_off.E is None
    _, res_on = _singlet(pol="unpolarized")
    # geometry must be identical whether or not the field is carried
    assert abs(res_off.rms_spot_um - res_on.rms_spot_um) < 1e-9
    assert abs(res_off.rms_waves - res_on.rms_waves) < 1e-9


def test_transmission_requires_polarization():
    _, res = _singlet(pol=None)
    try:
        res.transmission()
        assert False, "expected RuntimeError"
    except RuntimeError:
        pass


def test_transmission_in_unit_interval_and_states_agree_on_axis():
    vals = {p: _singlet(pol=p)[1].transmission() for p in ("x", "y", "unpolarized")}
    for v in vals.values():
        assert 0.0 < v <= 1.0
    assert abs(vals["x"] - vals["y"]) < 1e-3           # ~equal (tiny pupil-sampling asymmetry)
    assert abs(vals["unpolarized"] - 0.5 * (vals["x"] + vals["y"])) < 1e-9   # unpol = mean of the two


def test_field_is_transverse_at_image():
    _, res = _singlet(pol="x")
    al = res.alive
    dot = np.sum(res.E[:, al, :] * res.d[al][None], axis=-1)   # E . d
    assert np.max(np.abs(dot)) < 1e-6


def test_metal_mirror_below_unity_ideal_is_unity():
    def mirror(metal=""):
        M = ot.System(587.6, object_distance=float("inf"), field_type="angle", weights=None)
        M.add(radius=float("inf"), thickness=-30, glass="mirror", semi_dia=10, stop=True, metal=metal)
        M.set_fields([(0, 0)])
        return M.trace(ot.Collimated(diameter=8, n_rays=400, polarization="unpolarized"))
    assert 0.88 < mirror("Al").transmission() < 0.95
    assert abs(mirror("").transmission() - 1.0) < 1e-9        # ideal mirror = 100%


def test_psf_apodization_is_small_and_off_is_unchanged():
    _, off = _singlet(pol=None)
    _, on = _singlet(pol="unpolarized")
    # carrying the field only mildly apodizes a slow uncoated singlet; off must be usable/identical path
    assert abs(off.psf(plot=False).strehl - on.psf(plot=False).strehl) < 1e-3


def test_relative_illumination_dims_off_axis():
    F = ot.System(587.6, object_distance=float("inf"), field_type="angle", weights=None)
    F.add(radius=20, thickness=4, glass="N-BK7", semi_dia=9, stop=True)
    F.add(radius=-60, thickness=40, glass="air", semi_dia=9)
    F.set_fields([(0, 0), (0, 10), (0, 20)])
    F.focus()
    mf = F.trace(ot.Pupil(n_rays=600, polarization="unpolarized"))
    ri = mf.relative_illumination()
    assert ri[0] == 1.0
    assert ri[-1] < 1.0 and ri[-1] > 0.9        # edge field dims a little (Fresnel)


def test_polarization_with_perturbation_raises():
    L, _ = _singlet(pol=None)
    L.tilt_decenter(1, 2, tilt=(0.0, 0.5, 0.0))
    try:
        L.trace(ot.Collimated(diameter=9, n_rays=200, polarization="x"))
        assert False, "expected NotImplementedError"
    except NotImplementedError:
        pass
