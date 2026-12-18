"""polychromatic_spot(airy=) records the primary-wavelength Airy radius for the plot."""
import numpy as np
import optray as ot


def _singlet():
    s = ot.System([486.1, 587.6, 656.3], object_distance=float("inf"), field_type="angle")
    s.set_primary(1)
    s.add(radius=77.0, thickness=3.0, glass="N-BK7", semi_dia=3.75, stop=True)
    s.add(radius=-77.0, thickness=75.0, glass="air", semi_dia=3.75)
    s.set_fields([(0, 0)])
    return s


def test_polyspot_airy_matches_primary_spot():
    res = _singlet().trace(ot.Pupil(n_rays=1200))[0]      # SpectralResult
    ps = res.polychromatic_spot(plot=False)               # default airy=True
    a_primary = res.primary.spot(plot=False).airy_um
    assert np.isfinite(ps.airy_um) and ps.airy_um > 0
    assert abs(ps.airy_um - a_primary) < 1e-9             # same Airy radius as the primary spot


def test_polyspot_airy_off_is_inf():
    res = _singlet().trace(ot.Pupil(n_rays=800))[0]
    ps = res.polychromatic_spot(airy=False, plot=False)
    assert ps.airy_um == float("inf")                     # inf -> plot draws no ring


def test_polyspot_airy_through_polyfield_wrapper():
    pfr = _singlet().trace(ot.Pupil(n_rays=800))          # PolyFieldResult
    ps = pfr.polychromatic_spot(plot=False)
    assert np.isfinite(ps.airy_um) and ps.airy_um > 0
