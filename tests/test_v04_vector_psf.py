"""v0.4 tier 3 — vector (polarization-resolved) PSF."""
import numpy as np
import optray as ot


def _lens(semi=4, r2=-120):
    S = ot.System(587.6, object_distance=float("inf"), field_type="angle", weights=None)
    S.add(radius=40, thickness=4, glass="N-BK7", semi_dia=semi, stop=True)
    S.add(radius=r2, thickness=80, glass="air", semi_dia=semi)
    S.set_fields([(0, 0)]); S.focus()
    return S


def test_uniform_polarization_matches_scalar():
    r = _lens().trace(ot.Collimated(diameter=6, n_rays=1000, polarization="x"))
    vp, sp = r.vector_psf(plot=False), r.psf(plot=False)
    assert abs(vp.strehl - sp.strehl) < 5e-3          # uniform pol → no extra penalty
    assert vp.iy.max() < 1e-6                          # x-polarized → ~no y-component at focus
    assert abs(vp.intensity.max() - 1.0) < 1e-9        # normalized


def test_forty_five_degrees_splits_equally():
    r = _lens().trace(ot.Collimated(diameter=6, n_rays=1000, polarization=45))
    vp = r.vector_psf(plot=False)
    assert abs(vp.ix.max() - vp.iy.max()) < 1e-3       # equal x / y components


def test_components_sum_to_total():
    r = _lens().trace(ot.Collimated(diameter=6, n_rays=800, polarization=30))
    vp = r.vector_psf(plot=False)
    assert np.max(np.abs((vp.ix + vp.iy) - vp.intensity)) < 1e-9


def test_polarization_penalty_vector_le_scalar():
    r = _lens(semi=9, r2=-60).trace(ot.Pupil(n_rays=800, polarization="unpolarized"))[0]
    assert r.vector_psf(plot=False).strehl <= r.psf(plot=False).strehl + 1e-6


def test_vector_psf_needs_polarization():
    r = _lens().trace(ot.Collimated(diameter=6, n_rays=100))
    try:
        r.vector_psf(plot=False)
        assert False, "expected RuntimeError"
    except RuntimeError:
        pass
