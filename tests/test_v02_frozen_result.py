"""A trace result is an immutable snapshot: editing the live lens never changes it,
and each per-wavelength result is stamped with the wavelength it was traced at."""
import optray as ot


def _poly():
    s = ot.System([486.1, 587.6, 656.3]); s.set_primary(1)
    s.add(radius=50, thickness=4, glass="N-BK7", semi_dia=12, stop=True)
    s.add(radius=-50, thickness=95, glass="air", semi_dia=12)
    s.set_fields([(0, 0)])
    return s


def test_result_holds_a_frozen_copy_not_the_live_system():
    lens = _poly()
    res = lens.trace(ot.Pupil(n_rays=800))
    assert res[0].system is not lens                 # deep-copied snapshot
    assert res[0][1].system is not lens


def test_editing_live_lens_does_not_change_old_result():
    lens = _poly()
    res = lens.trace(ot.Pupil(n_rays=1000))
    bf0, sp0 = res[0][1].best_focus, res[0][1].rms_spot_um
    # mutate the live lens hard: change a thickness AND add a surface
    lens.s(2).thickness = 40.0
    lens.add(radius=-900, thickness=95, glass="air", semi_dia=12)
    assert res[0][1].best_focus == bf0               # frozen
    assert res[0][1].rms_spot_um == sp0


def test_per_wavelength_result_is_stamped_and_used():
    lens = _poly()
    res = lens.trace(ot.Pupil(n_rays=1000))
    assert res[0][0].wavelength_nm == 486.1
    assert res[0][1].wavelength_nm == 587.6
    assert res[0][2].wavelength_nm == 656.3
    # the Airy disk scales with the result's OWN wavelength (blue < red), not the primary
    assert res[0][0].spot(plot=False).airy_um < res[0][2].spot(plot=False).airy_um
