"""Public ``spot(plane=...)`` — evaluate the spot at a chosen axial plane (v0.6).

Mirrors the ``plane=`` already on ``mtf`` / ``psf`` / ``encircled_energy``: ``plane=None`` keeps the
field's own best focus (unchanged default), a value evaluates at that z (e.g. the common flat sensor).
"""
import numpy as np
import optray as ot


def _singlet():
    s = ot.System(wavelength_nm=632.8)
    s.add(radius=np.inf, thickness=4.0,  glass="N-BK7", semi_dia=12.5, stop=True)
    s.add(radius=-51.51, thickness=100.0, glass="air",  semi_dia=12.5)
    s.set_fields([(0, 0), (0, 5)])
    return s


def test_default_is_best_focus():
    """plane=None (default) equals explicitly asking for best_focus."""
    r = _singlet().trace(ot.Pupil(n_rays=1500))[1]
    assert abs(r.spot(plot=False).rms_um - r.spot(plot=False, plane=r.best_focus).rms_um) < 1e-6


def test_plane_matches_internal_projection():
    """spot(plane=z) agrees with the internal _spot_rms_at(z)."""
    s = _singlet(); r = s.trace(ot.Pupil(n_rays=1500))[1]
    z = s.image_plane_z
    assert abs(r.spot(plot=False, plane=z).rms_um - r._spot_rms_at(z)[0] * 1e3) < 1e-6


def test_best_focus_is_the_minimum():
    """The default (best-focus) spot is no larger than the spot on a defocused plane."""
    s = _singlet(); r = s.trace(ot.Pupil(n_rays=1500))[1]
    at_bf = r.spot(plot=False).rms_um
    assert at_bf <= r.spot(plot=False, plane=r.best_focus + 2.0).rms_um + 1e-9
    assert at_bf <= r.spot(plot=False, plane=r.best_focus - 2.0).rms_um + 1e-9
