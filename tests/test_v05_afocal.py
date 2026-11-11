"""Afocal image-space mode (Zemax-style): angular spot + plane-referenced wavefront — v0.5."""
import numpy as np
import optray as ot


def _plane_wave_system(afocal):
    """A flat window: collimated in -> a perfect plane wave out (afocal, zero aberration)."""
    L = ot.System(1550.0, object_distance=float("inf"), field_type="angle", afocal=afocal)
    L.add_field(0.0)
    L.add(np.inf, 5.0, glass="N-BK7", semi_dia=10.0, stop=True)
    L.add(np.inf, 60.0, glass="air", semi_dia=10.0)
    return L


def test_afocal_flag_snapshots_to_result():
    L = _plane_wave_system(True)
    res = L.trace(ot.Collimated(diameter=6.0, n_rays=400))
    assert res.afocal is True
    assert _plane_wave_system(False).trace(ot.Collimated(6.0, 400)).afocal is False


def test_focus_is_noop_for_afocal():
    L = _plane_wave_system(True)
    t_before = L.surfaces[-1].thickness
    assert L.focus() is L                         # must not raise (no finite focus to search)
    assert L.surfaces[-1].thickness == t_before   # last thickness untouched


def test_plane_wave_is_perfect_in_afocal_mode():
    """A perfect plane-wave output → zero angular spot and zero plane-referenced wavefront."""
    res = _plane_wave_system(True).trace(ot.Collimated(diameter=6.0, n_rays=600))
    assert res.rms_spot_mrad < 1e-6              # angular spot ~ 0
    assert res.rms_waves < 1e-6                  # plane-referenced OPD ~ 0


def test_focus_referenced_wavefront_would_be_spurious():
    """Same plane wave without the afocal flag: the focus-referenced wavefront picks up a large
    spurious defocus — which is exactly why afocal mode references a plane instead."""
    res = _plane_wave_system(False).trace(ot.Collimated(diameter=6.0, n_rays=600))
    assert res.rms_waves > 1.0                   # big spurious number (plane wave is actually perfect)


def test_afocal_wavefront_curved_exit_no_spurious_defocus():
    """A near-collimated output through a CURVED exit surface: the afocal wavefront must propagate
    rays to a common plane before referencing, else the exit-surface sag leaks in as a huge spurious
    defocus. rms_waves must be small and consistent with the (small) angular spread, not ~100+ waves."""
    from optray.materials import index
    wl = 1550.0; n = index("N-BK7", wl)
    f1, f2 = -15.0, 75.0
    R1b = (n - 1) * abs(f1); R2b = -(n - 1) * f2
    t1 = 0.1 * abs(R1b); t2 = 0.1 * abs(R2b)
    L = ot.System(wl, object_distance=float("inf"), field_type="angle", afocal=True)
    L.add_field(0.0)
    L.add(np.inf, 2.0, glass="air", semi_dia=1.5, stop=True)
    L.add(np.inf, t1, glass="N-BK7", semi_dia=3.0)
    L.add(R1b, 57.24, glass="air", semi_dia=3.0)
    L.add(np.inf, t2, glass="N-BK7", semi_dia=15.0)
    L.add(R2b, 20.0, glass="air", semi_dia=15.0)       # curved (convex) exit surface
    res = L.trace(ot.Collimated(diameter=3.0, n_rays=600))
    assert res.rms_waves < 1.0                          # not the ~145-wave sag artifact
    # a nearly collimated beam (small angular spread) must have a small wavefront error
    assert res.rms_waves < 5.0 * max(res.rms_spot_mrad, 1e-3) + 0.5


def test_spot_is_angular_in_afocal_mode():
    res = _plane_wave_system(True).trace(ot.Collimated(diameter=6.0, n_rays=400))
    sp = res.spot(plot=False)
    assert sp.units == "mrad"
    assert np.isfinite(sp.airy_um)               # angular Airy radius 1.22 λ/D
    # a focal system still reports µm
    assert _plane_wave_system(False).trace(ot.Collimated(6.0, 400)).spot(plot=False).units == "µm"
