"""v0.5 — image-space telecentricity analysis + merit operand.

Telecentric construction used here: object at infinity, the aperture stop placed one focal
length *in front* of a lens. The stop then images to infinity (exit pupil at infinity), so the
real chief rays leave parallel to the axis -> image-space telecentric (near-zero chief-ray angle).
Putting the stop *at* the lens instead gives an ordinary, non-telecentric system.
"""
import numpy as np
import pytest
import optray as ot
from optray.materials import index
from optray.merit import Operand, evaluate
from optray.analyses import Telecentricity


def _lens_radii(f, wl=587.6, glass="N-BK7"):
    n = index(glass, wl)
    R = 2 * (n - 1) * f                 # equiconvex thin-lens radii
    return R, -R


def _telecentric_system(stop_gap):
    """Object at infinity; flat stop; air gap `stop_gap`; equiconvex f=100 lens; image.
    stop_gap == f  ->  image-space telecentric."""
    f = 100.0
    R1, R2 = _lens_radii(f)
    L = ot.System(587.6, object_distance=float("inf"), field_type="angle")
    for a in (0.0, 5.0, 10.0):
        L.add_field(a)
    L.add(float("inf"), stop_gap, glass="air",    semi_dia=4.0, stop=True)   # s1 = stop
    L.add(R1,           1.5,      glass="N-BK7",  semi_dia=18.0)              # s2 lens front
    L.add(R2,           100.0,    glass="air",    semi_dia=18.0)             # s3 lens back -> image
    L.focus()
    return L


def _ordinary_system():
    """Stop at the lens -> not telecentric."""
    f = 100.0
    R1, R2 = _lens_radii(f)
    L = ot.System(587.6, object_distance=float("inf"), field_type="angle")
    for a in (0.0, 5.0, 10.0):
        L.add_field(a)
    L.add(R1, 1.5,   glass="N-BK7", semi_dia=10.0, stop=True)   # s1 = stop at the lens
    L.add(R2, 100.0, glass="air",   semi_dia=10.0)              # s2 -> image
    L.focus()
    return L


def _object_telecentric_system():
    """Finite object; lens; stop one focal length *behind* the lens -> entrance pupil at
    infinity -> object-space telecentric (chief rays leave the object parallel to the axis)."""
    f = 100.0
    R1, R2 = _lens_radii(f)
    L = ot.System(587.6, object_distance=200.0, field_type="height")
    for h in (0.0, 6.0, 12.0):
        L.add_field(h)
    L.add(R1,            1.5,   glass="N-BK7", semi_dia=22.0)                 # s1 lens front
    L.add(R2,            100.0, glass="air",   semi_dia=22.0)                 # s2 lens back
    L.add(float("inf"),  50.0,  glass="air",   semi_dia=8.0, stop=True)      # s3 = stop at rear focus
    L.focus()
    return L


def _object_telecentric_exact():
    """Object-space telecentric with the stop EXACTLY at the lens's rear focal point, so the
    entrance pupil is at infinity. This used to make ray-aiming produce all-nan (pupil point
    at z=inf); the direction-based aim must trace it cleanly."""
    f = 100.0
    R1, R2 = _lens_radii(f)
    t = 0.10 * R1
    # the lens's own back focal distance (rear focal point behind the rear vertex)
    lens = ot.System(587.6, object_distance=float("inf"), field_type="angle")
    lens.add_field(0.0)
    lens.add(R1, t, glass="N-BK7", semi_dia=20); lens.add(R2, 50.0, glass="air", semi_dia=20)
    lens.focus()
    bfd = lens.bfd
    L = ot.System(587.6, object_distance=300.0, field_type="height")
    for h in (0.0, 5.0, 10.0):
        L.add_field(h)
    L.add(R1, t,   glass="N-BK7", semi_dia=20)
    L.add(R2, bfd, glass="air",   semi_dia=20)                 # stop at the rear focal point
    L.add(float("inf"), 30.0, glass="air", semi_dia=4.0, stop=True)
    L.focus()
    return L


def test_telecentricity_is_aperture_independent():
    """On a well-behaved design the chief ray reaches the stop centre, so telecentricity is the
    exact chief-ray angle and must not depend on the stop size (aperture)."""
    out = []
    for stop_r in (2.0, 4.0, 8.0):
        L = _object_telecentric_exact()
        L.s(L.stop).semi_dia = stop_r
        L.focus()
        out.append(L.trace(ot.Pupil(n_rays=300)).telecentricity(plot=False).max_abs_obj_deg)
    assert max(out) - min(out) < 1e-3            # aperture-independent to < 0.001 deg


def test_entrance_pupil_at_infinity_traces_cleanly():
    """Regression: object-space telecentric (entrance pupil at infinity) must aim/trace, not nan."""
    from optray.paraxial import entrance_pupil
    L = _object_telecentric_exact()
    assert not np.isfinite(entrance_pupil(L).z)                # pupil genuinely at infinity
    r = L.trace(ot.Pupil(n_rays=150))
    assert all(r[k].alive.sum() > 0 for k in range(len(L.fields)))   # rays survive (no nan aim)
    tc = r.telecentricity(plot=False)
    assert np.isfinite(tc.cra_obj_deg).all()                   # finite chief-ray angles
    assert tc.max_abs_obj_deg < 0.5                            # well-behaved slow lens is near-telecentric


def _bitelecentric_system():
    """Finite object; two f=100 lenses with the stop at their shared focal point -> entrance
    *and* exit pupils at infinity -> bi-telecentric."""
    f = 100.0
    R1, R2 = _lens_radii(f)
    L = ot.System(587.6, object_distance=200.0, field_type="height")
    for h in (0.0, 5.0, 10.0):
        L.add_field(h)
    L.add(R1,            1.5,   glass="N-BK7", semi_dia=24.0)                 # s1 lens1 front
    L.add(R2,            100.0, glass="air",   semi_dia=24.0)                 # s2 lens1 back
    L.add(float("inf"),  100.0, glass="air",   semi_dia=8.0, stop=True)      # s3 = shared focus = stop
    L.add(R1,            1.5,   glass="N-BK7", semi_dia=24.0)                 # s4 lens2 front
    L.add(R2,            100.0, glass="air",   semi_dia=24.0)                 # s5 lens2 back -> image
    L.focus()
    return L


# ---------------------------------------------------------------- analysis

def test_telecentric_design_has_small_cra():
    L = _telecentric_system(stop_gap=100.0)       # stop one focal length before the lens
    tc = L.trace(ot.Pupil(n_rays=120)).telecentricity(plot=False)
    assert tc.cra_deg[0] == pytest.approx(0.0, abs=1e-6)     # on-axis chief ray is the axis
    assert tc.max_abs_deg < 1.0                              # near-telecentric (thick-lens residual)
    # exit pupil pushed far from the lens -> the paraxial telecentric signature
    assert abs(tc.exit_pupil_z) > 2000.0 or not np.isfinite(tc.exit_pupil_z)
    # and far smaller chief-ray angle than the ordinary (stop-at-lens) design
    ord_tc = _ordinary_system().trace(ot.Pupil(n_rays=120)).telecentricity(plot=False)
    assert tc.max_abs_deg < 0.2 * ord_tc.max_abs_deg


def test_ordinary_design_is_not_telecentric():
    L = _ordinary_system()
    tc = L.trace(ot.Pupil(n_rays=120)).telecentricity(plot=False)
    assert tc.max_abs_deg > 3.0                              # several degrees of chief-ray angle
    assert np.isfinite(tc.exit_pupil_z) and abs(tc.exit_pupil_z) < 500.0   # exit pupil nearby


def test_cra_grows_with_field_when_not_telecentric():
    L = _ordinary_system()
    tc = L.trace(ot.Pupil(n_rays=120)).telecentricity(plot=False)
    assert tc.cra_deg[2] > tc.cra_deg[1] > tc.cra_deg[0]     # monotone with field
    assert np.allclose(tc.cra_mrad, np.radians(tc.cra_deg) * 1e3)


def test_signed_cra_magnitude_and_onaxis():
    L = _ordinary_system()
    tc = L.trace(ot.Pupil(n_rays=120)).telecentricity(plot=False)
    assert np.allclose(np.abs(tc.cra_signed_deg), tc.cra_deg)   # magnitude agrees with |signed|
    assert tc.cra_signed_deg[0] == pytest.approx(0.0, abs=1e-6) # on-axis has no direction
    assert np.allclose(tc.cra_signed_mrad, np.radians(tc.cra_signed_deg) * 1e3)


# ---------------------------------------------------------------- object space

def test_object_space_not_applicable_for_infinite_object():
    L = _ordinary_system()                          # object at infinity
    tc = L.trace(ot.Pupil(n_rays=120)).telecentricity(plot=False)
    assert tc.object_applicable is False
    assert np.all(np.isnan(tc.cra_obj_deg))
    assert np.isnan(tc.max_abs_obj_deg)
    assert tc.is_telecentric_object is False


def test_object_space_telecentric_design():
    L = _object_telecentric_system()
    tc = L.trace(ot.Pupil(n_rays=120)).telecentricity(plot=False)
    assert tc.object_applicable is True
    assert tc.cra_obj_deg[0] == pytest.approx(0.0, abs=1e-6)     # on-axis
    assert tc.max_abs_obj_deg < 1.0                             # object-space chief rays ~parallel
    assert abs(tc.entrance_pupil_z) > 2000.0 or not np.isfinite(tc.entrance_pupil_z)  # EP ~at infinity
    # this design is object-telecentric but NOT image-telecentric (exit pupil is the nearby stop)
    assert tc.max_abs_deg > tc.max_abs_obj_deg


# ---------------------------------------------------------------- bi-telecentric

def test_bitelecentric_design():
    L = _bitelecentric_system()
    tc = L.trace(ot.Pupil(n_rays=120)).telecentricity(plot=False)
    assert tc.object_applicable is True
    assert tc.max_abs_obj_deg < 1.0 and tc.max_abs_deg < 1.0    # both sides near-parallel
    # both pupils pushed far from the lens -> the bi-telecentric signature
    assert abs(tc.entrance_pupil_z) > 2000.0 or not np.isfinite(tc.entrance_pupil_z)
    assert abs(tc.exit_pupil_z)     > 2000.0 or not np.isfinite(tc.exit_pupil_z)


def test_bitelecentric_flag_logic():
    n = 3
    tiny = np.full(n, 5e-4)                          # ~9 µrad, below the 1 mrad threshold
    big  = np.full(n, 2.0)                           # 2 deg
    z = np.zeros(n)
    both = Telecentricity(np.arange(n), tiny, tiny, float("inf"),
                          tiny, tiny, float("inf"), True, "height")
    assert both.is_telecentric and both.is_telecentric_object and both.is_bitelecentric
    one = Telecentricity(np.arange(n), tiny, tiny, float("inf"),
                         big, big, 50.0, True, "height")
    assert one.is_telecentric and not one.is_telecentric_object and not one.is_bitelecentric


# ---------------------------------------------------------------- operand

def test_operand_residuals_match_analysis():
    L = _ordinary_system()
    src = ot.Pupil(n_rays=120)
    op = Operand("telecentricity")                 # one residual per field, radians
    r = evaluate(L, [op], source=src)
    tc = L.trace(src).telecentricity(plot=False)
    assert len(r) == len(L.fields)
    assert np.allclose(r, np.radians(tc.cra_deg), atol=1e-6)


def test_object_operand_residuals_match_analysis():
    L = _object_telecentric_system()
    src = ot.Pupil(n_rays=120)
    r = evaluate(L, [Operand("telecentricity_object")], source=src)   # object-space, radians
    tc = L.trace(src).telecentricity(plot=False)
    assert len(r) == len(L.fields)
    assert np.allclose(r, np.radians(tc.cra_obj_deg), atol=1e-6)


def test_operand_bound_only_penalizes_above():
    L = _ordinary_system()
    src = ot.Pupil(n_rays=120)
    # target far above any real chief-ray angle -> '<' bound gives zero penalty everywhere
    r_hi = evaluate(L, [Operand("telecentricity", target=1.0, op="<")], source=src)
    assert np.allclose(r_hi, 0.0)
    # target 0 -> every positive chief-ray angle is penalized (and stays non-negative)
    r_lo = evaluate(L, [Operand("telecentricity", target=0.0, op="<")], source=src)
    assert np.all(r_lo >= 0.0) and r_lo[2] > 0.0


def test_distortion_operand_matches_chief_ray_height():
    """Distortion operand = (h_real - h_ideal)/h_ideal of the chief ray at `plane`,
    one residual per field, zero on-axis, and plane-aware."""
    L = _ordinary_system()                             # object at infinity -> h_ideal = f·tanθ
    src = ot.Pupil(n_rays=120)
    res = L.trace(src)
    z_sensor = res[0].best_focus
    efl = float(L.efl)
    manual = []
    for fi, (fx, fy) in enumerate(L.fields):
        m = np.hypot(fx, fy)
        if m < 1e-9:
            manual.append(0.0); continue
        tr = res[fi]
        cP = np.asarray(tr.chief_P, float); cd = np.asarray(tr.chief_dir, float)
        t = (z_sensor - cP[2]) / cd[2]
        h = np.hypot(cP[0] + cd[0] * t, cP[1] + cd[1] * t)
        manual.append((h - efl * np.tan(np.radians(m))) / (efl * np.tan(np.radians(m))))
    r = evaluate(L, [Operand("distortion", plane="sensor")], source=src)
    assert len(r) == len(L.fields)
    assert r[0] == 0.0                                 # on-axis distortion is zero by definition
    assert np.allclose(r, manual, atol=1e-9)


def test_distortion_operand_bound_only_penalizes_above():
    L = _ordinary_system()
    src = ot.Pupil(n_rays=120)
    # 100% bound is far above any real distortion -> '<' gives zero penalty
    assert np.allclose(evaluate(L, [Operand("distortion", target=1.0, op="<")], source=src), 0.0)


def test_dls_drives_toward_telecentric():
    """Start with the stop too close to the lens; let DLS move it to make the system telecentric."""
    L = _telecentric_system(stop_gap=60.0)         # not yet telecentric
    before = L.trace(ot.Pupil(n_rays=120)).telecentricity(plot=False).max_abs_deg
    res = L.optimize_dls(
        vary=["s1.thickness"],
        targets={"telecentricity": "min"},
        source=ot.Pupil(n_rays=120),
        bounds={"s1.thickness": (20.0, 180.0)},
        maxiter=30,
    )
    after = L.trace(ot.Pupil(n_rays=120)).telecentricity(plot=False).max_abs_deg
    assert after < before * 0.25                   # chief-ray angle cut substantially
    assert L.s(1).thickness == pytest.approx(100.0, abs=15.0)   # stop moved toward front focal point
