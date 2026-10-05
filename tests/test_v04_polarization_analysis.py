"""v0.4 tier 3 — diattenuation / retardance pupil maps."""
import numpy as np
import optray as ot
from optray.polarization import diatten_retard


def _R(t):
    c, s = np.cos(t), np.sin(t)
    return np.array([[c, -s], [s, c]])


# ---- the σ/λ extraction against known Jones matrices --------------------------

def test_pure_diattenuator():
    a, b = 1.0, 0.6
    D, ret = diatten_retard(np.diag([a, b]).astype(complex)[None])
    assert abs(D[0] - (a**2 - b**2) / (a**2 + b**2)) < 1e-9
    assert ret[0] < 1e-9


def test_perfect_polarizer_diattenuation_one():
    D, _ = diatten_retard(np.diag([1.0, 0.0]).astype(complex)[None])
    assert abs(D[0] - 1.0) < 1e-9


def test_pure_retarders():
    for deg in (45, 90, 180):
        d = np.deg2rad(deg)
        D, ret = diatten_retard(np.diag([1.0, np.exp(1j * d)])[None])
        assert D[0] < 1e-9
        assert abs(ret[0] - deg / 360.0) < 1e-9        # retardance in waves


def test_retardance_basis_invariant():
    d = np.deg2rad(90)
    J = (_R(np.deg2rad(30)) @ np.diag([1.0, np.exp(1j * d)]) @ _R(-np.deg2rad(30)))[None]
    D, ret = diatten_retard(J)
    assert D[0] < 1e-9 and abs(ret[0] - 0.25) < 1e-9      # rotated QWP still 1/4 wave


# ---- end-to-end pupil maps ----------------------------------------------------

def _fast():
    F = ot.System(587.6, object_distance=float("inf"), field_type="angle", weights=None)
    F.add(radius=18, thickness=4, glass="N-BK7", semi_dia=9, stop=True)
    F.add(radius=-60, thickness=40, glass="air", semi_dia=9)
    F.set_fields([(0, 0)]); F.focus()
    return F.trace(ot.Pupil(n_rays=600, polarization="unpolarized"))[0]


def test_polarization_aberration_grows_to_pupil_edge():
    p = _fast().polarization(plot=False)
    rho = np.hypot(p.xp, p.yp)
    edge = rho > 0.8 * rho.max()
    ctr = rho < 0.2 * rho.max()
    assert p.diattenuation[edge].mean() > 10 * p.diattenuation[ctr].mean()   # edge >> center
    assert p.retardance[edge].mean() > 10 * p.retardance[ctr].mean()
    assert 0.0 <= p.max_diattenuation <= 1.0


def test_slow_lens_polarization_neutral():
    S = ot.System(587.6, object_distance=float("inf"), field_type="angle", weights=None)
    S.add(radius=200, thickness=4, glass="N-BK7", semi_dia=5, stop=True)
    S.add(radius=-200, thickness=390, glass="air", semi_dia=5)
    S.set_fields([(0, 0)]); S.focus()
    p = S.trace(ot.Pupil(n_rays=400, polarization="unpolarized"))[0].polarization(plot=False)
    assert p.max_diattenuation < 1e-3 and p.max_retardance < 1e-3


def test_polarization_needs_unpolarized_trace():
    F = ot.System(587.6, object_distance=float("inf"), field_type="angle", weights=None)
    F.add(radius=18, thickness=4, glass="N-BK7", semi_dia=9, stop=True)
    F.add(radius=-60, thickness=40, glass="air", semi_dia=9)
    F.set_fields([(0, 0)]); F.focus()
    try:
        F.trace(ot.Collimated(diameter=9, n_rays=100, polarization="x")).polarization(plot=False)
        assert False, "expected RuntimeError (needs K=2)"
    except RuntimeError:
        pass
