"""v0.5 optimizer groundwork — the analytic (closed-form) best_focus.

best_focus is now the vertex z* = -B/(2A) of the spot-variance parabola (exact, since each ray is a
straight line), replacing the old grid scan. These tests lock in the three properties the optimizer
needs: it is the true minimum, it matches a brute-force scan, and it is *continuous* in the lens
variables (the whole point — a differentiable merit for the DLS Jacobian)."""
import numpy as np
import optray as ot


def _triplet():
    s = ot.System(587.6)
    s.add(radius=40.1,   thickness=6.0,  glass="N-SK16", semi_dia=15)
    s.add(radius=-537.0, thickness=10.0, glass="air",    semi_dia=15)
    s.add(radius=-47.0,  thickness=1.0,  glass="F2",     semi_dia=10)
    s.add(radius=40.0,   thickness=10.8, glass="air",    semi_dia=4.7, stop=True)
    s.add(radius=234.5,  thickness=6.0,  glass="N-SK16", semi_dia=12.5)
    s.add(radius=-37.9,  thickness=70.0, glass="air",    semi_dia=12.5)
    s.set_fields([(0, 0), (0, 14), (0, 20)])
    s.focus("rms_spot")
    return s


def test_best_focus_is_the_minimum():
    """Spot at best_focus is not beaten by a small step either side (it's a true minimum)."""
    res = _triplet().trace(ot.Pupil(n_rays=1000))
    for i in range(len(res)):
        tr = res[i]
        z = tr.best_focus
        r0 = tr._spot_rms_at(z)[0]
        rp = tr._spot_rms_at(z + 0.01)[0]      # +10 µm
        rm = tr._spot_rms_at(z - 0.01)[0]
        assert r0 <= rp + 1e-9 and r0 <= rm + 1e-9


def test_best_focus_matches_bruteforce_scan():
    """The closed form agrees with a fine grid scan to < 1 µm."""
    res = _triplet().trace(ot.Pupil(n_rays=1000))
    for i in range(len(res)):
        tr = res[i]
        z = tr.best_focus
        zs = np.linspace(z - 0.5, z + 0.5, 4001)             # 0.25 µm grid around the vertex
        rms = [tr._spot_rms_at(zf)[0] for zf in zs]
        z_scan = zs[int(np.argmin(rms))]
        assert abs(z - z_scan) < 1e-3                        # < 1 µm


def test_best_focus_is_continuous_in_variables():
    """A tiny radius change moves best_focus smoothly (locally linear) — no grid-step jumps.
    This is the property the optimizer's finite-difference Jacobian depends on."""
    s = _triplet()
    r0 = s.s(1).radius

    def focus0(radius):
        s.s(1).radius = radius
        return s.trace(ot.Pupil(n_rays=1200))[0].best_focus

    f0 = focus0(r0)
    d = 1e-5 * abs(r0)                                       # finite-difference-scale nudge
    f1 = focus0(r0 + d)
    f2 = focus0(r0 + 2 * d)
    s.s(1).radius = r0                                       # restore

    # response must be nonzero (not quantized to a flat grid cell) ...
    assert abs(f1 - f0) > 1e-7
    # ... and locally linear: f(2d) - f0 ~ 2*(f(d) - f0)  (second difference ~ 0)
    second_diff = (f2 - f0) - 2.0 * (f1 - f0)
    assert abs(second_diff) < 0.05 * abs(f1 - f0)
