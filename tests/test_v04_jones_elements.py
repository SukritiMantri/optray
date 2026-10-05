"""v0.4 tier 3 — idealized Jones-matrix elements (polarizer / waveplate / general 2x2)."""
import numpy as np
import optray as ot


def _through(elements, pol="x", n_rays=200):
    S = ot.System(587.6, object_distance=float("inf"), field_type="angle", weights=None)
    for i, el in enumerate(elements):
        S.add(radius=float("inf"), thickness=2, glass="air", semi_dia=10, stop=(i == 0), jones=el)
    S.add(radius=float("inf"), thickness=10, glass="air", semi_dia=10)
    S.set_fields([(0, 0)])
    return S.trace(ot.Collimated(diameter=6, n_rays=n_rays, polarization=pol))


def test_crossed_and_parallel_polarizers():
    assert _through([ot.Polarizer(0), ot.Polarizer(90)]).transmission() < 1e-9   # crossed → 0
    assert abs(_through([ot.Polarizer(0), ot.Polarizer(0)]).transmission() - 1.0) < 1e-9  # parallel → 1


def test_malus_law():
    for th in (0, 30, 45, 60, 90):
        T = _through([ot.Polarizer(th)]).transmission()          # linear-x through analyzer at θ
        assert abs(T - np.cos(np.deg2rad(th)) ** 2) < 1e-6


def test_partial_polarizer_extinction():
    # a real polarizer with 100:1 extinction, crossed, leaks ~1/100
    T = _through([ot.Polarizer(0), ot.Polarizer(90, extinction=100)]).transmission()
    assert abs(T - 0.01) < 2e-3


def test_quarter_waveplate_retardance():
    S = ot.System(587.6, object_distance=float("inf"), field_type="angle", weights=None)
    S.add(radius=float("inf"), thickness=2, glass="air", semi_dia=10, stop=True,
          jones=ot.Waveplate(0.25, 45))
    S.add(radius=float("inf"), thickness=10, glass="air", semi_dia=10)
    S.set_fields([(0, 0)])
    p = S.trace(ot.Pupil(n_rays=200, polarization="unpolarized"))[0].polarization(plot=False)
    assert abs(p.mean_retardance - 0.25) < 1e-6            # quarter-wave
    assert p.mean_diattenuation < 1e-6                    # a retarder has no diattenuation


def test_quarter_waveplate_makes_circular():
    # linear-x into a QWP at 45° comes out circular: |Ex| == |Ey|, 90° out of phase
    r = _through([ot.Waveplate(0.25, 45)], pol="x", n_rays=40)
    E = r.E[0, r.alive][0]
    assert abs(abs(E[0]) - abs(E[1])) < 1e-6
    assert abs(abs(np.angle(E[0]) - np.angle(E[1])) - np.pi / 2) < 1e-6


def test_half_waveplate_rotates_linear():
    # HWP at θ rotates linear polarization by 2θ: x through HWP@45 → y (blocked by an x analyzer)
    assert _through([ot.Waveplate(0.5, 45), ot.Polarizer(0)]).transmission() < 1e-9
    assert abs(_through([ot.Waveplate(0.5, 45), ot.Polarizer(90)]).transmission() - 1.0) < 1e-9


def test_general_jones_rotator():
    t = np.pi / 4
    rot = ot.JonesElement([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    E = _through([rot], pol="x", n_rays=40).E[0]
    al = _through([rot], pol="x", n_rays=40).alive
    e = E[al][0]
    assert abs(abs(e[0]) - abs(e[1])) < 1e-6              # x rotated to 45° → equal components


def test_jones_off_by_default():
    # no jones element → ordinary trace, geometry untouched
    S = ot.System(587.6, object_distance=float("inf"), field_type="angle", weights=None)
    S.add(radius=50, thickness=4, glass="N-BK7", semi_dia=5, stop=True)
    S.add(radius=-50, thickness=20, glass="air", semi_dia=5)
    S.set_fields([(0, 0)]); S.focus()
    r = S.trace(ot.Collimated(diameter=9, n_rays=200))
    assert r.E is None and r.system.surfaces[0].jones is None
