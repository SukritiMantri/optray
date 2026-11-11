"""v0.5 — ABCD ray-transfer matrices (System.abcd + paraxial primitives)."""
import numpy as np
import pytest
import optray as ot
from optray.materials import index
from optray import ABCD


def test_primitives():
    assert np.allclose(ABCD.free_space(50), [[1, 50], [0, 1]])
    assert np.allclose(ABCD.thin_lens(100), [[1, 0], [-0.01, 1]])
    # refraction air->glass, flat surface -> no power, det = n1/n2
    assert np.allclose(ABCD.refraction(float("inf"), 1.0, 1.5), [[1, 0], [0, 1/1.5]])
    r = ABCD.refraction(50.0, 1.0, 1.5)
    assert r[1, 0] == pytest.approx(-(1.5 - 1.0) / (1.5 * 50.0))
    assert r[1, 1] == pytest.approx(1.0 / 1.5)


def test_efl_from_abcd_matches_paraxial():
    """For an air->air system, EFL = -1/C of the system matrix."""
    L = ot.System(587.6)
    L.add(61.47,  6.0, glass="N-BK7", semi_dia=12)
    L.add(-43.16, 2.5, glass="N-SF2", semi_dia=12)
    L.add(-543.3, 95.0, glass="air",  semi_dia=12)
    M = L.abcd()
    assert np.linalg.det(M) == pytest.approx(1.0, abs=1e-9)      # air -> air
    assert -1.0 / M[1, 0] == pytest.approx(L.efl, rel=1e-6)


def test_afocal_expander_has_zero_power_and_right_magnification():
    """A Galilean beam expander is afocal (C~0) with transverse magnification A = |f2/f1|."""
    n = index("N-BK7", 633.0)
    f1, f2 = -25.0, 75.0
    R1, R2 = 2*(n-1)*f1, 2*(n-1)*f2
    E = ot.System(633.0)
    E.add( R1, 2, glass="N-BK7", semi_dia=4);  E.add(-R1, 50, glass="air", semi_dia=4)
    E.add( R2, 3, glass="N-BK7", semi_dia=10); E.add(-R2, 30, glass="air", semi_dia=10)
    M = E.abcd()
    assert abs(M[1, 0]) < 2e-3                                   # afocal: ~no net power
    assert M[0, 0] == pytest.approx(f2/abs(f1), rel=0.05)        # beam magnification ~3x
    assert np.linalg.det(M) == pytest.approx(1.0, abs=1e-9)


def test_partial_range_composes_to_full():
    """abcd(first..mid) then the gap then abcd(mid+1..last) == full abcd."""
    L = ot.System(587.6)
    L.add(61.47,  6.0, glass="N-BK7", semi_dia=12)
    L.add(-43.16, 8.0, glass="air",   semi_dia=12)
    L.add(100.0,  4.0, glass="N-BK7", semi_dia=12)
    L.add(-100.0, 50.0, glass="air",  semi_dia=12)
    full  = L.abcd()
    front = L.abcd(first=1, last=2)                              # through the first element
    back  = L.abcd(first=3, last=4)                              # through the second element
    gap   = ABCD.free_space(L.s(2).thickness)                        # the air gap between them
    assert np.allclose(back @ gap @ front, full, atol=1e-9)
