"""v0.5 — double-bounce ghost (reflection-path stray light) analysis."""
import numpy as np
import pytest
import optray as ot
from optray.coatings import interface_RT


def singlet(coat=None):
    L = ot.System(587.6, object_distance=float("inf"), field_type="angle", weights=None)
    L.add(radius=60, thickness=4, glass="N-BK7", semi_dia=14, stop=True, coating=coat)
    L.add(radius=-60, thickness=95, glass="air", semi_dia=14, coating=coat)
    L.add_field(0)
    L.focus()
    return L


# ---- v0.5 power channel (prerequisite) ----

def test_power_channel_matches_transmission():
    """The scalar power channel reproduces the |E|²-based transmission() (no polarization needed).

    They agree to ~1e-4, not exactly: the scalar channel averages s/p *per surface*
    (∏ ½(T_s+T_p)) while the carried field averages at the end (½(∏T_s + ∏T_p)) — benign for ghosts."""
    r_scalar = singlet().trace(ot.Pupil(n_rays=400))[0]
    r_pol = singlet().trace(ot.Pupil(n_rays=400, polarization="unpolarized"))[0]
    assert r_scalar.power() == pytest.approx(r_pol.transmission(), abs=2e-4)
    assert 0.0 <= r_scalar.power() <= 1.0


# ---- ghost brightness physics ----

def test_singlet_ghost_brightness_near_normal():
    """A thin on-axis beam's single ghost brightness ≈ R0·R1·T0·T1 at normal incidence."""
    gr = singlet().ghosts(ot.Collimated(diameter=0.6, n_rays=200))   # thin → near-normal
    assert len(gr.ghosts) == 1                                       # 2 refracting surfaces → 1 pair
    g = gr.ranked[0]
    assert g.surfaces == (1, 2)
    # analytic product at normal incidence (cos_i = 1)
    d = np.array([[0, 0, 1.0]]); N = np.array([[0, 0, -1.0]])
    R0, T0 = interface_RT(d, N, 1.0, 1.5167984, False)              # air→glass (s1)
    R1, T1 = interface_RT(d, N, 1.5167984, 1.0, False)              # glass→air (s2)
    expected = float((T0 * R1 * R0 * T1)[0])
    assert g.brightness == pytest.approx(expected, rel=0.03)
    assert 0.0 < g.brightness < 1.0


def test_ar_coating_suppresses_ghost():
    """An AR coating (lower surface R) dramatically dims the ghost vs bare glass."""
    bare = singlet().ghosts(ot.Collimated(diameter=12, n_rays=400)).ranked[0].brightness
    ar = singlet(ot.Coating([("MgF2", 0.25)], design_nm=550.0)) \
        .ghosts(ot.Collimated(diameter=12, n_rays=400)).ranked[0].brightness
    assert ar < 0.3 * bare                                          # ~(0.013/0.042)² ≈ 0.1× per bounce²


def test_ghost_much_fainter_than_main_path():
    """Every ghost is far dimmer than the directly transmitted beam, and a valid fraction."""
    L = singlet()
    main = L.trace(ot.Pupil(n_rays=400))[0].power()
    gr = L.ghosts(ot.Collimated(diameter=12, n_rays=400))
    for g in gr.ghosts:
        assert 0.0 <= g.brightness < 0.05 * main


# ---- enumeration + API ----

def test_pair_count_is_n_choose_2():
    """N refracting surfaces → C(N,2) double-bounce pairs."""
    L = ot.System(587.6, object_distance=float("inf"), field_type="angle", weights=None)
    L.add(radius=40, thickness=6, glass="N-BK7", semi_dia=12, stop=True)
    L.add(radius=-40, thickness=4, glass="air", semi_dia=12)
    L.add(radius=-200, thickness=90, glass="N-BK7", semi_dia=12)
    L.add(radius=200, thickness=40, glass="air", semi_dia=12)
    L.add_field(0); L.focus()
    gr = L.ghosts(ot.Collimated(diameter=16, n_rays=300))
    assert len(gr.ghosts) == 6                                      # C(4,2)
    b = [g.brightness for g in gr.ranked]
    assert b == sorted(b, reverse=True)                             # ranked brightest-first


def test_surfaces_restriction():
    """Passing `surfaces=` restricts which surfaces may reflect (→ fewer pairs)."""
    L = ot.System(587.6, object_distance=float("inf"), field_type="angle", weights=None)
    L.add(radius=40, thickness=6, glass="N-BK7", semi_dia=12, stop=True)
    L.add(radius=-40, thickness=4, glass="air", semi_dia=12)
    L.add(radius=-200, thickness=90, glass="N-BK7", semi_dia=12)
    L.add(radius=200, thickness=40, glass="air", semi_dia=12)
    L.add_field(0); L.focus()
    gr = L.ghosts(ot.Collimated(diameter=16, n_rays=200), surfaces=[1, 2])
    assert len(gr.ghosts) == 1 and gr.ghosts[0].surfaces == (1, 2)


def test_rejects_unsupported_cases():
    L = singlet()
    with pytest.raises(ValueError):
        L.ghosts(ot.Collimated(diameter=4), order=3)                # only double-bounce in v0.5
    with pytest.raises(TypeError):
        L.ghosts(ot.Pupil(n_rays=100))                             # whole-beam source required
    M = ot.System(587.6, object_distance=float("inf"), field_type="angle", weights=None)
    M.add(radius=float("inf"), thickness=-30, glass="mirror", semi_dia=10, stop=True)
    M.add_field(0)
    with pytest.raises(NotImplementedError):
        M.ghosts(ot.Collimated(diameter=4))                        # mirror in path = future work
