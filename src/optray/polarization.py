"""Polarization analyses (v0.4 tier 3).

From a ``polarization="unpolarized"`` trace (two orthogonal input states → ``res.E`` of shape
``(2, N, 3)``), reconstruct each ray's **2×2 Jones matrix** and read off:

  * **diattenuation** — amplitude asymmetry between the two eigen-polarizations, from the singular
    values ``σ`` of ``J``:  ``D = (σ₁² − σ₂²)/(σ₁² + σ₂²)`` (0 = none, 1 = perfect polarizer);
  * **retardance** — phase asymmetry, from the eigenvalues ``λ`` of ``J``'s unitary (retarder) part:
    ``δ = |arg λ₁ − arg λ₂|`` (reported in **waves**, 0 … 0.5).

Both are shown as **per-ray pupil maps** (values vs the exit-pupil footprint), the polarization analog
of a wavefront map. Both are invariant to the choice of orthonormal input/output bases.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import matplotlib.pyplot as plt


def _transverse_basis(d):
    """Per-ray orthonormal basis (e1, e2) ⊥ each direction in ``d`` (N,3) — same construction the
    source uses, so it's well-defined off-axis."""
    d = d / np.linalg.norm(d, axis=1, keepdims=True)
    up = np.array([0.0, 1.0, 0.0])
    a = np.tile(up, (len(d), 1))
    bad = np.abs(d @ up) > 0.999
    a[bad] = np.array([0.0, 0.0, 1.0])
    e1 = np.cross(a, d); e1 /= np.linalg.norm(e1, axis=1, keepdims=True)
    e2 = np.cross(d, e1)
    return e1, e2


def jones_matrices(res):
    """Per-ray 2×2 Jones matrices ``J`` (n_alive, 2, 2) from a K=2 (unpolarized) trace, plus the
    alive exit-pupil coordinates ``(xp, yp)``. Columns of ``J`` are the two orthogonal-input outputs
    projected onto a per-ray output transverse basis."""
    if res.E is None or res.E.shape[0] < 2:
        raise RuntimeError(
            "diattenuation / retardance need an unpolarized trace "
            "(polarization='unpolarized'): the two orthogonal input states give the 2x2 Jones matrix")
    al = res.alive
    E1, E2 = res.E[0, al], res.E[1, al]                     # outputs for the two orthogonal inputs
    o1, o2 = _transverse_basis(res.d[al])                   # output transverse basis
    n = int(al.sum())
    J = np.empty((n, 2, 2), complex)
    J[:, 0, 0] = np.sum(E1 * o1, axis=1); J[:, 1, 0] = np.sum(E1 * o2, axis=1)   # input 1 → col 0
    J[:, 0, 1] = np.sum(E2 * o1, axis=1); J[:, 1, 1] = np.sum(E2 * o2, axis=1)   # input 2 → col 1
    return J, res.xp[al], res.yp[al]


@dataclass
class PolarizationPupil:
    """Per-ray polarization pupil maps: ``diattenuation`` (0..1) and ``retardance`` (waves) over the
    exit-pupil footprint ``(xp, yp)``."""
    xp: np.ndarray
    yp: np.ndarray
    diattenuation: np.ndarray
    retardance: np.ndarray            # waves

    @property
    def max_diattenuation(self):
        return float(self.diattenuation.max()) if self.diattenuation.size else 0.0

    @property
    def mean_diattenuation(self):
        return float(self.diattenuation.mean()) if self.diattenuation.size else 0.0

    @property
    def max_retardance(self):
        return float(self.retardance.max()) if self.retardance.size else 0.0

    @property
    def mean_retardance(self):
        return float(self.retardance.mean()) if self.retardance.size else 0.0

    def plot(self):
        return _plot_polarization(self)


def diatten_retard(J):
    """Diattenuation (0..1) and retardance (waves) of each 2×2 Jones matrix in ``J`` (…, 2, 2).
    ``D`` from the singular values; retardance from the eigenvalues of the unitary (retarder) part of
    the polar decomposition. Both invariant to the input/output basis."""
    U, s, Vh = np.linalg.svd(J)                            # batched SVD
    s1, s2 = s[..., 0], s[..., 1]
    D = (s1 ** 2 - s2 ** 2) / (s1 ** 2 + s2 ** 2 + 1e-300)
    Q = U @ Vh                                            # unitary retarder part
    lam = np.linalg.eigvals(Q)
    dphi = np.angle(lam[..., 0]) - np.angle(lam[..., 1])
    ret = np.abs((dphi + np.pi) % (2 * np.pi) - np.pi) / (2 * np.pi)   # → waves in [0, 0.5]
    return D, ret


def polarization_pupil(res) -> PolarizationPupil:
    """Compute the diattenuation + retardance pupil maps for a (K=2) trace result."""
    J, xp, yp = jones_matrices(res)
    D, ret = diatten_retard(J)
    return PolarizationPupil(xp, yp, D, ret)


def _plot_polarization(p: PolarizationPupil):
    fig, ax = plt.subplots(1, 2, figsize=(9.0, 3.8))
    for a, val, title, unit in ((ax[0], p.diattenuation, "Diattenuation", ""),
                                (ax[1], p.retardance, "Retardance", " (waves)")):
        sc = a.scatter(p.xp, p.yp, c=val, s=14, cmap="viridis")
        fig.colorbar(sc, ax=a, shrink=0.85)
        a.set_aspect("equal"); a.set_xlabel("pupil x (mm)"); a.set_ylabel("pupil y (mm)")
        a.set_title(f"{title}{unit}  (max {val.max():.3g})" if val.size else title)
    plt.tight_layout(); plt.show()
    return fig
