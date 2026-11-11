"""Damped-least-squares (Levenberg–Marquardt) optimizer (v0.5).

Minimizes ``||r||²`` over the named variables, where ``r`` is the residual vector from a list of
:class:`~optray.merit.Operand` (see optray.merit). Each iteration forms the finite-difference Jacobian
``J = ∂r/∂x``, then takes the damped step solving ``(JᵀJ + λ·diag(JᵀJ))Δx = −Jᵀr`` (Marquardt
scaling). λ adapts: accept the step and shrink λ when the cost drops, else grow λ and retry. Variables
are internally scaled by their magnitude for conditioning; bounds are applied by projection.

Unlike the scalar :func:`optray.optimize.optimize` (scipy Powell/Nelder-Mead on one metric at each
field's own focus), this is true least squares over a multi-operand, **plane-aware** merit — so it can
see and correct field curvature on a common sensor plane, and it won't stall on the noise that defeats
the gradient-free methods."""
from __future__ import annotations
from dataclasses import dataclass
from typing import List, Optional
import numpy as np

from .optimize import _accessors
from .merit import evaluate, merit_value, targets_to_operands


@dataclass
class DLSResult:
    """Summary of a DLS run."""
    success: bool                 # converged and improved on the start
    vary: List[str]
    x0: np.ndarray                # starting variable values (physical units)
    x: np.ndarray                 # final values (physical units)
    merit0: float                 # sqrt(mean r²) at start
    merit: float                  # sqrt(mean r²) at end
    iterations: int
    nfev: int                     # residual-vector evaluations (≈ traces)

    def __repr__(self):
        pairs = ", ".join(f"{k}={v:.4g}" for k, v in zip(self.vary, self.x))
        return (f"DLSResult({self.merit0:.4g} -> {self.merit:.4g}, "
                f"iters={self.iterations}, nfev={self.nfev}, {pairs})")


def optimize_dls(system, vary: List[str], operands=None, source=None, targets=None,
                 plane="sensor", maxiter: int = 50, tol: float = 1e-8, lm_lambda: float = 1e-3,
                 bounds=None, verbose: bool = False) -> DLSResult:
    """Levenberg–Marquardt minimization of the operand residuals.

    vary     : parameter handles ('s1.radius', 's2.thickness', ...), as in :func:`optimize`.
    operands : list of :class:`~optray.merit.Operand` (full control), OR
    targets  : a friendly ``{'efl': 49.45, 'spot': 'min', ...}`` dict compiled to operands
               (see :func:`~optray.merit.targets_to_operands`); ``plane`` sets its ray-operand plane.
    source   : ray source (needed if any ray operand is present), e.g. ``ot.Pupil(n_rays=...)``.
    bounds   : optional {handle: (lo, hi)} hard limits (physical units); None sides are one-sided.
    Mutates `system` in place to the best point found; restores the start if it cannot improve.
    """
    if operands is None:
        if targets is None:
            raise ValueError("pass operands=[...] or targets={...}")
        operands = targets_to_operands(targets, plane=plane)
    gets, sets = zip(*[_accessors(system, h) for h in vary])
    x0 = np.array([g() for g in gets], float)
    scale = np.where(np.abs(x0) > 1e-9, np.abs(x0), 1.0)         # condition the search
    n = len(x0)

    lo = np.full(n, -np.inf); hi = np.full(n, np.inf)
    if bounds:
        for i, h in enumerate(vary):
            b = bounds.get(h, (None, None))
            if b[0] is not None: lo[i] = b[0] / scale[i]
            if b[1] is not None: hi[i] = b[1] / scale[i]

    def apply(xs):                                              # xs in scaled units
        for s, v in zip(sets, xs * scale):
            s(v)

    def resid(xs):
        apply(np.clip(xs, lo, hi))
        return evaluate(system, operands, source)

    x = np.clip(x0 / scale, lo, hi)
    r = resid(x); cost = float(r @ r); nfev = 1
    merit0 = float(np.sqrt(np.mean(r ** 2))) if len(r) else 0.0
    lam = float(lm_lambda)
    iters = 0

    for iters in range(1, maxiter + 1):
        # ---- finite-difference Jacobian J[:, j] = ∂r/∂x_j (scaled vars, forward diff) ----
        J = np.empty((len(r), n))
        for j in range(n):
            h = 1e-6 * max(1.0, abs(x[j]))
            xj = x.copy(); xj[j] += h
            J[:, j] = (resid(xj) - r) / h
            nfev += 1
        apply(np.clip(x, lo, hi))                               # restore to current point
        JtJ = J.T @ J
        Jtr = J.T @ r
        diag = np.diag(JtJ).copy()
        diag[diag <= 0] = 1e-12                                 # keep the damping positive

        # ---- adapt λ until a step reduces the cost (or give up) ----
        improved = False
        for _ in range(12):
            try:
                step = np.linalg.solve(JtJ + lam * np.diag(diag), -Jtr)
            except np.linalg.LinAlgError:
                lam *= 10.0; continue
            x_new = np.clip(x + step, lo, hi)
            r_new = resid(x_new); nfev += 1
            cost_new = float(r_new @ r_new)
            if cost_new < cost:
                dcost = cost - cost_new
                x, r, cost = x_new, r_new, cost_new
                lam = max(lam * 0.3, 1e-12)
                improved = True
                if verbose:
                    print(f"  iter {iters:2d}: merit {np.sqrt(np.mean(r**2)):.5g}  λ={lam:.1e}")
                break
            lam *= 10.0
        if not improved:
            break
        if dcost <= tol * max(cost, 1e-30):                     # converged
            break

    merit = float(np.sqrt(np.mean(r ** 2))) if len(r) else 0.0
    if merit <= merit0:
        apply(np.clip(x, lo, hi)); xbest, ok = x * scale, True
    else:                                                       # safety: never return worse
        apply(x0 / scale); xbest, merit, ok = x0, merit0, False
    system.focus()
    return DLSResult(ok, list(vary), x0, np.asarray(xbest, float),
                     merit0, merit, iters, nfev)
