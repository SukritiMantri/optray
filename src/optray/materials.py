"""Glass catalog — refractive index via Sellmeier dispersion.

This module is functional (not a stub): index() works today.
Coefficients are public catalog values; extend `_SELLMEIER` as needed.
"""
from __future__ import annotations
from dataclasses import dataclass
import warnings
import numpy as np

# Fraunhofer reference lines [nm] used for n_d and the Abbe number V_d.
LINE_d, LINE_F, LINE_C = 587.5618, 486.1327, 656.2725

# Nominal wavelength window [nm] over which the catalog's Sellmeier fits are
# trustworthy (Schott glasses are fit ~0.31–2.5 um). Outside this the formula is
# an extrapolation and `dispersion()` warns; near a Sellmeier pole it errors.
VALID_NM = (350.0, 2500.0)

# name: (B1, B2, B3, C1, C2, C3)   with C in um^2   (Sellmeier equation)
_SELLMEIER = {
    "N-BK7":  (1.03961212, 0.231792344, 1.01046945, 6.00069867e-3, 2.00179144e-2, 103.560653),
    "N-SF2":  (1.47343127, 0.163681849, 1.36920899, 1.09019098e-2, 5.85683687e-2, 127.404933),
    "N-SF11": (1.73759695, 0.313747346, 1.89878101, 1.31887070e-2, 6.23068142e-2, 155.236290),
    "N-BAF10":(1.5851495,  0.143559385, 1.08521269,  9.26681282e-3, 4.24489805e-2, 105.613573),
    "F2":     (1.34533359, 0.209073176, 0.937357162, 9.97743871e-3, 4.70450767e-2, 111.886764),
    "N-SK16": (1.34317774, 0.241144399, 0.994317969, 7.04687339e-3, 2.29005000e-2, 92.7508526),
    # --- low-dispersion crowns (apo / fluorite end) ---
    "N-FK51A":(0.971247817, 0.216901417, 0.904651666, 4.72301995e-3, 1.53575612e-2, 168.681330),
    "CaF2":   (0.5675888,   0.4710914,   3.8484723,   2.52643000e-3, 1.00783400e-2, 1200.55560),
    "N-BAK4": (1.28834642,  0.132817724, 0.945395373, 7.79980626e-3, 3.15631177e-2, 105.965875),
    # --- high-index crown (field flattening) ---
    "N-LAK22":(1.14229781,  0.535138441, 1.04088385,  5.85778594e-3, 1.98546147e-2, 100.834017),
    # --- flints (dispersion ladder) ---
    "N-SF6":  (1.77931763,  0.338149866, 2.08734474,  1.33714182e-2, 6.17533621e-2, 174.017590),
    "N-SF5":  (1.52481889,  0.187085527, 1.42729015,  1.12547560e-2, 5.88995392e-2, 129.141675),
    # --- special short flint (apo secondary-spectrum tuning) ---
    "N-KZFS4":(1.35055424,  0.197575506, 1.09962992,  8.76282070e-3, 3.71767201e-2, 90.3866994),
    # TODO: extend the catalog as needed.
}


def index(glass: str, wavelength_nm: float) -> float:
    """Refractive index of `glass` at `wavelength_nm`.

    'air' / 'vacuum' / '' -> 1.0.  Unknown names raise KeyError.
    """
    g = (glass or "").strip()
    if g.lower() in ("air", "vacuum", ""):
        return 1.0
    if g not in _SELLMEIER:
        raise KeyError(f"Unknown glass {glass!r}; known: {sorted(_SELLMEIER)} (+ air)")
    B1, B2, B3, C1, C2, C3 = _SELLMEIER[g]
    l2 = (wavelength_nm * 1e-3) ** 2          # wavelength in um, squared
    n2 = 1.0 + B1 * l2 / (l2 - C1) + B2 * l2 / (l2 - C2) + B3 * l2 / (l2 - C3)
    return float(np.sqrt(n2))


def catalog() -> list:
    """Names of glasses currently in the catalog."""
    return sorted(_SELLMEIER)


def abbe(glass: str):
    """Return ``(n_d, V_d)`` for a catalog glass (Fraunhofer d/F/C lines).

    V_d = (n_d - 1) / (n_F - n_C) is the Abbe number: large = low dispersion
    (crown), small = high dispersion (flint).
    """
    nd = index(glass, LINE_d)
    nF = index(glass, LINE_F)
    nC = index(glass, LINE_C)
    return nd, (nd - 1.0) / (nF - nC)


def _poles_nm(glass: str):
    """Sellmeier resonance wavelengths [nm] (sqrt of the C coefficients)."""
    C = _SELLMEIER[glass][3:]
    return sorted(float(np.sqrt(c) * 1e3) for c in C)


@dataclass
class Dispersion:
    """Sampled dispersion curve of one glass, plus its d/F/C indices and V_d."""
    glass: str
    wavelengths: np.ndarray          # nm
    n: np.ndarray                    # index at each wavelength
    n_d: float
    n_F: float
    n_C: float
    V_d: float

    def __repr__(self):
        return (f"Dispersion({self.glass}: n_d={self.n_d:.5f}, V_d={self.V_d:.2f}, "
                f"{self.wavelengths[0]:.0f}-{self.wavelengths[-1]:.0f} nm)")

    def plot(self, ax=None):
        import matplotlib.pyplot as plt
        if ax is None:
            _, ax = plt.subplots(figsize=(6, 4))
        ax.plot(self.wavelengths, self.n, lw=2, color="#1f77b4")
        for wl, name, c in ((LINE_F, "F", "#2c7fb8"),
                            (LINE_d, "d", "#000000"),
                            (LINE_C, "C", "#d62728")):
            if self.wavelengths[0] <= wl <= self.wavelengths[-1]:
                ax.axvline(wl, ls="--", lw=0.8, color=c, alpha=0.6)
                ax.text(wl, ax.get_ylim()[1], name, color=c, va="bottom", ha="center", fontsize=9)
        ax.set_xlabel("wavelength (nm)")
        ax.set_ylabel("refractive index  n")
        ax.set_title(f"{self.glass}   n_d={self.n_d:.4f},  V_d={self.V_d:.1f}")
        ax.grid(True, alpha=0.3)
        return ax


def dispersion(glass: str, wl_range=(380.0, 750.0), num: int = 200, plot: bool = True):
    """Sample (and optionally plot) a glass's refractive index vs wavelength.

    Parameters
    ----------
    glass : catalog glass name (see :func:`catalog`).
    wl_range : (min_nm, max_nm) wavelength span to sample. You may widen it, but
        Sellmeier is a *fit*: outside ``VALID_NM`` (~350–2500 nm) a warning is
        issued, and a range that reaches a Sellmeier pole raises ``ValueError``.
    num : number of samples across the range.
    plot : draw n vs lambda with the d/F/C lines marked.

    Returns a :class:`Dispersion` (curve arrays + n_d/n_F/n_C + V_d).
    """
    g = (glass or "").strip()
    if g not in _SELLMEIER:
        raise KeyError(f"Unknown glass {glass!r}; known: {sorted(_SELLMEIER)}")
    lo, hi = float(wl_range[0]), float(wl_range[1])
    if not lo < hi:
        raise ValueError(f"wl_range must be increasing, got {wl_range}")
    # hard guard: never sample across a Sellmeier resonance (n diverges there)
    for p in _poles_nm(g):
        if lo <= p <= hi:
            raise ValueError(f"{g}: wl_range {wl_range} crosses a Sellmeier pole at "
                             f"{p:.0f} nm — index diverges; stay within the transparency band.")
    # soft guard: warn if extrapolating beyond the nominal fit window
    if lo < VALID_NM[0] or hi > VALID_NM[1]:
        warnings.warn(f"{g}: wl_range {wl_range} nm extends beyond the nominal Sellmeier "
                      f"validity window {VALID_NM} nm — values there are extrapolated.",
                      stacklevel=2)
    wl = np.linspace(lo, hi, int(num))
    n = np.array([index(g, w) for w in wl])
    nd, Vd = abbe(g)
    res = Dispersion(g, wl, n, nd, index(g, LINE_F), index(g, LINE_C), Vd)
    if plot:
        res.plot()
    return res


def glass_map(glasses=None, plot: bool = True, annotate: bool = True):
    """Abbe diagram: n_d vs V_d for the catalog (V_d axis reversed, by convention).

    Parameters
    ----------
    glasses : names to include (default: the whole catalog).
    plot : draw the scatter (crown on the left / high-V, flint on the right).
    annotate : label each point with its glass name.

    Returns a list of ``(name, n_d, V_d)`` tuples.
    """
    names = list(glasses) if glasses is not None else catalog()
    data = [(g, *abbe(g)) for g in names]        # (name, n_d, V_d)
    if plot:
        import matplotlib.pyplot as plt
        _, ax = plt.subplots(figsize=(7, 5))
        for name, nd, Vd in data:
            ax.scatter(Vd, nd, s=45, color="#1f77b4", zorder=3)
            if annotate:
                ax.annotate(name, (Vd, nd), textcoords="offset points",
                            xytext=(5, 4), fontsize=8)
        ax.invert_xaxis()                        # Abbe convention: V_d decreases left→right
        ax.set_xlabel("Abbe number  V_d")
        ax.set_ylabel("refractive index  n_d")
        ax.set_title("Glass map (Abbe diagram)")
        ax.grid(True, alpha=0.3)
    return data
