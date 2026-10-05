"""optray — an exact, thick-lens, non-paraxial sequential optical ray tracer.

Public API:
    System, Surface, PointSource, Collimated, GaussianMode
"""
from .surface import Surface
from .system import System
from .sources import PointSource, Collimated, Pupil
from .physicaloptics import GaussianMode
from .tolerance import ToleranceSpec, Criterion
from .coatings import Coating, CoatingSpectrum, JonesElement, Polarizer, Waveplate

__all__ = ["System", "Surface", "PointSource", "Collimated", "Pupil", "GaussianMode",
           "ToleranceSpec", "Criterion", "Coating", "CoatingSpectrum",
           "JonesElement", "Polarizer", "Waveplate"]
__version__ = "0.4.0.dev1"
