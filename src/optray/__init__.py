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
from .ghosts import GhostResult, Ghost
from .merit import Operand, targets_to_operands
from .dls import optimize_dls, DLSResult
from .paraxial import ABCD

__all__ = ["System", "Surface", "PointSource", "Collimated", "Pupil", "GaussianMode",
           "ToleranceSpec", "Criterion", "Coating", "CoatingSpectrum",
           "JonesElement", "Polarizer", "Waveplate", "GhostResult", "Ghost",
           "Operand", "targets_to_operands", "optimize_dls", "DLSResult", "ABCD"]
__version__ = "0.5.0.dev1"
