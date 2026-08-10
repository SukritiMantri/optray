"""optray — an exact, thick-lens, non-paraxial sequential optical ray tracer.

Public API:
    System, Surface, PointSource, Collimated, GaussianMode
"""
from .surface import Surface
from .system import System
from .sources import PointSource, Collimated, Pupil
from .physicaloptics import GaussianMode

__all__ = ["System", "Surface", "PointSource", "Collimated", "Pupil", "GaussianMode"]
__version__ = "0.2.0.dev1"
