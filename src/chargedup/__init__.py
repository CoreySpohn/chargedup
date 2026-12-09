"""chargedup -- Detector physics for the HWO simulation suite.

Pixel response, inter-pixel capacitance, flat field, gain and readout behind the
``AbstractDetector`` contract of optixstuff.
"""

from chargedup._version import __version__
from chargedup.coupling import InterpixelCapacitance, apply_kernel
from chargedup.detector import IntegratingDetector
from chargedup.readout import AbstractReadout, CoaddedReadout, RampReadout
from chargedup.response import (
    DIFFUSION_MARGIN_WIDTHS,
    PixelResponse,
    Refinement,
    refinement,
    sample_pixels,
)

__all__ = [
    "DIFFUSION_MARGIN_WIDTHS",
    "AbstractReadout",
    "CoaddedReadout",
    "IntegratingDetector",
    "InterpixelCapacitance",
    "PixelResponse",
    "RampReadout",
    "Refinement",
    "__version__",
    "apply_kernel",
    "refinement",
    "sample_pixels",
]
