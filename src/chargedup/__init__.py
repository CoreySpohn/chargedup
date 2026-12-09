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
    ChargeResponse,
    Refinement,
    diffusion_margin_px,
    refinement,
    sample_pixels,
)

__all__ = [
    "DIFFUSION_MARGIN_WIDTHS",
    "AbstractReadout",
    "ChargeResponse",
    "CoaddedReadout",
    "IntegratingDetector",
    "InterpixelCapacitance",
    "RampReadout",
    "Refinement",
    "__version__",
    "apply_kernel",
    "diffusion_margin_px",
    "refinement",
    "sample_pixels",
]
