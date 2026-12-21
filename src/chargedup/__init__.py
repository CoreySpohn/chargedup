"""chargedup -- Detector physics for the HWO simulation suite.

Pixel response, inter-pixel capacitance, flat field, gain and readout behind the
``AbstractDetector`` contract of optixstuff.
"""

from chargedup._emccd import EMCCDDetector
from chargedup._version import __version__
from chargedup.coupling import InterpixelCapacitance
from chargedup.detector import IntegratingDetector
from chargedup.offsets import OffsetNoiseDetector, ReadOffsets, RowCoadd
from chargedup.readout import AbstractReadout, CoaddedReadout, RampReadout
from chargedup.response import ChargeResponse

__all__ = [
    "AbstractReadout",
    "ChargeResponse",
    "CoaddedReadout",
    "EMCCDDetector",
    "IntegratingDetector",
    "InterpixelCapacitance",
    "OffsetNoiseDetector",
    "RampReadout",
    "ReadOffsets",
    "RowCoadd",
    "__version__",
]
