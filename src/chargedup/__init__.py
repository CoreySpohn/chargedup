"""chargedup -- Detector physics for coronagraph simulation.

Pixel response, inter-pixel capacitance, flat field, gain and readout, and the law
of a recorded frame.
"""

from chargedup._version import __version__
from chargedup.coupling import InterpixelCapacitance
from chargedup.detector import DetectorHardware
from chargedup.pairs import fit_pair_variance
from chargedup.readout import AbstractReadout, CoaddedReadout, RampReadout
from chargedup.response import ChargeResponse

__all__ = [
    "AbstractReadout",
    "ChargeResponse",
    "CoaddedReadout",
    "DetectorHardware",
    "InterpixelCapacitance",
    "RampReadout",
    "__version__",
    "fit_pair_variance",
]
