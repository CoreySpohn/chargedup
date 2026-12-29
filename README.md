<p align="center">
  <a href="https://pypi.org/project/chargedup/"><img src="https://img.shields.io/pypi/v/chargedup.svg?style=flat-square&logo=pypi" alt="PyPI"/></a>
  <a href="https://chargedup.readthedocs.io"><img src="https://readthedocs.org/projects/chargedup/badge/?version=latest&style=flat-square" alt="Documentation Status"/></a>
  <a href="https://github.com/CoreySpohn/chargedup/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/CoreySpohn/chargedup/ci.yml?branch=main&style=flat-square&logo=github&label=tests" alt="Tests"/></a>
  <a href="https://github.com/CoreySpohn/chargedup/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg?style=flat-square" alt="License"/></a>
  <a href="https://github.com/CoreySpohn/chargedup/blob/main/pyproject.toml"><img src="https://img.shields.io/badge/python-3.12%2B-blue.svg?style=flat-square&logo=python" alt="Python 3.12+"/></a>
</p>

---

# chargedup

**chargedup** is detector physics for coronagraph simulation: pixel response, inter-pixel capacitance, flat field, gain and readout, written in JAX and Equinox.

`DetectorHardware` holds the pixels and the electronics. `chargedup.integration.IntegratingDetector` collects an optical field over those pixels (box and charge diffusion as one Fourier multiplier on the band-limited oversampled intensity), then applies the flat, inter-pixel capacitance and read noise in a fixed order, with the exact marginal variance and correlated draws. `CoaddedReadout` is the readout law of a sum of whole frames, `RampReadout` of a fitted slope.

`chargedup.counting.CountingDetector` counts the frames above an output threshold with a binomial law. The page [from a data sheet to a frame](https://chargedup.readthedocs.io/en/latest/from_a_data_sheet_to_a_frame.html) builds a detector step by step, and the [documentation](https://chargedup.readthedocs.io) says which object does what.

## Installation

```bash
pip install chargedup
```
