<p align="center">
  <a href="https://pypi.org/project/chargedup/"><img src="https://img.shields.io/pypi/v/chargedup.svg?style=flat-square&logo=pypi" alt="PyPI"/></a>
  <a href="https://chargedup.readthedocs.io"><img src="https://readthedocs.org/projects/chargedup/badge/?version=latest&style=flat-square" alt="Documentation Status"/></a>
  <a href="https://github.com/CoreySpohn/chargedup/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/CoreySpohn/chargedup/ci.yml?branch=main&style=flat-square&logo=github&label=tests" alt="Tests"/></a>
  <a href="https://github.com/CoreySpohn/chargedup/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg?style=flat-square" alt="License"/></a>
  <a href="https://github.com/CoreySpohn/chargedup/blob/main/pyproject.toml"><img src="https://img.shields.io/badge/python-3.12%2B-blue.svg?style=flat-square&logo=python" alt="Python 3.12+"/></a>
</p>

---

# chargedup

**chargedup** is detector physics for coronagraph simulation: pixel response, inter-pixel capacitance, flat field, gain and readout, written in JAX and Equinox. The concrete detectors build on the `AbstractDetector` contract from [optixstuff](https://github.com/CoreySpohn/optixstuff).

`IntegratingDetector` collects an optical field over the pixels (box and charge diffusion as one Fourier multiplier on the band-limited oversampled intensity), then applies the flat, inter-pixel capacitance, read noise and gain in a fixed order, with the exact marginal variance and correlated draws. `CoaddedReadout` is the readout law of a sum of whole frames.

`chargedup.counting.CountingDetector` counts the frames above an output threshold with a binomial law. `OffsetNoiseDetector` models a single-band rate image with correlated read offsets. See the [detector laws and input masks](docs/index.md) for units and binding requirements.

## Installation

```bash
pip install chargedup
```
