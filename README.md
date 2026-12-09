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

The package is a scaffold. It has no detector models yet.

## Installation

```bash
pip install chargedup
```
