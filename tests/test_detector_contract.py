"""Residual and mask contracts for the chargedup detector laws."""

import ineedvalidation as vv
import jax.numpy as jnp
import numpy as np
import optixstuff as ox
import pytest
from hwoutils.epoch import Epoch
from hwoutils.provenance import build_stamps
from optixstuff import testing

from chargedup import IntegratingDetector, OffsetNoiseDetector, ReadOffsets

DETECTORS = (IntegratingDetector, OffsetNoiseDetector)
FLOAT64 = pytest.mark.float64_only(reason="bound detector likelihoods require float64")


def test_documented_detectors():
    """Every concrete detector must have a residual case."""
    testing.check_detector_set([cls.__name__ for cls in DETECTORS], package="chargedup")


def _case(cls):
    bands = (ox.Band(450, 500),)
    plan = ox.FramePlan(0.75, 4)
    hardware = {}
    binding = {}
    if cls is OffsetNoiseDetector:
        plan = ox.RampPlan(1.0, 2, 1)
        product = dict(readout_pattern="uniform", product_level="native")
        conversion = dict(zero_point_conversion="unit")
        hardware = dict(
            variance_floor=1.0,
            variance_slope=0.0,
            offsets=ReadOffsets(0.5, 0.0),
            built_at=build_stamps(**conversion),
            **product,
        )
        binding["built_at"] = build_stamps(**product, **conversion, resampled=False)

    detector = cls(pixel_scale_arcsec=0.01, shape=(2, 3), **hardware)
    base = np.linspace(0.2, 1.8, 6).reshape(1, 2, 3)
    valid = (
        np.random.default_rng(614)
        .permutation([True, True, True, True, False, False])
        .reshape(base.shape)
    )
    image = ox.Image(
        jnp.full(base.shape, 2.0),
        detector.grid,
        ("band",),
        ox.Measure.integral(),
        detector.observable,
    )
    exposure = ox.Exposure(
        0.0, ox.Pointing(0.0), plan, epoch=Epoch(), instrument="detector", bands=bands
    )
    data = ox.ExposureData(
        image,
        exposure,
        variance=np.linspace(1.3, 2.9, base.size).reshape(base.shape),
        valid=valid,
        **binding,
    )
    obs = detector.bind(data, plan, variance_source=detector.variance_sources[0])
    rates = ox.Rates(bands, "electron", planet=jnp.asarray(base))
    return detector, obs, rates, plan


@FLOAT64
@vv.case("detector-readout", "code-verification")
@pytest.mark.parametrize("cls", DETECTORS)
def test_residual_matches_scoring_law(cls):
    """Fails if the residual and score disagree on moments, sign or offset."""
    detector, obs, rates, plan = _case(cls)
    covariance = None
    if cls is OffsetNoiseDetector:
        # Unit independent variance plus a shared half-electron/s row offset.
        rows = np.nonzero(np.asarray(obs.valid))[1]
        covariance = np.eye(rows.size) + 0.5**2 * (rows[:, None] == rows[None, :])
    testing.check_residual_matches_scoring_law(
        detector, obs, rates, plan, covariance=covariance
    )


@FLOAT64
@vv.regression
def test_independent_mask_matches_zeroed_rates_bitwise():
    """Fails if masked light affects the uncoupled integrating detector."""
    testing.check_independent_mask_matches_zeroed_rates_bitwise(
        *_case(IntegratingDetector)
    )
