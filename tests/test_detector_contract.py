"""Residual and mask contracts for the chargedup detector laws."""

from dataclasses import replace

import equinox as eqx
import ineedvalidation as vv
import jax
import jax.numpy as jnp
import numpy as np
import optixstuff as ox
import pytest
from hwoutils import PrecisionError
from hwoutils.epoch import Epoch
from hwoutils.provenance import StampMismatchError, build_stamps
from optixstuff import testing

from chargedup import (
    EMCCDDetector,
    IntegratingDetector,
    InterpixelCapacitance,
    OffsetNoiseDetector,
    ReadOffsets,
)

DETECTORS = (IntegratingDetector, OffsetNoiseDetector, EMCCDDetector)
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
    np.testing.assert_array_equal(detector.input_support(obs.valid), obs.valid)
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


@pytest.mark.float32_only(reason="EMCCD has a binary64 accuracy contract")
def test_count_precision():
    """Fails if the threshold probability silently runs in single precision."""
    detector = EMCCDDetector(pixel_scale_arcsec=0.01, shape=(2, 3))
    with pytest.raises(PrecisionError, match="EMCCD"):
        detector.count_log_probabilities(0.5)


@FLOAT64
def test_obsolete_count_binding():
    """Fails if a persisted count or stack from the interim class can be scored."""
    detector, obs, rates, _ = _case(EMCCDDetector)
    old = build_stamps(detector_class="optixstuff._emccd.EMCCDDetector")
    stale = replace(obs, built_at=tuple((dict(obs.built_at) | dict(old)).items()))
    for record in (stale, ox.stack_observations((stale, stale), axis="draw")):
        for evaluate in (detector.score, detector.information, detector.residual):
            with pytest.raises(StampMismatchError, match="detector_class"):
                evaluate(record, rates)


@eqx.filter_jit
def _draw_pair(detector, rates, plan, key):
    """Use the same random stream to compare uniform and explicit pixel rates."""
    image = jnp.broadcast_to(rates.planet[:, None, None], (1, *detector.shape))
    expanded = ox.Rates(rates.bands, "electron", planet=image)
    return detector.draw(key, rates, plan), detector.draw(key, expanded, plan)


@vv.regression
def test_uniform_pixel_draw():
    """Fails if a uniform band becomes a single draw or IPC loses its edges."""
    rates = ox.Rates((ox.Band(450, 500),), "electron", planet=[12.0])
    plan = ox.FramePlan(0.75, 4)
    for ipc in (None, InterpixelCapacitance([[0.0, 0.0, 0.25]])):
        detector = IntegratingDetector(pixel_scale_arcsec=0.01, shape=(2, 3), ipc=ipc)
        actual, expected = _draw_pair(detector, rates, plan, jax.random.key(0))
        np.testing.assert_array_equal(actual, expected)
        assert np.ptp(actual) > 0


@eqx.filter_jit
def _ipc_trial(detector, obs, image, supported):
    """Evaluate the same masked experiment for each rate or coverage mutation."""
    rates = ox.Rates(obs.bands, "electron", planet=image, supported=supported)
    residual = detector.residual(obs, rates)
    info = detector.information(obs, rates)
    return (
        detector.input_support(obs.valid),
        detector.score(obs, rates),
        residual,
        info.product(jnp.ones_like(image)),
    )


@FLOAT64
@vv.case("detector-ipc", "code-verification")
def test_hidden_neighbour():
    """Fails if a displaced input is hidden, reversed or used outside its reach.

    The tap two columns right carries 10000 electrons and variance 2500.
    The scored negative rate is within the floor of 4. All values are dyadic.
    """
    ipc = InterpixelCapacitance([[0.0, 0.0, 0.0, 0.0, 0.25]])
    detector = IntegratingDetector(pixel_scale_arcsec=0.01, shape=(1, 7), ipc=ipc)
    valid = jnp.array([[[True, False, False, True, False, False, False]]])
    obs = ox.Observation(
        jnp.zeros(valid.shape),
        valid,
        None,
        ox.FramePlan(1.0, 1),
        "electron",
        "model",
        (),
        (ox.Band(450, 500),),
    )
    image = np.array([[[1.0, 40000.0, 0.0, -3.0, 0.0, np.nan, 0.0]]])
    covered = np.ones_like(image, dtype=bool)
    support, (_, word), result, _ = _ipc_trial(detector, obs, image, covered)
    np.testing.assert_array_equal(support, [[[1, 1, 0, 1, 0, 0, 0]]])
    assert word == 0
    assert result.residual[0, 0, 3] == -200.0

    for missing in (False, True):
        trial, coverage = image.copy(), covered.copy()
        if missing:
            coverage[0, 0, 1] = False
        else:
            trial[0, 0, 1] = np.nan
        _, score, result, product = _ipc_trial(detector, obs, trial, coverage)
        assert score == (-np.inf, ox.INFEASIBLE_RATE)
        np.testing.assert_array_equal(
            result.status, [[[0, 0, 0, ox.INFEASIBLE_RATE, 0, 0, 0]]]
        )
        for part in product:
            np.testing.assert_array_equal(part, 0.0)
    image[0, 0, 3], image[0, 0, 5] = -5.0, 1e9
    assert _ipc_trial(detector, obs, image, covered)[1][1] == ox.INFEASIBLE_RATE


@FLOAT64
@vv.case("detector-gradient", "code-verification")
def test_zero_tap_derivative():
    """Fails if a fitted zero tap masks the input needed by its derivative.

    The right neighbor has 8 electrons and the center is empty. Unit read
    variance gives a residual slope of -8 at zero coupling.
    """
    ipc = InterpixelCapacitance([[0.0, 0.0, 0.0]], fitted_taps=[[True, False, False]])
    detector = IntegratingDetector(
        pixel_scale_arcsec=0.01, shape=(1, 3), ipc=ipc, read_noise_e_rms=1.0
    )
    image = jnp.array([[[0.0, 0.0, 8.0]]])
    valid = jnp.array([[[False, True, False]]])
    obs = ox.Observation(
        jnp.zeros_like(image),
        valid,
        None,
        ox.FramePlan(1.0, 1),
        "electron",
        "model",
        (),
        (ox.Band(450, 500),),
    )
    rates = ox.Rates(obs.bands, "electron", planet=image)

    def residual(taps):
        trial = eqx.tree_at(lambda d: d.ipc.neighbours, detector, taps)
        return trial.residual(obs, rates).residual[0, 0, 1]

    gradient = jax.jit(jax.grad(residual))(ipc.neighbours)
    assert gradient[0, 0] == -8.0


@eqx.filter_jit
def _count_experiment(detector, obs, rates, key):
    """Compare against the old strict-threshold and rare-outcome draw expressions."""
    plan = obs.plan
    lam = rates.planet * plan.frame_time_s
    # Test-only copy of the old zero-noise, zero-threshold branch.
    hit = -jnp.expm1(-lam)
    miss = jnp.exp(-lam)
    log_hit = jnp.where(lam > 1, -jnp.log1p(miss / hit), jnp.log(hit))
    rare = jax.random.binomial(key, plan.n_frames, jnp.exp(jnp.minimum(log_hit, -lam)))
    expected = jnp.where(-lam < log_hit, plan.n_frames - rare, rare)
    info = detector.information(obs, rates)
    return (
        detector.draw(key, rates, plan),
        expected,
        detector.mean_and_variance(rates, plan),
        info.product(jnp.ones_like(lam))[0],
        info.status,
    )


@FLOAT64
@vv.case("detector-readout", "code-verification")
def test_threshold_counts():
    """Fails if the empty register counts or a complementary draw is reversed.

    At zero threshold exactly one or more electrons count. Allow 16 ulps
    for the exponential, the binomial moments and the squared log slope.
    """
    detector, obs, rates, plan = _case(EMCCDDetector)
    detector = eqx.tree_at(lambda d: d.threshold_e, detector, jnp.asarray(0.0))
    draw, reference, (mean, var), product, word = _count_experiment(
        detector, obs, rates, jax.random.key(0)
    )
    assert word == 0
    np.testing.assert_array_equal(draw, reference)
    time = float(plan.frame_time_s)
    frames = float(plan.n_frames)
    lam = np.asarray(rates.planet) * time
    p = -np.expm1(-lam)
    np.testing.assert_array_max_ulp(mean, frames * p, maxulp=16)
    np.testing.assert_array_max_ulp(var, frames * p * np.exp(-lam), maxulp=16)
    fisher = frames * time**2 / np.expm1(lam)
    np.testing.assert_array_max_ulp(product, np.where(obs.valid, fisher, 0), maxulp=16)


@eqx.filter_jit
def _count_status(detector, obs, rates):
    """Separate the support of a counted frame from a failed probability bound."""
    return detector.score(obs, rates), detector.mean_and_variance(rates, obs.plan)


@FLOAT64
@vv.case("detector-readout", "code-verification")
def test_threshold_domain():
    """Fails if impossible counts and an uncertified probability share a status.

    With negative threshold every noiseless frame counts, even in the dark.
    A threshold of 100 gains at occupancy 100 exceeds the default cutoff.
    """
    detector, obs, rates, plan = _case(EMCCDDetector)
    empty = eqx.tree_at(lambda r: r.planet, rates, jnp.zeros_like(rates.planet))
    negative = eqx.tree_at(lambda d: d.threshold_e, detector, jnp.asarray(-1.0))
    (score, word), (mean, variance) = _count_status(negative, obs, empty)
    assert score == -np.inf and word == 0
    np.testing.assert_array_equal(mean, float(plan.n_frames))
    np.testing.assert_array_equal(variance, 0.0)

    excess = replace(obs, observed=jnp.full_like(obs.observed, 5.0))
    (score, word), _ = _count_status(detector, excess, rates)
    assert score == -np.inf and word == 0

    high = eqx.tree_at(lambda d: d.threshold_e, detector, 100 * detector.em_gain)
    bright = eqx.tree_at(
        lambda r: r.planet, rates, jnp.full_like(rates.planet, 100 / plan.frame_time_s)
    )
    (score, word), moments = _count_status(high, obs, bright)
    assert score == -np.inf and word == ox.HEAD_ACCURACY
    for value in moments:
        assert np.isnan(value).all()
