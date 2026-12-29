"""Fitted ramps against single electrons and a dense least-squares fit."""

import equinox as eqx
import ineedvalidation as vv
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.status import SATURATED
from hwoutils.testing import ulps
from jax.test_util import check_grads
from optixstuff import FramePlan
from optixstuff.light import Image
from priorities.testing import KS_SCALE, check_law, check_shifts
from scipy.stats import norm

from chargedup import (
    DetectorHardware,
    InterpixelCapacitance,
    RampReadout,
    fit_pair_variance,
)
from chargedup.integration import INVALID_SETTING, NO_SLOPE, IntegratingDetector
from chargedup.readout import FlaggedPlan

pytestmark = pytest.mark.float64_only(reason="sampled light requires float64")

PIXEL = 0.125  # arcsec
FRAME_S = 2.0
PATTERN = (5, 2, 1)  # groups, frames in each, frames dropped between them
FRAMES = 14
RAMPS = 2


def _detector(shape, *, pattern=PATTERN, ratio=0.0, read=8.0, **effects):
    readout = RampReadout(*pattern, ratio)
    settings = dict(read_noise_e_rms=read, readout=readout) | effects
    hardware = DetectorHardware(pixel_scale_arcsec=PIXEL, shape=shape, **settings)
    return IntegratingDetector(hardware)


def _dense(pattern, rate, read, ratio, bad=None, jump=None):
    """One slope over all ramps by generalized least squares, from the reads up.

    The covariance of the reads is that of a running sum of Poisson electrons plus the
    read noise. A jump adds a column that steps up there, and each ramp has its own
    level. Returns the row that turns the frames of all ramps into the reported
    electrons, and the variance at the rate and read noise given.
    """
    groups, averaged, drops = pattern
    step, frames = averaged + drops, (groups - 1) * (averaged + drops) + averaged
    ramps = 1 if bad is None else len(bad)
    average = np.zeros((groups, frames))
    for g in range(groups):
        average[g, g * step : g * step + averaged] = 1 / averaged
    time = np.arange(1.0, frames + 1)
    running = np.minimum.outer(time, time)
    rows, columns = np.kron(np.eye(ramps), average), [np.tile(average @ time, ramps)]
    for r in range(ramps):
        level = np.zeros((ramps, groups))
        level[r] = 1
        columns.append(level.ravel())
        for g in np.flatnonzero(jump[r, 1:]) + 1 if jump is not None else ():
            columns.append(np.where(np.arange(groups) >= g, level, 0).ravel())
    use = np.ones(ramps * groups, bool) if bad is None else ~bad.ravel()

    def covariance(rate, variance):
        frames_only = np.kron(np.eye(ramps), rate * running + variance * np.eye(frames))
        return rows @ frames_only @ rows.T

    design = np.stack(columns, 1)[use]
    white = np.linalg.inv(np.linalg.cholesky(covariance(ratio, 1.0)[use][:, use]))
    slope = np.linalg.pinv(white @ design)[0] @ white
    reported = (groups - 1) * step * ramps * slope
    matrix = covariance(rate, read**2)[use][:, use]
    return reported @ rows[use], reported @ matrix @ reported


@vv.case("detector-ramp", "code-verification")
def test_single_electrons():
    """Fails if electrons, coupling or read noise enter the reads in another order.

    Seed 0, 1,500 exposures of two ramps on 20 coupled pixels, five for each rate from
    0.01 to 10 electrons per frame. Every electron has an arrival time, every frame its
    own read noise, and each ramp a straight-line fit. The pixels follow the normal
    law to the Kolmogorov distance of 1e-6 per rate (0.031). Means and variances, also
    those of two signed sums, lie within five standard errors.
    """
    rng = np.random.default_rng(0)
    rates = np.repeat([0.01, 0.1, 1.0, 10.0], 5).reshape(4, 5)
    kernel = [[0.02, 0.0, 0.01]]
    dark, offset = 0.004, 3.0
    detector = _detector(
        (4, 5),
        dark_current_e_per_pixel_s=dark / FRAME_S,
        flat=rates / rates.mean(),
        ipc=InterpixelCapacitance(kernel),
    )
    detector = eqx.tree_at(lambda d: d.offset_e, detector, jnp.asarray(offset))
    plan = FramePlan(FRAMES * FRAME_S, RAMPS)

    lead = (1500, RAMPS, 4, 5)
    arrived = rng.poisson((rates + dark) * FRAMES, lead)
    owner = np.repeat(np.arange(arrived.size), arrived.ravel())
    frame = rng.integers(0, FRAMES, owner.size)
    reads = np.bincount(owner * FRAMES + frame, minlength=arrived.size * FRAMES)
    reads = np.cumsum(reads.reshape(*lead, FRAMES), axis=-1).astype(float)
    row = 0.97 * np.eye(5) + 0.02 * np.eye(5, k=1) + 0.01 * np.eye(5, k=-1)
    reads = np.einsum("nrykf,kx->nryxf", reads, row) + rng.normal(0, 8, reads.shape)
    groups = np.stack([reads[..., 3 * g : 3 * g + 2].mean(-1) for g in range(5)], -1)
    slope = np.polyfit(np.arange(5), groups.reshape(-1, 5).T, 1)[0]
    draws = 4 * slope.reshape(lead).sum(1) + offset

    def moments(density, weights):
        light = Image(density, 0, detector.cells(), (), "density", 2.0)
        charge = detector.gather(light).data
        rows = detector.pull_back(weights, charge, plan)
        terms = density, detector.dark_charge(plan), detector.read_terms(charge, plan)
        total = sum((a * b).sum((1, 2)) for a, b in zip(rows, terms, strict=True))
        spread = detector.hardware.ipc.couple_variance(
            detector.charge_variance(charge, plan)
        )
        spread = spread + detector.read_variance(plan)
        return total, detector.read_out(charge, plan), spread

    level = rates.mean() * FRAMES * RAMPS / PIXEL**2
    density = jnp.full(detector.cells().shape, level)
    weights = jnp.sin(jnp.arange(40.0)).reshape(2, 4, 5)
    totals, mean, variance = eqx.filter_jit(jax.vmap(moments, (None, 0)))(
        density, weights
    )
    np.testing.assert_allclose(moments(density, weights[0])[0], totals[0], rtol=1e-12)
    for sample, expected, spread in (
        (draws, mean[0], variance[0]),
        (np.einsum("nyx,wyx->nw", draws, weights), totals[:, 0], totals[:, 1]),
    ):
        n = len(sample)
        assert np.all(abs(sample.mean(0) - expected) < 5 * np.sqrt(spread / n))
        np.testing.assert_allclose(sample.var(0), spread, rtol=5 * np.sqrt(2 / n))
    unit = norm.cdf((draws - mean[0]) / np.sqrt(variance[0])).transpose(1, 0, 2)
    unit = np.sort(unit.reshape(4, -1), axis=1)
    n = unit.shape[1]
    assert np.all(abs(unit - (np.arange(n) + 0.5) / n) < KS_SCALE / np.sqrt(n))


@vv.case("detector-ramp", "code-verification")
@pytest.mark.parametrize("ratio", [0.0, 0.7])
@pytest.mark.parametrize("pattern", [(5, 2, 1), (6, 1, 0), (3, 4, 2)])
def test_generalized_least_squares(pattern, ratio):
    """Fails if a weight or a variance leaves the dense fit of the reads.

    Six pixels hold no flag, a jump, a saturated end, both, two jumps in one ramp and
    a ramp that is lost. Mean and variance agree to 1e-10 with a fit that knows
    nothing of differences between groups. Weights at the true ratio also reach the
    smallest variance that any unbiased fit has.
    """
    groups = pattern[0]
    bad, jump = np.zeros((2, RAMPS, groups, 1, 6), bool)
    jump[0, 1, 0, 1] = jump[1, 2, 0, 3] = True
    jump[0, [1, 2], 0, 4] = True
    bad[1, 2:, 0, 2] = bad[0, 2:, 0, 3] = bad[0, :, 0, 5] = True
    detector = _detector((1, 6), pattern=pattern, ratio=ratio, read=3.0)
    readout = detector.hardware.readout
    frames = readout.frames_per_ramp
    flagged = FlaggedPlan(frames * FRAME_S, bad, jump)
    rate = 0.7 * 9
    charge = jnp.full((1, 6), rate * frames * RAMPS)
    noise = eqx.filter_jit(detector.noise)(charge, flagged)
    mean = detector.read_out(charge, flagged)
    # Light that varies from frame to frame, with nothing to cancel by symmetry.
    trend = rate * (1 + np.sin(np.arange(1.0, RAMPS * frames + 1))).reshape(RAMPS, -1)
    rows = readout.interval_weights(flagged) * trend[:, :, None, None]
    averaged = rows.sum((1, 2))
    changed = detector.read_out(averaged[0], flagged)
    spread = detector.noise(averaged[1], flagged).before
    best = []
    for i in range(6):
        flags = bad[:, :, 0, i], jump[:, :, 0, i]
        row, variance = _dense(pattern, rate, 3.0, ratio, *flags)
        best.append(_dense(pattern, rate, 3.0, 0.7, *flags)[1])
        np.testing.assert_allclose(noise.variance[0, i], variance, rtol=1e-10)
        reads = np.cumsum(np.full_like(trend, rate), axis=1).ravel()
        np.testing.assert_allclose(mean[0, i], row @ reads, rtol=1e-10)
        light = np.cumsum(trend, axis=1).ravel()
        np.testing.assert_allclose(changed[0, i], row @ light, rtol=1e-10)
        # The weight of an increment is the sum of those of the frames after it.
        c = np.cumsum(row.reshape(RAMPS, -1)[:, ::-1], axis=1)[:, ::-1]
        np.testing.assert_allclose(spread[0, i], (c**2 * trend).sum(), rtol=1e-10)
    np.testing.assert_array_less(np.array(best) * (1 - 1e-9), noise.variance[0])
    plain = FramePlan(frames * FRAME_S, RAMPS)
    np.testing.assert_allclose(mean[0], detector.read_out(charge, plan=plain)[0])
    np.testing.assert_allclose(
        noise.variance[0, 0], detector.noise(charge, plain).variance[0, 0], rtol=1e-12
    )


def _dense_differences(readout, kept):
    """Fit one slope over all ramps with a dense solve for each pixel.

    Returns the weights on the charge of each frame and on the read noise of each group,
    with the axes (integration, y, x, frame or group).
    """
    groups, averaged = readout.n_groups, readout.n_frames_per_group
    step = averaged + readout.n_drops
    reads = np.zeros((groups, readout.frames_per_ramp))
    for g in range(groups):
        reads[g, g * step : g * step + averaged] = 1 / averaged
    # The charge of a frame enters that read and every later one.
    light = np.diff(np.cumsum(reads[:, ::-1], axis=1)[:, ::-1], axis=0)
    read = np.diff(np.eye(groups), axis=0) / np.sqrt(averaged)
    covariance = readout.shot_to_read_variance_ratio * light @ light.T + read @ read.T
    kept = np.moveaxis(np.asarray(kept), 1, -1)
    both = kept[..., None] & kept[..., None, :]
    covariance = np.where(both, covariance, np.eye(groups - 1))
    weights = np.linalg.solve(covariance, kept[..., None].astype(float))[..., 0]
    span = step * weights.sum((0, -1))
    weights = weights / np.where(span > 0, span, np.nan)[..., None]
    return weights @ light, weights @ read


@vv.case("detector-ramp", "code-verification")
@pytest.mark.parametrize(
    "pattern",
    [
        (2, 1, 0, 0.0),
        (3, 4, 1, 0.3),
        (6, 2, 3, 30.0),
        (16, 8, 1, 1e-3),
        (40, 4, 0, 1e4),
    ],
)
def test_flagged_slopes_equal_a_dense_solve(pattern):
    """Fails if stretches of a ramp are found, weighted or joined in another way.

    Seed 0, two ramps on 20 by 20 pixels: 5 percent of the groups are bad, 8 percent
    follow a jump, half of the ramps are full from some group on, and one pixel has
    nothing left. Weights and variances agree to 1e-14 with a solve for each pixel. In
    32 bits they agree to 1e-6.
    """
    rng = np.random.default_rng(0)
    readout = RampReadout(*pattern)
    lead = (RAMPS, readout.n_groups, 20, 20)
    full = rng.integers(1, 2 * readout.n_groups, (RAMPS, 1, 20, 20))
    bad = (rng.random(lead) < 0.05) | (np.arange(lead[1])[:, None, None] >= full)
    bad[:, :, 0, 0] = True
    jump = rng.random(lead) < 0.08

    def fit(bad, jump):
        plan = FlaggedPlan(1.0, bad, jump)
        read = readout.read_variance(plan, plan.frame_time_s, 1.0)
        return (
            *readout.interval_weights(plan),
            readout.variance_per_electron(plan),
            read,
        )

    light, read = _dense_differences(readout, FlaggedPlan(1.0, bad, jump).kept)
    shot = (light**2).sum((0, -1))
    frames = readout.frames_per_ramp
    scale = RAMPS * readout.effective_frames**2
    expected = (
        np.moveaxis(light, -1, 1) * RAMPS * frames,
        np.moveaxis(light**2, -1, 1) * RAMPS * frames / shot,
        scale * shot / frames,
        scale * RAMPS * (read**2).sum((0, -1)),
    )
    assert np.isnan(shot[0, 0])
    assert np.isfinite(shot).any()
    with jax.enable_x64(False):
        single = eqx.filter_jit(fit)(bad, jump)
    double = eqx.filter_jit(fit)(bad, jump)
    for values, tolerance in ((double, ulps(45, 1.0)), (single, 1e-6)):
        for value, wanted in zip(values, expected, strict=True):
            peak = np.nanmax(wanted)
            np.testing.assert_allclose(value, wanted, rtol=0, atol=tolerance * peak)


@vv.case("detector-ramp", "code-verification")
def test_steady_drift():
    """Fails if the weights are uneven in time without flags, or stay even with them.

    A linear change gives the flux halfway between the first and the last read, exactly.
    A jump in the first ramp breaks that. A hit inside a group enters no weight if the
    group is bad, and enters if it is marked as a jump before the group. A pixel with
    coupled neighbors has the variance of one that collects their squared shares.
    """
    readout = RampReadout(*PATTERN, 0.4)
    time = np.arange(1.0, FRAMES + 1)
    drift = np.tile(1 + 0.02 * time, (RAMPS, 1))[:, :, None, None]
    even = readout.interval_weights(FramePlan(1.0, RAMPS))
    assert even.shape == (2, 1, FRAMES, 1, 1)
    # An increment belongs to the time between two reads, half a frame before its own.
    middle = 1 + 0.02 * (1 + FRAMES + 1) / 2
    np.testing.assert_allclose((even[0] * drift).sum((0, 1)), middle * FRAMES * RAMPS)

    bad, jump = np.zeros((2, RAMPS, 5, 1, 2), bool)
    jump[0, 1, 0, 0] = True
    bad[0, 2, 0, 1] = True
    plan = FlaggedPlan(FRAMES * FRAME_S, bad, jump)
    shares = readout.interval_weights(plan)[0] * drift
    assert abs(shares.sum((0, 1))[0, 0] / (middle * FRAMES * RAMPS) - 1) > 1e-3
    # The groups average frames 0 and 1, 3 and 4, 6 and 7. A hit after frame 6 is read
    # in half of the third group, and first enters with the increment of frame 7.
    assert readout.interval_weights(plan)[0, 0, 7, 0, 1] == 0
    late = FlaggedPlan(FRAMES * FRAME_S, np.zeros_like(bad), bad)
    assert readout.interval_weights(late)[0, 0, 7, 0, 1] > 0.1
    with pytest.raises(ValueError, match="flags"):
        _detector((2, 2)).read_out(jnp.ones((2, 2)), plan)
    coupled = _detector((1, 2), ipc=InterpixelCapacitance([[0.1, 0, 0.1]]))
    with pytest.raises(ValueError, match="flagged"):
        coupled.charge_variance(jnp.ones((1, 2)), plan)
    shares = jnp.array([[0.64 * 40 + 0.01 * 90, 0.01 * 40 + 0.64 * 90]])
    expected = _detector((1, 2)).variance(shares, plan)
    assert expected[0, 0] / shares[0, 0] != expected[0, 1] / shares[0, 1]
    np.testing.assert_allclose(
        coupled.variance(jnp.array([[40.0, 90.0]]), plan), expected, rtol=1e-12
    )
    with pytest.raises(ValueError, match="flags"):
        FlaggedPlan(1.0, bad.astype(int), jump)


@vv.case("detector-gradient", "code-verification")
def test_law_and_derivatives():
    """Fails if the record of flagged ramps is drawn or scored with other moments.

    Six pixels of one exposure, two of them with flags. Then the score of fixed
    data is differentiated in light, dark current, read noise and offset, by central
    differences with a step of 1e-4.
    """
    bad, jump = np.zeros((2, RAMPS, 5, 2, 3), bool)
    jump[0, 2, 0, 1] = bad[1, 3:, 1, 0] = True
    plan = FlaggedPlan(FRAMES * FRAME_S, bad, jump)
    pattern = jnp.arange(1.0, 7.0).reshape(2, 3)

    def law(parameters):
        level, dark, read, offset = parameters
        detector = eqx.tree_at(
            lambda d: (
                d.hardware.dark_current_e_per_pixel_s,
                d.hardware.read_noise_e_rms,
                d.offset_e,
            ),
            _detector((2, 3)),
            (dark, read, offset),
        )
        return detector.law(10 * level * pattern, plan, 0)

    points = jnp.array([[1.0, 0.5, 2.0, 0.3], [2.0, 0.1, 3.0, -1.0]])
    built = law(points[0])
    moments = lambda a: (a.mean, a.noise.before)  # noqa: E731
    check_law(built, jax.random.key(0), where=moments, n_draws=4000)
    check_shifts(built, jax.random.key(0), n_draws=4000)

    def score(parameters):
        return law(parameters).log_prob(8 * pattern[None])

    check_grads(jax.jit(score), (points[0],), order=1, eps=1e-4, atol=1e-5, rtol=1e-6)
    slopes = eqx.filter_jit(jax.vmap(jax.grad(score)))(points)
    assert jnp.all(slopes != 0)
    np.testing.assert_allclose(slopes[0], jax.grad(score)(points[0]), rtol=1e-11)


@vv.case("detector-ramp", "code-verification")
def test_pixels_that_cannot_be_read():
    """Fails if a pixel without a slope looks measured, or spoils a sum without it.

    Two pixels collect 40 electrons in a ramp of four single reads with a read noise
    of one electron. The first pixel reports the span of three frames, 30 electrons,
    with a variance from the dense fit. The second has only its first group.
    """
    bad = np.zeros((1, 4, 1, 2), bool)
    bad[0, 1:, 0, 1] = True
    plan = FlaggedPlan(4 * FRAME_S, bad, np.zeros_like(bad))
    detector = _detector((1, 2), pattern=(4, 1, 0), read=1.0, flat=[[1.0, 1.0]])
    charge = jnp.full((1, 2), 40.0)
    density = jnp.full(detector.cells().shape, 40.0 / PIXEL**2)

    def total(weights):
        rows = detector.pull_back(weights, charge, plan)
        terms = density, detector.dark_charge(plan), detector.read_terms(charge, plan)
        return sum((a * b).sum((1, 2)) for a, b in zip(rows, terms, strict=True))

    weights = jnp.array([[[1.0, 0.0]], [[1.0, 1e-9]]])
    alone, both = eqx.filter_jit(jax.vmap(total))(weights)
    variance = _dense((4, 1, 0), 10.0, 1.0, 0.0)[1]
    np.testing.assert_allclose(alone, [30.0, variance], rtol=1e-12)
    assert jnp.all(jnp.isnan(both))
    np.testing.assert_array_equal(detector.status(charge, plan), [[0, NO_SLOPE]])
    assert jnp.isnan(detector.read_out(charge, plan)[0, 1])

    law = detector.law(charge, plan, 0)
    data = jnp.array([[[30.0, 30.0]]])
    assert law.given(data, 0).log_prob == -jnp.inf
    assert law.given(data, 0).status == NO_SLOPE
    score = law.given(data, jnp.array([0, 1]))
    np.testing.assert_allclose(score.log_prob, norm.logpdf(0, 0, variance**0.5))

    # The noise of the pixel that is left out must not reach the slopes of the other.
    def scored(point):
        where = lambda d: d.hardware.read_noise_e_rms  # noqa: E731
        trial = eqx.tree_at(where, detector, point[1])
        law = trial.law(point[0] * charge, plan, 0)
        return law.given(data, jnp.array([0, 1])).log_prob

    check_grads(scored, (jnp.array([1.1, 1.3]),), order=1, eps=1e-4)

    # A trial of a fit gets past the constructor, and its square would hide the sign.
    for where, value in (
        (lambda d: d.hardware.read_noise_e_rms, -1.0),
        (lambda d: d.hardware.read_noise_e_rms, jnp.nan),
        (lambda d: d.hardware.dark_current_e_per_pixel_s, -0.1),
        (lambda d: d.hardware.excess_noise_factor_sq, 2.0),
        (lambda d: d.hardware.clock_induced_charge_e_per_pixel_frame, 0.1),
        (lambda d: d.hardware.flat, [[1.0, 0.0]]),
    ):
        trial = eqx.tree_at(where, detector, jnp.asarray(value))
        score = trial.law(charge, FramePlan(4 * FRAME_S, 1), 0).given(data, 0)
        assert score.log_prob == -jnp.inf and score.status & INVALID_SETTING

    # A plan takes a traced number of ramps, and a read is of whole ones.
    read = jax.jit(lambda n: detector.read_out(charge, FramePlan(4 * FRAME_S, n)))
    np.testing.assert_allclose(read(1.0), [[30.0, 30.0]])
    assert jnp.all(jnp.isnan(read(1.5)))


@vv.case("detector-ramp", "code-verification")
def test_a_ramp_that_fills_up_is_lost_unless_its_full_groups_are():
    """Fails if a pixel is thrown away whose full groups were left out already.

    Reads at a quarter, a half, three quarters and the end of two ramps hold 10, 20, 30
    and 40 electrons. The first pixel loses the last read of both ramps, the second of
    one of them, and the third none. What is left spans two reads or three.
    """
    bad = np.zeros((2, 4, 1, 3), bool)
    bad[0, 3, 0, :2] = bad[1, 3, 0, 0] = True
    flagged = FlaggedPlan(4 * FRAME_S, bad, np.zeros_like(bad))
    charge = jnp.full((1, 3), 80.0)
    for well, lost, whole in (
        (41.0, [0, 0, 0], 0),
        (35.0, [0, SATURATED, SATURATED], SATURATED),
        (25.0, [SATURATED] * 3, SATURATED),
    ):
        detector = _detector((1, 3), pattern=(4, 1, 0), read=1.0, full_well_e=well)
        np.testing.assert_array_equal(detector.status(charge, flagged), [lost])
        kept = np.array([lost]) == 0
        mean = np.asarray(detector.read_out(charge, flagged))
        np.testing.assert_allclose(mean[kept], 60.0, rtol=1e-12)
        assert np.all(np.isnan(mean[~kept]))
        status = detector.status(charge, FramePlan(4 * FRAME_S, 2))
        np.testing.assert_array_equal(status, [[whole] * 3])


def test_shot_and_floor_from_two_levels():
    """Fails if differences are halved twice or one level identifies two variances.

    The solver stops at 1e-10 in the mean loss, quadratic near this minimum.
    """
    shot = np.tile([0.0, 1.0], (3, 4))
    good = np.ones_like(shot, bool)
    read = np.ones_like(shot)
    one = np.sqrt(2 + 2 * shot)
    diff = np.stack([one, -one])
    fit, errors = fit_pair_variance(diff, good, read, shot, 0)
    np.testing.assert_allclose(fit, [2, 1], atol=2e-5, rtol=0)
    # Each level has 24 samples, so its variance estimate has variance 2 v^2 / 24.
    np.testing.assert_allclose(errors, np.sqrt([20 / 12, 4 / 12]), atol=2e-5, rtol=0)
    with pytest.raises(ValueError, match="singular"):
        fit_pair_variance(diff, good, read, read, 0)


def test_floor_at_zero_has_no_symmetric_error():
    """Fails if excluded samples enter the fit or a bound has a symmetric error."""
    shot = np.array([[0.0, 1.0, 2.0]])
    diff = np.array([[[0.0, 2.0, np.nan]]])
    fit, errors = fit_pair_variance(diff, shot < 2, np.ones_like(shot), shot, 0)
    assert fit[1] == 0 and errors[1] is None
    assert fit[0] == pytest.approx(3, abs=2e-5)


def test_shared_row_variance_is_counted_once():
    """Fails if the row determinant or off-diagonal precision drops out.

    These differences have second moment [[3, 1], [1, 5]], so removing a
    common variance of 1 leaves 2 and 4. The precision is [[5, -1], [-1, 3]]
    divided by 14. Its squared entries give information [[9, 10], [10, 36]]
    divided by 196. Allow the square root of the solver's loss tolerance twice.
    """
    diff = np.array([[[np.sqrt(6), np.sqrt(2 / 3)]], [[0, np.sqrt(28 / 3)]]])
    fit, errors = fit_pair_variance(diff, [[True, True]], [[1, 1]], [[0, 1]], 1)
    np.testing.assert_allclose(fit, [2, 1], rtol=0, atol=2e-5)
    np.testing.assert_allclose(
        errors, np.sqrt(np.array([36, 9]) * 196 / 224), rtol=0, atol=2e-5
    )
