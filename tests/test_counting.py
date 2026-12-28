"""Counted frames against a simulation of single electrons."""

import math
from dataclasses import replace
from itertools import pairwise

import equinox as eqx
import ineedvalidation as vv
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.status import HEAD_ACCURACY, INFEASIBLE_RATE, NONFINITE, SATURATED
from jax.test_util import check_grads
from optixstuff import FramePlan
from optixstuff.light import PIXEL_UNKNOWN, SOURCE_LEFT_OUT, Image
from priorities.testing import check_law
from scipy.integrate import quad_vec
from scipy.special import i0e, i1e, ndtr
from scipy.stats import binom

from chargedup import (
    ChargeResponse,
    DetectorHardware,
    InterpixelCapacitance,
    RampReadout,
)
from chargedup._emccd import count_logs
from chargedup.counting import CountingDetector, CountingLaw
from chargedup.integration import INVALID_SETTING
from chargedup.readout import FlaggedPlan

pytestmark = pytest.mark.float64_only(reason="sampled light requires float64")

PIXEL = 0.125  # arcsec
SHAPE = (4, 5)
GAIN, THRESHOLD, READ = 1000.0, 300.0, 60.0  # output electrons
RATES = np.array([0.01, 0.1, 1.0, 10.0])  # electrons per pixel and frame, one per row
PLAN = FramePlan(2.0, 20)


def _detector(em_gain=GAIN, threshold_e=THRESHOLD, **effects):
    defaults = dict(
        response=ChargeResponse(1.5, max_sigma_um=2.0),
        pixel_pitch_um=(10.0, 15.0),
        dark_current_e_per_pixel_s=0.001,
        clock_induced_charge_e_per_pixel_frame=0.003,
        read_noise_e_rms=READ,
        qe=0.75,
    )
    hardware = DetectorHardware(
        pixel_scale_arcsec=PIXEL, shape=SHAPE, **(defaults | effects)
    )
    return CountingDetector(hardware, 2, em_gain=em_gain, threshold_e=threshold_e)


def _count_frames(rng, electrons, frames):
    """Follow every electron of every frame through the register and the comparison.

    An electron that doubles at random at a constant chance per unit of register leaves
    a geometric number of them, with a mean of GAIN.
    """
    arrived = rng.poisson(electrons[..., None], (*electrons.shape, frames))
    owner = np.repeat(np.arange(arrived.size), arrived.ravel())
    out = np.bincount(owner, rng.geometric(1 / GAIN, owner.size), arrived.size)
    out = out.reshape(arrived.shape) + rng.normal(0, READ, arrived.shape)
    return np.sum(out > THRESHOLD, axis=-1)


def _weighted(detector, density, weights, plan):
    """Mean and variance of a weighted sum, as an exposure-time calculator does it."""
    light = Image(density, 0, detector.cells(), (), "density", 2.0)
    charge = detector.gather(light).data
    rows = detector.pull_back(weights, charge, plan)
    terms = (density, detector.dark_charge(plan), detector.read_terms(charge, plan))
    moments = sum((a * b).sum((1, 2)) for a, b in zip(rows, terms, strict=True))
    return moments, detector.read_out(charge, plan), detector.noise(charge, plan).after


@vv.case("detector-readout", "code-verification")
def test_single_electrons():
    """Fails if coincidence, threshold, register, dark or clock charge is wrong.

    Seed 0, 1,500 exposures of 20 pixels, five for each rate from 0.01 to 10 electrons
    per frame. How often each count comes is compared with its probability by exact
    binomial tails, with a chance of 1e-6 of a false failure over all 84 of them. The
    means and variances of the pixels and of two signed sums lie within five standard
    errors, those of a variance from the fourth moment of the draws.
    """
    detector = _detector(response=None, flat=jnp.repeat(RATES[:, None], 5, 1) / 2.7775)
    frames = int(PLAN.n_frames)
    level = 2.7775 * frames  # electrons per pixel before the flat
    density = jnp.full(detector.cells().shape, level / PIXEL**2)
    dark = 0.001 * 2.0 + 0.003
    electrons = np.repeat(RATES[:, None], 5, 1) + dark
    draws = _count_frames(
        np.random.default_rng(0), np.broadcast_to(electrons, (1500, *SHAPE)), frames
    )
    counts = jnp.arange(frames + 1.0)
    law = detector.law(density[0, 0] * PIXEL**2 * detector.hardware.flat, PLAN, 0)

    def outcome(row, count):
        parts = lambda a: (a.electrons, a.status)  # noqa: E731
        one = eqx.tree_at(parts, law, (law.electrons[0, row, :1], law.status[0, 0, :1]))
        return jnp.exp(one.log_prob(count[None]))

    chance = eqx.filter_jit(jax.vmap(jax.vmap(outcome, (None, 0)), (0, None)))(
        jnp.arange(4), counts
    )
    np.testing.assert_allclose(chance.sum(1), 1.0, rtol=1e-12)
    n = draws.shape[0] * 5
    found = (draws[..., None] == np.asarray(counts)).sum((0, 2))
    chance = np.clip(chance, 0, 1)
    tail = np.minimum(binom.sf(found - 1, n, chance), binom.cdf(found, n, chance))
    assert tail.min() > 1e-6 / (2 * chance.size)

    weights = jnp.sin(jnp.arange(40.0)).reshape(2, *SHAPE)
    mapped = eqx.filter_jit(jax.vmap(_weighted, (None, None, 0, None)))
    moments, mean, variance = mapped(detector, density, weights, PLAN)
    sums = np.einsum("nyx,wyx->nw", draws, weights)
    for sample, expected, spread in (
        (draws, mean[0], variance[0]),
        (sums, moments[:, 0], moments[:, 1]),
    ):
        error = np.sqrt(spread / len(sample))
        assert np.all(abs(sample.mean(0) - expected) < 5 * error)
        square = (sample - expected) ** 2
        error = square.std(0) / np.sqrt(len(sample)) + 1e-3 * spread
        assert np.all(abs(square.mean(0) - spread) < 5 * error)


def _integral(electrons, threshold, noise):
    """Log chances of a hit and a miss and their slopes, by adaptive integration.

    The output of a register of gain one, summed over the electrons that came, has the
    density ``exp(-(sqrt(x) - sqrt(n))**2) sqrt(n / x) i1e(2 sqrt(n x))``, and an atom
    ``exp(-n)`` at zero (Basden, Haniff and Mackay 2003). The rarer of the two outcomes
    is integrated, for its last digits.
    """
    hit = threshold >= electrons

    def passes(output):
        if noise == 0:
            return float((output > threshold) == hit)
        side = (output - threshold) if hit else (threshold - output)
        return ndtr(side / noise)

    def density(output):
        z = 2 * math.sqrt(electrons * output)
        weight = math.exp(-((math.sqrt(output) - math.sqrt(electrons)) ** 2))
        value = weight * math.sqrt(electrons / output) * i1e(z)
        return np.array([value, weight * i0e(z) - value]) * passes(output)

    atom = math.exp(-electrons) * passes(0.0)
    total = np.array([atom, -atom])
    edges = [0.0, threshold, np.inf] if threshold else [0.0, np.inf]
    for ends in pairwise(edges):
        total += quad_vec(density, *ends, epsrel=1e-12, epsabs=1e-300, norm="max")[0]
    chance, slope = total
    rare = math.log(chance), slope / chance
    common = math.log1p(-chance), -slope / (1 - chance)
    first, second = (rare, common) if hit else (common, rare)
    return first[0], second[0], first[1], second[1]


@vv.case("detector-readout", "code-verification")
@pytest.mark.parametrize("noise", [0.0, 0.06, 1.0])
def test_the_chance_of_a_count_against_an_integral(noise):
    """Fails if a chance or its slope is off by more than the 1e-9 that is promised.

    Thresholds of 0 to 50 gains, and 0.01 to 2 electrons in a frame. Up to 35 electrons
    at one gain, where some frames hold more than the 64 that are summed. Without read
    noise also 400 gains at 0.01 electrons, where a count has a chance of 1e-176.
    """

    def logs(electrons, threshold):
        hit, miss, failed = count_logs(electrons, threshold, noise, 64, 48, 1e-9)
        return jnp.stack((hit, miss)), failed

    cases = [(threshold, [0.01, 1.0, 2.0]) for threshold in (0.0, 0.3, 5.0, 50.0)]
    cases.append((1.0, [20.0, 30.0, 35.0]))
    for threshold, some in [*cases, *([(400.0, [0.01])] if noise == 0 else [])]:
        electrons = jnp.array(some)
        got, slopes, failed = jax.jvp(
            lambda x, at=threshold: logs(x, at),
            (electrons,),
            (jnp.ones(len(some)),),
            has_aux=True,
        )
        assert not np.any(failed)
        expected = np.stack([_integral(x, threshold, noise) for x in some], -1)
        np.testing.assert_allclose(jnp.concatenate((got, slopes)), expected, rtol=1e-9)


def test_counts_of_long_and_bright_exposures():
    """Fails if a sum of logs cancels, or a chance next to 0 or 1 loses its slope.

    An ideal register at half occupancy, log 2 electrons: the chances of 2000 frames sum
    to one, and 1e18 frames have their normal limit in the middle and beside it. At 40
    electrons a miss has the chance exp(-40), and a rate of 1e-300 is a hit of 1e-300.
    A rate of 1e-310 may count as zero in a comparison, and is refused.
    """
    half = lambda n: CountingLaw([math.log(2)], 0, n, 1.0, 0.0, 0.0)  # noqa: E731
    law = half(2000.0)
    chance = jax.vmap(lambda k: jnp.exp(law.log_prob(k[None])))(jnp.arange(2001.0))
    np.testing.assert_allclose(chance.sum(), 1, rtol=1e-12)
    long = half(1e18)
    for sigmas in (-1.0, 0.0, 3.0):
        height = long.log_prob(jnp.array([5e17 + sigmas * 5e8]))
        normal = -0.5 * math.log(math.pi * 1e18 / 2) - sigmas**2 / 2
        np.testing.assert_allclose(height, normal, rtol=1e-6)
    hit, miss, failed = count_logs(jnp.array([1e-300, 40.0]), 0.0, 0.0, 64, 48, 1e-9)
    assert not np.any(failed)
    np.testing.assert_allclose(hit, [math.log(1e-300), -math.exp(-40)], rtol=1e-14)
    np.testing.assert_allclose(miss, [-1e-300, -40.0], rtol=1e-14)
    failed = count_logs(jnp.array([1e-310, 1.0]), 0.0, 0.0, 64, 48, 1e-9)[2]
    np.testing.assert_array_equal(failed, [True, False])


@vv.case("detector-readout", "code-verification")
@pytest.mark.medium(reason="second derivatives through the quadrature, 20 s cold")
def test_law_scores():
    """Fails if the counts drawn are not those scored, or a slope of the score is wrong.

    Two pixels and two frames have nine outcomes, so the scores and the information are
    sums and not averages. Light, threshold and read noise vary.
    """
    law = CountingLaw(jnp.array([[0.1, 1.0]]), 0, 2.0, 1.0, 0.3, 0.06)
    outcomes = jnp.stack(jnp.meshgrid(*[jnp.arange(3.0)] * 2), -1).reshape(9, 1, 2)
    where = lambda a: (a.electrons, a.threshold_e, a.read_noise_e)  # noqa: E731
    check_law(law, jax.random.key(0), where=where, outcomes=outcomes, n_draws=500)
    mapped = eqx.filter_jit(jax.vmap(CountingLaw.log_prob, (None, 0)))(law, outcomes)
    np.testing.assert_allclose(mapped[5], law.log_prob(outcomes[5]), rtol=1e-14)
    for value in ([[0.5, 1.0]], [[3.0, 0.0]], [[-1.0, 0.0]]):
        assert law.log_prob(jnp.array(value)) == -jnp.inf


@vv.case("detector-readout", "code-verification")
def test_status_and_refusals():
    """Fails if a bad read or an impossible trial scores, or spoils another pixel.

    The score of the good pixel alone is the reference throughout.
    """
    register = (GAIN, THRESHOLD, READ)
    one = CountingLaw([[0.3]], 0, 5.0, *register).log_prob(jnp.array([[2.0]]))
    data = jnp.array([[2.0, jnp.nan]])
    for electrons, word, reason in (
        (0.3, PIXEL_UNKNOWN, PIXEL_UNKNOWN),
        (-0.1, 0, INFEASIBLE_RATE),
        (jnp.nan, 0, NONFINITE),
        (100.0, 0, HEAD_ACCURACY),
        (1e5, 0, HEAD_ACCURACY),
    ):
        law = CountingLaw([[0.3, electrons]], jnp.array([[0, word]]), 5.0, *register)
        assert jnp.isnan(law.moments()[0][0, 1]) and jnp.isfinite(
            law.moments()[0][0, 0]
        )
        bad = jnp.array([[0, PIXEL_UNKNOWN]])
        value, status = eqx.filter_jit(law.given)(data, bad)
        np.testing.assert_allclose(value, one, rtol=1e-14)
        assert status == 0
        slope = jax.grad(lambda law, d, bad: law.given(d, bad)[0], allow_int=True)
        slope = slope(law, data, bad).electrons
        assert slope[0, 0] != 0 and slope[0, 1] == 0
        value, status = law.given(jnp.array([[2.0, 1.0]]), 0)
        assert value == -jnp.inf and status == reason
    law = CountingLaw([[0.3, 0.3]], jnp.array([[0, SOURCE_LEFT_OUT]]), 5.0, *register)
    value, status = law.given(jnp.array([[2.0, 2.0]]), 0)
    np.testing.assert_allclose(value, 2 * one, rtol=1e-14)
    assert status == SOURCE_LEFT_OUT
    value, status = law.given(data, 0)
    assert jnp.isnan(value) and status & NONFINITE
    for words in (jnp.zeros((2, 1, 2), int), jnp.array([[False, True]]), 1 << 40):
        with pytest.raises((TypeError, ValueError)):
            law.given(data, words)
        with pytest.raises((TypeError, ValueError)):
            CountingLaw([[0.3, 0.3]], words, 5.0, *register)

    detector = _detector()
    charge = jnp.full(SHAPE, 2.0).at[1, 1].set(-0.05).at[2, 2].set(-1.0)
    expected = np.zeros(SHAPE, int)
    expected[2, 2] = INFEASIBLE_RATE  # the dark charge covers -0.05 but not -1
    np.testing.assert_array_equal(detector.status(charge, PLAN), expected)
    shallow = _detector(full_well_e=0.1)  # 2 electrons in 20 frames, and the dark ones
    expected = np.where(charge == 2, SATURATED, expected)
    np.testing.assert_array_equal(shallow.status(charge, PLAN), expected)
    law = detector.law(charge, PLAN, SOURCE_LEFT_OUT)
    np.testing.assert_array_equal(
        law.given(jnp.zeros((1, *SHAPE)), 0).status, SOURCE_LEFT_OUT | INFEASIBLE_RATE
    )
    for change in (
        dict(em_gain=jnp.ones(SHAPE)),
        dict(em_gain=0.0),
        dict(threshold_e=-1.0),
        dict(excess_noise_factor_sq=2.0),
        dict(ipc=InterpixelCapacitance([[0.1, 0, 0.1]])),
        dict(readout=RampReadout(3), clock_induced_charge_e_per_pixel_frame=0.0),
    ):
        with pytest.raises(ValueError):
            _detector(**change)
    flags = jnp.zeros((2, 3, *SHAPE), bool)
    with pytest.raises(ValueError, match="flags"):
        detector.read_out(charge, FlaggedPlan(2.0, flags, flags))


@vv.case("detector-gradient", "code-verification")
@pytest.mark.medium(reason="six slopes of the whole path, both ways, 15 s cold")
def test_derivatives_and_tangent():
    """Fails if light, threshold, gain, read noise, dark or clock charge has no slope.

    The parameters are scaled to order one. Central differences at a step of 1e-4 reach
    1e-6 for the moments and the score. The weighted moments that ``pull_back`` gives
    equal those of the pixels, and its light weights are their slope in the light.
    """
    grid = _detector().cells()
    x, _ = grid.coordinates()
    pattern = (5 + 4 * jnp.cos(2 * jnp.pi * 3 * x / (7 * PIXEL))) / PIXEL**2
    weights = jnp.sin(jnp.arange(20.0)).reshape(SHAPE)
    data = jnp.arange(20.0).reshape(SHAPE)

    def expose(parameters):
        level, threshold, gain, read, dark, clock = parameters
        detector = eqx.tree_at(
            lambda d: (
                d.threshold_e,
                d.em_gain,
                d.hardware.read_noise_e_rms,
                d.hardware.dark_current_e_per_pixel_s,
                d.hardware.clock_induced_charge_e_per_pixel_frame,
            ),
            _detector(),
            (THRESHOLD * threshold, GAIN * gain, READ * read, dark, clock),
        )
        density = level * pattern
        charge = detector.gather(Image(density, 0, grid, (), "density", 4.0)).data
        return detector, density, charge

    def direct(parameters):
        detector, _, charge = expose(parameters)
        mean = (weights * detector.read_out(charge, PLAN)).sum()
        variance = (weights**2 * detector.noise(charge, PLAN).variance).sum()
        score = detector.law(charge, PLAN, 0).log_prob(data[None])
        return jnp.stack((mean, variance, score))

    points = jnp.array([[1.0, 1.0, 1.0, 1.0, 0.1, 0.2], [0.2, 1.5, 0.9, 2.0, 0.0, 0.1]])
    settings = dict(order=1, modes=("fwd", "rev"), eps=1e-4, atol=1e-5, rtol=1e-6)
    check_grads(jax.jit(direct), (points[0],), **settings)
    values = eqx.filter_jit(jax.vmap(direct))(points)
    np.testing.assert_allclose(values[0], direct(points[0]), rtol=1e-12)
    slopes = eqx.filter_jit(jax.vmap(jax.jacrev(direct)))(points)
    assert jnp.all(slopes != 0)

    def pulled(parameters):
        detector, density, charge = expose(parameters)
        light = detector.pull_back(weights, charge, PLAN)[0]
        total = _weighted(detector, density, weights, PLAN)[0]
        return total, (light * pattern).sum((1, 2))

    moments, slope = eqx.filter_jit(jax.vmap(pulled))(points)
    np.testing.assert_allclose(moments, values[:, :2], rtol=1e-12)
    np.testing.assert_allclose(slope, slopes[:, :2, 0], rtol=1e-11)


@vv.case("detector-readout", "code-verification")
def test_impossible_settings():
    """Fails if a trial of a fit scores with a register that cannot exist.

    A constructor does not see the leaves that a fit replaces. A read noise that is
    negative or NaN must not pass for none, nor 80 percent for a factor of 80. No frames
    give no counts. Also if a compiled function cannot build a register with a traced
    gain on known hardware, or builds one with an efficiency above one without a word.
    """
    detector = _detector()
    charge = jnp.full(SHAPE, 2.0)
    data = jnp.ones((1, *SHAPE))
    score = eqx.filter_jit(lambda d, p: d.law(charge, p, 0).given(data, 0))
    assert score(detector, PLAN).status == 0
    built = eqx.filter_jit(lambda gain: score(replace(detector, em_gain=gain), PLAN))
    assert built(jnp.asarray(GAIN)) == score(detector, PLAN)
    percent = eqx.filter_jit(lambda qe: score(_detector(qe=qe), PLAN))
    assert percent(jnp.asarray(0.75)) == score(detector, PLAN)
    assert percent(jnp.asarray(75.0)) == (-jnp.inf, INVALID_SETTING)
    for where, value in (
        (lambda d: d.hardware.read_noise_e_rms, jnp.nan),
        (lambda d: d.hardware.read_noise_e_rms, -READ),
        (lambda d: d.em_gain, jnp.inf),
        (lambda d: d.em_gain, 0.0),
        (lambda d: d.threshold_e, -1.0),
        (lambda d: d.hardware.read_time_s, -1.0),
        (lambda d: d.hardware.clock_induced_charge_e_per_pixel_frame, -1e-3),
    ):
        trial = eqx.tree_at(where, detector, jnp.asarray(value))
        value, status = score(trial, PLAN)
        assert value == -jnp.inf and status == INVALID_SETTING
    assert jnp.all(jnp.isnan(trial.read_out(charge, PLAN)))
    part = eqx.tree_at(lambda p: p.n_frames, FramePlan(2.0, 20.0), jnp.asarray(2.5))
    assert score(detector, part) == (-jnp.inf, INVALID_SETTING)

    none, empty = FramePlan(2.0, 0), jnp.zeros(SHAPE)
    np.testing.assert_array_equal(detector.read_out(empty, none), 0.0)
    np.testing.assert_array_equal(detector.noise(empty, none).variance, 0.0)
    law = detector.law(empty, none, 0)
    assert law.log_prob(empty[None]) == 0 and law.log_prob(data) == -jnp.inf


@vv.case("detector-readout", "code-verification")
def test_unused_pixel():
    """Fails if light that is never resolved spoils a sum that does not use it.

    Pixels of 0.1 electrons per frame give the reference. The bright one, 300 electrons
    per frame, has no weight in the first sum and hardly any in the second.
    """
    detector = _detector()
    charge = jnp.full(SHAPE, 2.0)
    bright = charge.at[1, 1].set(6000.0)
    weights = jnp.ones(SHAPE).at[1, 1].set(0.0)

    def total(charge, weights):
        light, dark, read = detector.pull_back(weights, charge, PLAN)
        terms = detector.dark_charge(PLAN), detector.read_terms(charge, PLAN)
        moments = (dark * (charge + terms[0])).sum((1, 2)) + (read * terms[1]).sum(
            (1, 2)
        )
        return moments, light

    used = weights.at[1, 1].set(1e-9)
    trials = jnp.stack((charge, bright, bright)), jnp.stack((weights, weights, used))
    moments, light = eqx.filter_jit(jax.vmap(total))(*trials)
    np.testing.assert_allclose(moments[1], moments[0], rtol=1e-14)
    np.testing.assert_array_equal(light[1], light[0])
    assert jnp.all(jnp.isnan(moments[2]))
    assert detector.status(bright, PLAN)[1, 1] == HEAD_ACCURACY
    unknown = jnp.isnan(detector.variance(bright, PLAN))
    np.testing.assert_array_equal(unknown, weights == 0)
    slope = jax.grad(lambda q: total(q, weights)[0][1])(bright)
    assert slope[1, 1] == 0 and jnp.all(jnp.isfinite(slope))


def _noise_of_a_second(detector, rate, read_s, frame_s):
    """Noise of a faint source after one second, from the exact law of the counts."""

    def frame(charge):
        law = detector.law(
            jnp.full(detector.charge_grid.shape, charge), FramePlan(frame_s, 1), 0
        )
        return tuple(value[0, 0, 0] for value in law.moments())

    (_, variance), (slope, _) = jax.jvp(frame, (rate * frame_s,), (1.0,))
    # A source of one electron per second adds frame_s electrons to each frame.
    return jnp.sqrt(variance * (frame_s + read_s)) / (slope * frame_s)


# Rate in electrons per pixel per second, dark current, clock-induced charge, read time.
CASES = {
    "dim": (1e-4, 3e-5, 0.0013, 0.0),
    "dim read": (1e-3, 3e-5, 0.02, 1.0),
    "middle": (0.03, 3e-5, 0.0013, 0.0),
    "middle read": (0.3, 1e-3, 0.01, 0.5),
    "bright": (30.0, 3e-5, 0.0013, 0.0),
}


@pytest.mark.slow
@pytest.mark.parametrize("case", CASES)
def test_the_best_frame_time_against_a_search_of_the_exact_law(case):
    """Fails if the frame time is more than 1 percent of noise from the best one.

    Brute force over 600 frame times, a factor of 30 to each side, with the law of the
    counts itself, which sums over electrons and read noise. The threshold is five read
    noises and the register gain 1000.
    """
    rate, dark, cic, read_s = CASES[case]
    detector = _detector(
        response=None,
        pixel_pitch_um=None,
        dark_current_e_per_pixel_s=dark,
        clock_induced_charge_e_per_pixel_frame=cic,
        read_time_s=read_s,
    )
    chosen = detector.best_frame_time_s(rate)
    times = chosen * jnp.geomspace(1 / 30, 30, 600)
    noise = jax.jit(jax.vmap(lambda t: _noise_of_a_second(detector, rate, read_s, t)))
    searched = noise(times)
    assert 0 < jnp.nanargmin(searched) < times.size - 1
    assert noise(chosen[None])[0] <= 1.01 * jnp.nanmin(searched)


def test_frame_time_uses_the_recorded_window():
    """Dark current and clock charge must come from the selected pixel."""
    values = jnp.arange(4.0).reshape(2, 2)
    hardware = DetectorHardware(
        shape=(2, 2),
        pixel_scale_arcsec=1.0,
        dark_current_e_per_pixel_s=values,
        clock_induced_charge_e_per_pixel_frame=0.01 * values,
    )
    full = CountingDetector(hardware, em_gain=1.0, threshold_e=0.0)
    window = replace(full, shape=(1, 1), origin_yx=(1, 1))
    got = window.best_frame_time_s(jnp.ones((1, 1)))
    assert got.shape == (1, 1)
    np.testing.assert_allclose(got, full.best_frame_time_s(jnp.ones((2, 2)))[1:, 1:])


def test_the_best_frame_time_of_an_ideal_register():
    """Closed form without threshold, read noise or dark: (1 - u) exp(u) = exp(-c).

    ``u`` is the electrons of light in a frame and ``c`` the clock-induced charge. With
    ``u = 1/2`` the charge is ``c = -log(1/2) - 1/2``. Then the derivatives in the rate,
    also with a read that costs time, and under vmap, the frames where nothing bounds
    them and where no light comes. Fails if a final Newton step loses the
    curvature in rate. The central difference at 0.3 uses a step of 1e-4.
    Allow 1e-5 relative for truncation and cancellation.
    """
    charge = float(np.log(2.0) - 0.5)
    ideal = dict(response=None, pixel_pitch_um=None, dark_current_e_per_pixel_s=0.0)
    quiet = dict(threshold_e=0.0, read_noise_e_rms=0.0)
    detector = _detector(
        clock_induced_charge_e_per_pixel_frame=charge, **ideal, **quiet
    )
    np.testing.assert_allclose(detector.best_frame_time_s(0.1), 5.0, rtol=1e-12)
    rates = jnp.array([0.1, 2.0])
    frames = jax.vmap(detector.best_frame_time_s)(rates)
    np.testing.assert_allclose(frames, 0.5 / rates, rtol=1e-12)
    slow = _detector(read_time_s=3.0, **ideal, **quiet)
    for one in (detector, slow):
        check_grads(one.best_frame_time_s, (0.3,), order=1, modes=("fwd", "rev"))
    time = slow.best_frame_time_s
    rate, step = 0.3, 1e-4
    second = (time(rate + step) - 2 * time(rate) + time(rate - step)) / step**2
    np.testing.assert_allclose(jax.grad(jax.grad(time))(rate), second, rtol=1e-5)
    assert detector.best_frame_time_s(0.0) == jnp.inf
    bare = _detector(clock_induced_charge_e_per_pixel_frame=0.0, **ideal, **quiet)
    np.testing.assert_allclose(bare.best_frame_time_s(1.0), 0.02, rtol=1e-12)


def test_frame_time_at_high_read_noise():
    """At zero threshold the optimal rate solves u=1-exp(-u)/2."""
    from scipy.optimize import brentq
    from scipy.special import erfcx

    detector = CountingDetector(
        DetectorHardware(pixel_scale_arcsec=0.01, shape=(5, 5), read_noise_e_rms=50.0),
        em_gain=1.0,
        threshold_e=0.0,
    )
    expected = brentq(lambda u: 1 - 0.5 * np.exp(-u) - u, 0.1, 1.0) / erfcx(
        50 / np.sqrt(2)
    )
    np.testing.assert_allclose(detector.best_frame_time_s(1.0), expected, rtol=1e-9)
