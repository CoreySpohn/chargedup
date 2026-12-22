"""Counted frames against a simulation of single electrons."""

import equinox as eqx
import ineedvalidation as vv
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.status import NONFINITE
from jax.test_util import check_grads
from optixstuff import HEAD_ACCURACY, FramePlan
from optixstuff.light import PIXEL_UNKNOWN, SOURCE_LEFT_OUT, Image
from optixstuff.status import INFEASIBLE_RATE
from priorities.testing import check_law
from scipy.stats import binom

from chargedup import ChargeResponse, InterpixelCapacitance, RampReadout
from chargedup import IntegratingDetector as Hardware
from chargedup.counting import CountingDetector, CountingLaw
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
    hardware = Hardware(pixel_scale_arcsec=PIXEL, shape=SHAPE, **(defaults | effects))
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
        one = eqx.tree_at(lambda a: a.electrons, law, law.electrons[row, :1, None])
        one = eqx.tree_at(lambda a: a.status, one, one.status[row, :1, None])
        return jnp.exp(one.log_prob(count[None, None]))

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


@vv.case("detector-readout", "code-verification")
@pytest.mark.medium(reason="second derivatives through the quadrature, 20 s cold")
def test_law_scores():
    """Fails if the counts drawn are not those scored, or a slope of the score is wrong.

    Two pixels and two frames have nine outcomes, so the scores and the information are
    sums and not averages. Light, threshold and read noise vary.
    """
    law = CountingLaw(jnp.array([[0.1, 1.0]]), 0, 2.0, 0.3, 0.06)
    outcomes = jnp.stack(jnp.meshgrid(*[jnp.arange(3.0)] * 2), -1).reshape(9, 1, 2)
    where = lambda a: (a.electrons, a.threshold, a.read_noise)  # noqa: E731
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
    one = CountingLaw(jnp.array([[0.3]]), 0, 5.0, 0.3, 0.06).log_prob(
        jnp.array([[2.0]])
    )
    data = jnp.array([[2.0, jnp.nan]])
    for electrons, word, reason in (
        (0.3, PIXEL_UNKNOWN, PIXEL_UNKNOWN),
        (-0.1, 0, INFEASIBLE_RATE),
        (jnp.nan, 0, NONFINITE),
        (300.0, 0, HEAD_ACCURACY),
    ):
        law = CountingLaw([[0.3, electrons]], jnp.array([[0, word]]), 5.0, 0.3, 0.06)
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
    law = CountingLaw([[0.3, 0.3]], jnp.array([[0, SOURCE_LEFT_OUT]]), 5.0, 0.3, 0.06)
    value, status = law.given(jnp.array([[2.0, 2.0]]), 0)
    np.testing.assert_allclose(value, 2 * one, rtol=1e-14)
    assert status == SOURCE_LEFT_OUT
    value, status = law.given(data, 0)
    assert jnp.isnan(value) and status & NONFINITE

    detector = _detector()
    charge = jnp.full(SHAPE, 2.0).at[1, 1].set(-0.05).at[2, 2].set(-1.0)
    status = detector.law(charge, PLAN, SOURCE_LEFT_OUT)._outcomes()[2]
    expected = np.full(SHAPE, SOURCE_LEFT_OUT)
    expected[2, 2] |= INFEASIBLE_RATE  # the dark charge covers -0.05 but not -1
    np.testing.assert_array_equal(status, expected)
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
        score = detector.law(charge, PLAN, 0).log_prob(data)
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
