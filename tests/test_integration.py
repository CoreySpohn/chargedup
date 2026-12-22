"""Absolute scale, spatial transport and noise of integrated frames."""

import math
from dataclasses import replace

import equinox as eqx
import ineedvalidation as vv
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.status import NONFINITE, is_unknown
from hwoutils.testing import ulps
from jax.test_util import check_grads
from optixstuff import Band, FramePlan, Rates
from optixstuff.light import PIXEL_UNKNOWN, SOURCE_LEFT_OUT, Image
from priorities import INVALID_VARIANCE, Gaussian, SetLaw

from chargedup import ChargeResponse, InterpixelCapacitance, RampReadout
from chargedup import IntegratingDetector as Hardware
from chargedup.integration import INCOMPLETE_DENSITY, IntegratingDetector

pytestmark = pytest.mark.float64_only(reason="sampled light requires float64")

PIXEL = 0.125  # arcsec
SHAPE = (4, 5)


def _detector(shape=SHAPE, *, offset_e=0.0, **effects):
    defaults = dict(
        response=ChargeResponse(1.5, max_sigma_um=2.0),
        pixel_pitch_um=(10.0, 15.0),
        flat=jnp.linspace(0.6, 1.4, math.prod(shape)).reshape(shape),
        dark_current_e_per_pixel_s=0.3,
        clock_induced_charge_e_per_pixel_frame=0.4,
        read_noise_e_rms=1.7,
        excess_noise_factor_sq=1.3,
        qe=0.75,
        survival_fraction=0.8,
        gain_e_per_dn=2.5,
    )
    return IntegratingDetector(
        Hardware(pixel_scale_arcsec=PIXEL, shape=shape, **(defaults | effects)),
        2,
        offset_e=offset_e,
    )


def _close(actual, expected, n=64):
    """FFT and reduction roundoff at the peak scale."""
    np.testing.assert_allclose(
        actual, expected, rtol=0, atol=ulps(n, np.max(np.abs(expected)))
    )


@vv.case("detector-pixel-scale", "code-verification")
def test_spot_integral_and_flux():
    """Fails if the pixel box, half-cell phase, area or diffusion is omitted.

    A cos^28 spot has 14 harmonics per axis. Integrate their primitives
    at the box edges with exact Gaussian damping. Allow 128 peak ulps for
    the powers, trigonometry and FFT. The cropped tail must be below 1e-8
    of total flux at every shift (the accuracy required of the integral).
    """
    detector = _detector((15, 17), flat=None)
    grid = detector.cells()
    x, y = grid.coordinates()
    shifts = jnp.array([[0.0, 0.0], [0.21, -0.39], [-0.47, 0.13]])
    periods = (19, 17)  # detector plus one pixel on each side

    def spot(shift):
        u = (x / PIXEL - shift[0]) / periods[0]
        v = (y / PIXEL - shift[1]) / periods[1]
        return (jnp.cos(jnp.pi * u) * jnp.cos(jnp.pi * v)) ** 28

    def integral(period, sigma, shift):
        t = np.arange(period - 2) - (period - 3) / 2 - shift
        k = np.arange(1, 15)
        omega = 2 * np.pi * k / period
        amplitude = np.array([2 * math.comb(28, 14 - i) for i in k]) / 2**28
        damped = amplitude * np.exp(-0.5 * (sigma * omega) ** 2)
        upper = np.sin((t[:, None] + 0.5) * omega)
        lower = np.sin((t[:, None] - 0.5) * omega)
        return math.comb(28, 14) / 2**28 + (upper - lower) @ (damped / omega)

    def collect(d, data):
        return d.gather(Image(data, 0, d.cells(), (), "density", 14 / (17 * PIXEL)))

    data = jax.vmap(spot)(shifts)
    mapped = eqx.filter_jit(jax.vmap(collect, (None, 0)))(detector, data)
    assert mapped.grid == detector.grid and mapped.measure == "total"
    assert mapped.cutoff is None and mapped.axes == ()
    flux = math.prod(periods) * PIXEL**2 * (math.comb(28, 14) / 2**28) ** 2
    for i, (dx, dy) in enumerate(np.asarray(shifts)):
        expected = PIXEL**2 * np.outer(integral(17, 0.1, dy), integral(19, 0.15, dx))
        _close(collect(detector, data[i]).data, expected, 128)
        _close(mapped.data[i], expected, 128)
        np.testing.assert_allclose(mapped.data[i].sum(), flux, rtol=1e-8, atol=0)


@vv.case("detector-pixel-scale", "code-verification")
def test_sampling_and_status():
    """Fails if a total or aliased density is integrated, or bits cross axes.

    The static reach of diffusion plus one IPC pixel is two. A nonfinite
    cell in the margin must not poison the remaining frame through the FFT.
    """
    d = _detector(ipc=InterpixelCapacitance([[0.2, 0, 0.1]]))
    assert d.margin_px == 2
    grid = d.cells()
    data = jnp.ones((3, *grid.shape)).at[0, 2, 3].set(jnp.nan)
    words = jnp.zeros_like(data, dtype=jnp.int32)
    words = words.at[0, 2, 3].set(PIXEL_UNKNOWN).at[1, 8, 8].set(SOURCE_LEFT_OUT)
    words = words.at[2, 2, 3].set(PIXEL_UNKNOWN)
    light = Image(data, words, grid, ("node",), "density", 6.0)
    expected = np.full((3, *SHAPE), INCOMPLETE_DENSITY, dtype=np.int32)
    expected[0, :2, :2] |= PIXEL_UNKNOWN | NONFINITE
    expected[1] = SOURCE_LEFT_OUT
    expected[2, :2, :2] |= PIXEL_UNKNOWN
    for frame in (d.gather(light), eqx.filter_jit(d.gather)(light)):
        np.testing.assert_array_equal(frame.status, expected)
        assert frame.axes == ("node",)
        assert np.all(np.isfinite(frame.data))
        # A missing source must leave the other sources' light in the sum.
        _close(frame.data[2], PIXEL**2 * d.hardware.flat)
    for bad in (
        replace(light, cutoff=None),
        replace(light, measure="total", cutoff=None),
        replace(light, cutoff=8.0),
        replace(light, cutoff=10.0),
        replace(light, grid=replace(grid, center_x=grid.center_x + 1)),
    ):
        with pytest.raises(ValueError):
            d.gather(bad)
    with pytest.raises(ValueError, match="covariance"):
        eqx.filter_jit(d.noise)(jnp.ones(SHAPE), FramePlan(1.0, 1))
    with pytest.raises(ValueError, match="scalar frame"):
        d.dark_charge(FramePlan([1.0], 1))
    with pytest.raises(ValueError, match="offset"):
        _detector(offset_e=jnp.zeros((2, 3)))
    with pytest.raises(ValueError, match="pose"):
        _detector(registration_mas=(1.0, 0.0))
    with pytest.raises(ValueError, match="CoaddedReadout"):
        _detector(
            readout=RampReadout(3),
            excess_noise_factor_sq=1.0,
            clock_induced_charge_e_per_pixel_frame=0.0,
        )


@vv.case("detector-ipc", "code-verification")
def test_weighted_moments():
    """Fails if weights are squared on the wrong side of coupling or the flat.

    Compare a non-symmetric three-tap matrix with zero physical edges to
    the whole path. Allow 128 peak ulps for two FFTs and dense contractions.
    """
    d = _detector(
        ipc=InterpixelCapacitance([[0.2, 0.0, 0.1]]),
        offset_e=jnp.arange(20.0).reshape(SHAPE),
    )
    grid = d.cells()
    x, y = grid.coordinates()
    density = 500 + 300 * jnp.cos(2 * jnp.pi * (x / (9 * PIXEL) + y / (8 * PIXEL)))
    plan = FramePlan(2.0, 3)
    weights = jnp.sin(jnp.arange(40.0)).reshape(2, *SHAPE)
    row = 0.7 * np.eye(5) + 0.2 * np.eye(5, k=1) + 0.1 * np.eye(5, k=-1)
    kernel = np.kron(np.eye(4), row)
    charge = d.gather(Image(density, 0, grid, (), "density", 2.0)).data
    dark = 0.3 * 6 + 0.4 * 3
    total = np.asarray(charge).ravel() + dark
    mean = kernel @ total + np.asarray(d.offset_e).ravel()
    covariance = kernel @ np.diag(1.3 * total) @ kernel.T + 3 * 1.7**2 * np.eye(20)
    _close(d.read_out(charge, plan).ravel(), mean)

    def moments(detector, w):
        light, added, read = detector.pull_back(w)
        return (
            (light * density).sum((1, 2))
            + (added * detector.dark_charge(plan)).sum((1, 2))
            + (read * jnp.stack((detector.offset_e, detector.read_variance(plan)))).sum(
                (1, 2)
            )
        )

    mapped = eqx.filter_jit(jax.vmap(moments, (None, 0)))(d, weights)
    for w, result in zip(weights, mapped, strict=True):
        v = np.asarray(w).ravel()
        expected = np.array([v @ mean, v @ covariance @ v])
        _close(moments(d, w), expected, 128)
        _close(result, expected, 128)


def _law(detector, plan, charges):
    mean = jax.vmap(detector.read_out, (0, None))(charges, plan)
    noise = jax.vmap(detector.noise, (0, None))(charges, plan)
    return SetLaw(
        mean,
        jnp.zeros_like(mean, dtype=jnp.int32),
        noise,
        None,
        jnp.zeros((*mean.shape, 0)),
        Gaussian((), jnp.zeros(0), jnp.zeros((0, 0))),
        ((),) * len(charges),
    )


@vv.case("detector-flat", "code-verification")
def test_coadd_and_draws():
    """Fails if yield, flat, dark, CIC, excess, offset or read noise is misplaced.

    A uniform density of 640 photons per square arcsec per second gives ten
    photons per pixel per second. Compare with native integrated rates to
    64 peak ulps. For 1600 normal draws use five standard errors on each
    mean and variance (about 0.18 relative on variance, 40 pixels).
    """
    d = _detector(response=None, offset_e=4.0)
    plan = FramePlan(2.0, 3)
    nodes = jnp.array([500.0, 600.0])

    def expose(detector, scale):
        light = Image(
            scale * 640 * 6 * jnp.ones((2, *detector.cells().shape)),
            0,
            detector.cells(),
            ("node",),
            "density",
            2.0,
        )
        return detector.gather(light.weigh("node", detector.quantum_yield(nodes) / 2))

    scales = jnp.array([1.0, 0.25])
    charges = eqx.filter_jit(jax.vmap(expose, (None, 0)))(d, scales)
    law = _law(d, plan, charges.data)
    for i, scale in enumerate(scales):
        _close(charges.data[i], expose(d, scale).data)
        rates = Rates(
            (Band(500.0, 600.0),), "electron", planet=scale * 6 * jnp.ones((1, *SHAPE))
        )
        mean, variance = d.hardware.mean_and_variance(rates, plan, offset=4.0)
        _close(law.center[i], mean[0])
        _close(law.variance[i], variance[0])
    n = 1600
    keys = jax.random.split(jax.random.key(0), n)
    samples = eqx.filter_jit(jax.vmap(SetLaw.sample, (None, 0)))(law, keys)
    _close(samples[0], law.sample(keys[0]))
    assert jnp.all(abs(samples.mean(0) - law.center) < 5 * jnp.sqrt(law.variance / n))
    np.testing.assert_allclose(
        samples.var(0, ddof=1), law.variance, rtol=5 * math.sqrt(2 / (n - 1)), atol=0
    )


@vv.case("detector-gain", "code-verification")
def test_trial_and_bad_read():
    """Fails if a signed trial eats dark variance or loses a recorded pixel.

    One bad read removes only its own likelihood. Test that the score still
    uses the adjacent pixel to floating-point accuracy (64 peak ulps).
    """
    plan = FramePlan(2.0, 3)
    charges = jnp.ones((1, *SHAPE)).at[0, 1, 2].set(-0.1)
    d = _detector()
    noise = d.noise(charges[0], plan)
    _close(noise.before[1, 2], 1.3 * 3.0)
    _close(d.read_out(charges[0], plan)[1, 2], 2.9)
    quiet = _detector(
        dark_current_e_per_pixel_s=0.0,
        clock_induced_charge_e_per_pixel_frame=0.0,
        read_noise_e_rms=0.0,
    )
    law = eqx.filter_jit(_law)(quiet, plan, charges)
    refused = law.given(charges, 0)
    assert refused.log_prob == -jnp.inf and refused.status & INVALID_VARIANCE
    bad = jnp.zeros_like(charges, dtype=jnp.int32).at[0, 1, 2].set(PIXEL_UNKNOWN)
    data = charges.at[0, 1, 2].set(jnp.nan).at[0, 1, 3].add(2.0)
    score = law.given(data, bad)
    assert not is_unknown(score.status)
    _close(score.log_prob, -0.5 * (19 * np.log(2 * np.pi * 1.3) + 4 / 1.3))


@vv.case("detector-gradient", "code-verification")
def test_count_derivatives():
    """Fails if light, diffusion, dark, gain or offset loses its derivative.

    The selected pixel probes a nonconstant Fourier mode. Compare both
    moments in counts to central differences at step 1e-4 (truncation
    scales as step squared). Allow 1e-6 for scaled derivatives and compare
    eager and mapped Jacobians to 128 peak ulps.
    """
    d = _detector()
    plan = FramePlan(2.0, 3)
    grid = d.cells()
    x, _ = grid.coordinates()
    pattern = 5 + 4 * jnp.cos(2 * jnp.pi * 3 * x / (7 * PIXEL))

    def counts(parameters):
        level, sigma, dark, gain, offset = parameters
        detector = eqx.tree_at(
            lambda a: (
                a.hardware.response.diffusion_sigma_um,
                a.hardware.dark_current_e_per_pixel_s,
                a.hardware.gain_e_per_dn,
                a.offset_e,
            ),
            d,
            (sigma, dark, gain, offset),
        )
        light = Image(level * pattern / PIXEL**2, 0, grid, (), "density", 4.0)
        charge = detector.gather(light).data
        mean = detector.read_out(charge, plan)
        variance = detector.noise(charge, plan).variance
        scale = detector.hardware.gain_e_per_dn
        return jnp.stack((mean[1, 2] / scale, variance[1, 2] / scale**2))

    points = jnp.array([[1.0, 1.5, 0.3, 2.5, 0.7], [1.2, 1.1, 0.6, 2.0, -1.0]])
    check_grads(
        counts,
        (points[0],),
        order=1,
        modes=("fwd", "rev"),
        eps=1e-4,
        atol=1e-6,
        rtol=1e-6,
    )
    jac = jax.jacrev(counts)
    mapped = eqx.filter_jit(jax.vmap(jac))(points)
    for point, derivative in zip(points, mapped, strict=True):
        assert jnp.all(derivative[:, :-1] != 0)
        _close(derivative[:, -1], jnp.array([1 / point[3], 0.0]))
        _close(derivative, jac(point), 128)
