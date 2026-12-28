"""Absolute scale, spatial transport and noise of integrated frames."""

import math
from dataclasses import replace

import equinox as eqx
import ineedvalidation as vv
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.status import NONFINITE, SATURATED, is_unknown
from hwoutils.testing import ulps
from jax.test_util import check_grads
from optixstuff import FramePlan
from optixstuff.light import PIXEL_UNKNOWN, SOURCE_LEFT_OUT, Image
from priorities import INVALID_VARIANCE, Gaussian, GridNoise, SetLaw
from scipy.special import sici

from chargedup import ChargeResponse, DetectorHardware, InterpixelCapacitance
from chargedup.coupling import apply_kernel
from chargedup.integration import IntegratingDetector
from chargedup.readout import RampReadout

pytestmark = pytest.mark.float64_only(reason="sampled light requires float64")

PIXEL = 0.125  # arcsec
SHAPE = (4, 5)


def _detector(shape=SHAPE, *, offset_e=0.0, oversample=2, **effects):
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
        DetectorHardware(pixel_scale_arcsec=PIXEL, shape=shape, **(defaults | effects)),
        oversample,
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

    At four samples per pixel the six-pixel taper acts in the faint
    wings. A cos^28 spot has 14 harmonics per axis. Integrate their primitives
    at the box edges with exact Gaussian damping. Allow 128 peak ulps for
    the powers, trigonometry and FFT. The cropped tail must be below 1e-8
    of total flux at every shift (the accuracy required of the integral).
    """
    detector = _detector((15, 17), flat=None, oversample=4)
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
@pytest.mark.parametrize(
    ("samples", "cutoff", "limit"), [(1, 0.25, 2e-4), (2, 0.5, 2e-6), (3, 1.0, 1e-6)]
)
def test_sinc_spot(samples, cutoff, limit):
    """Fails if an edge source wraps to the opposite side of the image.

    Compare every pixel with the sine-integral primitive. Bounds in units
    of the centered peak cover the measured finite-field error at each
    sampling. Without a guard the error reaches percent levels. At two
    samples require 1e-8 in the interior for three subpixel phases.
    """
    d = IntegratingDetector(
        DetectorHardware(pixel_scale_arcsec=PIXEL, shape=(32, 32)), samples
    )
    grid = d.cells()
    x, y = grid.coordinates()
    centers = np.array([-0.47, 0.0, 0.2, 16.0, 16.5])
    spots = (
        jnp.sinc(cutoff * (x / PIXEL - centers[:, None, None]))
        * jnp.sinc(cutoff * (y / PIXEL + 0.3))
    ) ** 2
    light = Image(spots / PIXEL**2, 0, grid, ("source",), "density", cutoff / PIXEL)
    result = eqx.filter_jit(IntegratingDetector.gather)(d, light)

    def integral(center):
        u = cutoff * (np.arange(-16, 17) - np.asarray(center)[..., None])
        return np.diff(sici(2 * np.pi * u)[0] / np.pi - u * np.sinc(u) ** 2) / cutoff

    expected = integral(-0.3)[:, None] * integral(centers)[:, None, :]
    np.testing.assert_allclose(
        result.data, expected, atol=limit * expected.max(), rtol=0
    )
    if samples == 2:
        np.testing.assert_allclose(
            result.data[:3], expected[:3], atol=1e-8 * expected.max(), rtol=0
        )


@vv.case("detector-pixel-scale", "code-verification")
@pytest.mark.parametrize(
    ("samples", "whole", "part"), [(1, 0.03, 0.6), (2, 1e-6, 0.04), (3, 1e-9, 0.02)]
)
def test_a_dark_hole_beside_bright_light(samples, whole, part):
    """Fails if bright light far from a pixel rings in it, or a mark misses its width.

    A hole with a light of one, and up to 200 around it, that varies almost as fast as
    one sample per pixel allows, on an even number of samples. ``whole`` is the largest
    error of the pixels in the hole, against Gauss-Legendre integrals. Without the wave
    at the Nyquist frequency it was 0.5 at one sample per pixel, at any distance from
    the bright light. Then the light beyond nine pixels from the middle is lost, and
    holds zero. The first pixel beside it is marked and no other, and ``part`` is the
    largest error of the rest.
    """
    d = IntegratingDetector(
        DetectorHardware(pixel_scale_arcsec=PIXEL, shape=(5, 44)), samples
    )
    grid = d.cells()
    x = np.asarray(grid.coordinates().x) / PIXEL
    at = np.arange(44) - 21.5
    hole, cutoff = abs(at) < 9, (0.4 + 2 / 43) / PIXEL

    def light(x):
        ripple = 1 + np.cos(2 * np.pi * (0.4 * x + 0.2))
        return 1 + 100 * np.sin(np.pi * x / 43) ** 4 * ripple

    nodes, weights = np.polynomial.legendre.leggauss(12)
    true = light(at[:, None] + nodes / 2) @ weights / 2

    def seen(values, words):
        image = d.gather(Image(jnp.asarray(values), words, grid, (), "density", cutoff))
        return np.asarray(image.data)[2] / PIXEL**2, np.asarray(image.status)[2]

    data, words = seen(light(x), 0)
    assert not words.any()
    np.testing.assert_allclose(data[hole], true[hole], rtol=0, atol=whole)
    known = abs(x) < 9
    data, words = seen(
        np.where(known, light(x), 0.0), jnp.where(known, 0, PIXEL_UNKNOWN)
    )
    np.testing.assert_array_equal(words == 0, abs(at) < 8)
    np.testing.assert_allclose(data[words == 0], true[words == 0], rtol=0, atol=part)


@vv.case("detector-pixel-scale", "code-verification")
@pytest.mark.parametrize(("samples", "limit"), [(1, 5e-6), (2, 1e-10), (3, 1e-12)])
def test_the_end_of_bright_light_stays_far_from_a_dark_hole(samples, limit):
    """Fails if light that ends somewhere rings in all pixels of the array.

    Bright spots, as fine as a telescope makes them at 0.465 cycles per pixel, stand
    beyond 28 pixels from the middle, and the light is known up to 40. The array ends 8
    pixels before that or 20 beyond. Either way the pixels in the middle hold the
    sine-integral primitive, to ``limit`` of the brightest spot, and only the pixels at
    the end and beyond it are marked. While the samples ended in a jump the errors were
    2e-5, 1e-7 and 6e-7.
    """
    cutoff, spots = 0.465, np.array([-51, -40.3, -33.6, 28.4, 34.7, 39.9, 46, 53])
    height = spots**2

    def primitive(x):
        u = cutoff * (x[:, None] - spots)
        return (sici(2 * np.pi * u)[0] / np.pi - u * np.sinc(u) ** 2) @ height / cutoff

    for width in (64, 120):
        hardware = DetectorHardware(pixel_scale_arcsec=PIXEL, shape=(32, width))
        d = IntegratingDetector(hardware, samples)
        x = np.asarray(d.cells().coordinates().x) / PIXEL
        at = np.arange(width) - (width - 1) / 2
        known = abs(x) < 40
        values = np.sinc(cutoff * (x[..., None] - spots)) ** 2 @ height
        words = jnp.where(known, 0, PIXEL_UNKNOWN)
        light = Image(
            jnp.asarray(values * known), words, d.cells(), (), "density", cutoff / PIXEL
        )
        image = d.gather(light)
        np.testing.assert_array_equal(np.asarray(image.status)[16] == 0, abs(at) < 39)
        dark = abs(at) < 12
        true = primitive(at[dark] + 0.5) - primitive(at[dark] - 0.5)
        seen = np.asarray(image.data)[16, dark] / PIXEL**2
        np.testing.assert_allclose(seen, true, rtol=0, atol=limit * height.max())


@vv.case("detector-pixel-scale", "code-verification")
def test_sampling_and_status():
    """Fails if a total or aliased density is integrated, or bits cross axes.

    The static reach of diffusion plus one IPC pixel is two. A nonfinite
    cell in the margin must not poison the remaining frame through the FFT.
    """
    d = _detector(ipc=InterpixelCapacitance([[0.2, 0, 0.1]]))
    assert d.margin_px == 2
    grid = d.cells()
    # A lost subpixel two native pixels before the first row and column
    # reaches exactly the first two rows and columns (two plus one).
    # One in the first pixel reaches three further.
    start = (grid.shape[0] - 2 * SHAPE[0]) // 2
    i = start - 4
    data = jnp.ones((3, *grid.shape)).at[0, i, i + 1].set(jnp.nan)
    words = jnp.zeros_like(data, dtype=jnp.int32)
    words = words.at[0, i, i + 1].set(PIXEL_UNKNOWN)
    words = words.at[1, start, start].set(SOURCE_LEFT_OUT)
    words = words.at[2, i, i + 1].set(PIXEL_UNKNOWN)
    light = Image(data, words, grid, ("node",), "density", 6.0)
    expected = np.zeros((3, *SHAPE), dtype=np.int32)
    expected[0, :2, :2] = PIXEL_UNKNOWN | NONFINITE
    expected[1, :, :4] = SOURCE_LEFT_OUT
    expected[2, :2, :2] = PIXEL_UNKNOWN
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
    with pytest.raises(ValueError, match="scalar frame"):
        d.dark_charge(FramePlan([1.0], 1))
    with pytest.raises(ValueError, match="offset"):
        _detector(offset_e=jnp.zeros((2, 3)))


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
    _close(d.variance(charge, plan).ravel(), np.diag(covariance))

    def moments(detector, w):
        light, added, read = detector.pull_back(w, charge, plan)
        return (
            (light * density).sum((1, 2))
            + (added * detector.dark_charge(plan)).sum((1, 2))
            + (read * detector.read_terms(charge, plan)).sum((1, 2))
        )

    mapped = eqx.filter_jit(jax.vmap(moments, (None, 0)))(d, weights)
    for w, result in zip(weights, mapped, strict=True):
        v = np.asarray(w).ravel()
        expected = np.array([v @ mean, v @ covariance @ v])
        _close(moments(d, w), expected, 128)
        _close(result, expected, 128)


@vv.case("detector-ipc", "code-verification")
def test_window_charge_and_read():
    """Fails if the crop removes neighbors or adds dark outside the array.

    Compare a window touching the top edge to a full read cut afterward.
    Nonuniform hardware maps distinguish the origin and the two grids.
    Allow 128 peak ulps for the FFTs and contractions with signed weights.
    """
    pattern = jnp.arange(56.0).reshape(7, 8) / 56
    full = _detector(
        pattern.shape,
        ipc=InterpixelCapacitance([[0, 0.1, 0], [0.02, 0, 0.04], [0, 0.05, 0]]),
        dark_current_e_per_pixel_s=pattern,
        read_noise_e_rms=1 + pattern,
        excess_noise_factor_sq=1 + pattern,
    )
    plan = FramePlan(2.0, 3)
    d = replace(full, origin_yx=(0, 2), shape=SHAPE)
    grid = d.cells()
    density = jnp.full(grid.shape, 10000.0 / PIXEL**2)
    weights = jnp.sin(jnp.arange(20.0)).reshape(SHAPE)
    light = Image(density, 0, grid, (), "density", 2.0)
    charge = d.gather(light)
    assert charge.grid == d.grid.padded(1)
    assert (charge.grid.center_y, charge.grid.center_x) == (4.0, 2.5)
    expected = 10000.0 * full.hardware.flat
    crop = np.s_[:4, 2:7]
    _close(charge.data, jnp.pad(expected[:5, 1:8], ((1, 0), (0, 0))))
    _close(d.read_variance(plan), 3 * (1 + pattern[crop]) ** 2)
    before = (expected + 6 * pattern + 1.2) * (1 + pattern)
    _close(
        d.charge_variance(charge.data, plan), jnp.pad(before[:5, 1:8], ((1, 0), (0, 0)))
    )

    def observe(camera, image, w):
        photo = camera.gather(image).data
        mean = camera.read_out(photo, plan)
        optical, dark, read = camera.pull_back(w, photo, plan)
        moments = (
            (optical * image.data).sum((1, 2))
            + (dark * camera.dark_charge(plan)).sum((1, 2))
            + (read * camera.read_terms(photo, plan)).sum((1, 2))
        )
        return mean, moments

    # Put the aperture back on the full array for an independent variance.
    mean = full.read_out(expected, plan)[crop]
    w = jnp.zeros_like(pattern).at[crop].set(weights)
    impulses = jnp.eye(56).reshape(56, *pattern.shape)
    matrix = full.hardware.ipc.couple(impulses).reshape(56, 56)
    u = (matrix @ w.ravel()).reshape(pattern.shape)
    variance = (u**2 * before).sum() + (w**2 * 3 * (1 + pattern) ** 2).sum()
    single = (matrix.T**2 @ before.ravel()).reshape(pattern.shape)
    _close(d.variance(charge.data, plan), (single + 3 * (1 + pattern) ** 2)[crop])
    actual, moments = observe(d, light, weights)
    _close(actual, mean)
    _close(moments, jnp.stack(((mean * weights).sum(), variance)), 128)
    mapped = eqx.filter_jit(jax.vmap(observe, (None, None, 0)))
    reads, sums = mapped(d, light, jnp.stack((weights, -weights)))
    _close(reads, jnp.stack((mean, mean)))
    _close(sums, jnp.stack((moments, moments * jnp.array([-1, 1]))), 128)
    with pytest.raises(ValueError, match="charge_grid"):
        d.noise(mean, plan)
    with pytest.raises(ValueError, match="inside"):
        replace(d, origin_yx=(4, 2))


@vv.case("detector-ipc", "code-verification")
def test_the_noise_of_coupled_pixels():
    """Fails if noise or law drop the coupling, its margin or the status of a read.

    A window two pixels in from the edges, so light comes from its margin. The
    covariance of the law is K diag(v) K^T of the charge on charge_grid, cut to the
    window, plus the read noise, written out as matrices. An unknown charge in the
    margin, infinite or NaN, marks the read and the variance of the pixels that the
    status marks. Beyond the edge of the array it marks nothing.
    """
    ipc = InterpixelCapacitance([[0.0, 0.02, 0.0], [0.03, 0, 0.04], [0.0, 0.05, 0.0]])
    whole = _detector((7, 7), ipc=ipc, offset_e=4.0)
    detector = replace(whole, origin_yx=(2, 2), shape=(3, 3))
    plan = FramePlan(10.0, 2)
    charge = jnp.linspace(5.0, 60.0, 25).reshape(5, 5)
    noise = eqx.filter_jit(detector.noise)(charge, plan)
    np.testing.assert_array_equal(noise.kernel, ipc.kernel)
    assert noise.before.shape == (5, 5) and noise.after.shape == (3, 3)
    couple = np.asarray(jax.vmap(ipc.couple)(jnp.eye(25).reshape(25, 5, 5)))
    couple = couple.reshape(25, 25).T
    cut = np.arange(25).reshape(5, 5)[1:4, 1:4].ravel()
    shot = couple[cut] @ np.diag(noise.before.ravel()) @ couple[cut].T
    wanted = shot + np.diag(noise.after.ravel())
    law = detector.law(charge, plan, 0)
    covariance = law.noise.covary(jnp.eye(9).reshape(1, 3, 3, 9))
    _close(covariance.reshape(9, 9), wanted)
    _close(law.noise.variance[0], np.diag(wanted).reshape(3, 3))
    _close(detector.variance(charge, plan), np.diag(wanted).reshape(3, 3))

    # A charge in the margin above the middle column couples into the first row.
    for value in (jnp.nan, jnp.inf, -jnp.inf):
        lost = charge.at[0, 2].set(value)
        noise, law = detector.noise(lost, plan), detector.law(lost, plan, 0)
        bad = np.asarray(detector.status(lost, plan) != 0)
        assert bad[0, 1] and not bad[1:].any()
        assert np.isnan(noise.before[0, 2]) and np.isnan(noise.before).sum() == 1
        np.testing.assert_array_equal(np.isnan(noise.after), bad)
        np.testing.assert_array_equal(law.status[0] != 0, bad)
        np.testing.assert_array_equal(np.isnan(law.noise.variance[0]), bad)

    # The same place in a window on the first row is beyond the array.
    edge = replace(whole, origin_yx=(0, 2), shape=(3, 3))
    beyond, nothing = charge.at[0].set(jnp.nan), charge.at[0].set(0.0)
    for read in (edge.read_out, edge.variance, edge.status, edge.noise):
        found, wanted = read(beyond, plan), read(nothing, plan)
        jax.tree.map(np.testing.assert_array_equal, found, wanted)

    # A fit has stepped to a dark current that no detector has.
    stepped = eqx.tree_at(
        lambda d: d.hardware.dark_current_e_per_pixel_s, detector, jnp.asarray(-10.0)
    )
    noise = stepped.noise(charge, plan)
    assert np.isnan(noise.before).all() and np.isnan(noise.after).all()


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
        # Six electrons per pixel and second for six seconds, dark and three CIC.
        electrons = d.hardware.flat * scale * 36 + 0.3 * 6 + 0.4 * 3
        _close(law.center[i], electrons + 4.0)
        _close(law.variance[i], 1.3 * electrons + 3 * 1.7**2)
    n = 1600
    keys = jax.random.split(jax.random.key(0), n)
    samples = eqx.filter_jit(jax.vmap(SetLaw.sample, (None, 0)))(law, keys)
    _close(samples[0], law.sample(keys[0]))
    assert jnp.all(abs(samples.mean(0) - law.center) < 5 * jnp.sqrt(law.variance / n))
    np.testing.assert_allclose(
        samples.var(0, ddof=1), law.variance, rtol=5 * math.sqrt(2 / (n - 1)), atol=0
    )


@vv.case("detector-ipc", "code-verification")
def test_a_full_pixel_is_unknown_with_those_that_it_reaches():
    """Fails if a well is compared with a sum of frames, or without the dark charge.

    Three frames of 1 dark electron each. Of two pixels in a window, one is 0.1 under
    the well of 100 in each frame and one is 0.1 over. A star of ten wells beside the
    window reaches one recorded pixel through the vertical tap.
    """
    ipc = InterpixelCapacitance([[0, 0.1, 0], [0.02, 0, 0.04], [0, 0.05, 0]])
    plan = FramePlan(2.0, 3)
    charge = jnp.zeros(SHAPE).at[1, 1].set(3 * 98.9).at[2, 3].set(3 * 99.1)
    marked = np.zeros(SHAPE, int)
    marked[2, 3] = SATURATED
    plain = _detector(full_well_e=100.0)
    np.testing.assert_array_equal(plain.status(charge, plan), marked)
    law = plain.law(charge, plan, 0)
    data = jnp.nan_to_num(law.mean)
    assert law.given(data, 0).status == SATURATED
    assert jnp.isfinite(law.given(data, marked[None]).log_prob)
    np.testing.assert_array_equal(_detector().status(1e9 + charge, plan), 0)

    well = jnp.full((7, 8), 100.0).at[3, 3].set(98.0)  # the pixel (1, 1) of the window
    whole = _detector((7, 8), ipc=ipc, full_well_e=well)
    window = replace(whole, origin_yx=(2, 2), shape=SHAPE)
    around = jnp.pad(charge, 1).at[0, 4].set(3000.0)
    marked[1, :3] = marked[:3, 1] = SATURATED
    marked[2, 2:5] = marked[:, 3] = SATURATED
    np.testing.assert_array_equal(window.status(around, plan), marked)
    everywhere = jnp.zeros((7, 8)).at[1:7, 1:8].set(around)
    seen = whole.status(everywhere, plan)[2:6, 2:7]
    np.testing.assert_array_equal(seen, marked)
    with pytest.raises(ValueError, match="native maps"):
        _detector(full_well_e=jnp.ones(3))
    with pytest.raises(ValueError, match="full_well_e"):
        _detector(full_well_e=0.0)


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


@vv.case("detector-readout", "code-verification")
def test_a_read_that_is_drawn():
    """Fails if a drawn read has another mean, scatter or coupling than its noise.

    Coupled pixels, a gain that is noisy and, once, a noise of the read's own. 20000
    reads give a variance to 1 percent, and an entry of the covariance of two pixels to
    0.7 percent of their variances. Five of those are allowed.
    """
    ipc = InterpixelCapacitance([[0.0, 0.02, 0.0], [0.03, 0, 0.03], [0.0, 0.02, 0.0]])
    detector, plan = _detector((3, 3), ipc=ipc, offset_e=4.0), FramePlan(10.0, 2)
    charge = jnp.linspace(5.0, 60.0, 9).reshape(3, 3)
    keys = jax.random.split(jax.random.key(0), 20_000)
    shot = np.diag(detector.charge_variance(charge, plan).ravel())
    late = np.diag(detector.read_variance(plan).ravel())
    couple = np.asarray(jax.vmap(ipc.couple)(jnp.eye(9).reshape(9, 3, 3)))
    couple = couple.reshape(9, 9)
    own = GridNoise(jnp.full((1, 3, 3), 7.0), jnp.full((1, 3, 3), 2.0), ipc.kernel)
    for noise, wanted in (
        (None, couple.T @ shot @ couple + late),
        (own, 7 * couple.T @ couple + 2 * np.eye(9)),
    ):
        reads = jax.vmap(
            lambda key, noise=noise: detector.draw(key, charge, plan, noise)
        )
        drawn = np.asarray(reads(keys)).reshape(-1, 9)
        width = np.sqrt(np.diag(wanted))
        miss = drawn.mean(0) - np.asarray(detector.read_out(charge, plan)).ravel()
        assert np.max(np.abs(miss) / width) < 5 / 20_000**0.5
        excess = np.cov(drawn.T) - wanted
        assert np.max(np.abs(excess) / np.outer(width, width)) < 5 * 0.01


@vv.case("detector-readout", "code-verification")
def test_a_bright_pixel_scatters_as_its_light():
    """Fails if a draw loses the scatter of many electrons.

    Light alone: its variance is its mean. 40000 reads of 9 pixels give the scatter to
    0.12 percent. A sampler that accepts its draws in 32 bits is off by 2 percent at a
    million electrons, 11 percent at 1e7 and 32 percent at 1e9.
    """
    plain = dict(dark_current_e_per_pixel_s=0.0, read_noise_e_rms=0.0, qe=1.0)
    hardware = DetectorHardware(pixel_scale_arcsec=PIXEL, shape=(3, 3), **plain)
    detector, plan = IntegratingDetector(hardware), FramePlan(10.0, 1)
    keys = jax.random.split(jax.random.key(3), 40_000)

    @jax.jit
    def reads(light):
        return jax.vmap(lambda key: detector.draw(key, light, plan))(keys)

    for electrons in (1e2, 1e6, 1e7, 1e9):
        light = jnp.full((3, 3), electrons)
        miss = (np.asarray(reads(light)) - electrons) / electrons**0.5
        assert abs(miss.std() - 1) < 5 * 0.0012, electrons
        assert abs(miss.mean()) < 5 / 360_000**0.5, electrons


@vv.case("detector-pixel-scale", "code-verification")
def test_oblique_pixels_and_a_moved_axis():
    """Fails if a side is taken for both, an area is a square or the axis stays.

    A Gaussian on the sky, two pixels wide, has its mean where the inverse of
    the basis puts it, and its light in the area of the parallelogram. The
    pixel box and the taper do not move a mean. The array ends six widths from
    the Gaussian, so less than 1e-8 of the light is outside.
    """
    basis, axis = ((0.125, 0.0), (-0.02, 0.15)), (11.3, 9.6)
    plain = _detector((24, 24), flat=None, response=None, oversample=3)
    detector = replace(plain, axis_xy=axis, basis_arcsec=basis)
    assert detector.grid.basis == basis and plain.grid.basis == ((PIXEL, 0), (0, PIXEL))
    cells = detector.cells()
    x, y = cells.coordinates()
    at, width = np.array([0.02, -0.03]), 0.21
    data = jnp.exp(-((x - at[0]) ** 2 + (y - at[1]) ** 2) / (2 * width**2))
    # The cutoff only has to be below half a cycle per sample to be taken. The longer
    # side of a pixel is 0.15, which allows 10 at three samples. A row of the basis, in
    # place of a column, would allow 9.91.
    out = detector.gather(Image(data, 0, cells, (), "density", 9.95)).data
    total = float(jnp.sum(out))
    np.testing.assert_allclose(total, 2 * np.pi * width**2, rtol=1e-7)
    rows, columns = np.indices(out.shape)
    centre = [float(jnp.sum(out * columns)), float(jnp.sum(out * rows))]
    expected = np.linalg.solve(basis, at) + axis
    np.testing.assert_allclose(np.array(centre) / total, expected, rtol=0, atol=1e-6)


def test_an_axis_or_basis_that_is_not_one_is_refused():
    """Fails if a wrong shape or a singular basis is accepted."""
    detector = _detector((4, 5), flat=None)
    with pytest.raises(ValueError, match="column and row"):
        replace(detector, axis_xy=(1.0,))
    with pytest.raises(ValueError, match="2 by 2"):
        replace(detector, basis_arcsec=((0.1, 0.0),))
    with pytest.raises(ValueError, match="singular"):
        replace(detector, basis_arcsec=((0.1, 0.0), (0.2, 0.0)))


def test_integer_charge_keeps_fractional_taps():
    """An impulse deposits a quarter of its charge in each adjacent pixel."""
    image = jnp.array([[0, 2, 0]])
    taps = jnp.array([[0.25, 0.5, 0.25]])
    np.testing.assert_array_equal(apply_kernel(image, taps), [[0.5, 1.0, 0.5]])


@pytest.mark.parametrize("taps", [[[0.1, 0, 0.3]], [[0.1], [0], [0.3]]])
def test_a_window_of_pixels_that_couple_along_one_axis(taps):
    """Fails if a window has another margin for such a coupling than its law expects.

    The middle of nine pixels takes 0.1 and 0.3 of the charge of its two neighbors and
    keeps 0.6 of its own.
    """
    ipc = InterpixelCapacitance(taps)
    chip = DetectorHardware(pixel_scale_arcsec=PIXEL, shape=(3, 3), ipc=ipc)
    detector = IntegratingDetector(chip, origin_yx=(1, 1), shape=(1, 1))
    charge = jnp.arange(9.0).reshape(3, 3)
    law = detector.law(charge, FramePlan(1.0, 1), 0)
    beside = charge[1] if len(taps) == 1 else charge[:, 1]
    shares = np.array([0.3, 0.6, 0.1])
    np.testing.assert_allclose(law.center, shares @ beside)
    np.testing.assert_allclose(law.variance, shares**2 @ beside)


def test_an_electron_adds_the_same_before_the_coupling_in_every_pixel():
    """Fails if what the coupling loses at an edge is taken off the electrons too.

    A window of three pixels in the corner of an array of the same width: no pixel has
    all of its neighbors, and the ramp reports the time between its first and last read.
    """
    ipc = InterpixelCapacitance([[0, 0.1, 0], [0.02, 0, 0.04], [0, 0.05, 0]])
    chip = DetectorHardware(
        pixel_scale_arcsec=PIXEL, shape=(5, 1), ipc=ipc, readout=RampReadout(4)
    )
    detector = IntegratingDetector(chip, shape=(3, 1))
    charge, plan = jnp.ones(detector.charge_grid.shape), FramePlan(1.0, 1)
    adds = detector.response_per_electron(charge, plan)
    expected = np.zeros((5, 3))
    expected[1:, 1] = 3 / 4
    np.testing.assert_array_equal(adds, expected)
    seen = detector.push_forward(charge, charge, plan)
    np.testing.assert_allclose(seen, detector.recorded(ipc.couple(adds)), rtol=1e-15)


def test_zero_fitted_well():
    """A fit cannot reduce a well capacity to zero."""
    detector = IntegratingDetector(
        DetectorHardware(shape=(5, 5), pixel_scale_arcsec=0.01, full_well_e=1.0)
    )
    fitted = eqx.tree_at(lambda d: d.hardware.full_well_e, detector, jnp.array(0.0))
    assert fitted._settings_status(FramePlan(1.0, 1)) != 0


def test_saturation_follows_charge():
    """A single off-center tap has no diagonal neighbors.

    Taps that a fit may change count as well, also where they are zero now, and with
    them the center.
    """
    taps = np.array([[0.0, 0.0, 0.0], [0.0, 0.8, 0.2], [0.0, 0.0, 0.0]])
    ipc = InterpixelCapacitance.from_kernel(taps)
    detector = IntegratingDetector(
        DetectorHardware(
            shape=(5, 5), pixel_scale_arcsec=0.01, full_well_e=1.0, ipc=ipc
        )
    )
    charge = jnp.zeros(detector.charge_grid.shape).at[2, 2].set(2.0)
    expected = np.zeros((5, 5), int)
    expected[2, 2:4] = SATURATED
    np.testing.assert_array_equal(
        detector._well_status(charge, FramePlan(1.0, 1)), expected
    )
    fitted = InterpixelCapacitance([[0, 0, 1.0]], fitted_taps=[[True, False, False]])
    detector = eqx.tree_at(lambda d: d.hardware.ipc, detector, fitted)
    expected[2, 1] = SATURATED
    np.testing.assert_array_equal(
        detector._well_status(charge, FramePlan(1.0, 1)), expected
    )
