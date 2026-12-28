"""Coupling statistics (T5) and gradients through the detector (T7)."""

import equinox as eqx
import ineedvalidation as vv
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.testing import ulps
from jax.test_util import check_grads
from optixstuff import FramePlan
from optixstuff.light import Image

import chargedup.coupling as coupling_module
from chargedup import DetectorHardware, InterpixelCapacitance
from chargedup.integration import IntegratingDetector

pytestmark = pytest.mark.float64_only(reason="a recorded frame requires float64")

# Asymmetric and strong: a transposed kernel or a swapped axis differs.
TAPS = np.array([[0.0, 0.10, 0.0], [0.02, 0.0, 0.01], [0.0, 0.03, 0.01]])


@vv.case("detector-ipc", "code-verification")
def test_t5_impulse_is_the_kernel_and_charge_is_conserved(precision):
    """T5a: an impulse becomes the forward kernel itself; interior charge is conserved.

    Taps sum to 0.17 outside the centre, so the centre is 0.83. Expected from the
    definition ``out[i, j] = sum K[a, b] x[i - (a - 1), j - (b - 1)]``. Tolerance:
    4 ulps of one (a sum of nine products).

    Fails if the kernel is transposed (the 0.10 tap lands left instead of above),
    or the centre tap is not one minus the neighbours (the sum moves off one).

    Args:
        precision: Active floating-point dtype.
    """
    ipc = InterpixelCapacitance(TAPS)
    impulse = jnp.zeros((1, 9, 9), dtype=precision).at[0, 4, 4].set(1.0)
    out = np.asarray(ipc.couple(impulse))[0]
    kernel = np.asarray(ipc.kernel)
    np.testing.assert_allclose(out[3:6, 3:6], kernel, rtol=0, atol=ulps(4, 1.0))
    assert abs(kernel.sum() - 1.0) < ulps(4, 1.0)
    assert abs(kernel[1, 1] - 0.83) < ulps(4, 1.0)
    assert not np.allclose(
        out[3:6, 3:6], kernel.T, atol=1e-3
    )  # a transposed mutant differs
    np.testing.assert_allclose(out.sum(), 1.0, rtol=ulps(8, 1.0), atol=0)


@vv.case("detector-ipc", "code-verification")
def test_t5_deconvolution_kernel_composes_to_an_impulse(precision):
    """T5b: the forward kernel from a deconvolution kernel composes to an impulse.

    The truncation residual returned by the inversion is the largest deviation of
    the composition from an impulse. Stated bound 1e-3: the 5 by 5 deconvolution of
    a 4 percent nearest-neighbour coupling leaves mass of order the coupling to the
    fourth power outside the support (measured 1.2e-4). The recovered taps match the
    true forward kernel to the same order.

    Fails if the forward and deconvolution kernels are swapped (the inversion
    returns negative taps and raises), or if the residual is that of another kernel.

    Args:
        precision: Active floating-point dtype.
    """
    forward = np.zeros((3, 3))
    forward[0, 1] = forward[1, 0] = forward[1, 2] = forward[2, 1] = 0.04
    forward[0, 0] = forward[0, 2] = forward[2, 0] = forward[2, 2] = 0.006
    forward[1, 1] = 1.0 - forward.sum()
    size = 64
    inverse = np.fft.ifft2(1 / np.fft.fft2(coupling_module._embed(forward, size))).real
    deconv = np.array(
        [[inverse[(a - 2) % size, (b - 2) % size] for b in range(5)] for a in range(5)]
    )
    ipc, residual = InterpixelCapacitance.from_deconvolution_kernel(
        deconv, support=(3, 3)
    )
    assert residual < 1e-3
    np.testing.assert_allclose(np.asarray(ipc.kernel), forward, rtol=0, atol=1e-5)
    with pytest.raises(ValueError, match="non-negative"):
        InterpixelCapacitance.from_deconvolution_kernel(forward, support=(3, 3))

    # More is cut off here. It goes to the center, and the residual has to know that.
    sharp = np.array([[0.0, -0.02, 0.0], [-0.02, 1.08, -0.02], [0.0, -0.02, 0.0]])
    ipc, residual = InterpixelCapacitance.from_deconvolution_kernel(sharp, (3, 3))
    both = [np.fft.fft2(coupling_module._embed(x, size)) for x in (ipc.kernel, sharp)]
    left = np.fft.ifft2(both[0] * both[1]).real
    left[0, 0] -= 1
    np.testing.assert_allclose(residual, np.abs(left).max(), rtol=1e-9)


@vv.case("detector-ipc", "code-verification")
def test_t5_marginal_variance_and_correlated_draws(precision):
    """T5c: draws carry ``K diag(v) K^T``; the score variance is its diagonal.

    A 300 by 300 interior of a flat field of 40 e per pixel (Poisson, F2 = 1)
    gives 90 000 pixels per statistic. Expected variance ``v * sum(K^2)`` and
    neighbour covariance ``v * sum_a K[a] K[a + shift]`` from the kernel. Sample
    tolerance: 5 standard errors, the standard error of a covariance of N
    products being sqrt((1 + rho^2) / N) times the variance (rho the correlation).

    Fails if Poisson noise is drawn after coupling (neighbour covariance zero),
    the variance uses K instead of K squared (0.76 against 0.60 of the right
    value), or the kernel is transposed (the row and column covariances swap).

    Args:
        precision: Active floating-point dtype.
    """
    mean_e = 40.0
    n = 300
    ipc = InterpixelCapacitance(TAPS)
    detector = IntegratingDetector(
        DetectorHardware(pixel_scale_arcsec=0.02, shape=(n, n), ipc=ipc), 1
    )
    charge = jnp.full((n, n), mean_e, dtype=precision)
    plan = FramePlan(1.0, 1)
    var = detector.variance(charge, plan)
    kernel = np.asarray(ipc.kernel, dtype=np.float64)
    inner = (slice(10, -10), slice(10, -10))
    np.testing.assert_allclose(
        np.asarray(var)[inner],
        mean_e * np.sum(kernel**2),
        rtol=ulps(16, 1.0),
        atol=0,
    )
    draws = np.asarray(detector.draw(jax.random.key(7), charge, plan), dtype=np.float64)
    patch = draws[inner]
    count = patch.size
    centred = patch - patch.mean()
    v0 = mean_e * np.sum(kernel**2)
    assert abs(centred.var() / v0 - 1) < 5 * np.sqrt(2 / count)

    def cov(dy, dx):
        a = centred[
            max(0, -dy) : centred.shape[0] - max(0, dy),
            max(0, -dx) : centred.shape[1] - max(0, dx),
        ]
        b = centred[
            max(0, dy) : centred.shape[0] - max(0, -dy) or None,
            max(0, dx) : centred.shape[1] - max(0, -dx) or None,
        ]
        return float(np.mean(a * b))

    def expected(dy, dx):
        # Cov(out[i, j], out[i + dy, j + dx]) = v sum K[a, b] K[a + dy, b + dx]
        total = 0.0
        for a in range(3):
            for b in range(3):
                if 0 <= a + dy < 3 and 0 <= b + dx < 3:
                    total += kernel[a, b] * kernel[a + dy, b + dx]
        return mean_e * total

    for shift in ((0, 1), (1, 0), (1, 1), (1, -1)):
        sigma = v0 * np.sqrt((1 + (expected(*shift) / v0) ** 2) / count)
        assert abs(cov(*shift) - expected(*shift)) < 5 * sigma, shift

    # Mutants, each many sigma from the truth at the shifts tested above.
    def sigma(shift):
        return v0 * np.sqrt((1 + (expected(*shift) / v0) ** 2) / count)

    # The transposed kernel moves the (0, 1) covariance to the (1, 0) one.
    assert abs(expected(1, 0) - expected(0, 1)) > 20 * sigma((0, 1))
    assert expected(0, 1) > 8 * sigma((0, 1))  # Poisson after coupling has none
    assert np.sum(kernel) ** 2 > 1.3 * np.sum(
        kernel**2
    )  # K in place of K squared is far off


@vv.case("detector-gradient", "code-verification")
def test_t7_gradients_reach_the_coupling_and_the_flat(precision):
    """T7: the mean and the variance differentiate through the coupling and flat.

    ``check_grads`` against finite differences in float64 (first order, reverse
    and forward; tolerance 1e-5 relative, the finite-difference error of a
    smooth rational function at step 1e-6). Every derivative is also nonzero.

    Fails if a coefficient is cut with ``stop_gradient`` (the derivative is
    exactly zero and the nonzero assertion trips).

    Args:
        precision: Active floating-point dtype.
    """
    plan = FramePlan(3.0, 2)
    # No tap at zero, where a finite-difference step would leave the allowed range.
    open_taps = np.where(TAPS > 0, TAPS, 0.005)
    # The eight neighbors; the centre of the matrix is not a tap.
    around = np.delete(np.arange(9), 4)
    open_taps[1, 1] = 0.0
    flat0 = jnp.linspace(0.9, 1.1, 42).reshape(6, 7)
    flat0 = flat0 / flat0.mean()

    hardware = DetectorHardware(
        pixel_scale_arcsec=0.02,
        shape=(6, 7),
        ipc=InterpixelCapacitance(open_taps),
        flat=flat0,
        read_noise_e_rms=2.0,
    )
    template = IntegratingDetector(hardware, 1)
    cells = template.cells()
    # Ten electrons per second on every pixel of 0.02 arcsec.
    light = Image(jnp.full(cells.shape, 10 / 0.02**2), 0, cells, (), "density", 2.0)

    def build(taps, flat):
        taps = jnp.zeros(9).at[around].set(taps).reshape(3, 3)
        # tree_at skips construction checks, which a finite-difference step on the
        # flat would otherwise trip (its mean moves off one by the step).
        return eqx.tree_at(
            lambda d: (d.hardware.ipc.neighbours, d.hardware.flat),
            template,
            (taps, flat),
        )

    def moments(taps, flat):
        detector = build(taps, flat)
        charge = detector.gather(light).data
        mean = detector.read_out(charge, plan)
        return mean.sum(), (detector.variance(charge, plan) ** 2).sum()

    taps0 = jnp.asarray(open_taps.ravel()[around])
    args = (taps0, flat0)
    check_grads(moments, args, order=1, modes=("fwd", "rev"), rtol=1e-5, atol=1e-8)
    grads = jax.jacrev(moments, argnums=(0, 1))(*args)
    for per_output in grads:
        for g in per_output:
            assert float(jnp.max(jnp.abs(g))) > 1e-6
    # Mutant: a stopped coupling coefficient gives an exactly zero derivative.
    stopped = jax.jacrev(lambda t: moments(jax.lax.stop_gradient(t), flat0)[0])(taps0)
    assert float(jnp.max(jnp.abs(stopped))) == 0.0


def test_coupling_needs_per_pixel_rates():
    """Fails if a coupling acts on rates with no spatial layout (an aperture sum)."""
    ipc = InterpixelCapacitance(jnp.zeros((3, 3)).at[0, 1].set(0.02))
    with pytest.raises(ValueError, match="per-pixel rates"):
        ipc.couple(jnp.ones(3))
