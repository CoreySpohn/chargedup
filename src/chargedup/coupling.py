"""Inter-pixel capacitance: charge that leaks to the neighbours of a pixel."""

import math

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from hwoutils.leaves import as_float_leaf, is_concrete
from jaxtyping import Array

MIN_INVERTIBLE_TRANSFER = 1e-6  # tol: algorithm, smallest invertible transfer


def apply_kernel(image: Array, kernel: Array) -> Array:
    """Convolve the last two axes with ``kernel``, filling outside the array with zero.

    ``out[i, j] = sum_ab kernel[a, b] * image[i - (a - cy), j - (b - cx)]`` with
    ``(cy, cx)`` the centre tap, so an impulse becomes the kernel itself, not its
    transpose: ``kernel[a, b]`` is the share of a pixel's charge that lands at
    row offset ``a - cy`` and column offset ``b - cx``. Charge that would leave
    the array is lost; carry a margin of ``ky // 2`` rows and ``kx // 2`` columns
    (one pixel for a 3 by 3 kernel, two for 5 by 5) and crop after.

    Args:
        image: Array of shape ``(..., ny, nx)``.
        kernel: Odd-by-odd taps ``(ky, kx)``.

    Returns:
        Array of the shape of ``image``, and of its dtype where that is a float.

    Raises:
        ValueError: If ``image`` has fewer than two axes (invariant: the layout
            convention is owned here).
    """
    if image.ndim < 2:
        raise ValueError("inter-pixel coupling needs per-pixel rates")
    image = as_float_leaf(image)
    ky, kx = kernel.shape
    cy, cx = ky // 2, kx // 2
    ny, nx = image.shape[-2:]
    padded = jnp.pad(image, [(0, 0)] * (image.ndim - 2) + [(cy, cy), (cx, cx)])
    taps = kernel.astype(image.dtype)
    out = jnp.zeros_like(image)
    for a in range(ky):
        for b in range(kx):
            out = (
                out
                + taps[a, b]
                * padded[
                    ..., 2 * cy - a : 2 * cy - a + ny, 2 * cx - b : 2 * cx - b + nx
                ]
            )
    return out


class InterpixelCapacitance(eqx.Module):
    """Forward coupling of the charge of a pixel into its neighbours.

    The coefficients of the neighbours are the free leaves; the centre tap is
    one minus their sum, so the kernel keeps unit sum under a fit and charge is
    conserved away from the array edge.

    Attributes:
        neighbours: Taps ``(k, k)``, odd by odd, non-negative, whose centre
            entry is zero (the center tap is implied).
        fitted_taps: Optional boolean mask of positions that may change in a fit,
            including taps that are currently zero.
    """

    neighbours: Array = eqx.field(converter=as_float_leaf)
    fitted_taps: Array | None

    def __init__(self, neighbours, *, fitted_taps=None):
        """Store the neighbour taps with the centre entry cleared.

        Args:
            neighbours: Taps ``(ky, kx)``, odd by odd. Whatever sits in the
                center entry is replaced by zero. Taps along one axis are stored in a
                square with zeros, since a window has one margin on all sides.
            fitted_taps: Boolean mask matching the taps. Declare every free
                neighbor before tracing. The center depends on all of them.
        """
        taps = as_float_leaf(neighbours)
        fitted = None if fitted_taps is None else jnp.asarray(fitted_taps)
        if taps.ndim == 2 and all(n % 2 == 1 for n in taps.shape):
            taps = taps.at[taps.shape[0] // 2, taps.shape[1] // 2].set(0.0)
            if taps.shape[0] != taps.shape[1]:
                rims = [((max(taps.shape) - n) // 2,) * 2 for n in taps.shape]
                if fitted is not None and fitted.shape == taps.shape:
                    fitted = jnp.pad(fitted, rims)
                taps = jnp.pad(taps, rims)
        self.neighbours = taps
        self.fitted_taps = fitted

    def __check_init__(self):
        """Validate the support and the physical range of concrete taps.

        Raises:
            ValueError: If the support is not odd by odd, or a concrete tap is
                negative or nonfinite, or the neighbours sum above one.
        """
        taps = self.neighbours
        if taps.ndim != 2 or any(n % 2 == 0 for n in taps.shape):
            raise ValueError("neighbours must be an odd-by-odd array of taps")
        if self.fitted_taps is not None and (
            self.fitted_taps.dtype != jnp.bool_ or self.fitted_taps.shape != taps.shape
        ):
            raise ValueError("fitted_taps must be a boolean mask matching neighbours")
        if is_concrete(taps):
            values = np.asarray(taps)
            if not np.all(np.isfinite(values) & (values >= 0)):
                raise ValueError("coupling taps must be finite and non-negative")
            if values.sum() > 1:
                raise ValueError("the neighbour coefficients must sum to at most one")

    @property
    def kernel(self) -> Array:
        """The unit-sum forward kernel, centre tap one minus the neighbours."""
        taps = jnp.asarray(self.neighbours)
        cy, cx = taps.shape[0] // 2, taps.shape[1] // 2
        return taps.at[cy, cx].set(1.0 - (jnp.sum(taps) - taps[cy, cx]))

    @property
    def footprint(self) -> Array:
        """Forward charge support, including potential changes of the center."""
        fixed = self.kernel != 0
        if self.fitted_taps is None:
            return fixed
        cy, cx = (n // 2 for n in fixed.shape)
        fitted = self.fitted_taps.at[cy, cx].set(jnp.any(self.fitted_taps))
        return fixed | fitted

    @classmethod
    def from_kernel(cls, kernel) -> "InterpixelCapacitance":
        """Build from a full forward kernel, whose sum must be one.

        Args:
            kernel: Taps ``(ky, kx)``, odd by odd, in the ``apply_kernel`` convention.

        Returns:
            The coupling.

        Raises:
            ValueError: If the sum differs from one by more than rounding.
        """
        taps = np.asarray(kernel, dtype=np.float64)
        if not math.isclose(taps.sum(), 1.0, rel_tol=0, abs_tol=1e-9):
            raise ValueError("a forward coupling kernel must sum to one")
        return cls(taps)

    @classmethod
    def from_deconvolution_kernel(
        cls, deconvolution, support: tuple[int, int] = (5, 5), size: int = 64
    ) -> tuple["InterpixelCapacitance", float]:
        """Invert a reference-file deconvolution kernel onto a larger support.

        The inverse of a finite kernel is not finite, so it is computed on the
        host in the Fourier domain of a ``size`` by ``size`` periodic array and
        cut to ``support``; the cut mass returns to the centre tap. A spatially
        varying reference is not supported: pass one kernel.

        Args:
            deconvolution: Taps ``(ky, kx)`` of the kernel that removes the
                coupling, applied as ``apply_kernel`` applies a kernel (convolution;
                flip it first for a reference that is applied by correlation).
            support: Static odd-by-odd support of the forward kernel.
            size: Side of the periodic array used for the inversion.

        Returns:
            The forward coupling and the truncation residual, the largest
            absolute deviation from an impulse of the deconvolution convolved
            with the truncated forward kernel.

        Raises:
            ValueError: If the kernel has a zero in its transfer function, the
                support is not odd by odd, or the cut leaves a negative tap.
        """
        deconv = np.asarray(deconvolution, dtype=np.float64)
        if deconv.ndim != 2 or any(n % 2 == 0 for n in (*deconv.shape, *support)):
            raise ValueError("kernel and support must be odd by odd")
        big = _embed(deconv, size)
        transfer = np.fft.fft2(big)
        if np.min(np.abs(transfer)) < MIN_INVERTIBLE_TRANSFER:
            raise ValueError("the deconvolution kernel has no inverse")
        inverse = np.fft.ifft2(1 / transfer).real
        sy, sx = support[0] // 2, support[1] // 2
        forward = inverse[_periodic_indices(support, size)]
        forward[sy, sx] = 0.0
        forward[sy, sx] = 1.0 - forward.sum()
        coupling = cls(forward)
        composed = np.fft.ifft2(transfer * np.fft.fft2(_embed(forward, size))).real
        impulse = np.zeros((size, size))
        impulse[0, 0] = 1.0
        return coupling, float(np.abs(composed - impulse).max())

    def couple(self, charge: Array) -> Array:
        """Couple charge once: ``K * charge``.

        Args:
            charge: Array ``(..., ny, nx)`` of charge on the native pixels.

        Returns:
            Coupled charge of the same shape.
        """
        return apply_kernel(charge, self.kernel)

    def couple_variance(self, variance: Array) -> Array:
        """Exact marginal variance of coupled independent charge: ``K**2 * v``.

        The kernel weights enter squared, elementwise. Neighbouring pixels of
        the coupled charge are correlated; this is the diagonal of
        ``K diag(v) K^T`` only.

        Args:
            variance: Array ``(..., ny, nx)`` of the variance of independent charge.

        Returns:
            Marginal variance after coupling, of the same shape.
        """
        return apply_kernel(variance, self.kernel**2)


def _periodic_indices(shape: tuple[int, int], size: int):
    """Index a rectangular kernel with its center at the periodic origin."""
    return np.ix_(*((np.arange(n) - n // 2) % size for n in shape))


def _embed(kernel: np.ndarray, size: int) -> np.ndarray:
    """Place a centred odd kernel on a periodic array with its centre at the origin."""
    big = np.zeros((size, size))
    big[_periodic_indices(kernel.shape, size)] = kernel
    return big
