"""Pixel response of a detector: the box and charge diffusion on a fine field."""

import math
from typing import ClassVar, NamedTuple

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from hwoutils.leaves import as_float_leaf, is_concrete
from hwoutils.precision import like
from jaxtyping import Array
from optixstuff import Image, Measure, PixelGrid, require_band_limit

DIFFUSION_MARGIN_WIDTHS = 5.0
GRID_RATIO_RTOL = 1e-9  # tol: algorithm, grid bases are built from exact integer ratios
"""Diffusion widths of real field a fine image must hold beyond the target grid.

The edge test (a bright source at the crop edge) converges flux to 1e-5 and
centroid to 1e-4 pixel at four widths; five widths give 3e-11 and 5e-10, so the
margin keeps one width of slack."""


class Refinement(NamedTuple):
    """How a fine grid samples a native grid.

    Attributes:
        factor: Fine samples per native pixel along ``(x, y)``.
        start: Integer fine index of the first native pixel centre, ``(x, y)``.
        phase: Fractional fine-sample offset of the pixel centres, ``(x, y)``, in
            ``[0, 1)``: a centre sits at ``start + phase + factor * k``.
    """

    factor: tuple[int, int]
    start: tuple[int, int]
    phase: tuple[float, float]


def refinement(fine: PixelGrid, native: PixelGrid) -> Refinement:
    """Derive the integer refinement and sampling phase of ``fine`` over ``native``.

    Both come from the two bases and centres, never from a bare integer or the
    parity of the factor. The fine grid must share the native grid's frame and
    unit, have its basis divided by an integer along each pixel index axis, and
    contain every native pixel centre inside its array.

    Args:
        fine: Oversampled grid of the continuous field.
        native: Target detector grid.

    Returns:
        The factors, first fine index and phase per axis.

    Raises:
        ValueError: If the grids are not one refined from the other.
    """
    if (fine.unit, fine.frame, fine.orientation) != (
        native.unit,
        native.frame,
        native.orientation,
    ):
        raise ValueError("fine and native grids must share unit, frame and orientation")
    fine_basis, basis = np.asarray(fine.basis), np.asarray(native.basis)
    factors, start, phase = [], [], []
    for axis, (fine_n, n, fine_c, c) in enumerate(
        (
            (fine.shape[1], native.shape[1], fine.center_x, native.center_x),
            (fine.shape[0], native.shape[0], fine.center_y, native.center_y),
        )
    ):
        column, fine_column = basis[:, axis], fine_basis[:, axis]
        q = np.linalg.norm(column) / np.linalg.norm(fine_column)
        if abs(q - round(q)) > GRID_RATIO_RTOL * q or round(q) < 1:
            raise ValueError(
                f"native pixel is not an integer multiple of the fine pixel along "
                f"axis {'xy'[axis]} (ratio {q})"
            )
        q = round(q)
        if not np.allclose(column, q * fine_column, rtol=GRID_RATIO_RTOL, atol=0):
            raise ValueError("fine basis must be the native basis divided by integers")
        # Native index k sits at fine index q (k - c) + c_fine.
        first = fine_c - q * c
        nearest = round(first)
        if abs(first - nearest) < GRID_RATIO_RTOL * max(1.0, abs(first)):
            first = float(nearest)
        low = math.floor(first)
        last = first + q * (n - 1)
        if low < 0 or last > fine_n - 1 + GRID_RATIO_RTOL:
            raise ValueError(
                f"the fine array does not contain every native pixel centre along "
                f"axis {'xy'[axis]}"
            )
        factors.append(q)
        start.append(low)
        phase.append(first - low)
    return Refinement(tuple(factors), tuple(start), tuple(phase))


class ChargeResponse(eqx.Module):
    """Pixel box and Gaussian charge diffusion as one unit-DC Fourier multiplier.

    The response is defined in pixel-index coordinates, so it is separable on a
    sheared sky grid. The multiplier acts on the density of a band-limited
    field; it has unit DC and is real and even, so it moves no flux and no
    centroid. A measured intra-pixel map is not part of the first version.

    Attributes:
        diffusion_sigma_um: Gaussian charge-diffusion width in micrometres, a fit
            leaf. Zero leaves the bare pixel box.
        max_sigma_um: Static upper bound on the width, in micrometres. It sizes
            the detector's ``margin_px`` so the margin is static under ``jit``
            and ``grad``; a width above it raises in ``multiplier``, also under
            ``jit``.
        achromatic: The response does not depend on wavelength, so it commutes
            with the weighted sum over nodes.
    """

    diffusion_sigma_um: Array = eqx.field(converter=as_float_leaf)
    max_sigma_um: float = eqx.field(static=True)
    achromatic: ClassVar[bool] = True

    def __init__(self, diffusion_sigma_um, max_sigma_um: float | None = None):
        """Store the width and its bound.

        Args:
            diffusion_sigma_um: Charge-diffusion width in micrometres.
            max_sigma_um: Upper bound on the width in micrometres; defaults to
                the width itself, which needs a concrete width.

        Raises:
            ValueError: If the width is traced and no bound is given (the margin
                is static and cannot be read from a traced width).
        """
        sigma = as_float_leaf(diffusion_sigma_um)
        if max_sigma_um is None:
            if not is_concrete(sigma):
                raise ValueError(
                    "a traced diffusion width needs max_sigma_um: the margin is "
                    "static and cannot be read from a traced width"
                )
            max_sigma_um = float(sigma)
        self.diffusion_sigma_um = sigma
        self.max_sigma_um = float(max_sigma_um)

    def __check_init__(self):
        """Validate the width and its bound (invariant).

        Raises:
            ValueError: If the width is not a finite nonnegative scalar, the bound
                is not finite and nonnegative, or a concrete width exceeds it.
        """
        sigma = self.diffusion_sigma_um
        if sigma.shape != ():
            raise ValueError("diffusion_sigma_um must be a scalar")
        if not math.isfinite(self.max_sigma_um) or self.max_sigma_um < 0:
            raise ValueError("max_sigma_um must be finite and non-negative")
        if is_concrete(sigma):
            width = float(sigma)
            if not math.isfinite(width) or width < 0:
                raise ValueError("diffusion_sigma_um must be finite and non-negative")
            if width > self.max_sigma_um:
                raise ValueError(
                    "diffusion_sigma_um exceeds max_sigma_um, which sizes the margin"
                )

    def multiplier(
        self,
        freq_x: Array,
        freq_y: Array,
        pixel_pitch_um: tuple[float, float],
    ) -> Array:
        """Return ``sinc(f_x) sinc(f_y) exp(-2 pi^2 (s_x^2 f_x^2 + s_y^2 f_y^2))``.

        Args:
            freq_x: Frequencies along the column axis, cycles per native pixel.
            freq_y: Frequencies along the row axis, cycles per native pixel.
            pixel_pitch_um: Physical pixel pitch ``(x, y)`` in micrometres, which
                sets the diffusion width in pixels per axis.

        Returns:
            The multiplier on the ``(len(freq_y), len(freq_x))`` frequency grid.
        """
        sigma = eqx.error_if(
            self.diffusion_sigma_um,
            self.diffusion_sigma_um > self.max_sigma_um,
            "diffusion_sigma_um exceeds max_sigma_um: the margin is too small "
            "for this width",
        )
        fx = jnp.asarray(freq_x, dtype=sigma.dtype)
        fy = jnp.asarray(freq_y, dtype=sigma.dtype)
        sx, sy = (sigma / pitch for pitch in pixel_pitch_um)
        gx = jnp.sinc(fx) * jnp.exp(-2 * jnp.pi**2 * (sx * fx) ** 2)
        gy = jnp.sinc(fy) * jnp.exp(-2 * jnp.pi**2 * (sy * fy) ** 2)
        return gy[:, None] * gx[None, :]


def diffusion_margin_px(
    max_sigma_um: float, pixel_pitch_um: tuple[float, float]
) -> int:
    """Native pixels of real field to carry beyond a crop for a width bound.

    Static: it is computed from a declared upper bound on the width, never from
    the fitted leaf, so it sizes a grid under ``jit`` and ``grad``.

    Args:
        max_sigma_um: Upper bound on the diffusion width, in micrometres.
        pixel_pitch_um: Physical pixel pitch ``(x, y)`` in micrometres.

    Returns:
        ``DIFFUSION_MARGIN_WIDTHS`` widths of the wider axis, rounded up.

    Raises:
        ValueError: If the bound is negative or not finite.
    """
    bound = float(max_sigma_um)
    if not math.isfinite(bound) or bound < 0:
        raise ValueError("max_sigma_um must be finite and non-negative")
    widest = max(bound / p for p in pixel_pitch_um)
    return math.ceil(DIFFUSION_MARGIN_WIDTHS * widest)


def sample_pixels(
    image: Image,
    grid: PixelGrid,
    response: ChargeResponse,
    pixel_pitch_um: tuple[float, float],
) -> Image:
    """Integrate a band-limited fine image over the pixels of ``grid``.

    The only Fourier pixel integration in the stack. The density of the fine
    image is multiplied by the unit-DC response multiplier, point-sampled at the
    native pixel centres (a fractional sample phase is folded into the
    multiplier as a shift) and multiplied by the native pixel area. The fine
    grid must refine ``grid`` padded by a margin of real field; the field is
    treated as periodic over the fine array, so the margin keeps the wrapped
    edge out of the kept pixels (``diffusion_margin_px``).

    Args:
        image: Integral or density image on the fine grid with
            ``reconstruction="band_limited"`` and a declared cutoff strictly
            below Nyquist on both axes. Leading axes are kept.
        grid: Native target grid, in the fine grid's frame.
        response: Pixel response to apply.
        pixel_pitch_um: Physical pixel pitch ``(x, y)`` in micrometres.

    Returns:
        Integral image on exactly ``grid``, tagged ``footprint="box"``.

    Raises:
        ValueError: If the image is intensive, already a box integral, not
            band-limited with a valid cutoff, or its grid does not refine ``grid``.
    """
    if image.measure.kind == "intensive":
        raise ValueError("an intensive image has no pixel integral to collect")
    if image.footprint == "box":
        raise ValueError(
            "a box-tagged image is already a cell integral: a detector with "
            "diffusion refuses it, because its pixel box cannot be removed"
        )
    if image.reconstruction != "band_limited":
        raise ValueError(
            f"a detector with charge diffusion needs a band_limited image, got "
            f"{image.reconstruction!r}; falling back to area overlap would "
            "silently switch the fitted diffusion off"
        )
    require_band_limit(image)
    (qx, qy), (nx0, ny0), (dx, dy) = refinement(image.grid, grid)
    density = image.density("grid")
    data = density.data
    ny_f, nx_f = data.shape[-2:]
    ny, nx = grid.shape

    cycles_x = np.fft.rfftfreq(nx_f)
    cycles_y = np.fft.fftfreq(ny_f)
    multiplier = response.multiplier(cycles_x * qx, cycles_y * qy, pixel_pitch_um)

    def phase(cycles, shift, length):
        """Build the static grid shift with the Nyquist bin suppressed.

        Args:
            cycles: FFT frequencies along the axis, in cycles per sample.
            shift: Grid shift along the axis, in samples.
            length: Transform length along the axis.

        Returns:
            The phase ramp, zero at the Nyquist bin of an even length.
        """
        ramp = np.exp(2j * np.pi * cycles * shift)
        if length % 2 == 0:
            ramp[length // 2] = 0
        return like(ramp, multiplier)

    ramp_x = phase(cycles_x, dx, nx_f)
    ramp_y = phase(cycles_y, dy, ny_f)
    transfer = multiplier * ramp_y[:, None] * ramp_x[None, :]
    # The even response and conjugate phases give a real spatial filter.
    spectrum = jnp.fft.rfft2(data.real)
    filtered = jnp.fft.irfft2(
        spectrum * transfer.astype(spectrum.dtype), s=(ny_f, nx_f)
    )
    sampled = filtered[
        ...,
        ny0 : ny0 + qy * (ny - 1) + 1 : qy,
        nx0 : nx0 + qx * (nx - 1) + 1 : qx,
    ]
    return Image(
        sampled * grid.pixel_area,
        grid,
        image.leading_axes,
        Measure.integral(),
        image.quantity,
        "nearest",
        footprint="box",
    )
