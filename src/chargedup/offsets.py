"""Joint Gaussian rate images with row, column and alternating read offsets."""

from dataclasses import replace
from typing import ClassVar, Literal, NamedTuple, override

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.leaves import as_float_leaf, is_concrete, require_range
from hwoutils.lowrank import factor_modes, solve_modes
from hwoutils.precision import float_dtype
from hwoutils.provenance import Stamps, build_stamps, check_stamps, merge_stamps
from jaxtyping import Array
from optixstuff import (
    AbstractDetector,
    AbstractInformation,
    Observation,
    RampPlan,
    ZeroPoint,
    align_band,
    finish_status,
    offset_mean,
    per_pixel_rate,
    prepare_rates,
)
from optixstuff.status import INFEASIBLE_RATE


class ReadOffsets(eqx.Module):
    """Independent Gaussian offsets for a single integration.

    The columns of U are row indicators, column indicators and one alternating
    column pattern, each multiplied by its RMS. Thus U U.T is the read-offset
    covariance. Column zero has positive sign, even if it is masked.

    Attributes:
        row_rms: RMS per row in electron/s.
        column_rms: RMS per column in electron/s.
        alternating_rms: RMS of the shared alternating amplitude in electron/s.
        fast_axis: Axis along a row in a two-dimensional image. The default
            (-1) makes each image[i, :] a row. Use 0 for image[:, i].
    """

    row_rms: Array = eqx.field(converter=as_float_leaf)
    column_rms: Array = eqx.field(converter=as_float_leaf)
    alternating_rms: Array = eqx.field(default=0.0, converter=as_float_leaf)
    fast_axis: int = eqx.field(static=True, default=-1)

    def __check_init__(self):
        """Require finite nonnegative scalar amplitudes and a spatial axis."""
        for name in ("row_rms", "column_rms", "alternating_rms"):
            value = getattr(self, name)
            if value.ndim:
                raise ValueError(f"{name} must be scalar")
            require_range(name, value, 0.0)
        if (
            isinstance(self.fast_axis, bool)
            or not isinstance(self.fast_axis, (int, np.integer))
            or self.fast_axis not in (-2, -1, 0, 1)
        ):
            raise ValueError("fast_axis must index a two-dimensional image")

    def _orient(self, image: Array) -> Array:
        """Convert between detector order and (row, column) order."""
        return image if self.fast_axis in (-1, 1) else image.T

    def _on_modes(self, operation, *inputs):
        """Apply a solve or product to the active block of the offset basis.

        At zero amplitude the last unit eigenvalue is redundant. Dropping it
        preserves the rounding of the row/column solves and eigensystem.
        Inputs are mode vectors or square matrices. Restore the trailing zero
        on their outputs so traced amplitudes share one result layout.
        """

        def reduced(*arrays):
            block = [x[:-1] if x.ndim == 1 else x[:-1, :-1] for x in arrays]
            return jax.tree.map(
                lambda x: jnp.pad(x, (0, 1)) if x.ndim else x, operation(*block)
            )

        inactive = self.alternating_rms == 0
        if is_concrete(inactive):
            return reduced(*inputs) if inactive else operation(*inputs)
        return jax.lax.cond(inactive, reduced, operation, *inputs)

    def _alternating(self, columns: int) -> Array:
        """Return the signed amplitude at each column."""
        parity = jnp.arange(columns, dtype=jnp.int32) % 2
        return jnp.where(parity == 0, self.alternating_rms, -self.alternating_rms)

    def project(self, image: Array) -> Array:
        """Apply U.T to a detector image.

        Args:
            image: Pixel values of shape (ny, nx).

        Returns:
            Row, column and alternating projections in a single vector.
        """
        pixels = self._orient(image)
        columns = pixels.sum(0)
        alternating = self._alternating(columns.size) @ columns
        return jnp.concatenate(
            (
                self.row_rms * pixels.sum(1),
                self.column_rms * columns,
                alternating[None],
            )
        )

    def expand(self, vector: Array, n_rows: int) -> Array:
        """Apply U by broadcasting the three contributions over the grid.

        Args:
            vector: Row coefficients, column coefficients and one amplitude.
            n_rows: Number of rows in readout order.

        Returns:
            Offset image in detector order.
        """
        pattern = self._alternating(vector.size - n_rows - 1)
        return self._orient(
            self.row_rms * vector[:n_rows, None]
            + self.column_rms * vector[None, n_rows:-1]
            + pattern * vector[-1]
        )

    def gram(self, weight: Array) -> Array:
        """Build U.T diag(weight) U without forming the pixel indicators.

        Args:
            weight: Diagonal weights in detector order.

        Returns:
            Symmetric matrix in the offset basis.
        """
        w = self._orient(weight)
        pattern = self._alternating(w.shape[1])
        columns = w.sum(0)
        rows = jnp.diag(self.row_rms**2 * w.sum(1))
        cols = jnp.diag(self.column_rms**2 * columns)
        cross = self.row_rms * self.column_rms * w
        row_alt = self.row_rms * (w @ pattern)
        col_alt = self.column_rms * columns * pattern
        alt = self.alternating_rms**2 * columns.sum()
        return jnp.block(
            [
                [rows, cross, row_alt[:, None]],
                [cross.T, cols, col_alt[:, None]],
                [row_alt, col_alt, alt],
            ]
        )

    def pixel_diagonal(self, matrix: Array, n_rows: int) -> Array:
        """Extract diag(U matrix U.T) using the three entries of U per pixel.

        Args:
            matrix: Symmetric matrix on offset coefficients.
            n_rows: Number of rows in readout order.

        Returns:
            Pixel diagonal in detector order.
        """
        row, col = self.row_rms, self.column_rms
        pattern = self._alternating(matrix.shape[0] - n_rows - 1)
        diagonal = jnp.diag(matrix)
        row_alt = row * matrix[:n_rows, -1, None]
        col_alt = col * matrix[None, n_rows:-1, -1]
        return self._orient(
            row**2 * diagonal[:n_rows, None]
            + col**2 * diagonal[None, n_rows:-1]
            + 2 * row * col * matrix[:n_rows, n_rows:-1]
            + self.alternating_rms**2 * diagonal[-1]
            + 2 * pattern * (row_alt + col_alt)
        )


def _whitening_spectrum(cap):
    """Evaluate the mode correction and retain its spectral factors for the JVP.

    The capacitance is the identity plus a positive semidefinite Gram matrix,
    so every exact eigenvalue is at least 1. Rounding in ``eigh`` can return a
    smaller value, even a negative one, when the capacitance is large, so the
    eigenvalues are clamped at 1.
    """
    values, vectors = jnp.linalg.eigh(cap)
    values = jnp.maximum(values, 1.0)
    roots = jnp.sqrt(values)
    factors = 1.0 / (values + roots)
    return (vectors * factors) @ vectors.T, vectors, roots, factors


@jax.custom_jvp
def _whitening_correction(cap):
    """Apply f(s) = 1 / (s + sqrt(s)) to the capacitance eigenvalues.

    Since (sqrt(a) - sqrt(b)) / (a - b) = 1 / (sqrt(a) + sqrt(b)), the
    divided difference of f is -f(a) f(b) (1 + 1 / (sqrt(a) + sqrt(b))).
    """
    return _whitening_spectrum(cap)[0]


@_whitening_correction.defjvp
def _whitening_correction_jvp(primals, tangents):
    """Differentiate the matrix function, including at repeated eigenvalues."""
    (cap,), (d_cap,) = primals, tangents
    correction, vectors, roots, factors = _whitening_spectrum(cap)
    phi = -(factors[:, None] * factors[None, :]) * (
        1.0 + 1.0 / (roots[:, None] + roots[None, :])
    )
    projected = vectors.T @ (0.5 * (d_cap + d_cap.T)) @ vectors
    return correction, vectors @ (phi * projected) @ vectors.T


class RowCoadd(eqx.Module):
    """Conditional Gaussian law for independent rows of a weighted coadd.

    Integration IDs share one axis across all pixels. Given fixed masks and
    normalized coefficients H, each row has covariance D + s^2 H H.T.
    Missing samples have zero weight. An empty pixel contributes no density.
    Selection by measured intensity requires a separate selection model.

    Attributes:
        weights: Normalized (integration, row, column) coefficients.
        variance: Independent variance D of the mean, zero off support.
        row_variance: Offset variance per integration, in squared image units.
        logdet: Log determinant on retained pixels.
        failed: True if the covariance could not be factored.
    """

    weights: Array
    variance: Array
    row_variance: Array
    logdet: Array
    failed: Array
    _scale: Array
    _basis: Array
    _correction: Array

    def __init__(self, weights, variance, row_variance):
        """Prepare a law from a delivered diagonal variance of the mean.

        Args:
            weights: Nonnegative weights or usable mask, shape (integration,
                row, column). Each nonempty pixel is normalized separately.
            variance: Independent variance of the coadd, without row offsets.
            row_variance: Nonnegative scalar variance of each integration offset.
        """
        w = jnp.asarray(weights, dtype=float_dtype())
        if w.ndim != 3 or not all(w.shape):
            raise ValueError("weights must have shape (integration, row, column)")
        require_range("weights", w, 0)
        total = w.sum(axis=0)
        valid = total > 0
        self.weights = w / jnp.where(valid, total, 1)
        v = jnp.broadcast_to(jnp.asarray(variance, w.dtype), total.shape)
        s2 = jnp.asarray(row_variance, w.dtype)
        if s2.ndim:
            raise ValueError("row_variance must be scalar")
        require_range("row_variance", s2, 0)
        self.row_variance = s2
        diag = jnp.where(valid, v, 1)
        require_range("variance", diag, 0, open_low=True)
        self.variance = jnp.where(valid, v, 0)
        bad = (~jnp.isfinite(diag)) | (diag <= 0)
        safe = jnp.where(bad, 1, diag)
        self._scale = jnp.where(valid, jax.lax.rsqrt(safe), 0)
        self._basis = jnp.moveaxis(self.weights * self._scale, 0, -1)
        gram = s2 * (self._basis.mT @ self._basis)
        _, log_cap, singular = jax.vmap(factor_modes)(gram)
        self.failed = (
            jnp.any(singular)
            | jnp.any(bad)
            | jnp.any(w < 0)
            | ~jnp.all(jnp.isfinite(total))
            | (s2 < 0)
            | ~jnp.isfinite(s2)
        )
        cap = jnp.eye(w.shape[0], dtype=w.dtype) + jnp.where(self.failed, 0, gram)
        self._correction = s2 * jax.vmap(_whitening_correction)(cap)
        self.logdet = jnp.log(safe).sum() + log_cap.sum()

    @classmethod
    def from_integrations(cls, weights, variances, row_variance):
        """Propagate independent sample variances into a coadd.

        Args:
            weights: Fixed nonnegative coefficients or usable mask.
            variances: Independent sample variances, broadcastable to weights.
            row_variance: Per-integration offset variance.

        Returns:
            A row law with the independent variance summed in quadrature.
        """
        w = jnp.asarray(weights, dtype=float_dtype())
        v = jnp.where(w > 0, jnp.asarray(variances, w.dtype), 0)
        require_range("variances", v, 0)
        total = w.sum(axis=0)
        h = w / jnp.where(total > 0, total, 1)
        diagonal = jnp.where(jnp.any(v < 0, axis=0), -1, (h**2 * v).sum(axis=0))
        return cls(w, diagonal, row_variance)

    def mean(self, samples):
        """Coadd images with the retained integration identities.

        Args:
            samples: Images with the same axes as weights.

        Returns:
            Weighted image, zero off support.
        """
        return (self.weights * jnp.where(self.weights > 0, samples, 0)).sum(axis=0)

    def _standardize(self, x):
        """Apply the symmetric inverse root in white coordinates."""
        projected = self._basis.mT @ x[..., None]
        correction = (self._basis @ (self._correction @ projected))[..., 0]
        return jnp.where(self.failed, 0, x - correction)

    def factor(self, images):
        """Whiten residuals or mean tangents at fixed variance.

        Args:
            images: Images with trailing row and column axes.

        Returns:
            Whitened images. Check failed before using the result.
        """
        x = jnp.where(self._scale > 0, images, 0)
        return self._standardize(self._scale * x)

    def factor_transpose(self, images):
        """Apply the adjoint of the fixed-noise mean factor.

        Args:
            images: Whitened directions with trailing row and column axes.

        Returns:
            Cotangents in image coordinates.
        """
        return self._scale * self._standardize(jnp.where(self._scale > 0, images, 0))

    def inverse(self, images):
        """Apply the retained inverse covariance.

        Args:
            images: Images with trailing row and column axes.

        Returns:
            Precision-weighted images.
        """
        return self.factor_transpose(self.factor(images))

    def log_prob(self, residual):
        """Score the retained residuals jointly within each image.

        Args:
            residual: Images of observed minus predicted values.

        Returns:
            Normalized log density per image, negative infinity on failure.
        """
        norm = self.logdet + (self._scale > 0).sum() * np.log(2 * np.pi)
        square = jnp.sum(self.factor(residual) ** 2, axis=(-2, -1))
        return jnp.where(self.failed, -jnp.inf, -0.5 * (norm + square))

    def draw(self, key):
        """Sample one zero-mean coadded noise image.

        Args:
            key: JAX random key.

        Returns:
            Sample with zero outside the mask.
        """
        white, rows = jax.random.split(key)
        noise = jax.random.normal(white, self.variance.shape, self.variance.dtype)
        offsets = jax.random.normal(
            rows, (*self.weights.shape[:2], 1), self.weights.dtype
        )
        valid = self._scale > 0
        white_sd = jnp.sqrt(jnp.where(valid, self.variance, 1))
        return jnp.where(valid, white_sd * noise, 0) + jnp.sqrt(
            self.row_variance
        ) * self.mean(offsets)


class _Retained(NamedTuple):
    """Finite inputs on the detector grid, with zero weight outside the mask.

    Attributes:
        readout: Read offsets scaled for the integration average.
        gram: Inverse-variance-weighted indicator Gram matrix.
        weight: Retained inverse white variance.
        diagonal: White variance with unit placeholders on excluded pixels.
        residual: Retained data minus the offset-inclusive mean.
        active: Pixels where the rate passes the floor and has a mean derivative.
        rate: Floored rate before adding the electronic offset.
        status: Trial status at the base.
    """

    readout: ReadOffsets
    gram: Array
    weight: Array
    diagonal: Array
    residual: Array
    active: Array
    rate: Array
    status: Array

    @property
    def n_rows(self) -> int:
        """Number of rows in readout order."""
        return self.readout._orient(self.weight).shape[0]


class _ReadoutInformation(AbstractInformation):
    """Gaussian information at fixed rates and mask, using the Woodbury identity.

    The inherited status word combines the input and model status.

    Attributes:
        readout: Scaled offset indicators.
        weight: Retained inverse diagonal variance, zero elsewhere.
        inverse: Inverse on active modes, zero on an unused alternating mode.
        active: Pixels where the mean changes with rate.
        slope: Pixel variance derivative with respect to rate.
    """

    readout: ReadOffsets = eqx.field(kw_only=True)
    weight: Array = eqx.field(kw_only=True)
    inverse: Array = eqx.field(kw_only=True)
    active: Array = eqx.field(kw_only=True)
    slope: Array = eqx.field(kw_only=True)

    @override
    def product(self, d_rate, d_offset=None) -> tuple[Array, Array]:
        """Apply mean and covariance information to image tangents.

        Args:
            d_rate: Change of total electron rate, broadcastable to the image.
            d_offset: Change of the electronic offset, or None for zero.

        Returns:
            Rate and offset cotangents in band image shape.
        """
        w = self.weight
        n_rows = self.readout._orient(w).shape[0]
        rate = jnp.where(self.active, d_rate, 0.0).reshape(w.shape)
        offset = 0.0 if d_offset is None else d_offset
        mean = rate + jnp.where(w > 0, offset, 0.0).reshape(w.shape)

        # Keep the column layout of the triangular solves across the branch
        # to preserve the reduction order of the matrix-vector product.
        def products(columns, projected, gram):
            inverse = columns.T
            return inverse @ projected, inverse @ gram @ inverse

        # P = W - W U K^-1 U.T W. Expand diag(P diag(d) P) in three terms.
        d = self.slope * rate
        modes, sandwich = self.readout._on_modes(
            products,
            self.inverse.T,
            self.readout.project(w * mean),
            self.readout.gram(w**2 * d),
        )
        mean_part = w * (mean - self.readout.expand(modes, n_rows))
        leverage = self.readout.pixel_diagonal(self.inverse, n_rows)
        correction = self.readout.pixel_diagonal(sandwich, n_rows)
        variance_part = w**2 * (d * (1 - 2 * w * leverage) + correction)
        rate_part = (
            jnp.where(self.active, mean_part, 0.0) + 0.5 * self.slope * variance_part
        )
        return rate_part[None], mean_part[None]


class OffsetNoiseDetector(AbstractDetector):
    """Single-band Gaussian rate image with white noise and shared read offsets.

    At rate r, the covariance is (diag(variance_floor + variance_slope * r)
    + U U.T) / n_integrations. The electronic pedestal shifts only the mean.
    Scoring, whitening and information use the retained pixels jointly.

    Calibration parameters are scalar leaves for one readout pattern and product
    level. A ramp averages independent integrations. The photon conversion has
    unit quantum efficiency, appropriate for an already calibrated response.

    Attributes:
        observable: Rate in electron/s.
        law: Exact Gaussian density for the physical draw.
        pixels_independent: False because detector offsets couple pixels.
        plan_type: Ramp acquisition plan.
        variance_sources: Modeled covariance.
        aperture_reducible: False because the readout modes require pixel geometry.
        has_information: Provides local expected information.
        has_factor: Provides the information product only.
        count_law: The observed rate has continuous support.
        variance_floor: Positive white variance at zero rate in (electron/s)**2.
        variance_slope: Nonnegative slope of white variance versus rate in electron/s.
        offsets: Per-integration read offsets in electron/s.
        readout_pattern: Calibrated readout pattern.
        product_level: Calibrated pipeline product level.
        built_at: Calibration provenance, including the zero_point_conversion
            fact from the calibration zero point's conversion_digest().
    """

    observable: ClassVar[str] = "electron/s"
    law: ClassVar[Literal["exact"]] = "exact"
    pixels_independent: ClassVar[bool] = False
    plan_type: ClassVar[type] = RampPlan
    variance_sources: ClassVar[tuple[str, ...]] = ("model",)
    aperture_reducible: ClassVar[bool] = False
    has_information: ClassVar[bool] = True
    has_factor: ClassVar[bool] = False
    count_law: ClassVar[bool] = False

    variance_floor: Array = eqx.field(kw_only=True, converter=as_float_leaf)
    variance_slope: Array = eqx.field(kw_only=True, converter=as_float_leaf)
    offsets: ReadOffsets = eqx.field(kw_only=True)
    readout_pattern: str = eqx.field(static=True, kw_only=True)
    product_level: str = eqx.field(static=True, kw_only=True)
    built_at: Stamps = eqx.field(static=True, kw_only=True)

    def __check_init__(self):
        """Require finite calibration coefficients and a recorded conversion."""
        if not isinstance(self.offsets, ReadOffsets):
            raise TypeError("offsets must be a ReadOffsets instance")
        for field in ("variance_floor", "variance_slope"):
            value = getattr(self, field)
            if value.ndim:
                raise ValueError(f"{field} must be scalar")
            require_range(field, value, 0.0, open_low=field == "variance_floor")
        if dict(self.built_at).get("zero_point_conversion") in (
            None,
            "unknown",
            "str:unknown",
            "absent",
        ):
            raise ValueError("built_at requires a known zero_point_conversion digest")

    @override
    def quantum_efficiency(self, wavelength_nm) -> Array:
        """Return the unit efficiency of the calibrated response.

        Args:
            wavelength_nm: Wavelengths in nanometers.

        Returns:
            Unit efficiencies of the same shape.
        """
        return jnp.ones_like(wavelength_nm, dtype=self.variance_slope.dtype)

    @override
    def spectral_breaks_nm(self) -> np.ndarray:
        """Return the breaks in the constant response.

        Returns:
            Empty array of wavelength breaks.
        """
        return np.empty(0)

    @override
    def bind(
        self, data, plan, *, variance_source="model", zero_point=None, pedestal=None
    ) -> Observation:
        """Bind a native product with matching calibration and acquisition facts.

        Args:
            data: ExposureData with build_stamps facts product_level,
                readout_pattern and resampled (False for native detector pixels).
            plan: Ramp acquisition plan.
            variance_source: Must be "model".
            zero_point: Optional conversion from surface brightness to electron/s.
            pedestal: A continuous exposure takes its pedestal as a scoring offset.

        Returns:
            Bound single-band observation on the detector grid.

        Raises:
            ValueError: If an acquisition fact is missing or incompatible, if
                neither the data nor a zero_point records the conversion, or if
                the exposure violates the detector binding requirements.
            StampMismatchError: If the conversion differs from the calibration.
        """
        expected = build_stamps(
            product_level=self.product_level,
            readout_pattern=self.readout_pattern,
            resampled=False,
        )
        facts = dict(data.built_at)
        for field, stamp in expected:
            if facts.get(field) != stamp:
                raise ValueError(f"expected {field}={stamp}, got {facts.get(field)!r}")
        if len(data.exposure.bands) != 1:
            raise ValueError("bands must contain one calibrated band")
        if isinstance(zero_point, ZeroPoint) and zero_point.band != next(
            iter(data.exposure.bands)
        ):
            raise ValueError("zero_point band differs from the exposure band")
        obs = super().bind(
            data,
            plan,
            variance_source=variance_source,
            zero_point=zero_point,
            pedestal=pedestal,
        )
        if data.exposure.plan is None:
            raise ValueError("the exposure must record its ramp plan")
        conversion = obs.built_at
        if zero_point is not None and "zero_point_conversion" not in dict(conversion):
            if not isinstance(zero_point, ZeroPoint):
                raise ValueError("zero_point must be an optixstuff.ZeroPoint")
            conversion = build_stamps(
                zero_point_conversion=zero_point.conversion_digest()
            )
        unverified = [
            bool(
                check_stamps(
                    self.built_at,
                    provenance,
                    what="calibration",
                    labels=("zero_point_conversion",),
                )
            )
            for provenance in (data.built_at, conversion)
        ]
        if all(unverified):
            raise ValueError(
                "zero_point_conversion is not recorded on the data and no "
                "zero_point was given, so the calibration cannot be verified"
            )
        known = (
            ("zero_point_conversion", dict(self.built_at)["zero_point_conversion"]),
        )
        return replace(obs, built_at=merge_stamps(obs.built_at, known))

    def _rate_image(self, rates, variance, *, sampling=False):
        """Expand a single band of per-pixel electron rates onto the detector."""
        if variance is not None:
            raise ValueError("variance is supplied by the detector model")
        if len(rates.bands) != 1 or rates.carrier != "electron" or rates.spectral:
            raise ValueError("rates must be one band of integrated electron/s")
        if rates.n_pix is not None or rates.variance is not None:
            raise ValueError("rates must be per pixel")
        # Components are summed at the scoring precision, as log_prob does.
        if sampling:
            image = per_pixel_rate(rates, dtype=float_dtype())
        else:
            image = prepare_rates(rates, dtype=float_dtype()).raw_total
        if image.ndim not in (1, 3):
            raise ValueError("rates must broadcast to (band, ny, nx)")
        return jnp.broadcast_to(align_band(image, 3), (1, *self.shape))

    def _noise(self, rate, plan):
        """Scale the white variance and read offsets for the integration average."""
        count = plan.n_integrations.astype(rate.dtype).reshape(())
        diagonal = (
            self.variance_floor + self.variance_slope * jnp.where(rate > 0, rate, 0.0)
        ) / count
        root = jnp.sqrt(count)
        return diagonal, jax.tree.map(lambda rms: rms / root, self.offsets)

    @override
    def mean_and_variance(
        self, rates, plan, *, offset=None, variance=None, sum_bands=False
    ) -> tuple[Array, Array]:
        """Return the pixel mean and the diagonal of the full covariance.

        Args:
            rates: One band of electron rates.
            plan: Ramp integration plan.
            offset: Electronic pedestal in electron/s.
            variance: Reserved for delivered-variance laws. Must be None.
            sum_bands: Band summation is unsupported.

        Returns:
            Band images of the mean and marginal variance.

        Raises:
            ValueError: If band summation, delivered variance or incompatible rates
                are supplied.
        """
        if sum_bands:
            raise ValueError("sum_bands=True is unsupported for a calibrated band")
        rate = self._rate_image(rates, variance)
        diagonal, readout = self._noise(rate, plan)
        mean = offset_mean(rate, offset)
        return (
            mean,
            diagonal
            + readout.row_rms**2
            + readout.column_rms**2
            + readout.alternating_rms**2,
        )

    @override
    def draw(
        self, key: Array, rates, plan: RampPlan, *, offset=None, variance=None
    ) -> Array:
        """Sample white noise, row and column offsets and one alternating amplitude.

        Args:
            key: JAX random key for this exposure.
            rates: One band of per-pixel electron rates.
            plan: Ramp integration plan.
            offset: Electronic pedestal in electron/s.
            variance: Reserved for delivered-variance laws. Must be None.

        Returns:
            Simulated rate image with a leading band axis.
        """
        rate = self._rate_image(rates, variance, sampling=True)
        diagonal, readout = self._noise(rate, plan)
        mean = readout._orient(offset_mean(rate, offset)[0])
        # Keep the pixel, row and column streams in their original order.
        pixel_key, row_key, column_key, alt_key = jax.random.split(key, 4)
        rows, columns = mean.shape
        pixel = jax.random.normal(pixel_key, (1, rows, columns), rate.dtype)
        row = jax.random.normal(row_key, (rows, 1), rate.dtype)
        column = jax.random.normal(column_key, (1, columns), rate.dtype)
        amplitude = jax.random.normal(alt_key, (), rate.dtype)
        sample = (
            mean
            + jnp.sqrt(readout._orient(diagonal[0])) * pixel[0]
            + readout.row_rms * row
            + readout.column_rms * column
            + readout._alternating(columns) * amplitude
        )
        return readout._orient(sample)[None]

    def _retained(self, observation, rates, offset):
        """Sanitize the retained problem before factorization, division or logs."""
        if observation.valid.shape != (1, *self.shape):
            raise ValueError("observation must contain one band on the detector shape")
        prepared, observed, pedestal, bits, active = self._scoring_inputs(
            observation, rates, offset
        )
        rate = prepared.planet[0]
        diag, readout = self._noise(rate, observation.plan)
        residual = observed[0] - (rate + pedestal[0])
        bad = (
            ~((self.variance_floor > 0) & (self.variance_slope >= 0))
            | ~(
                (readout.row_rms >= 0)
                & (readout.column_rms >= 0)
                & (readout.alternating_rms >= 0)
            )
            | (diag <= 0)
            | ~jnp.isfinite(diag)
            | ~jnp.isfinite(residual)
            | ~jnp.isfinite(
                readout.row_rms**2 + readout.column_rms**2 + readout.alternating_rms**2
            )
        )
        law_bits = jnp.where(bad, jnp.int32(INFEASIBLE_RATE), 0)
        use, word = finish_status(bits[0], law_bits, observation.valid[0], rates.status)
        diag = jnp.where(use, diag, 1.0)
        any_used = jnp.any(use)
        readout = jax.tree.map(lambda rms: jnp.where(any_used, rms, 0.0), readout)
        w = jnp.where(use, 1.0 / diag, 0.0)
        return _Retained(
            readout,
            readout.gram(w),
            w,
            diag,
            jnp.where(use, residual, 0.0),
            use & active[0],
            rate,
            word,
        )

    @override
    def _joint_score(self, observation, rates, offset):
        """Use the matrix determinant lemma and the Woodbury quadratic form."""
        base = self._retained(observation, rates, offset)

        def fit(gram, projected):
            lower, log_det, failed = factor_modes(gram)
            modes = solve_modes(lower, projected)
            return modes, modes @ modes, log_det, failed

        modes, penalty, log_cap, singular = base.readout._on_modes(
            fit,
            base.gram,
            base.readout.project(base.weight * base.residual),
        )
        # This sum of squares avoids subtraction of two large quadratic forms.
        fitted = base.readout.expand(modes, base.n_rows)
        remainder = base.residual - jnp.where(base.weight > 0, fitted, 0.0)
        quadratic = jnp.sum((jnp.sqrt(base.weight) * remainder) ** 2) + penalty
        log_det = jnp.log(base.diagonal).sum() + log_cap
        value = -0.5 * (
            quadratic + log_det + observation.valid.sum() * np.log(2 * np.pi)
        )
        return value, base.status | jnp.where(
            jnp.isfinite(value) & ~singular, 0, jnp.int32(INFEASIBLE_RATE)
        )

    @override
    def information(
        self, observation: Observation, rates, *, offset=None
    ) -> AbstractInformation:
        """Build the expected information at fixed rates and electronic offset.

        Args:
            observation: Bound single-band exposure.
            rates: Per-pixel electron rates at the base.
            offset: Base electronic pedestal.

        Returns:
            Information operator on rate and offset image tangents. If the
            capacitance rounds to singular, the status word includes
            ``INFEASIBLE_RATE`` and the operator returns zero products.
        """
        base = self._retained(observation, rates, offset)

        def inverse_modes(gram):
            lower, _, failed = factor_modes(gram)
            identity = jnp.eye(gram.shape[0], dtype=gram.dtype)
            return solve_modes(lower, identity), failed

        inverse, singular = base.readout._on_modes(inverse_modes, base.gram)
        active = base.active & ~singular
        slope = jnp.where(
            active & (base.rate > 0),
            self.variance_slope.astype(base.rate.dtype)
            / observation.plan.n_integrations.astype(base.rate.dtype).reshape(()),
            0.0,
        )
        return _ReadoutInformation(
            readout=base.readout,
            weight=jnp.where(singular, 0.0, base.weight),
            inverse=inverse,
            active=active,
            slope=slope,
            status=base.status | jnp.where(singular, jnp.int32(INFEASIBLE_RATE), 0),
        )

    def mean_factor(self, observation, tangent, rates, *, offset=None):
        """Apply the fixed-covariance mean factor for a uniform ramp.

        The variance derivative is separate and only included by information().
        Use RowCoadd for integration-dependent pixel selection.

        Args:
            observation: Bound uniform ramp.
            tangent: Tangent of the predicted mean in electron/s.
            rates: Electron rates defining the covariance.
            offset: Base electronic pedestal.

        Returns:
            Whitened mean tangent in band image shape.
        """
        return self.whiten(observation, tangent, rates, offset=offset)

    @override
    def whiten(
        self, observation: Observation, residual, rates, *, offset=None
    ) -> Array:
        """Apply the symmetric standardization W = (I + B B.T)^(-1/2) D^(-1/2).

        With B = D^(-1/2) U, W.T W = C^-1 on retained pixels and W is
        invariant to the ordering of the readout modes.

        Args:
            observation: Bound single-band exposure.
            residual: Residual image in electron/s.
            rates: Electron rates defining the covariance.
            offset: Base electronic pedestal.

        Returns:
            Dimensionless whitened image with zeros on excluded pixels. If the
            capacitance rounds to singular, the values are a zero placeholder
            with zero gradient. The caller must check ``status()``, which carries
            ``INFEASIBLE_RATE`` there.
        """
        base = self._retained(observation, rates, offset)
        singular = base.readout._on_modes(lambda gram: factor_modes(gram)[2], base.gram)
        keep = (base.weight > 0) & ~singular
        # Use unit variances before differentiating reciprocals on the wall.
        # The zero weights then give an identity capacitance for the eigensolve.
        diagonal = jnp.where(keep, base.diagonal, 1.0)
        gram = base.readout.gram(jnp.where(keep, 1.0 / diagonal, 0.0))
        cap = jnp.eye(gram.shape[0], dtype=gram.dtype) + gram
        inv_std = jnp.where(keep, jax.lax.rsqrt(diagonal), 0.0)
        standardized = inv_std * jnp.where(keep, residual, 0.0).reshape(keep.shape)
        modes = base.readout.project(inv_std * standardized)
        correction = base.readout._on_modes(
            lambda matrix, vector: _whitening_correction(matrix) @ vector, cap, modes
        )
        image = base.readout.expand(correction, base.n_rows)
        return jnp.where(keep, standardized - inv_std * image, 0.0)[None]
