"""The integrating detector: pixel response, flat, coupling, gain and a readout law."""

import math
from dataclasses import replace
from typing import ClassVar, Literal, override

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.leaves import as_float_leaf, is_concrete, require_range
from hwoutils.precision import float_dtype
from hwoutils.provenance import check_stamps
from jax.typing import ArrayLike
from jaxtyping import Array
from optixstuff import (
    AbstractGaussianDetector,
    AbstractInformation,
    FramePlan,
    Image,
    Observation,
    PixelGrid,
    Rates,
    ZeroPoint,
    check_electrons,
    diagonal_slopes,
    finish_status,
    gain_stamps,
    moment_rate,
    offset_mean,
    require_concrete_offset,
)

from chargedup._align import align_band
from chargedup.coupling import InterpixelCapacitance, apply_kernel
from chargedup.readout import AbstractReadout, CoaddedReadout
from chargedup.response import ChargeResponse, diffusion_margin_px, sample_pixels


def _require_flat(flat: Array, support: ArrayLike | None) -> None:
    """Check a flat and the mask it averages to one over (invariant, construction).

    Args:
        flat: Per-pixel gain map ``(ny, nx)``.
        support: Boolean mask the flat is normalized over, or None for every pixel.

    Raises:
        ValueError: If the shapes are not ``(ny, nx)``, or a concrete flat is not
            finite and positive, or does not average to one over the support.
    """
    mask = None if support is None else np.asarray(support, dtype=bool)
    if flat.ndim != 2 or (mask is not None and mask.shape != flat.shape):
        raise ValueError("flat and flat_support must be (ny, nx) arrays")
    if is_concrete(flat):
        values = np.asarray(flat)
        if not np.all(np.isfinite(values) & (values > 0)):
            raise ValueError("flat must be finite and positive")
        chosen = values if mask is None else values[mask]
        if chosen.size == 0 or not math.isclose(
            chosen.mean(), 1.0, rel_tol=1e-6, abs_tol=0.0
        ):
            raise ValueError("flat must average to one over flat_support")


class _IPCInformation(AbstractInformation):
    """Rate slopes before IPC and Gaussian weights on the measured pixels.

    Attributes:
        kernel: IPC coupling kernel.
        mean_rate: Slope of the mean with respect to rate, before coupling.
        shot_rate: Slope of the shot variance with respect to rate, before coupling.
        active_rate: Pixels whose rate tangent is admitted.
        inverse_sigma: Inverse marginal standard deviation, zero where unused.
        variance_weight: Variance whitening weight 1 / (sqrt(2) v), zero where unused.
    """

    kernel: Array
    mean_rate: Array
    shot_rate: Array
    active_rate: Array
    inverse_sigma: Array
    variance_weight: Array

    @override
    def factor(self, d_rate, d_offset=None) -> Array:
        """Whiten the coupled mean and marginal variance directions.

        Args:
            d_rate: Rate tangent before coupling, in electron/s.
            d_offset: Electronic offset tangent in electrons, or None.

        Returns:
            Whitened mean and variance components, stacked on axis 0.
        """
        # Discard placeholder tangents before they can reach a neighbor.
        rate = jnp.where(self.active_rate, d_rate, 0.0)
        mean = apply_kernel(self.mean_rate * rate, self.kernel)
        variance = apply_kernel(self.shot_rate * rate, self.kernel**2)
        if d_offset is not None:
            mean = mean + d_offset
        weighted = jnp.stack(
            (mean * self.inverse_sigma, variance * self.variance_weight)
        )
        return jnp.where(self.inverse_sigma != 0, weighted, 0.0)

    @override
    def factor_transpose(self, vector) -> tuple[Array, Array]:
        """Reverse both zero-padded convolutions before applying the rate slopes.

        Args:
            vector: Whitened mean and variance components, stacked on axis 0.

        Returns:
            The rate cotangent and the electronic offset cotangent.
        """
        mean, variance = jnp.where(self.inverse_sigma != 0, vector, 0.0)
        offset = mean * self.inverse_sigma
        reverse = self.kernel[::-1, ::-1]
        rate = self.mean_rate * apply_kernel(offset, reverse)
        rate += self.shot_rate * apply_kernel(
            variance * self.variance_weight, reverse**2
        )
        return jnp.where(self.active_rate, rate, 0.0), offset


class IntegratingDetector(AbstractGaussianDetector):
    """A detector that integrates charge: pixel response, flat, coupling, gain.

    Order of operations, the same in the mean, the variance and the draws:
    ``collect`` integrates the optical field over the pixels (box and charge
    diffusion); the flat multiplies the expected photocharge; dark current and
    clock-induced charge are added and shot noise is realized on the summed
    charge of each pixel; inter-pixel coupling mixes all of that charge once;
    read noise is added, uncoupled; ``electrons_to_dn`` applies the gain.

    The mean is ``K * charge`` and the variance ``K**2 * (F2 * charge) + read``,
    the exact marginal variance. Neighbouring pixels are correlated, which the
    draws carry (``K diag(v) K^T``) and the scores, which use the marginal
    variance, omit. Aperture rates cannot carry diffusion, a flat, the weights
    ``K^T w`` or a ramp law, so ``aperture_reducible`` is False for a detector
    with any of them and both the calculator and direct aperture moments refuse it.

    Attributes:
        law: The scores are Gaussian with the model's first two moments.
        response: Pixel box and diffusion applied by ``collect``, or None for an
            ideal pixel (exact area overlap).
        pixel_pitch_um: Static physical pixel pitch ``(x, y)`` in micrometres,
            required with a response; it sets the diffusion width per axis.
        ipc: Inter-pixel coupling, or None.
        flat: Positive per-pixel gain map on the native grid, mean one over the
            construction-time ``flat_support``, or None for a unit flat.
        gain_e_per_dn: Electrons per data count, a positive scalar leaf. It lives
            with the detector so it survives a zero-point swap.
        readout: Law of the integrated charge and read noise; its ``label`` is
            the readout configuration the gain is stamped with.
        full_well_e: Electrons that a pixel holds from one reset to the next, a scalar
            or a map, or None for a pixel that never fills up. The status of a fuller
            pixel, and of those it is coupled to, is ``SATURATED``.
    """

    law: ClassVar[Literal["moment_matched"]] = "moment_matched"
    response: ChargeResponse | None
    pixel_pitch_um: tuple[float, float] | None = eqx.field(static=True)
    ipc: InterpixelCapacitance | None
    flat: Array | None
    gain_e_per_dn: Array
    readout: AbstractReadout
    full_well_e: Array | None

    def __init__(
        self,
        *,
        pixel_scale_arcsec: float,
        shape: tuple[int, int],
        qe: ArrayLike | None = 1.0,
        qe_curve: tuple[ArrayLike, ArrayLike] | None = None,
        survival_fraction: ArrayLike = 1.0,
        dark_current_e_per_pixel_s: ArrayLike = 0.0,
        clock_induced_charge_e_per_pixel_frame: ArrayLike = 0.0,
        read_noise_e_rms: ArrayLike = 0.0,
        excess_noise_factor_sq: ArrayLike = 1.0,
        read_time_s: ArrayLike = 0.0,
        overlaps_read: bool = False,
        registration_mas: ArrayLike | None = None,
        response: ChargeResponse | None = None,
        pixel_pitch_um: tuple[float, float] | None = None,
        ipc: InterpixelCapacitance | None = None,
        flat: ArrayLike | None = None,
        flat_support: ArrayLike | None = None,
        gain_e_per_dn: ArrayLike = 1.0,
        readout: AbstractReadout | None = None,
        full_well_e: ArrayLike | None = None,
    ):
        """Create the detector; the arguments of the optixstuff frame law apply.

        Args:
            pixel_scale_arcsec: Detector pixel size in arcsec.
            shape: Detector pixel shape (ny, nx).
            qe: Constant quantum efficiency in [0, 1]; None gives unit QE.
            qe_curve: Measured QE as (wavelengths in nm, efficiencies).
            survival_fraction: Fraction of photons surviving the window.
            dark_current_e_per_pixel_s: Dark current, electron per pixel per second.
            clock_induced_charge_e_per_pixel_frame: CIC, electron per pixel per frame.
            read_noise_e_rms: Read noise, electron rms per pixel per frame.
            excess_noise_factor_sq: Variance multiplier F2 of the gain.
            read_time_s: Seconds spent reading a frame.
            overlaps_read: Whether collection continues during the read.
            registration_mas: Optional (x, y) displacement of the image in mas.
            response: Pixel box and diffusion, or None.
            pixel_pitch_um: Physical pixel pitch ``(x, y)`` in micrometres.
            ipc: Inter-pixel coupling, or None.
            flat: Positive flat map ``(ny, nx)``, or None.
            flat_support: Boolean mask ``(ny, nx)`` the flat averages to one
                over, checked here and not stored; defaults to every pixel.
            gain_e_per_dn: Electrons per data count.
            readout: Readout law; defaults to ``CoaddedReadout``.
            full_well_e: Electrons that a pixel holds in one frame, before the
                coupling, or in one ramp. Give the end of the range in which the
                record is linear, if that is known. In front of a multiplying register
                take the limit of the register over its gain, if that is less. None
                says that no pixel fills up.
        """
        super().__init__(
            pixel_scale_arcsec=pixel_scale_arcsec,
            shape=shape,
            qe=qe,
            qe_curve=qe_curve,
            survival_fraction=survival_fraction,
            dark_current_e_per_pixel_s=dark_current_e_per_pixel_s,
            clock_induced_charge_e_per_pixel_frame=clock_induced_charge_e_per_pixel_frame,
            read_noise_e_rms=read_noise_e_rms,
            excess_noise_factor_sq=excess_noise_factor_sq,
            read_time_s=read_time_s,
            overlaps_read=overlaps_read,
            registration_mas=registration_mas,
        )
        self.response = response
        self.pixel_pitch_um = (
            None if pixel_pitch_um is None else tuple(float(p) for p in pixel_pitch_um)
        )
        self.ipc = ipc
        self.flat = None if flat is None else as_float_leaf(flat)
        if self.flat is not None:
            _require_flat(self.flat, flat_support)
        self.gain_e_per_dn = as_float_leaf(gain_e_per_dn)
        self.readout = CoaddedReadout() if readout is None else readout
        self.full_well_e = None if full_well_e is None else as_float_leaf(full_well_e)

    def __check_init__(self):
        """Validate the response pairing, gain and readout (invariant).

        Raises:
            ValueError: If a field is out of range or inconsistent.
        """
        if self.response is not None:
            pitch = self.pixel_pitch_um
            if pitch is None or len(pitch) != 2:
                raise ValueError("a pixel response needs pixel_pitch_um as (x, y)")
            if not all(math.isfinite(p) and p > 0 for p in pitch):
                raise ValueError("pixel_pitch_um must be finite and positive")
        if self.gain_e_per_dn.shape != ():
            raise ValueError(
                "gain_e_per_dn must be a scalar: per-amplifier gain is refused "
                "until the zero point has a spatial conversion"
            )
        require_range("gain_e_per_dn", self.gain_e_per_dn, 0.0, open_low=True)
        if self.full_well_e is not None:
            require_range("full_well_e", self.full_well_e, 0.0, open_low=True)
        self.readout.check_detector(
            cic=self.clock_induced_charge_e_per_pixel_frame,
            excess=self.excess_noise_factor_sq,
        )

    @property
    @override
    def effective_time_fraction(self) -> float:
        """Fraction of live time represented by integrated charge."""
        return self.readout.effective_time_fraction

    @property
    @override
    def aperture_reducible(self) -> bool:  # ty: ignore[invalid-method-override]
        """Whether aperture-summed rates describe this detector.

        Diffusion, a flat and the coupling weights ``K^T w`` cannot be carried by
        an aperture sum, and a readout with its own law is not the co-added one.
        """
        plain = self.response is None and self.flat is None and self.ipc is None
        return plain and self.readout.aperture_reducible

    @property
    @override
    def rate_footprint(self) -> Array | None:
        """Declare the forward taps for the inherited inverse support and status."""
        return None if self.ipc is None else self.ipc.footprint

    @override
    def collect(self, image: Image, grid: PixelGrid) -> Image:
        """Integrate the optical field over the pixels of ``grid``.

        With a response this is ``sample_pixels``: the unit-DC multiplier on the
        density of a band-limited fine image, point sampling at the native pixel
        centres and the native pixel area. Without one, the exact area overlap of
        the optixstuff default. The flat and the coupling are not applied here.
        A diffusion width above the response's ``max_sigma_um`` raises, also
        under ``jit``.

        Args:
            image: Fine image on a grid that refines ``grid`` padded by a margin
                of real field.
            grid: Native target grid, in a fit the exposure crop.

        Returns:
            Integral image on ``grid``, tagged ``footprint="box"``.
        """
        if self.response is None:
            return super().collect(image, grid)
        return sample_pixels(image, grid, self.response, self.pixel_pitch_um)

    @override
    def margin_px(self) -> int:
        """Native pixels of real field to carry beyond a crop, static.

        The diffusion margin from the response's ``max_sigma_um`` plus the reach of
        the coupling kernel (one pixel for a 3 by 3 kernel), so that coupling at
        the crop edge sees the charge its outside neighbours hold.

        Returns:
            Native pixels on every side of the crop.
        """
        diffusion = (
            0
            if self.response is None
            else diffusion_margin_px(self.response.max_sigma_um, self.pixel_pitch_um)
        )
        return diffusion + self._ipc_reach()

    def _ipc_reach(self) -> int:
        """Native pixels the coupling kernel reaches, from its static shape."""
        if self.ipc is None:
            return 0
        ky, kx = self.ipc.neighbours.shape
        return max(ky, kx) // 2

    def flat_window(
        self,
        origin_yx: tuple[int, int],
        shape: tuple[int, int],
        margin: int = 0,
        *,
        dtype=None,
    ) -> Array:
        """Return the flat on a crop padded by ``margin``, zero off the detector.

        The one slicing of the detector's per-pixel state to a crop. Pixels of
        the padded window that fall outside the detector hold zero, because no
        pixel is there to collect charge; a detector with no flat has a unit flat.

        Args:
            origin_yx: Static ``(row, column)`` of the crop's first pixel on
                the detector.
            shape: Crop shape ``(ny, nx)``.
            margin: Native pixels added on every side.
            dtype: Floating dtype of a unit flat; defaults to the working precision.

        Returns:
            Array of shape ``(ny + 2 margin, nx + 2 margin)``.

        Raises:
            ValueError: If the crop is not inside the detector or the margin is
                negative.
        """
        row, column = (int(v) for v in origin_yx)
        (ny, nx), (dy, dx) = shape, self.shape
        if margin < 0 or row < 0 or column < 0 or row + ny > dy or column + nx > dx:
            raise ValueError(
                f"the crop of shape {tuple(shape)} at {(row, column)} with margin "
                f"{margin} is not inside the {self.shape} detector"
            )

        def span(origin, length, limit):
            """Split a padded axis into its detector slice and off-detector widths.

            Args:
                origin: First detector index of the window on this axis.
                length: Window length on this axis.
                limit: Detector length on this axis.

            Returns:
                The detector slice and the (before, after) zero-padding widths.
            """
            low, high = origin - margin, origin + length + margin
            start, stop = max(0, low), min(limit, high)
            return slice(start, stop), (start - low, high - stop)

        y, pad_y = span(row, ny, dy)
        x, pad_x = span(column, nx, dx)
        if self.flat is None:
            inside = (y.stop - y.start, x.stop - x.start)
            patch = jnp.ones(inside, dtype=dtype or float_dtype())
        else:
            patch = self.flat[y, x]
        return jnp.pad(patch, (pad_y, pad_x))

    @override
    def native_rate(
        self, image: Image, grid: PixelGrid, *, origin_yx: tuple[int, int] = (0, 0)
    ) -> Image:
        """Return ``K * (flat * collect(image))`` on the crop, edges included.

        The fine image is collected onto the crop padded by the coupling reach,
        the flat window (zero off the detector) multiplies it, the coupling mixes
        it once, and the crop is cut out: a crop-edge pixel holds the charge its
        outside neighbours couple in, as in a full-frame computation.

        Args:
            image: Fine rate image on ``grid.refined(q, margin_px())`` with
                ``reconstruction="band_limited"`` and a declared cutoff when the
                detector has a response; electron/s.
            grid: Native target grid, the crop of the exposure.
            origin_yx: Static ``(row, column)`` of the crop's first pixel on
                the detector, where the flat is read.

        Returns:
            Integral image of the charge rate on exactly ``grid``.

        Raises:
            ValueError: If the image is not ``grid.refined(q, margin_px())``
                (seam: ``native_rate`` is callable without the forward, and a
                short margin wraps the periodic field silently), or the crop is
                not inside the detector.
        """
        need = self.margin_px()
        if need and not image.grid.is_refinement_of(grid, margin=need):
            raise ValueError(
                f"the fine image is not grid.refined(q, margin_px()) with "
                f"margin_px()={need}: build it on grid.refined(q, margin_px())"
            )
        reach = self._ipc_reach()
        collected = self.collect(image, grid.padded(reach))
        data = collected.data
        if self.flat is not None or reach:
            window = self.flat_window(origin_yx, grid.shape, reach, dtype=data.dtype)
            data = data * window.astype(data.dtype)
        if self.ipc is not None:
            data = self.ipc.couple(data)
        ny, nx = grid.shape
        data = data[..., reach : reach + ny, reach : reach + nx]
        return replace(collected, data=data, grid=grid)

    def _flat(self, data: Array) -> Array:
        """Multiply by the flat, which must match the native spatial shape."""
        if self.flat is None:
            return data
        if data.shape[-2:] != self.flat.shape:
            raise ValueError(
                f"the flat has shape {self.flat.shape} but the rates have spatial "
                f"shape {data.shape[-2:]}; slice the detector to the crop first"
            )
        return data * self.flat.astype(data.dtype)

    def _noise(self):
        return dict(
            dark=self.dark_current_e_per_pixel_s,
            cic=self.clock_induced_charge_e_per_pixel_frame,
            excess=self.excess_noise_factor_sq,
        )

    def _photocharge(self, rates: Rates) -> Rates:
        """Per-pixel photocharge rates: the total, with the flat applied."""
        check_electrons(rates)
        return Rates(
            rates.bands,
            "electron",
            planet=self._flat(moment_rate(rates)),
            status=rates.status,
            frame=rates.frame,
        )

    def _charge_moments(self, rates: Rates, plan: FramePlan) -> tuple[Array, Array]:
        """Pixel-local moments including the flat, before IPC and read noise."""
        # The built-in coadd sums the components itself. Keep read noise separate
        # so an overflowing read variance stays infinite, and give custom laws
        # their usual single photocharge component.
        if not self.aperture_reducible or type(self.readout) is not CoaddedReadout:
            rates = self._photocharge(rates)
        return self.readout.charge_moments(rates, plan, **self._noise())

    @override
    def mean_and_variance(
        self,
        rates: Rates,
        plan: FramePlan,
        *,
        offset=None,
        variance=None,
        sum_bands: bool = False,
    ) -> tuple[Array, Array]:
        """Return the mean and exact marginal variance of the integrated electrons.

        The mean is ``K * charge`` and the variance ``K**2 * (F2 * charge) +
        n_frames * read**2``, with the charge the flat photocharge plus dark and
        CIC. The covariance between neighbours is not in the variance.

        Args:
            rates: Collected per-pixel rates in electron/s, before flat and coupling,
                or aperture rates when ``aperture_reducible`` is true.
            plan: Frame time and count per band.
            offset: Electronic pedestal added to the mean in electrons.
            variance: Reserved; this detector's model supplies its variance.
            sum_bands: Whether to sum over the band axis.

        Returns:
            Mean and variance, each ``(W, *spatial)``.

        Raises:
            ValueError: If aperture rates are unsupported or a delivered variance
                is passed.
        """
        if rates.n_pix is not None or rates.variance is not None:
            if not self.aperture_reducible:
                raise ValueError(f"{type(self).__name__} is not aperture_reducible")
            return super().mean_and_variance(
                rates, plan, offset=offset, variance=variance, sum_bands=sum_bands
            )
        require_concrete_offset(self, offset)
        if variance is not None:
            raise ValueError("variance is supplied by this detector's model")
        if (
            self.ipc is not None
            or self.flat is not None
            or (offset is not None and jnp.ndim(offset) >= 2)
        ):
            rates = self._pixel_rates(rates)
        mean, shot = self._charge_moments(rates, plan)
        if self.ipc is not None:
            mean, shot = self.ipc.couple(mean), self.ipc.couple_variance(shot)
        var = shot + self.readout.read_variance(plan, shot, self.read_noise_e_rms)
        if offset is not None:
            mean = offset_mean(mean, offset)
            var = jnp.broadcast_to(align_band(var, mean.ndim), mean.shape)
        if sum_bands:
            return jnp.sum(mean, axis=0), jnp.sum(var, axis=0)
        return mean, var

    @override
    def information(
        self, observation: Observation, rates: Rates, *, offset=None
    ) -> AbstractInformation:
        """Return the Gaussian factor for rate and electronic offset images.

        IPC mixes the mean and shot derivatives with different taps. The
        electronic offset enters only the mean, after mixing.

        Args:
            observation: Observed exposure scored by this detector.
            rates: Collected per-pixel rates in electron/s.
            offset: Electronic pedestal in electrons, or None for none.

        Returns:
            The expected Gaussian information operator for the rates.
        """
        if self.ipc is None:
            return super().information(observation, rates, offset=offset)

        prepared, observed, offset, bits, active = self._scoring_inputs(
            observation, rates, offset
        )
        _, variance, law_bits = self._gaussian_moments(
            observation, prepared, observed, offset
        )
        use, status = finish_status(bits, law_bits, observation.valid, rates.status)
        safe = jnp.where(use, variance, 1.0)

        # A single all-ones JVP gives the diagonal slopes only before coupling.
        def charge(rate):
            inputs = eqx.tree_at(lambda record: record.planet, prepared, rate)
            return self._charge_moments(inputs, observation.plan)

        _, (mean_rate, shot_rate) = diagonal_slopes(charge, prepared.planet)
        return _IPCInformation(
            self.ipc.kernel,
            mean_rate,
            shot_rate,
            active & (status == 0),
            jnp.where(use, 1 / jnp.sqrt(safe), 0.0),
            jnp.where(use, 1.0 / (jnp.sqrt(2.0) * safe), 0.0),
            status=status,
        )

    @override
    def draw(
        self, key: Array, rates: Rates, plan: FramePlan, *, offset=None, variance=None
    ) -> Array:
        """Sample one exposure: Poisson charge, coupled once, then read noise.

        Pixels of the draw carry the full covariance ``K diag(v) K^T``.

        Args:
            key: JAX PRNG key.
            rates: Collected per-pixel rates in electron/s.
            plan: Frame time and count per band.
            offset: Electronic pedestal in electrons.
            variance: Reserved; this detector's model supplies its variance.

        Returns:
            Sampled integrated electrons, shape ``(W, *spatial)``.
        """
        require_concrete_offset(self, offset)
        if variance is not None:
            raise ValueError("variance is supplied by this detector's model")
        key_charge, key_read = jax.random.split(key)
        # Floor the component sum before the flat changes the relative scale.
        inputs = self._draw_rates(rates)
        if self.flat is not None:
            inputs = eqx.tree_at(lambda r: r.planet, inputs, self._flat(inputs.planet))
        charge = self.readout.draw_charge(key_charge, inputs, plan, **self._noise())
        coupled = charge if self.ipc is None else self.ipc.couple(charge)
        read = self.readout.draw_read(key_read, plan, coupled, self.read_noise_e_rms)
        return offset_mean(coupled + read, offset)

    @override
    def check_zero_point(self, zero_point: ZeroPoint) -> None:
        """Refuse a zero point stamped with another gain or readout label.

        The one pair check (seam): a hand-built zero point that stamps neither
        is refused, because the pairing cannot be verified.

        Args:
            zero_point: Calibration to pair with this detector.

        Raises:
            StampMismatchError: If a stamped gain or readout differs.
            ValueError: If the zero point does not stamp the gain or the readout.
        """
        unverified = check_stamps(
            zero_point.built_at,
            gain_stamps(self.gain_e_per_dn, self.readout.label),
            what="zero point",
            labels=("gain", "readout"),
        )
        if unverified:
            raise ValueError(
                f"the zero point does not stamp {', '.join(unverified)}: build it "
                "with the detector's gain and readout label"
            )
