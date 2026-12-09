"""The integrating detector: pixel response, flat, coupling, gain and a readout law."""

import math
from dataclasses import replace
from typing import ClassVar, Literal, override

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.leaves import as_float_leaf, as_leaf, is_concrete, require_range
from hwoutils.precision import float_dtype
from jax.typing import ArrayLike
from jaxtyping import Array
from optixstuff import (
    AbstractGaussianDetector,
    FramePlan,
    Image,
    PixelGrid,
    Rates,
    ZeroPoint,
    align_band,
    check_electrons,
    moment_rate,
    offset_mean,
    require_concrete_offset,
)

from chargedup.coupling import InterpixelCapacitance
from chargedup.readout import AbstractReadout, CoaddedReadout
from chargedup.response import (
    ChargeResponse,
    diffusion_margin_px,
    refinement,
    sample_pixels,
)

MARGIN_SLACK_PX = 1e-9  # tol: algorithm, margins are exact integers of native pixels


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
    variance, omit: ``correlated`` is True with a coupling. Aperture rates
    cannot carry a per-pixel flat or the weights ``K^T w``, so a detector with
    either refuses them.

    The pixel response of ``optixstuff.AbstractDetector.pixel_response`` is not
    used; this class owns the response and refuses one there.

    Attributes:
        law: The scores are Gaussian with the model's first two moments.
        response: Pixel box and diffusion applied by ``collect``, or None for an
            ideal pixel (exact area overlap).
        pixel_pitch_um: Static physical pixel pitch ``(x, y)`` in micrometres,
            required with a response; it sets the diffusion width per axis.
        max_diffusion_sigma_um: Static upper bound on the fitted diffusion
            width, in micrometres. It sizes ``margin_px`` so the margin is
            static under ``jit`` and ``grad``; a width above it raises at the
            next ``native_rate``. Defaults to the width of a concrete response.
        ipc: Inter-pixel coupling, or None.
        flat: Positive per-pixel gain map on the native grid, mean one over
            ``flat_support``, or None for a unit flat.
        flat_support: Boolean mask the flat is normalized over; the pixels with
            no calibrated response lie outside it.
        gain_e_per_dn: Electrons per data count, a positive scalar leaf. It lives
            with the detector so it survives a zero-point swap.
        readout_mode: Static label of the readout configuration the gain was
            measured for; stamped on the zero point beside the gain.
        readout: Law of the integrated charge and read noise.
    """

    law: ClassVar[Literal["moment_matched"]] = "moment_matched"
    response: ChargeResponse | None
    pixel_pitch_um: tuple[float, float] | None = eqx.field(static=True)
    max_diffusion_sigma_um: float | None = eqx.field(static=True)
    ipc: InterpixelCapacitance | None
    flat: Array | None
    flat_support: Array | None
    gain_e_per_dn: Array
    readout_mode: str = eqx.field(static=True)
    readout: AbstractReadout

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
        max_diffusion_sigma_um: float | None = None,
        ipc: InterpixelCapacitance | None = None,
        flat: ArrayLike | None = None,
        flat_support: ArrayLike | None = None,
        gain_e_per_dn: ArrayLike = 1.0,
        readout_mode: str = "",
        readout: AbstractReadout | None = None,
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
            max_diffusion_sigma_um: Upper bound on the diffusion width in
                micrometres; defaults to the width of a concrete ``response``.
            ipc: Inter-pixel coupling, or None.
            flat: Positive flat map ``(ny, nx)``, or None.
            flat_support: Boolean mask ``(ny, nx)`` the flat averages to one
                over; defaults to every pixel.
            gain_e_per_dn: Electrons per data count.
            readout_mode: Label of the readout configuration of the gain.
            readout: Readout law; defaults to ``CoaddedReadout``.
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
        if response is None or max_diffusion_sigma_um is not None:
            bound = max_diffusion_sigma_um
        elif is_concrete(response.diffusion_sigma_um):
            bound = float(response.diffusion_sigma_um)
        else:
            raise ValueError(
                "a traced response needs max_diffusion_sigma_um: the margin is "
                "static and cannot be read from a traced width"
            )
        self.max_diffusion_sigma_um = None if bound is None else float(bound)
        self.ipc = ipc
        self.flat = None if flat is None else as_float_leaf(flat)
        if flat is None:
            self.flat_support = None
        elif flat_support is None:
            self.flat_support = as_leaf(jnp.ones(jnp.shape(flat), dtype=bool))
        else:
            self.flat_support = as_leaf(jnp.asarray(flat_support, dtype=bool))
        self.gain_e_per_dn = as_float_leaf(gain_e_per_dn)
        self.readout_mode = readout_mode
        self.readout = CoaddedReadout() if readout is None else readout

    def __check_init__(self):
        """Validate the response, flat, gain and the unused optixstuff response.

        Raises:
            ValueError: If a field is out of range or inconsistent.
        """
        if self.pixel_response is not None:
            raise ValueError(
                "IntegratingDetector owns the pixel response: leave "
                "AbstractDetector.pixel_response empty and pass response="
            )
        if self.response is not None:
            pitch = self.pixel_pitch_um
            if pitch is None or len(pitch) != 2:
                raise ValueError("a pixel response needs pixel_pitch_um as (x, y)")
            if not all(math.isfinite(p) and p > 0 for p in pitch):
                raise ValueError("pixel_pitch_um must be finite and positive")
            if self.max_diffusion_sigma_um is None or not (
                math.isfinite(self.max_diffusion_sigma_um)
                and self.max_diffusion_sigma_um >= 0
            ):
                raise ValueError(
                    "max_diffusion_sigma_um must be finite and non-negative"
                )
            if is_concrete(self.response.diffusion_sigma_um) and (
                float(self.response.diffusion_sigma_um) > self.max_diffusion_sigma_um
            ):
                raise ValueError(
                    "diffusion_sigma_um exceeds max_diffusion_sigma_um, which sizes "
                    "the margin"
                )
        elif self.max_diffusion_sigma_um is not None:
            raise ValueError("max_diffusion_sigma_um needs a response")
        if self.gain_e_per_dn.shape != ():
            raise ValueError(
                "gain_e_per_dn must be a scalar: per-amplifier gain is refused "
                "until the zero point has a spatial conversion"
            )
        require_range("gain_e_per_dn", self.gain_e_per_dn, 0.0, open_low=True)
        self.readout.check_detector(
            cic=self.clock_induced_charge_e_per_pixel_frame,
            excess=self.excess_noise_factor_sq,
        )
        if self.flat is not None:
            if self.flat.ndim != 2 or self.flat_support.shape != self.flat.shape:
                raise ValueError("flat and flat_support must be (ny, nx) arrays")
            if is_concrete(self.flat):
                flat = np.asarray(self.flat)
                support = np.asarray(self.flat_support)
                if not np.all(np.isfinite(flat) & (flat > 0)):
                    raise ValueError("flat must be finite and positive")
                if not support.any() or not math.isclose(
                    flat[support].mean(), 1.0, rel_tol=1e-6, abs_tol=0.0
                ):
                    raise ValueError("flat must average to one over flat_support")

    @property
    @override
    def correlated(self) -> bool:  # ty: ignore[invalid-method-override]
        """Whether coupling correlates the pixels of a draw."""
        return self.ipc is not None

    @override
    def collect(self, image: Image, grid: PixelGrid) -> Image:
        """Integrate the optical field over the pixels of ``grid``.

        With a response this is ``sample_pixels``: the unit-DC multiplier on the
        density of a band-limited fine image, point sampling at the native pixel
        centres and the native pixel area. Without one, the exact area overlap of
        the optixstuff default. The flat and the coupling are not applied here.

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

        The diffusion margin from ``max_diffusion_sigma_um`` plus the reach of
        the coupling kernel (one pixel for a 3 by 3 kernel), so that coupling at
        the crop edge sees the charge its outside neighbours hold.

        Returns:
            Native pixels on every side of the crop.
        """
        diffusion = (
            0
            if self.response is None
            else diffusion_margin_px(self.max_diffusion_sigma_um, self.pixel_pitch_um)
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
        crop_origin: tuple[int, int],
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
            crop_origin: Static ``(row, column)`` of the crop's first pixel on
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
        row, column = (int(v) for v in crop_origin)
        (ny, nx), (dy, dx) = shape, self.shape
        if margin < 0 or row < 0 or column < 0 or row + ny > dy or column + nx > dx:
            raise ValueError(
                f"the crop of shape {tuple(shape)} at {(row, column)} with margin "
                f"{margin} is not inside the {self.shape} detector"
            )
        base = (
            jnp.ones(self.shape, dtype=dtype or float_dtype())
            if self.flat is None
            else self.flat
        )
        padded = jnp.pad(base, margin)
        return padded[row : row + ny + 2 * margin, column : column + nx + 2 * margin]

    def _require_margin(self, image: Image, grid: PixelGrid) -> None:
        """Refuse a fine image that holds less real field than ``margin_px``."""
        need = self.margin_px()
        if need == 0:
            return
        fine = image.grid
        (qx, qy), (x0, y0), (px, py) = refinement(fine, grid)
        have = []
        for q, first, n_fine, n in (
            (qx, x0 + px, fine.shape[1], grid.shape[1]),
            (qy, y0 + py, fine.shape[0], grid.shape[0]),
        ):
            last = first + q * (n - 1)
            have += [(first + 0.5) / q - 0.5, (n_fine - 1 - last + 0.5) / q - 0.5]
        if min(have) < need - MARGIN_SLACK_PX:
            raise ValueError(
                f"the fine image carries {min(have):.3g} native pixels of field "
                f"beyond the crop but the detector needs margin_px()={need}: build "
                "it on grid.refined(q, margin_px())"
            )

    @override
    def native_rate(
        self, image: Image, grid: PixelGrid, *, crop_origin: tuple[int, int] = (0, 0)
    ) -> Image:
        """Return ``K * (flat * collect(image))`` on the crop, edges included.

        The fine image is collected onto the crop padded by the coupling reach,
        the flat window (zero off the detector) multiplies it, the coupling mixes
        it once, and the crop is cut out: a crop-edge pixel holds the charge its
        outside neighbours couple in, as in a full-frame computation. A diffusion
        width above ``max_diffusion_sigma_um`` raises, also under ``jit``.

        Args:
            image: Fine rate image on ``grid.refined(q, margin_px())`` with
                ``reconstruction="band_limited"`` and a declared cutoff when the
                detector has a response; electron/s.
            grid: Native target grid, the crop of the exposure.
            crop_origin: Static ``(row, column)`` of the crop's first pixel on
                the detector, where the flat is read.

        Returns:
            Integral image of the charge rate on exactly ``grid``.

        Raises:
            ValueError: If the image holds less field than ``margin_px()``, or
                the crop is not inside the detector.
        """
        self._require_margin(image, grid)
        reach = self._ipc_reach()
        padded = grid.padded(reach)
        if self.response is None:
            collected = super().collect(image, padded)
        else:
            sigma = eqx.error_if(
                self.response.diffusion_sigma_um,
                self.response.diffusion_sigma_um > self.max_diffusion_sigma_um,
                "diffusion_sigma_um exceeds max_diffusion_sigma_um: the margin "
                "is too small for this width",
            )
            response = eqx.tree_at(lambda r: r.diffusion_sigma_um, self.response, sigma)
            collected = sample_pixels(image, padded, response, self.pixel_pitch_um)
        data = collected.data
        if self.flat is not None or reach:
            window = self.flat_window(crop_origin, grid.shape, reach, dtype=data.dtype)
            data = data * window.astype(data.dtype)
        data = self._couple_checked(data)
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

    def _couple_checked(self, data: Array) -> Array:
        """Couple charge once, which needs a two-dimensional native layout."""
        if self.ipc is None:
            return data
        if data.ndim < 2:
            raise ValueError("inter-pixel coupling needs per-pixel rates")
        return self.ipc.couple(data)

    @override
    def charge_rate(self, image: Image) -> Image:
        """Return ``K * (flat * rate)`` for a collected mean rate.

        Args:
            image: Collected integral image on the native grid, electron/s.

        Returns:
            Integral image of the charge rate on the same grid.

        Raises:
            ValueError: If the image is not an integral or the flat does not match.
        """
        if image.measure.kind != "integral":
            raise ValueError("charge_rate acts on a collected integral image")
        return replace(image, data=self._couple_checked(self._flat(image.data)))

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
        )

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
            rates: Collected per-pixel rates in electron/s, before flat and coupling.
            plan: Frame time and count per band.
            offset: Electronic pedestal added to the mean in electrons.
            variance: Reserved; this detector's model supplies its variance.
            sum_bands: Whether to sum over the band axis.

        Returns:
            Mean and variance, each ``(W, *spatial)``.

        Raises:
            ValueError: If aperture rates are given to a detector with a flat or
                a coupling, or a delivered variance is passed.
        """
        if rates.n_pix is not None or rates.variance is not None:
            if not self.readout.aperture_reducible:
                raise ValueError(
                    f"aperture rates follow the co-added frame law, which "
                    f"{type(self.readout).__name__} does not: give per-pixel rates"
                )
            if self.flat is not None or self.ipc is not None:
                raise ValueError(
                    "aperture rates cannot carry a per-pixel flat or the coupling "
                    "weights K^T w: give per-pixel rates"
                )
            return super().mean_and_variance(
                rates, plan, offset=offset, variance=variance, sum_bands=sum_bands
            )
        require_concrete_offset(self, offset)
        if variance is not None:
            raise ValueError("variance is supplied by this detector's model")
        charge, shot = self.readout.charge_moments(
            self._photocharge(rates), plan, **self._noise()
        )
        mean = self._couple_checked(charge)
        shot = self._couple_checked_variance(shot)
        var = shot + self.readout.read_variance(plan, shot, self.read_noise_e_rms)
        if offset is not None:
            mean = offset_mean(mean, offset)
            var = jnp.broadcast_to(align_band(var, mean.ndim), mean.shape)
        if sum_bands:
            return jnp.sum(mean, axis=0), jnp.sum(var, axis=0)
        return mean, var

    def _couple_checked_variance(self, variance: Array) -> Array:
        if self.ipc is None:
            return variance
        return self.ipc.couple_variance(variance)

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
        charge = self.readout.draw_charge(
            key_charge, self._photocharge(rates), plan, **self._noise()
        )
        coupled = self._couple_checked(charge)
        read = self.readout.draw_read(key_read, plan, coupled, self.read_noise_e_rms)
        return offset_mean(coupled + read, offset)

    @override
    def electrons_to_dn(self, electrons: ArrayLike) -> Array:
        """Divide integrated electrons by the gain.

        Acts on integrated counts. A variance converts by the square of the
        gain; a rate through ``ZeroPoint.to_data``.

        Args:
            electrons: Integrated electrons.

        Returns:
            Integrated data counts.
        """
        return jnp.asarray(electrons) / self.gain_e_per_dn

    @override
    def dn_to_electrons(self, counts: ArrayLike) -> Array:
        """Multiply integrated data counts by the gain.

        Args:
            counts: Integrated data counts.

        Returns:
            Integrated electrons.
        """
        return jnp.asarray(counts) * self.gain_e_per_dn

    @override
    def check_zero_point(self, zero_point: ZeroPoint) -> None:
        """Refuse a zero point stamped with another gain or readout mode.

        Args:
            zero_point: Calibration to pair with this detector.

        Raises:
            StampMismatchError: If the stamped gain or readout differs.
            ValueError: If the zero point stamps no gain.
        """
        zero_point.require_gain(self.gain_e_per_dn, self.readout_mode)
