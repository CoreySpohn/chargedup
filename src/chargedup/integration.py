"""From sampled light to electrons in a coadd.

Apply quantum yield at the wavelength nodes and integrate over wavelength
and time before reading the charge. All moments here are in electrons or
electrons squared. Conversion to data counts divides the mean by the gain
in electrons per count and the variance by its square.
"""

import math
from abc import abstractmethod
from operator import index
from typing import override

import equinox as eqx
import jax
import jax.numpy as jnp
from hwoutils.leaves import as_float_leaf
from hwoutils.precision import require_float64
from hwoutils.status import is_unknown
from jax import Array
from optixstuff import FramePlan, Measure, PixelGrid
from optixstuff import Image as SampledImage
from optixstuff.light import Image
from priorities import GridNoise

from chargedup.detector import IntegratingDetector as Hardware
from chargedup.readout import CoaddedReadout
from chargedup.response import ChargeResponse, sample_pixels

INCOMPLETE_DENSITY = 1 << 17
"""Some light is missing from the density used for Fourier interpolation."""


class AbstractDetector(eqx.Module):
    """A detector on a native pixel grid in arcsec."""

    grid: eqx.AbstractVar[PixelGrid]
    margin_px: eqx.AbstractVar[int]

    @abstractmethod
    def cells(self) -> PixelGrid:
        """Return the light sampling grid, including the static margin."""

    @abstractmethod
    def quantum_yield(self, nodes_nm: Array) -> Array:
        """Return electrons per photon at each wavelength, including survival."""

    @abstractmethod
    def gather(self, light: Image) -> Image:
        """Collect a density per arcsec squared into totals per native pixel."""

    @abstractmethod
    def read_out(self, charge: Array, plan: FramePlan) -> Array:
        """Return mean recorded electrons from total photocharge (ny, nx)."""

    @abstractmethod
    def noise(self, charge: Array, plan: FramePlan) -> GridNoise:
        """Return noise for one read. Map over exposures for a set of frames."""

    @abstractmethod
    def pull_back(self, weights: Array) -> tuple[Array, Array, Array]:
        """Return mean and variance weights on light, charge and read."""


class IntegratingDetector(AbstractDetector):
    """Integrating hardware with a fixed number of samples per pixel side.

    The native grid covers the whole active array. Coupling loses charge
    outside it. To model a crop, read the full detector and crop afterward.
    A bad read belongs in the data status. A hot pixel can also contaminate
    its neighbors through coupling. The data owner must mark those reads too.

    The detector adds the scalar or recorded pixel map offset_e once after
    coupling. The caller accounts for read_time_s and overlaps_read when
    scheduling frames and applies gain_e_per_dn when converting to counts.
    """

    hardware: Hardware
    oversample: int = eqx.field(default=1, static=True, converter=index)

    offset_e: Array = eqx.field(default=0.0, converter=as_float_leaf, kw_only=True)

    def __check_init__(self):
        """Reject hardware settings that would be ignored or misaligned."""
        h = self.hardware
        require_float64("integrating detector", h, self.offset_e)
        if self.offset_e.shape not in ((), self.grid.shape):
            raise ValueError("expected a scalar or recorded offset map")
        if type(h.readout) is not CoaddedReadout:
            raise ValueError("only CoaddedReadout is supported")
        if h.survival_fraction.ndim:
            raise ValueError("one detector needs a scalar survival fraction")
        if h.registration_mas is not None:
            raise ValueError("apply registration as a pose when sampling the light")
        if self.oversample < 1:
            raise ValueError("oversample must be positive")
        if h.flat is not None and h.flat.shape != h.shape:
            raise ValueError("flat must match the native grid")
        for value in (
            h.dark_current_e_per_pixel_s,
            h.clock_induced_charge_e_per_pixel_frame,
            h.read_noise_e_rms,
            h.excess_noise_factor_sq,
        ):
            if value.shape not in ((), h.shape):
                raise ValueError("noise parameters must be scalar or native maps")

    @property
    def grid(self) -> PixelGrid:
        """Native detector pixels."""
        return self.hardware.grid

    @property
    def margin_px(self) -> int:
        """Five diffusion widths rounded up, plus the coupling kernel radius."""
        return self.hardware.margin_px()

    @override
    def cells(self) -> PixelGrid:
        return self.grid.refined(self.oversample, self.margin_px)

    @override
    def quantum_yield(self, nodes_nm: Array) -> Array:
        h = self.hardware
        return h.survival_fraction * h.quantum_efficiency(nodes_nm)

    def _integrate(self, data, axes, cutoff_per_sample):
        """The linear part shared by collection and its transpose."""
        h = self.hardware
        samples = SampledImage(
            data,
            self.cells(),
            axes,
            Measure.density("grid"),
            "electron",
            "band_limited",
            cutoff_cycles_per_sample=(cutoff_per_sample,) * 2,
        )
        # A bare box is the zero-width limit, independent of physical pitch.
        response, pitch = h.response, h.pixel_pitch_um
        if response is None:
            response, pitch = ChargeResponse(0.0, max_sigma_um=0.0), (1.0, 1.0)
        return h._flat(sample_pixels(samples, self.grid, response, pitch).data)

    @override
    def gather(self, light: Image) -> Image:
        """Integrate the periodic band-limited density, then apply the flat.

        The returned status already covers the recorded pixel, including
        coupling. Combine it over components before scoring. Bits spread by
        physical reach, including fitted taps. A finite sample must contain
        the light that is known, even if another contribution is unknown.
        Replace nonfinite samples with zero before the transform. Fourier
        interpolation has global support, so any unknown sample also marks
        the entire plane INCOMPLETE_DENSITY (left out). Only a complete
        band-limited plane has the exact integral guarantee.
        """
        if light.grid != self.cells():
            raise ValueError("light must be sampled on detector.cells()")
        if light.measure != "density" or light.cutoff is None:
            raise ValueError("expected a density with a declared cutoff")
        if light.data.ndim > len(light.axes) + 2:
            return jax.vmap(self.gather)(light)
        q = self.oversample
        cutoff = light.cutoff * light.grid.basis[0][0]
        values = jnp.where(jnp.isfinite(light.data), light.data, 0.0)
        charge = self._integrate(values, light.axes, cutoff)
        leading = (1,) * len(light.axes)
        width = q * (2 * self.margin_px + 1)
        status = jax.lax.reduce_window(
            light.status,
            jnp.int32(0),
            jax.lax.bitwise_or,
            (*leading, width, width),
            (*leading, q, q),
            "VALID",
        )
        missing = jnp.any(is_unknown(light.status), axis=(-2, -1), keepdims=True)
        status = status | jnp.where(missing, jnp.int32(INCOMPLETE_DENSITY), 0)
        return Image(charge, status, self.grid, light.axes, "total")

    @staticmethod
    def _check_plan(plan: FramePlan):
        if plan.frame_time_s.ndim or plan.n_frames.ndim:
            raise ValueError("one exposure needs scalar frame time and count")
        require_float64("frame plan", plan)

    def dark_charge(self, plan: FramePlan) -> Array:
        """Dark and clock-induced electrons per charge pixel before coupling."""
        h = self.hardware
        self._check_plan(plan)
        dark = (
            h.dark_current_e_per_pixel_s * plan.live_time_s
            + h.clock_induced_charge_e_per_pixel_frame * plan.n_frames
        )
        return jnp.broadcast_to(dark, self.grid.shape)

    def read_variance(self, plan: FramePlan) -> Array:
        """Independent read variance in electrons squared per recorded pixel."""
        h = self.hardware
        self._check_plan(plan)
        read = jnp.broadcast_to(h.read_noise_e_rms, self.grid.shape)
        return h.readout.read_variance(plan, read, read)

    @override
    def read_out(self, charge: Array, plan: FramePlan) -> Array:
        require_float64("photocharge", charge)
        if charge.shape != self.grid.shape:
            raise ValueError("expected charge on the detector grid")
        total = charge + self.dark_charge(plan)
        ipc = self.hardware.ipc
        return (total if ipc is None else ipc.couple(total)) + self.offset_e

    @override
    def noise(self, charge: Array, plan: FramePlan) -> GridNoise:
        """Keep signed trial means but give negative photocharge no shot noise.

        The dark and read terms remain. A recorded pixel with zero total
        variance makes the Gaussian score invalid. In a faint dark hole,
        hold the noise at the last accepted fit while scoring trial means.
        Refresh it after accepting a step.
        """
        h = self.hardware
        if h.ipc is not None:
            raise ValueError("coupled charge requires a full covariance likelihood")
        require_float64("photocharge", charge)
        if charge.shape != self.grid.shape:
            raise ValueError("expected charge on the detector grid")
        photo = jnp.where(jnp.isfinite(charge) & (charge < 0), 0.0, charge)
        before = (photo + self.dark_charge(plan)) * h.excess_noise_factor_sq
        return GridNoise(before, self.read_variance(plan))

    @override
    def pull_back(self, weights: Array) -> tuple[Array, Array, Array]:
        """Pull one native aperture back to the independent noise sources.

        Each result has rows (mean, variance). Contract the light rows with
        the density, the charge rows with dark_charge(plan) and the read
        rows with offset_e and read_variance(plan), respectively.
        The first two variance rows include the excess noise factor squared.
        This linear variance calculation assumes nonnegative photocharge.
        """
        h = self.hardware
        if weights.shape != h.shape:
            raise ValueError("weights must match the native grid")
        w = as_float_leaf(weights)
        require_float64("aperture weights", w)
        u = w if h.ipc is None else jax.linear_transpose(h.ipc.couple, w)(w)[0]
        charge = jnp.stack((u, h.excess_noise_factor_sq * u**2))
        read = jnp.stack((w, w**2))
        # The operator is identical for every allowed cutoff. Its transpose
        # acts on the entire strictly sub-Nyquist space.
        shape = jax.ShapeDtypeStruct((2, *self.cells().shape), w.dtype)

        def integrate(x):
            return self._integrate(x, ("moment",), math.nextafter(0.5, 0.0))

        (light,) = jax.linear_transpose(integrate, shape)(charge)
        return light, charge, read
