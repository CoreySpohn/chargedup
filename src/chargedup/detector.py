"""The pixels of an integrating detector: geometry, response and electronics."""

import math

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from hwoutils.leaves import as_float_leaf, is_concrete, require_range
from hwoutils.precision import float_dtype
from jax.typing import ArrayLike
from jaxtyping import Array
from optixstuff import PixelGrid, SpectralResponse

from chargedup.coupling import InterpixelCapacitance
from chargedup.readout import AbstractReadout, CoaddedReadout
from chargedup.response import ChargeResponse, diffusion_margin_px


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


class DetectorHardware(eqx.Module):
    """The hardware of one detector that integrates charge.

    It holds the numbers and computes nothing about a frame:
    ``chargedup.integration.IntegratingDetector`` and
    ``chargedup.counting.CountingDetector`` read a frame from it.

    Attributes:
        pixel_scale_arcsec: Detector pixel size in arcsec.
        shape: Detector pixel shape (ny, nx).
        survival_fraction: Fraction of photons surviving the detector window.
        dark_current_e_per_pixel_s: Dark current in electrons per pixel per second.
        clock_induced_charge_e_per_pixel_frame: Spurious electrons per pixel per frame.
        read_noise_e_rms: Read noise in electrons rms per pixel per frame. For
            ``IntegratingDetector`` these are collected electrons, and for
            ``CountingDetector`` output electrons of the register.
        excess_noise_factor_sq: Gain variance multiplier, at least one.
            ``CountingDetector`` and ``RampReadout`` require one.
        read_time_s: Seconds spent reading a frame. Only
            ``CountingDetector.best_frame_time_s`` uses it. The dark charge takes the
            live time of the plan, and the caller schedules the reads.
        overlaps_read: Whether collection continues during the read. Only
            ``CountingDetector.best_frame_time_s`` uses it.
        response: Pixel box and diffusion, or None for an ideal pixel.
        pixel_pitch_um: Static physical pixel pitch ``(x, y)`` in micrometres,
            required with a response; it sets the diffusion width per axis.
        ipc: Inter-pixel coupling, or None.
        flat: Positive per-pixel gain map on the native grid, mean one over the
            construction-time ``flat_support``, or None for a unit flat.
        gain_e_per_dn: Electrons per data count, a positive scalar leaf. The
            detectors here report electrons and do not apply it.
        readout: Law of the integrated charge and read noise.
        full_well_e: Electrons that a pixel holds from one reset to the next, a scalar
            or a map, or None for a pixel that never fills up. The status of a fuller
            pixel, and of those it is coupled to, is ``SATURATED``.
    """

    pixel_scale_arcsec: float = eqx.field(static=True)
    shape: tuple[int, int] = eqx.field(static=True)
    survival_fraction: Array
    dark_current_e_per_pixel_s: Array
    clock_induced_charge_e_per_pixel_frame: Array
    read_noise_e_rms: Array
    excess_noise_factor_sq: Array
    read_time_s: Array
    overlaps_read: bool = eqx.field(static=True)
    response: ChargeResponse | None
    pixel_pitch_um: tuple[float, float] | None = eqx.field(static=True)
    ipc: InterpixelCapacitance | None
    flat: Array | None
    gain_e_per_dn: Array
    readout: AbstractReadout
    full_well_e: Array | None
    _qe: Array | None
    _qe_curve: SpectralResponse | None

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
        response: ChargeResponse | None = None,
        pixel_pitch_um: tuple[float, float] | None = None,
        ipc: InterpixelCapacitance | None = None,
        flat: ArrayLike | None = None,
        flat_support: ArrayLike | None = None,
        gain_e_per_dn: ArrayLike = 1.0,
        readout: AbstractReadout | None = None,
        full_well_e: ArrayLike | None = None,
    ):
        """Create the detector.

        Args:
            pixel_scale_arcsec: Detector pixel size in arcsec.
            shape: Detector pixel shape (ny, nx).
            qe: Constant quantum efficiency in [0, 1]; None gives unit QE.
            qe_curve: Measured QE as (wavelengths in nm, efficiencies), overriding
                ``qe``. It is linear between them and zero outside.
            survival_fraction: Fraction of photons surviving the window.
            dark_current_e_per_pixel_s: Dark current, electron per pixel per second.
            clock_induced_charge_e_per_pixel_frame: CIC, electron per pixel per frame.
            read_noise_e_rms: Read noise, electron rms per pixel per frame: collected
                electrons for ``IntegratingDetector``, output electrons of the register
                for ``CountingDetector``.
            excess_noise_factor_sq: Variance multiplier F2 of the gain: 1 without one,
                and 2 for an ideal register that multiplies electrons, read by
                ``IntegratingDetector`` with the read noise in collected electrons.
                ``CountingDetector`` and ``RampReadout`` require 1.
            read_time_s: Seconds spent reading a frame.
            overlaps_read: Whether collection continues during the read.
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
        self.pixel_scale_arcsec = float(pixel_scale_arcsec)
        self.shape = shape
        self.survival_fraction = as_float_leaf(survival_fraction)
        self.dark_current_e_per_pixel_s = as_float_leaf(dark_current_e_per_pixel_s)
        self.clock_induced_charge_e_per_pixel_frame = as_float_leaf(
            clock_induced_charge_e_per_pixel_frame
        )
        self.read_noise_e_rms = as_float_leaf(read_noise_e_rms)
        self.excess_noise_factor_sq = as_float_leaf(excess_noise_factor_sq)
        self.read_time_s = as_float_leaf(read_time_s)
        self.overlaps_read = overlaps_read
        self._qe = None if qe is None else as_float_leaf(qe)
        self._qe_curve = (
            None if qe_curve is None else SpectralResponse(*qe_curve, "qe", "zero")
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
        """Validate the geometry, the noise, the response, the gain and the readout.

        Raises:
            ValueError: If a field is out of range or inconsistent.
        """
        if not math.isfinite(self.pixel_scale_arcsec) or self.pixel_scale_arcsec <= 0:
            raise ValueError("pixel_scale_arcsec must be finite and positive")
        require_range("survival_fraction", self.survival_fraction, 0.0, 1.0)
        for name in (
            "dark_current_e_per_pixel_s",
            "clock_induced_charge_e_per_pixel_frame",
            "read_noise_e_rms",
            "read_time_s",
        ):
            require_range(name, getattr(self, name), 0.0)
        require_range("excess_noise_factor_sq", self.excess_noise_factor_sq, 1.0)
        if self._qe is not None:
            require_range("QE", self._qe, 0.0, 1.0)
            if self._qe.ndim != 0:
                raise ValueError("constant QE must be scalar")
        if self.response is not None:
            pitch = self.pixel_pitch_um
            if pitch is None or len(pitch) != 2:
                raise ValueError("a pixel response needs pixel_pitch_um as (x, y)")
            if not all(math.isfinite(p) and p > 0 for p in pitch):
                raise ValueError("pixel_pitch_um must be finite and positive")
        if self.gain_e_per_dn.shape != ():
            raise ValueError(
                "gain_e_per_dn must be a scalar"
            )
        require_range("gain_e_per_dn", self.gain_e_per_dn, 0.0, open_low=True)
        if self.full_well_e is not None:
            require_range("full_well_e", self.full_well_e, 0.0, open_low=True)
        self.readout.check_detector(
            cic=self.clock_induced_charge_e_per_pixel_frame,
            excess=self.excess_noise_factor_sq,
        )

    @property
    def grid(self) -> PixelGrid:
        """Centered detector pixel grid in arcsec, without a sky orientation."""
        return PixelGrid.regular(self.shape, self.pixel_scale_arcsec, "arcsec")

    def quantum_efficiency(self, wavelength_nm: ArrayLike) -> Array:
        """Return constant or linearly interpolated QE at every input wavelength.

        Args:
            wavelength_nm: Wavelengths in nm.

        Returns:
            Quantum efficiency in [0, 1], shaped like ``wavelength_nm``.
        """
        if self._qe_curve is None:
            qe = 1.0 if self._qe is None else self._qe
            return jnp.broadcast_to(qe, jnp.asarray(wavelength_nm).shape)
        return self._qe_curve(wavelength_nm)

    def spectral_breaks_nm(self) -> np.ndarray:
        """Wavelengths where the QE has a kink or a jump, in nm.

        Returns:
            The tabulated QE wavelengths, or an empty array for a constant QE.
        """
        if self._qe_curve is None:
            return np.empty(0)
        return self._qe_curve.spectral_breaks_nm()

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
