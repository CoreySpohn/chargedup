"""From sampled light to electrons in a coadd.

The caller applies the quantum yield at the wavelength nodes and integrates
over wavelength and time before the detector reads the charge. All moments here
are in electrons or electrons squared. Conversion to data counts divides the
mean by the gain in electrons per count and the variance by its square.
"""

import math
from abc import abstractmethod
from dataclasses import replace
from functools import partial
from operator import index
from typing import ClassVar, override

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.leaves import as_float_leaf
from hwoutils.precision import like, require_float64
from hwoutils.random import poisson
from hwoutils.status import (
    INVALID_SETTING,
    NO_SLOPE,
    NONFINITE,
    PIXEL_UNKNOWN,
    SATURATED,
    as_status,
    is_unknown,
    nonfinite_status,
)
from jax import Array
from jax.typing import ArrayLike
from optixstuff import FramePlan, Measure, PixelGrid
from optixstuff import Image as SampledImage
from optixstuff.light import Image
from priorities import AbstractLaw, Gaussian, GridNoise, SetLaw

from chargedup.detector import DetectorHardware
from chargedup.readout import CoaddedReadout, FlaggedPlan, RampReadout
from chargedup.response import ChargeResponse, sample_pixels

_GUARD_PX = 6
# With one sample per pixel light can hold nearly the finest wave of the samples. Over
# fewer of them than this the end of bright light still rings in pixels far from it.
_FADE_AT_ONE = 20


def _binomial(n: int) -> np.ndarray:
    """Return n + 1 weights, whose sum is a smooth step without the finest wave."""
    return np.array([math.comb(n, i) / 2**n for i in range(n + 1)])


def _fade_beside(ended: Array, n: int, dtype) -> Array:
    """Return one, and beside a sample without light a smooth fall to zero over n."""
    lost, ones = ended.astype(dtype), (1,) * ended.ndim
    for axis in (ended.ndim - 2, ended.ndim - 1):
        width = tuple(n + 1 if i == axis else 1 for i in range(ended.ndim))
        sides = [(n, n) if i == axis else (0, 0) for i in range(ended.ndim)]
        lost = jax.lax.reduce_window(lost, 0.0, jax.lax.max, width, ones, sides)
    for axis in (-2, -1):
        size = lost.shape[axis] - n
        lost = sum(
            share * jax.lax.slice_in_dim(lost, i, i + size, axis=axis)
            for i, share in enumerate(_binomial(n).tolist())
        )
    return 1 - lost


class AbstractDetector(eqx.Module):
    """A detector on a native pixel grid in arcsec.

    Attributes:
        grid: The recorded pixels.
        charge_grid: The pixels whose charge ``gather`` returns. It is ``grid``, with a
            margin on all sides where neighbors outside it are coupled to a record.
        margin_px: How far charge and coupling reach, in pixels.
        gaussian_reads: Whether ``read_out`` and ``noise`` are the whole law of a read.
            If so, reads that share unknowns belong in one ``priorities.SetLaw``, which
            integrates them out. If not, each read is scored by ``law``, and what they
            share has a value in the fit and a prior of its own.
    """

    grid: eqx.AbstractVar[PixelGrid]
    charge_grid: eqx.AbstractVar[PixelGrid]
    margin_px: eqx.AbstractVar[int]
    gaussian_reads: eqx.AbstractClassVar[bool]

    @abstractmethod
    def cells(self) -> PixelGrid:
        """Return the light sampling grid, including the static margin."""

    @abstractmethod
    def quantum_yield(self, wavelength_nm: Array) -> Array:
        """Return electrons per photon at each wavelength, including survival."""

    @abstractmethod
    def spectral_breaks_nm(self) -> np.ndarray:
        """Return the wavelengths in nm between which the quantum yield is a line.

        They are those of its table, and empty for a yield without color. Whoever
        integrates light over a band cannot see a kink that is not here.
        """

    @abstractmethod
    def gather(self, light: Image) -> Image:
        """Collect a density per arcsec squared into totals per native pixel."""

    @abstractmethod
    def read_out(self, charge: Array, plan: FramePlan) -> Array:
        """Return mean recorded electrons on grid from the full gathered charge."""

    def push_forward(self, added: Array, charge: Array, plan: FramePlan) -> Array:
        """Return what a little more charge adds to a record that holds some already.

        This is the tangent of ``read_out`` at ``charge``. ``pull_back`` takes the same
        tangent the other way, from a weighted sum of the record to the charge. Where
        the record is linear the charge does not matter. In a detector that counts
        photons an electron adds the less the fuller its pixel is: half of a count
        with 0.7 electrons in a frame, and nothing at the light at which each frame
        counts already.

        Args:
            added: Electrons that come on top, on the grid of ``gather``.
            charge: All the charge about which the record is a line, on the same grid.
            plan: Schedule of the read.

        Returns:
            What the record on ``grid`` gains, 0 where ``status`` at ``charge`` is
            unknown.
        """
        read = partial(self.read_out, plan=plan)
        return jax.jvp(read, (charge,), (added,))[1]

    @abstractmethod
    def response_per_electron(self, charge: Array, plan: FramePlan) -> Array:
        """Return what an electron adds to the whole record, by the pixel it falls on.

        It is that before the coupling moves a part of it to the neighbors. Light that a
        law couples itself, such as a pattern in ``priorities.SetLaw``, takes this.
        ``push_forward`` has the coupling in it, and what that loses at an edge.

        Args:
            charge: All the charge about which the record is a line, on ``charge_grid``.
            plan: Schedule of the read.

        Returns:
            Shares on ``charge_grid``, 0 where the array has no pixel.
        """

    @abstractmethod
    def noise(self, charge: Array, plan: FramePlan) -> GridNoise:
        """Return the independent variances of one read, for the law of a set of reads.

        Map over exposures for a set of frames.
        """

    @abstractmethod
    def variance(self, charge: Array, plan: FramePlan) -> Array:
        """Return the variance of each recorded pixel by itself, coupled or not.

        It is NaN where ``status`` is unknown. Coupled neighbors vary together, so the
        variance of a sum over them is not the sum of these: use ``pull_back``.
        """

    @abstractmethod
    def status(self, charge: Array, plan: FramePlan) -> Array:
        """Say why this detector cannot predict a recorded pixel, with 0 where it can.

        ``read_out`` and ``noise`` are NaN where a word is unknown. The words of the
        light are not included. A weighted sum is refused where a word is unknown and
        the weight is not zero, and ``pull_back`` then gives NaN.
        """

    @abstractmethod
    def law(self, charge: Array, plan: FramePlan, status: ArrayLike) -> AbstractLaw:
        """Return the law of one read at fixed unknowns.

        Its values have the shape ``(1, *grid.shape)``, an exposure axis first as in
        ``priorities.SetLaw``. It also has ``given(data, status)``, which leaves out bad
        pixels and returns a record with ``log_prob`` and ``status``.

        Args:
            charge: All the charge of the read, on the grid of ``gather``. Add the
                components first: a count of a sum is not the sum of the counts.
            plan: Schedule of the read.
            status: Status words of the light, integers that broadcast to grid.
        """

    @abstractmethod
    def draw(
        self,
        key: Array,
        charge: Array,
        plan: FramePlan,
        noise: GridNoise | None = None,
    ) -> Array:
        """Read a mean charge once, for a simulation.

        Args:
            key: PRNG key.
            charge: All the charge of the read, on the grid of ``gather``.
            plan: Schedule of the read.
            noise: The noise of this read if it is not the detector's own, with an axis
                of length one for the exposure. It is then drawn as normal.

        Returns:
            Recorded pixels on grid. A pixel whose ``status`` is unknown holds NaN.
        """

    @abstractmethod
    def dark_charge(self, plan: FramePlan) -> Array:
        """Return electrons per pixel that are not light, on the grid of gather."""

    @abstractmethod
    def read_terms(self, charge: Array, plan: FramePlan) -> Array:
        """Return the mean and variance, (2, *grid.shape), that charge does not carry.

        For a record that is not linear in the charge these are the values at zero
        charge of the tangents at the given charge. They are zero where ``status`` is
        unknown: ``pull_back`` refuses a sum that uses such a pixel.
        """

    @abstractmethod
    def pull_back(
        self, weights: Array, charge: Array, plan: FramePlan
    ) -> tuple[Array, Array, Array]:
        """Return weights on light, charge and read for one weighted sum of a record.

        Each result has rows (mean, variance). Contract the light rows with the
        density on cells(), the charge rows with dark_charge(plan) and the read rows
        with read_terms(charge, plan). The sum of the three is the mean and the
        variance of the weighted sum. It is exact at the given charge, and at every
        charge for a detector that is linear. A pixel of no weight cannot spoil it.
        """


def _axis(xy):
    """Return an optical axis as a pair of floats, or None."""
    if xy is None:
        return None
    pair = tuple(map(float, xy))
    if len(pair) != 2 or not all(map(math.isfinite, pair)):
        raise ValueError("axis_xy must be a finite column and row")
    return pair


def _basis(rows):
    """Return a pixel basis as nested tuples of floats, or None."""
    if rows is None:
        return None
    basis = np.asarray(rows, dtype=float)
    if basis.shape != (2, 2) or not np.isfinite(basis).all():
        raise ValueError("basis_arcsec must be a finite 2 by 2 matrix")
    if np.linalg.det(basis) == 0:
        raise ValueError("basis_arcsec must not be singular")
    return tuple(map(tuple, basis.tolist()))


class AbstractPixelArray(AbstractDetector):
    """The part that every array shares: which pixels, and how they collect light.

    By default grid covers the hardware array. For a window, set shape
    and the zero-based origin_yx of its first pixel in the array. The
    charge grid extends by the coupling radius on all sides of a window.
    Pixels outside the physical array hold zero charge. Hardware maps
    always cover the full array.

    A bad read belongs in the data status. A hot pixel can also contaminate
    its neighbors through coupling. The data owner must mark those reads too.

    The caller accounts for read_time_s and overlaps_read when scheduling frames.

    The optical axis, where a focal-plane mask and a star on it appear, is at
    ``axis_xy``. By default that is the geometric center of the array, (n - 1) / 2
    from the first pixel, also for even n. The pixels are square, of
    ``hardware.pixel_scale_arcsec``, unless ``basis_arcsec`` says otherwise.

    Attributes:
        hardware: Pixels, their response, and the electronics.
        oversample: Light samples per pixel side.
        origin_yx: First pixel of the window in the array.
        shape: Shape of the window, or None for the whole array.
        axis_xy: Optical axis as (column, row) from the first pixel of the array, not
            of the window, from zero. None is the middle of the array. This is where
            the array is, and a ``Pose`` is a move from there.
        basis_arcsec: Steps on the sky of one pixel, ``((a, b), (c, d))`` in arcsec,
            which maps steps in (column, row) to (x, y), so it holds unequal and
            oblique sides. None is the square of ``hardware.pixel_scale_arcsec``.
            That scale stays the nominal one for code that needs one number.
    """

    hardware: DetectorHardware
    oversample: int = eqx.field(default=1, static=True, converter=index)
    origin_yx: tuple[int, int] = eqx.field(
        default=(0, 0),
        static=True,
        kw_only=True,
        converter=lambda xy: tuple(map(index, xy)),
    )
    shape: tuple[int, int] | None = eqx.field(
        default=None,
        static=True,
        kw_only=True,
        converter=lambda shape: None if shape is None else tuple(map(index, shape)),
    )
    axis_xy: tuple[float, float] | None = eqx.field(
        default=None, static=True, kw_only=True, converter=_axis
    )
    basis_arcsec: tuple[tuple[float, float], tuple[float, float]] | None = eqx.field(
        default=None, static=True, kw_only=True, converter=_basis
    )

    def __check_init__(self):
        """Reject hardware settings that would be ignored or misaligned."""
        h = self.hardware
        require_float64("detector", h)
        row, col = self.origin_yx
        ny, nx = self.grid.shape
        if row < 0 or col < 0 or row + ny > h.shape[0] or col + nx > h.shape[1]:
            raise ValueError("window must lie inside the hardware array")
        if h.survival_fraction.ndim:
            raise ValueError("one detector needs a scalar survival fraction")
        if self.oversample < 1:
            raise ValueError("oversample must be positive")
        if h.flat is not None and h.flat.shape != h.shape:
            raise ValueError("flat must match the native grid")
        for value in (
            h.dark_current_e_per_pixel_s,
            h.clock_induced_charge_e_per_pixel_frame,
            h.read_noise_e_rms,
            h.excess_noise_factor_sq,
            h.full_well_e,
        ):
            if value is not None and value.shape not in ((), h.shape):
                raise ValueError(
                    "noise parameters and full_well_e must be scalar or native maps"
                )

    @property
    def array_grid(self) -> PixelGrid:
        """All pixels of the array, also those beside a window, around its own axis."""
        grid = self.hardware.grid
        if self.basis_arcsec is not None:
            grid = replace(grid, basis=self.basis_arcsec)
        if self.axis_xy is not None:
            grid = replace(grid, center_x=self.axis_xy[0], center_y=self.axis_xy[1])
        return grid

    @property
    def grid(self) -> PixelGrid:
        """Recorded pixels in the physical array's coordinate system."""
        grid = self.array_grid
        if self.shape is None:
            return grid
        row, col = self.origin_yx
        return replace(
            grid,
            shape=self.shape,
            center_x=grid.center_x - col,
            center_y=grid.center_y - row,
        )

    @property
    def _reach(self) -> int:
        return (
            0 if self.grid.shape == self.hardware.shape else self.hardware._ipc_reach()
        )

    @property
    def charge_grid(self) -> PixelGrid:
        """Native pixels that can feed the recorded grid before coupling."""
        return self.grid.padded(self._reach)

    def _window(self, value, margin):
        """Read a scalar or hardware map, assigning zero off the array."""
        if self.grid.shape == self.hardware.shape:
            return jnp.broadcast_to(value, self.hardware.shape)
        rows, cols, inside = self._pixels(margin)
        patch = value if value.ndim == 0 else value[rows, cols]
        return jnp.where(inside, patch, 0.0)

    def charge_weights(self, weights: Array, first: ArrayLike) -> Array:
        """Turn weights on recorded pixels into weights on the charge that feeds them.

        Args:
            weights: Weights on a patch of charge_grid, shape (h, w). Keep a rim of
                margin_px without weight, or the patch cuts off what leaks in.
            first: Row and column of its first pixel on charge_grid, integers.

        Returns:
            Weights on the charge of the same pixels, zero where the array has none.
        """
        ipc = self.hardware.ipc
        if ipc is not None:
            weights = jax.linear_transpose(ipc.couple, weights)(weights)[0]
        rows, columns = (
            jnp.arange(size) + start + origin - self._reach
            for size, start, origin in zip(
                weights.shape, first, self.origin_yx, strict=True
            )
        )
        ny, nx = self.hardware.shape
        inside = ((rows >= 0) & (rows < ny))[:, None]
        inside = inside & (columns >= 0) & (columns < nx)
        return jnp.where(inside, weights, 0.0)

    def _pixels(self, margin):
        """Rows and columns of the window in the array, and which are on it."""
        (y, x), (ny, nx) = self.origin_yx, self.grid.shape
        rows = jnp.arange(y - margin, y + ny + margin)[:, None]
        cols = jnp.arange(x - margin, x + nx + margin)
        height, width = self.hardware.shape
        inside = (rows >= 0) & (rows < height) & (cols >= 0) & (cols < width)
        return rows, cols, inside

    def _on_array(self, charge):
        """Set charge beyond the array to zero, whatever a caller has put there."""
        if not self._reach:
            return charge
        return jnp.where(self._pixels(self._reach)[2], charge, 0.0)

    @property
    def margin_px(self) -> int:
        """Five diffusion widths rounded up, plus the coupling kernel radius."""
        return self.hardware.margin_px()

    @override
    def cells(self) -> PixelGrid:
        """Sample real light through the physical margin and six guard pixels."""
        return self.grid.refined(self.oversample, self.margin_px + _GUARD_PX)

    @override
    def quantum_yield(self, wavelength_nm: Array) -> Array:
        h = self.hardware
        return h.survival_fraction * h.quantum_efficiency(wavelength_nm)

    @override
    def spectral_breaks_nm(self) -> np.ndarray:
        return self.hardware.spectral_breaks_nm()

    def _combine(self, words, radius):
        """Combine the words of all samples within some pixels of a charge pixel."""
        q, lead = self.oversample, words.shape[:-2]
        ny, nx = words.shape[-2:]
        words = words.reshape((*lead, ny // q, q, nx // q, q))
        words = jnp.bitwise_or.reduce(words, axis=(-3, -1))
        ones = (1,) * len(lead)
        border = _GUARD_PX + self.margin_px - self._reach - radius
        return jax.lax.reduce_window(
            words,
            jnp.int32(0),
            jax.lax.bitwise_or,
            (*ones, 2 * radius + 1, 2 * radius + 1),
            (*ones, 1, 1),
            ((0, 0),) * len(lead) + ((-border, -border),) * 2,
        )

    def _integrate(self, data, axes, cutoff_per_sample, ended=None):
        """The linear part shared by collection and its transpose.

        Light that ends rings through all pixels. So the samples fade smoothly to zero
        before the end of the array, and before those without data (``ended``, booleans
        with the shape of ``data``). The pixels whose own light that would touch are
        read from samples that fade in the outer guard alone, and only these see the
        ringing.
        """
        h = self.hardware
        cells = self.cells()
        guard = _GUARD_PX * self.oversample
        fade = _FADE_AT_ONE if self.oversample == 1 else guard

        def ends(n):
            """Fade n samples at each end of the array."""
            rows, columns = (np.ones(size) for size in cells.shape)
            # The step has a zero of high order at the Nyquist frequency.
            ramp = np.cumsum(_binomial(n))[:-1]
            for axis in (rows, rows[::-1], columns, columns[::-1]):
                axis[:n] *= ramp[: axis.size]
            return like(rows[:, None] * columns, data)

        # A bare box is the zero-width limit, independent of physical pitch.
        response, pitch = h.response, h.pixel_pitch_um
        if response is None:
            response, pitch = ChargeResponse(0.0, max_sigma_um=0.0), (1.0, 1.0)

        grid = self.charge_grid

        def collect(values, names):
            samples = SampledImage(
                values,
                cells,
                names,
                Measure.density("grid"),
                "electron",
                "band_limited",
                cutoff_cycles_per_sample=cutoff_per_sample,
            )
            return sample_pixels(samples, grid, response, pitch).data

        def through(window, needed=True):
            # Calibrate out the window's small response to uniform illumination.
            # This factor is independent of the incident field.
            unit = collect(window, axes if window.ndim > 2 else ()) / grid.pixel_area
            return collect(data * window, axes) / jnp.where(needed, unit, 1.0)

        window = ends(fade)
        if ended is not None:
            window = window * jax.lax.cond(
                jnp.any(ended),
                lambda: _fade_beside(ended, fade, data.dtype),
                lambda: jnp.ones(ended.shape, data.dtype),
            )
        # Charge diffuses into a pixel from as far as the margin without the coupling.
        faded = jnp.int32(window != 1)
        faded = self._combine(faded, self.margin_px - self._reach) != 0
        charge = through(window, ~faded)
        if ended is not None or fade > guard:
            charge = jax.lax.cond(
                jnp.any(faded),
                lambda: jnp.where(faded, through(ends(guard)), charge),
                lambda: charge,
            )
        if self.grid.shape == h.shape:
            return h._flat(charge)
        return charge * h.flat_window(
            self.origin_yx, self.grid.shape, self._reach, dtype=data.dtype
        )

    @override
    def gather(self, light: Image) -> Image:
        """Integrate a density onto charge_grid and apply the flat.

        A flat measured in even light includes diffusion. Apply it after
        diffusion and pixel integration. Absorber sensitivity variations
        before diffusion would require a different model.

        Fourier interpolation on a finite patch is approximate. For a
        separable sinc-squared spot at or half a pixel beyond the edge of
        a 32-pixel square, errors were below 2e-4, 2e-6 and 1e-6 of peak
        at 1, 2 and 3 samples per pixel (cutoffs 0.25, 0.5 and 1 cycle
        per pixel). These are examples, not bounds near Nyquist.

        **Marks.** Keep finite contributions even where another source is unknown.
        Nonfinite samples enter as zero. Status spreads by margin_px, as far as
        charge and coupling reach, and by one pixel more: the light inside a pixel
        is read between its samples, which takes in the ones beside it.
        Combine status over components and take the central grid.shape
        for the recorded frame. Coupling is already included in the reach.

        **Where light ends, only pixels near the end see it.** An image that covers a
        part of the array ends with a jump, which rings in an interpolation. So the
        samples fade out over the six pixels before one without data, or before the end
        of the array, and over 20 with one sample per pixel. A pixel that this does not
        reach sees nothing of the end. In the dark hole of a coronagraph whose data end
        40 pixels away, in light 2e6 times as bright, the error is below 3e-4 of the
        light of the hole. The jump would add 3, 0.01 and 0.1 times that light at 1, 2
        and 3 samples per pixel. Pixels nearer to the end keep all that is known, and
        see the ringing.

        **Beside bright light take two samples per pixel.** The interpolation has a
        faint tail, longer the closer the samples are to the coarsest that the light
        allows, so one width does not serve all light. For pixels of 0.45 lambda/D
        without diffusion, and nothing in place of the unknown light, the first pixel
        without a mark was off by 1.7, 8 and 24 percent (rms) of the light in a dark
        hole with 1, 11 and 130 times as much light around it. With oversample=2 it
        was off by 0.2, 0.6 and 2 percent.
        """
        if light.grid != self.cells():
            raise ValueError("light must be sampled on detector.cells()")
        if light.measure != "density" or light.cutoff is None:
            raise ValueError("expected a density with a declared cutoff")
        if light.data.ndim > len(light.axes) + 2:
            return jax.vmap(self.gather)(light)
        # A step along one pixel axis has the length of that column of the basis.
        sides = np.linalg.norm(light.grid.basis, axis=0)
        cutoff = tuple(float(light.cutoff * side) for side in sides)
        values = jnp.where(jnp.isfinite(light.data), light.data, 0.0)
        # Beside a source that nobody can place the light of the others goes on.
        ended = (light.status & (PIXEL_UNKNOWN | NONFINITE)) != 0
        charge = self._integrate(values, light.axes, cutoff, ended)
        # A sliding OR covers the physical reach and the samples beside a pixel.
        status = self._combine(light.status, self.margin_px + 1)
        return Image(charge, status, self.charge_grid, light.axes, "total")

    def _check_plan(self, plan: FramePlan):
        if plan.frame_time_s.ndim or plan.n_frames.ndim:
            raise ValueError("one exposure needs scalar frame time and count")
        if isinstance(plan, FlaggedPlan):
            readout = self.hardware.readout
            if type(readout) is not RampReadout or plan.kept.shape[1:] != (
                readout.n_groups - 1,
                *self.grid.shape,
            ):
                raise ValueError("flags need a ramp of their groups on the grid")
        require_float64("frame plan", plan)

    @override
    def dark_charge(self, plan: FramePlan) -> Array:
        """Dark and clock-induced electrons per charge pixel before coupling."""
        h = self.hardware
        self._check_plan(plan)
        dark = self._window(h.dark_current_e_per_pixel_s, self._reach)
        cic = self._window(h.clock_induced_charge_e_per_pixel_frame, self._reach)
        return dark * plan.live_time_s + cic * plan.n_frames

    def _check_charge(self, charge):
        require_float64("photocharge", charge)
        if charge.shape != self.charge_grid.shape:
            raise ValueError(
                "expected charge on charge_grid, including the coupling margin"
            )

    def _pull_light(self, charge_rows):
        """Weights on the density for weights (2, ny, nx) on the gathered charge."""
        # The operator is identical for every allowed cutoff. Its transpose
        # acts on the entire strictly sub-Nyquist space.
        shape = jax.ShapeDtypeStruct((2, *self.cells().shape), charge_rows.dtype)

        def integrate(x):
            return self._integrate(x, ("moment",), (math.nextafter(0.5, 0.0),) * 2)

        (light,) = jax.linear_transpose(integrate, shape)(charge_rows)
        return light

    def _settings_status(self, plan):
        """Repeat the checks of the constructors on numbers that they could not read.

        A fit replaces a leaf without a constructor, and one in a compiled function
        sees no numbers.
        """
        h = self.hardware
        # The constructors fix the excess noise of ramps and counts, and allow a ramp
        # no clock-induced charge.
        ramp = type(h.readout) is RampReadout
        free_excess = self.gaussian_reads and not ramp
        ranges = [
            (h.dark_current_e_per_pixel_s, 0.0, math.inf),
            (h.clock_induced_charge_e_per_pixel_frame, 0.0, 0.0 if ramp else math.inf),
            (h.read_noise_e_rms, 0.0, math.inf),
            (h.read_time_s, 0.0, math.inf),
            (h.excess_noise_factor_sq, 1.0, math.inf if free_excess else 1.0),
            (h.survival_fraction, 0.0, 1.0),
            (plan.n_frames, 0.0, math.inf),
        ]
        efficiency = h._qe if h._qe_curve is None else h._qe_curve.values
        if efficiency is not None:
            ranges.append((efficiency, 0.0, 1.0))
        for x in (h.gain_e_per_dn, h.full_well_e, h.flat, plan.frame_time_s):
            if x is not None:
                ranges.append((x, jnp.finfo(x.dtype).tiny, math.inf))
        if h.ipc is not None:
            ranges += [(h.ipc.neighbours, 0.0, 1.0), (h.ipc.neighbours.sum(), 0.0, 1.0)]
        good = [
            jnp.all(jnp.isfinite(x) & (x >= low) & (x <= high))
            for x, low, high in ranges
        ]
        good.append(plan.n_frames == jnp.floor(plan.n_frames))
        word = jnp.where(jnp.all(jnp.stack(good)), 0, INVALID_SETTING)
        return word.astype(jnp.int32)

    def _well_status(self, electrons, plan):
        """Mark the recorded pixels that fill up, or are coupled to one that does.

        ``electrons`` is all that a pixel of charge_grid collects in the plan. The mean
        of a frame decides, and not its scatter. A ramp collects up to its last read.
        Where the flags of a plan leave out its later groups, it collects up to the last
        group that is used, so a pixel whose full groups are flagged keeps the slope of
        the others.
        """
        h = self.hardware
        if h.full_well_e is None:
            return jnp.int32(0)
        frames = jnp.where(plan.n_frames > 0, plan.n_frames, 1)
        well = self._window(h.full_well_e, self._reach)
        # Beyond the array there is neither charge nor a well.
        filled = electrons / frames / jnp.where(well > 0, well, 1.0)
        if h.ipc is not None:
            # Tap (a, b) brings the charge of the pixel (a - cy, b - cx) before.
            taps = h.ipc.footprint
            (cy, cx), (ny, nx) = (n // 2 for n in taps.shape), filled.shape
            padded = jnp.pad(filled, ((cy, cy), (cx, cx)))
            filled = jnp.zeros_like(filled)
            for a, b in np.ndindex(taps.shape):
                y, x = 2 * cy - a, 2 * cx - b
                came = jnp.where(taps[a, b], padded[y : y + ny, x : x + nx], 0.0)
                filled = jnp.maximum(filled, came)
        filled = self.recorded(filled)
        if isinstance(plan, FlaggedPlan):
            filled = filled * h.readout.used_fraction(plan)
        return jnp.where(filled > 1, SATURATED, 0).astype(jnp.int32)

    def recorded(self, value: ArrayLike) -> ArrayLike:
        """Cut the recorded pixels out of a map on charge_grid.

        Args:
            value: A map on ``charge_grid``.

        Returns:
            Its values at the pixels of ``grid``.
        """
        r = self._reach
        ny, nx = self.grid.shape
        return value[r : r + ny, r : r + nx]

    def on_charge(self, noise: GridNoise) -> GridNoise:
        """Return the same noise in a form that has room for light on ``charge_grid``.

        Light that a law does not know, such as a star image, falls on the pixels of
        ``charge_grid`` and reaches the record through the coupling of this detector.
        The noise of a detector that couples has that form already. One that somebody
        states for the record, a variance for each recorded pixel, has no coupling: it
        is then all read noise, and the charge has none of its own.

        Args:
            noise: Noise of some exposures ``(E, ny, nx)``.

        Returns:
            The noise, with the same covariance.
        """
        ipc = self.hardware.ipc
        if noise.kernel is not None or ipc is None:
            return noise
        after = noise.before + noise.after
        before = jnp.zeros((len(after), *self.charge_grid.shape), after.dtype)
        return GridNoise(before, after, ipc.kernel, noise.offsets)

    def _used_weights(self, weights, known):
        """Check aperture weights, and make those of an unknown pixel NaN if used."""
        if weights.shape != self.grid.shape:
            raise ValueError("weights must match the native grid")
        w = as_float_leaf(weights)
        require_float64("aperture weights", w)
        return jnp.where((w != 0) & ~known, jnp.nan, w)


class IntegratingDetector(AbstractPixelArray):
    """An array whose record is linear in the charge, with Gaussian noise.

    With a CoaddedReadout the record is the sum of the frames. With a RampReadout it
    is the fitted slope of each ramp times the time that the fit spans, summed over the
    ramps. A frame of the plan is then one ramp, from its reset to its last read, and
    charge is what the pixel collects in all of that time.

    The slope weights the light in time. The record of a source that changes during the
    ramp is ``read_out`` of its charge averaged with ``RampReadout.interval_weights``,
    and its variance is ``noise`` of the charge averaged with the second row there.

    The caller applies gain_e_per_dn when converting to counts.

    Attributes:
        offset_e: Electronic offset, a scalar or a map of the recorded pixels, added
            once after coupling.
    """

    gaussian_reads: ClassVar[bool] = True
    offset_e: Array = eqx.field(default=0.0, converter=as_float_leaf, kw_only=True)

    def __check_init__(self):
        """Reject an offset or a readout that the record cannot carry."""
        require_float64("detector offset", self.offset_e)
        if self.offset_e.shape not in ((), self.grid.shape):
            raise ValueError("expected a scalar or recorded offset map")
        if type(self.hardware.readout) not in (CoaddedReadout, RampReadout):
            raise ValueError("expected a CoaddedReadout or a RampReadout")

    def read_variance(self, plan: FramePlan) -> Array:
        """Independent read variance in electrons squared per recorded pixel."""
        h = self.hardware
        self._check_plan(plan)
        read = self._window(h.read_noise_e_rms, 0)
        return h.readout.read_variance(plan, read, read)

    def _record(self, total):
        ipc = self.hardware.ipc
        if ipc is None:
            return total
        return self.recorded(ipc.couple(self._on_array(total)))

    def _mean(self, charge, plan):
        self._check_charge(charge)
        reported = self.hardware.readout.effective_time_fraction
        total = (charge + self.dark_charge(plan)) * reported
        return self._record(total) + self.offset_e

    @override
    def status(self, charge: Array, plan: FramePlan) -> Array:
        words = nonfinite_status(self._mean(charge, plan))
        if isinstance(plan, FlaggedPlan):
            words |= jnp.where(jnp.any(plan.kept, axis=(0, 1)), 0, NO_SLOPE)
        filled = self._well_status(self._collected(charge, plan), plan)
        return words | filled | self._settings_status(plan)

    @override
    def read_out(self, charge: Array, plan: FramePlan) -> Array:
        """Couple gathered charge and dark electrons before cutting the window."""
        known = ~is_unknown(self.status(charge, plan))
        return jnp.where(known, self._mean(charge, plan), jnp.nan)

    @override
    def response_per_electron(self, charge: Array, plan: FramePlan) -> Array:
        """The share of the time that the readout reports, whatever the charge."""
        reported = as_float_leaf(self.hardware.readout.effective_time_fraction)
        return self._window(reported, self._reach)

    def charge_variance(self, charge: Array, plan: FramePlan) -> Array:
        """Independent variance in electrons squared on charge_grid before IPC."""
        return self._collected(charge, plan) * self._variance_per_electron(plan)

    def _collected(self, charge, plan):
        """Electrons that make noise: the dark ones, and light where it is positive."""
        self._check_charge(charge)
        photo = jnp.where(jnp.isfinite(charge) & (charge < 0), 0.0, charge)
        return self._on_array(photo) + self.dark_charge(plan)

    @override
    def variance(self, charge: Array, plan: FramePlan) -> Array:
        h = self.hardware
        if h.ipc is None:
            shot = self.charge_variance(charge, plan)
        else:
            excess = self._window(h.excess_noise_factor_sq, self._reach)
            coupled = h.ipc.couple_variance(excess * self._collected(charge, plan))
            # The flags of a pixel weight in time all that it records.
            shot = self.recorded(coupled) * self._share_of_readout(plan)
        known = ~is_unknown(self.status(charge, plan))
        return jnp.where(known, shot + self.read_variance(plan), jnp.nan)

    def _variance_per_electron(self, plan):
        """Variance of the record per collected electron, on charge_grid."""
        h = self.hardware
        if isinstance(plan, FlaggedPlan) and h.ipc is not None:
            # Every recorded pixel then weights the charge of a neighbor in its own way.
            raise ValueError("flagged ramps of coupled pixels have no single variance")
        excess = self._window(h.excess_noise_factor_sq, self._reach)
        return excess * self._share_of_readout(plan)

    def _share_of_readout(self, plan):
        """What the readout makes of the variance of an electron, 0 without a slope.

        ``status`` marks a pixel without a slope. A NaN here would make the reverse
        slopes of all pixels NaN.
        """
        share = self.hardware.readout.variance_per_electron(plan)
        return jnp.where(jnp.isnan(share), 0.0, share)

    @override
    def noise(self, charge: Array, plan: FramePlan) -> GridNoise:
        """Keep signed trial means but give negative photocharge no shot noise.

        The dark and read terms remain. A recorded pixel with zero total
        variance makes the Gaussian score invalid. In a faint dark hole,
        hold the noise at the last accepted fit while scoring trial means.
        Refresh it after accepting a step. Supply the entire charge_grid
        even for a window. With coupling, ``before`` is the variance of the
        charge on charge_grid, ``after`` that of the read on grid, and the
        kernel joins them, which gives the covariance of neighbors. A flagged
        ramp of coupled pixels has no such form and is refused.
        """
        before = self.charge_variance(charge, plan)
        known = ~is_unknown(self.status(charge, plan))
        read = jnp.where(known, self.read_variance(plan), jnp.nan)
        ipc = self.hardware.ipc
        if ipc is None:
            return GridNoise(jnp.where(known, before, jnp.nan), read)
        # On charge_grid, a charge is unknown by itself. The kernel carries it to whom
        # it reaches.
        known = jnp.isfinite(before) & (self._settings_status(plan) == 0)
        return GridNoise(jnp.where(known, before, jnp.nan), read, ipc.kernel)

    @override
    def law(self, charge: Array, plan: FramePlan, status: ArrayLike) -> SetLaw:
        """Return the Gaussian law of one read, with the coupling of its pixels.

        Electrons are not Gaussian where there are few. Fit one light to many reads of
        1.5 electrons rms, with half an electron of dark and clock-induced charge in
        each, and let the noise follow the light. The result scatters with 1.06, 1.10,
        1.06 and 1.01 times the variance that this law promises for 0.01, 1, 10 and 100
        electrons in a pixel, and with 2.5 and 1.6 times for the first two without any
        read noise.
        """
        noise = self.noise(charge, plan)
        noise = GridNoise(noise.before[None], noise.after[None], noise.kernel)
        return self._one_read(charge, plan, as_status(status), noise)

    def _one_read(self, charge, plan, status, noise):
        """Return the law of one read, with the noise of one frame."""
        mean = self.read_out(charge, plan)
        words = jnp.broadcast_to(status, mean.shape) | self.status(charge, plan)
        slopes = jnp.zeros((1, *mean.shape, 0))
        nothing = Gaussian((), jnp.zeros(0), jnp.zeros((0, 0)))
        return SetLaw(mean[None], words[None], noise, None, slopes, nothing, ((),))

    @override
    def draw(
        self,
        key: Array,
        charge: Array,
        plan: FramePlan,
        noise: GridNoise | None = None,
    ) -> Array:
        """Let the electrons arrive one by one, couple the pixels and read them.

        The scatter of the arrivals is scaled to the variance that an electron has in
        the record, which holds the excess noise and the weights of a ramp.
        """
        if noise is not None:
            return self._one_read(charge, plan, 0, noise).sample(key)[0]
        mean = self.read_out(charge, plan)
        first, second = jax.random.split(key)
        electrons = self._collected(charge, plan)
        excess = poisson(first, electrons) - electrons
        excess = excess * jnp.sqrt(self._variance_per_electron(plan))
        late = jnp.sqrt(self.read_variance(plan)) * jax.random.normal(
            second, mean.shape
        )
        return mean + self._record(excess) + late

    @override
    def read_terms(self, charge: Array, plan: FramePlan) -> Array:
        """The electronic offset and the read variance, whatever the charge."""
        known = ~is_unknown(self.status(charge, plan))
        terms = (self.offset_e, self.read_variance(plan))
        return jnp.stack([jnp.where(known, term, 0.0) for term in terms])

    @override
    def pull_back(
        self, weights: Array, charge: Array, plan: FramePlan
    ) -> tuple[Array, Array, Array]:
        """Pull one native aperture back to the independent noise sources.

        The results are on cells(), charge_grid and grid. The record is linear, so they
        do not depend on the charge. They depend on the plan only through its flags.
        The first two variance rows include the excess noise factor squared.
        This linear variance calculation assumes nonnegative photocharge.
        """
        w = self._used_weights(weights, ~is_unknown(self.status(charge, plan)))
        layout = jax.ShapeDtypeStruct(self.charge_grid.shape, w.dtype)
        (u,) = jax.linear_transpose(self._record, layout)(w)
        reported = self.hardware.readout.effective_time_fraction
        # A pixel that no weight reaches may have no variance.
        variance = jnp.where(u != 0, self._variance_per_electron(plan), 0.0)
        rows = jnp.stack((reported * u, variance * u**2))
        return self._pull_light(rows), rows, jnp.stack((w, w**2))
