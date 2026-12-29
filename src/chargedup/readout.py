"""Readout laws: how collected photocharge becomes integrated electrons and noise."""

import abc
import functools
import math
from typing import override

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.leaves import is_concrete
from jax.typing import ArrayLike
from jaxtyping import Array
from optixstuff import FramePlan

from chargedup._align import align_offset


class AbstractReadout(eqx.Module):
    """What the readout does to the statistics of the collected electrons.

    A detector owns the order of operations: the flat, the coupling and the offset.
    The readout says what fraction of the integration is reported, how the variance
    follows the collected electrons, and what the read adds. The noise leaves belong
    to the detector and arrive as arguments.
    """

    @property
    def effective_time_fraction(self) -> float:
        """Fraction of each integration represented by the output electrons."""
        return 1.0

    def variance_per_electron(self, plan: FramePlan) -> ArrayLike:
        """Variance of the integrated electrons per collected electron, before gain.

        Collected means in the whole live time of the plan, at a constant rate.

        Args:
            plan: Frame time and count.
        """
        return 1.0

    def check_detector(self, *, cic, excess) -> None:
        """Refuse noise settings this law does not model; the default accepts all.

        Args:
            cic: Clock-induced charge in electron per pixel per frame.
            excess: Variance multiplier F2 of the gain.
        """

    @abc.abstractmethod
    def read_variance(self, plan: FramePlan, like: Array, read: Array) -> Array:
        """Variance the read adds to every pixel, uncorrelated.

        Args:
            plan: Frame time and count per band.
            like: Array of shape ``(W, ...)`` whose layout and dtype the result takes.
            read: Read noise in electron rms per pixel per frame.

        Returns:
            Variance broadcastable to ``like``.
        """


class CoaddedReadout(AbstractReadout):
    """Independent frames summed: every electron is reported, read noise per frame.

    The variance of the charge is F2 times its mean, and read noise adds
    ``n_frames * read**2``.
    """

    @override
    def read_variance(self, plan, like, read):
        return (
            align_offset(plan.n_frames.astype(like.dtype), like.shape)
            * jnp.asarray(read, dtype=like.dtype) ** 2
        )


class FlaggedPlan(FramePlan):
    """Ramps in which some groups are bad and some differences hold a jump.

    The flags are data. They come with the recorded frame, never from a trial, and the
    plan that holds them is made when the law of that frame is built, because the
    weights of its slopes follow them.

    Charge that arrives at once, as a cosmic ray leaves it, is marked by when it came:

    - between two groups, or in a skipped frame: a jump at the later group;
    - inside a group of averaged frames: that group is bad. Its mean holds part of the
      charge, so a jump alone would leave the rest in the slope.

    Every bad group breaks the ramp. The groups on its two sides get a free level each,
    which is right after a hit. A group that is only missing is treated the same way,
    although a fit across the gap would be sound and have a smaller variance.

    Attributes:
        kept: Which differences between a group and the next enter the slope,
            shape ``(n_integrations, n_groups - 1, ny, nx)``.
    """

    kept: Array

    def __init__(self, frame_time_s, bad, jump):
        """Drop every difference that touches a bad group or crosses a jump.

        Args:
            frame_time_s: Seconds of one ramp, from its reset to its last read.
            bad: Groups not to use, such as saturated ones, booleans of shape
                ``(n_integrations, n_groups, ny, nx)``.
            jump: Groups before which the charge jumped since the group before,
                same shape. The first group has none before it.
        """
        bad, jump = jnp.asarray(bad), jnp.asarray(jump)
        if bad.dtype != bool or jump.dtype != bool or bad.ndim != 4:
            raise ValueError("flags must be booleans (integration, group, y, x)")
        if bad.shape != jump.shape:
            raise ValueError(f"flags differ in shape: {bad.shape} and {jump.shape}")
        super().__init__(frame_time_s, len(bad))
        self.kept = ~(bad[:, 1:] | bad[:, :-1] | jump[:, 1:])


@functools.cache
def _stretch_slopes(
    n_groups: int,
    n_frames_per_group: int,
    n_drops: int,
    shot_to_read_variance_ratio: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Slopes by generalized least squares of every stretch that flags can leave.

    A stretch is a run of groups that no flag breaks. It is fitted through the
    differences between neighboring groups. Two neighbors among these share one group,
    and others share nothing, so their covariance has three diagonals (Brandt 2024,
    PASP 136, 045004). The diagonals are constant, and so one elimination serves the
    stretches of all lengths. A whole ramp is the longest of them.

    Args:
        n_groups: Number of groups in the ramp, at least two.
        n_frames_per_group: Frames averaged into each group.
        n_drops: Frames skipped between groups.
        shot_to_read_variance_ratio: Where the weights are the best ones. At zero they
            are those of a straight line through equally weighted groups.

    Returns:
        Weights of the differences, ``(n_groups, n_groups + 1)``. Row ``d`` is a stretch
        of ``d`` differences, and column ``g`` the difference that ends at its group
        ``g``, with zero where there is none. Then three numbers about the weighted sum
        of each stretch, ``(3, n_groups)``: its mean and its variance for one electron
        in every frame, and its variance for unit read noise in every frame. The best
        slope of several stretches is the sum of theirs over the sum of these means. A
        whole ramp has a mean of one.
    """
    step = n_frames_per_group + n_drops
    # An increment within a group enters the differences on its two sides in part.
    shared = (n_frames_per_group - 1 / n_frames_per_group) / 6
    own = shot_to_read_variance_ratio * (step - 2 * shared) + 2 / n_frames_per_group
    beside = shot_to_read_variance_ratio * shared - 1 / n_frames_per_group
    pivots, sides = [own], [1.0]
    for _ in range(n_groups - 2):
        sides.append(1 - beside / pivots[-1] * sides[-1])
        pivots.append(own - beside**2 / pivots[-1])
    weights = np.zeros((n_groups, n_groups + 1))
    for g in range(n_groups - 1, 0, -1):
        weights[g:, g] = (sides[g - 1] - beside * weights[g:, g + 1]) / pivots[g - 1]
    weights /= step * weights[-1].sum()
    neighbors = 2 * (weights[:, 1:] * weights[:, :-1]).sum(1)
    shot = (step - 2 * shared) * (weights**2).sum(1) + shared * neighbors
    read = (np.diff(weights) ** 2).sum(1) / n_frames_per_group
    return weights, np.stack((step * weights.sum(1), shot, read))


class RampReadout(AbstractReadout):
    """Up-the-ramp readout: groups of averaged frames and their least-squares slope.

    An integration starts with a reset, followed by
    ``n_groups`` groups, each the average of ``n_frames_per_group`` consecutive
    frames, with ``n_drops`` skipped frames between groups. The count of
    electrons reported is the slope of a straight-line fit to the group means
    (free intercept), equally weighted unless ``shot_to_read_variance_ratio`` is
    positive, times the effective integration time
    ``(n_groups - 1) * (n_frames_per_group + n_drops)`` frames, summed over the
    integrations of the plan.

    In a ``FramePlan`` one *frame* is one whole integration: ``frame_time_s`` is
    the duration of the ramp (``(n_groups - 1) * (n_frames_per_group + n_drops) +
    n_frames_per_group`` detector frames after the reset) and ``n_frames`` is the
    number of integrations, which add independently. The detector frame time is
    ``frame_time_s / frames_per_ramp``, the ramp duration over the number of
    detector frames in one ramp.

    Per integration, with ``t`` the detector frame time, ``r`` the rate in
    electron/s (photocharge plus dark) and ``M`` the effective integration time
    in frames, the variance of the reported electrons is

        ``M**2 * (r t sum_k c_k**2 + read**2 sum_g w_g**2 / n_frames_per_group)``

    where ``c_k`` are the coefficients of the slope on the independent Poisson
    increments of the frames and ``w_g`` the least-squares weights of the groups.
    The photon term carries the covariance between groups (they share every
    earlier increment) and the read term the averaging of ``n_frames_per_group``
    reads per group. For ``n`` groups of ``m`` frames with a group time ``t_g`` and
    equal weights, the variance of the slope has the standard closed form

        ``r (6 (n**2 + 1) / (5 t_g) - 2 (m**2 - 1) t / (m t_g**2)) / (n (n**2 - 1))``

    for photon noise (Rauscher et al. 2007, PASP 119, 768, with the erratum in PASP 122,
    1254) and ``12 read**2 / (m n (n**2 - 1) t_g**2)`` for read noise (also Robberto
    2009, JWST-STScI-001721).

    The law is exact for the model it states: Poisson photo and dark charge, read
    noise independent per read. It omits 1/f noise, nonlinearity and cosmic-ray jumps.
    A pixel that fills up before the last read has no value with a ``full_well_e`` of
    the detector, unless a ``FlaggedPlan`` leaves out its full groups. The law requires
    zero clock-induced charge and unit excess
    noise factor because their per-frame variance is not modeled here.

    The weights never follow the data or a trial, so the slope is linear in the charge.
    With ``shot_to_read_variance_ratio = 0`` they are the equal weights above, which are
    the best ones for read noise alone. Otherwise they are those of generalized least
    squares, with the covariance of the groups at that ratio. Any choice gives the same
    mean for a steady source.

    A ``FlaggedPlan`` drops differences between groups, pixel by pixel. What is left of
    all the integrations is fitted with one slope and a free level for each unbroken
    stretch. A steady source keeps its mean and gains variance. A pixel without any
    difference left has no slope, and a variance of NaN here.

    Attributes:
        n_groups: Groups per integration, at least two.
        n_frames_per_group: Frames averaged into one group.
        n_drops: Frames skipped between groups.
        shot_to_read_variance_ratio: Electrons per detector frame over the read variance
            of one frame, at which the weights are the best ones. Static.
    """

    n_groups: int = eqx.field(static=True)
    n_frames_per_group: int = eqx.field(static=True, default=1)
    n_drops: int = eqx.field(static=True, default=0)
    shot_to_read_variance_ratio: float = eqx.field(static=True, default=0.0)

    def __check_init__(self):
        """Validate the read pattern.

        Raises:
            ValueError: If a count is not an integer in range.
        """
        for name, low in (("n_groups", 2), ("n_frames_per_group", 1), ("n_drops", 0)):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
                raise ValueError(f"{name} must be an integer")
            if value < low:
                raise ValueError(f"{name} must be at least {low}")
        if not 0 <= self.shot_to_read_variance_ratio < math.inf:
            raise ValueError(
                "shot_to_read_variance_ratio must be finite and nonnegative"
            )

    @property
    def frames_per_ramp(self) -> int:
        """Detector frames from the reset to the end of the last group."""
        return (self.n_groups - 1) * (
            self.n_frames_per_group + self.n_drops
        ) + self.n_frames_per_group

    @property
    def effective_frames(self) -> int:
        """Effective integration time of one ramp in detector frames."""
        return (self.n_groups - 1) * (self.n_frames_per_group + self.n_drops)

    @property
    @override
    def effective_time_fraction(self) -> float:
        """Span between the first and last group centres in units of one ramp."""
        return self.effective_frames / self.frames_per_ramp

    def _slopes(self):
        weights, sums = _stretch_slopes(
            self.n_groups,
            self.n_frames_per_group,
            self.n_drops,
            self.shot_to_read_variance_ratio,
        )
        # JAX keeps an array in the precision of the first program that holds it. Copies
        # let programs of 32 and of 64 bits run in one process.
        return weights.copy(), sums.copy()

    def _sums(self, plan):
        """Add the three numbers of ``_stretch_slopes`` over the stretches of a ramp.

        Averaged over the ramps. Numbers without flags, and maps ``(ny, nx)`` with them.
        """
        _, sums = self._slopes()
        if not isinstance(plan, FlaggedPlan):
            return sums[:, -1].tolist()
        sums = jnp.asarray(sums)

        def follow(state, kept):
            # A dropped difference ends a stretch. One of no differences adds nothing.
            length, total = state
            total = total + jnp.where(kept, 0.0, sums[:, length])
            return (jnp.where(kept, length + 1, 0), total), None

        ramps = plan.kept[:, 0].shape
        start = jnp.zeros(ramps, jnp.int32), jnp.zeros((3, *ramps), sums.dtype)
        ends = jnp.pad(plan.kept, ((0, 0), (0, 1), (0, 0), (0, 0)))
        (_, total), _ = jax.lax.scan(follow, start, jnp.moveaxis(ends, 1, 0))
        return total.mean(1)

    @override
    def variance_per_electron(self, plan):
        span, shot, _ = self._sums(plan)
        return self.effective_frames**2 * shot / span**2 / self.frames_per_ramp

    def used_fraction(self, plan: FlaggedPlan) -> Array:
        """Return how far into its ramps each pixel is used.

        Args:
            plan: Schedule of the ramps, with their flags.

        Returns:
            Time from the reset to the end of the last group that enters a slope, in
            the ramp that is used the longest, over the time of a whole ramp. Shape
            ``(ny, nx)``, and 0 for a pixel without any slope.
        """
        ends = jnp.arange(1, self.n_groups) * (self.n_frames_per_group + self.n_drops)
        ends = (ends + self.n_frames_per_group) / self.frames_per_ramp
        used = jnp.any(plan.kept, axis=0)
        return jnp.max(jnp.where(used, ends[:, None, None], 0.0), axis=0)

    def interval_weights(self, plan: FramePlan) -> Array:
        """Weights that turn the charge of a changing source into that of a steady one.

        A slope weights the light in time: least at the ends of a ramp and most in its
        middle, as ``6 u (1 - u)`` for many equally weighted groups, with ``u`` the
        fraction of the ramp. The charge before the first read never enters. So a
        source that brightens linearly gives the flux it has halfway between the first
        and the last read, but one that peaks in the middle gives more than its mean.
        Flags make the weights uneven, and then a linear change no longer cancels.

        Multiply the charge that each detector frame adds, on the axes (integration,
        frame, y, x), by a row of these weights and sum over the first two axes.
        Give the first sum to ``read_out`` and the second to ``noise``.

        Args:
            plan: Schedule of the ramps, with their flags if there are any.

        Returns:
            Weights for the mean and for the variance, which broadcast to
            ``(2, n_integrations, frames_per_ramp, ny, nx)``. Each row averages to one.
        """
        weights, _ = self._slopes()
        if isinstance(plan, FlaggedPlan):
            # The place of each group in its stretch, in 16 bits to save memory. The one
            # added at the end stands alone and has no weight.
            kept = jnp.pad(plan.kept, ((0, 0), (1, 2), (0, 0), (0, 0)))
            group = jnp.arange(self.n_groups + 1, dtype=jnp.int16)[:, None, None]
            first = jnp.where(kept[:, :-1], 0, group)
            last = jnp.where(kept[:, 1:], self.n_groups, group)
            first = jax.lax.cummax(first, axis=1)
            last = jax.lax.cummin(last, axis=1, reverse=True)
            weights = jnp.asarray(weights)[last - first, group - first]
        else:
            weights = weights[-1][None, :, None, None]
        # The charge moves from the difference before a group to the one after it.
        frame = np.arange(self.n_frames_per_group + self.n_drops)[:, None, None]
        after = np.minimum(frame / self.n_frames_per_group, 1)
        light = weights[:, :-1, None] * (1 - after) + weights[:, 1:, None] * after
        light = jax.lax.collapse(light, 1, 3)[:, : self.frames_per_ramp]
        # Not a stack, which would hold both rows beside the result.
        rows = jnp.where(np.reshape([True, False], (2, 1, 1, 1, 1)), light, light**2)
        sums = jnp.asarray(self._sums(plan)[:2]).reshape(2, 1, 1, *light.shape[2:])
        return rows / (sums / self.frames_per_ramp)

    @override
    def check_detector(self, *, cic, excess) -> None:
        """Refuse clock-induced charge and excess noise, which this law omits.

        Args:
            cic: Clock-induced charge in electron per pixel per frame.
            excess: Variance multiplier F2 of the gain.

        Raises:
            ValueError: If a concrete value is not zero (CIC) or one (F2).
        """
        if is_concrete(cic) and np.any(np.asarray(cic) != 0.0):
            raise ValueError("RampReadout requires zero clock-induced charge")
        if is_concrete(excess) and np.any(np.asarray(excess) != 1.0):
            raise ValueError("RampReadout requires an excess noise factor of one")

    @override
    def read_variance(self, plan, like, read):
        count = align_offset(plan.n_frames.astype(like.dtype), like.shape)
        span, _, read_term = self._sums(plan)
        # A pixel without a slope divides by one, or all reverse slopes are NaN.
        lost = span == 0
        variance = (
            (self.effective_frames**2)
            * read_term
            / jnp.where(lost, 1.0, span) ** 2
            * count
            * jnp.asarray(read, dtype=like.dtype) ** 2
        )
        return jnp.where(lost, jnp.nan, variance)
