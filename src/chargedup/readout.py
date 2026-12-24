"""Readout laws: how collected photocharge becomes integrated electrons and noise."""

import abc
import functools
import math
from typing import ClassVar, override

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.leaves import is_concrete
from hwoutils.random import poisson
from jax.typing import ArrayLike
from jaxtyping import Array
from optixstuff import (
    FramePlan,
    Rates,
    coadded_draw,
    coadded_moments,
    moment_rate,
    per_pixel_rate,
)

from chargedup._align import align_offset


class AbstractReadout(eqx.Module):
    """The part of the electron statistics that does not depend on the pixels' coupling.

    A detector owns the order of operations: the flat multiplies the photocharge
    (outside), the readout realizes the charge and its shot noise
    (``charge_moments``, ``draw_charge``), the detector couples that charge once,
    and the readout adds read noise last, uncoupled (``read_variance``,
    ``draw_read``). The noise leaves belong to the detector and arrive as
    arguments.

    Attributes:
        aperture_reducible: Whether the law of the integrated electrons is the
            co-added frame law, so that the optixstuff aperture-rate moments
            describe this readout. A readout with another law leaves it False and
            its detector refuses aperture rates.
    """

    aperture_reducible: ClassVar[bool] = False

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

    @property
    @abc.abstractmethod
    def label(self) -> str:
        """Static name of the readout configuration, stamped beside the gain."""

    def check_detector(self, *, cic, excess) -> None:
        """Refuse noise settings this law does not model; the default accepts all.

        Args:
            cic: Clock-induced charge in electron per pixel per frame.
            excess: Variance multiplier F2 of the gain.
        """

    @abc.abstractmethod
    def charge_moments(
        self, rates: Rates, plan: FramePlan, *, dark, cic, excess
    ) -> tuple[Array, Array]:
        """Mean and shot variance of the integrated charge before coupling.

        Args:
            rates: Per-pixel photocharge rates in electron/s, flat applied.
            plan: Frame time and count per band.
            dark: Dark current in electron per pixel per second.
            cic: Clock-induced charge in electron per pixel per frame.
            excess: Variance multiplier F2 of the gain, at least one.

        Returns:
            Charge mean and the variance of its realization, each ``(W, ...)``.
        """

    @abc.abstractmethod
    def draw_charge(
        self, key: Array, rates: Rates, plan: FramePlan, *, dark, cic, excess
    ) -> Array:
        """Sample the integrated charge before coupling, one value per pixel.

        Args:
            key: JAX PRNG key.
            rates: Per-pixel photocharge rates in electron/s, flat applied.
            plan: Frame time and count per band.
            dark: Dark current in electron per pixel per second.
            cic: Clock-induced charge in electron per pixel per frame.
            excess: Variance multiplier F2 of the gain, at least one.

        Returns:
            Sampled charge of shape ``(W, ...)``.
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

    def draw_read(self, key: Array, plan: FramePlan, like: Array, read: Array) -> Array:
        """Sample the read noise, independent per pixel.

        Args:
            key: JAX PRNG key.
            plan: Frame time and count per band.
            like: Array of shape ``(W, ...)`` whose layout and dtype the result takes.
            read: Read noise in electron rms per pixel per frame.

        Returns:
            Gaussian noise with the variance of ``read_variance``, shape of ``like``.
        """
        sigma = jnp.sqrt(self.read_variance(plan, like, read))
        return sigma * jax.random.normal(key, shape=like.shape, dtype=like.dtype)


def _refuse_flags(plan):
    """Keep flags from the moments and draws of rates, which would ignore them."""
    if isinstance(plan, FlaggedPlan):
        raise ValueError("flags need chargedup.integration.IntegratingDetector")


class CoaddedReadout(AbstractReadout):
    """Independent frames summed: Poisson shot, dark, CIC and per-frame read noise.

    This is the electron law of ``optixstuff.Detector``, reused as it stands
    (``coadded_moments`` and ``coadded_draw`` with the read noise switched off),
    so the two never drift apart. The variance of the charge is F2 times its mean. Read
    noise adds ``n_frames * read**2``.

    Attributes:
        aperture_reducible: True; the aperture-rate moments are this law.
    """

    aperture_reducible: ClassVar[bool] = True

    @property
    @override
    def label(self) -> str:
        return "coadded"

    @override
    def charge_moments(self, rates, plan, *, dark, cic, excess):
        _refuse_flags(plan)
        return coadded_moments(rates, plan, dark=dark, cic=cic, read=0.0, excess=excess)

    @override
    def draw_charge(self, key, rates, plan, *, dark, cic, excess):
        _refuse_flags(plan)
        return coadded_draw(
            key, rates, plan, dark=dark, cic=cic, read=0.0, excess=excess
        )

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
def _difference_response(
    n_groups: int, n_frames_per_group: int, n_drops: int
) -> tuple[np.ndarray, np.ndarray]:
    """What the differences between consecutive groups are made of.

    A group averages consecutive frames. Frame ``m`` holds the sum of the independent
    Poisson increments up to its own, so all increments between two groups enter their
    difference in full, and those within a group in part.

    Args:
        n_groups: Number of groups in the ramp, at least two.
        n_frames_per_group: Frames averaged into each group.
        n_drops: Frames skipped between groups.

    Returns:
        Coefficients of the differences on the increments, ``(n_groups - 1, n_frames)``,
        and on the unit read noise of the group means, ``(n_groups - 1, n_groups)``.
    """
    step = n_frames_per_group + n_drops
    frames = np.zeros((n_groups, (n_groups - 1) * step + n_frames_per_group))
    for group in range(n_groups):
        frames[group, group * step : group * step + n_frames_per_group] = 1.0
    frames /= n_frames_per_group
    # An increment enters its own frame and every later one, those skipped included.
    increments = np.cumsum(frames[:, ::-1], axis=1)[:, ::-1]
    return (
        np.diff(increments, axis=0),
        np.diff(np.eye(n_groups), axis=0) / np.sqrt(n_frames_per_group),
    )


@functools.cache
def _ramp_weights(
    n_groups: int,
    n_frames_per_group: int,
    n_drops: int,
    shot_to_read_variance_ratio: float,
) -> tuple[np.ndarray, float, float]:
    """Frame coefficients of the uniform least-squares slope, in frame units.

    A group averages ``n_frames_per_group`` consecutive frames; frame ``m`` holds
    the cumulative charge ``N(m) = sum_{k <= m} dN_k`` of independent Poisson
    increments ``dN_k`` (frame 0 is the reset). The group means are fitted by a
    straight line with a free intercept. The slope is ``sum_g w_g y_g``, so it is a
    fixed combination ``sum_k c_k dN_k`` of the increments. That combination makes the
    covariance between groups exact (a later group contains every earlier increment).

    Args:
        n_groups: Number of groups in the ramp, at least two.
        n_frames_per_group: Frames averaged into each group.
        n_drops: Frames skipped between groups.
        shot_to_read_variance_ratio: Where the weights are the best ones.
            At zero ``w_g = (u_g - mean u) / sum (u - mean u)**2`` for the mean frame
            index ``u_g`` of each group.

    Returns:
        ``c`` of shape ``(n_frames,)`` with ``sum c = 1``, ``sum c**2`` (the shot
        term, in 1 / frame) and ``sum w**2 / n_frames_per_group`` (the read term).
    """
    light, read = _difference_response(n_groups, n_frames_per_group, n_drops)
    covariance = shot_to_read_variance_ratio * light @ light.T + read @ read.T
    weights = np.linalg.solve(covariance, np.ones(n_groups - 1))
    weights /= (n_frames_per_group + n_drops) * weights.sum()
    c = weights @ light
    return c, float(np.sum(c**2)), float(np.sum((weights @ read) ** 2))


class RampReadout(AbstractReadout):
    """Up-the-ramp readout: groups of averaged frames and their least-squares slope.

    An integration starts with a reset, followed by
    ``n_groups`` groups, each the average of ``n_frames_per_group`` consecutive
    frames, with ``n_drops`` skipped frames between groups. The count of
    electrons reported is the slope of the equally weighted straight-line fit to
    the group means (free intercept) times the effective integration time
    ``(n_groups - 1) * (n_frames_per_group + n_drops)`` frames, summed over the
    integrations of the plan.

    In a ``FramePlan`` one *frame* is one whole integration: ``frame_time_s`` is
    the duration of the ramp (``(n_groups - 1) * (n_frames_per_group + n_drops) +
    n_frames_per_group`` detector frames after the reset) and ``n_frames`` is the
    number of integrations, which add independently. The detector frame time is
    the ramp duration over that count.

    Per integration, with ``t`` the detector frame time, ``r`` the rate in
    electron/s (photocharge plus dark) and ``M`` the effective integration time
    in frames, the variance of the reported electrons is

        ``M**2 * (r t sum_k c_k**2 + read**2 sum_g w_g**2 / n_frames_per_group)``

    where ``c_k`` are the coefficients of the slope on the independent Poisson
    increments of the frames and ``w_g`` the least-squares weights of the groups.
    The photon term carries the covariance between groups (they share every
    earlier increment) and the read term the averaging of ``n_frames_per_group``
    reads per group. For single-frame groups with no drops this is the standard
    closed form of the equally weighted fit, ``r * 6 (n**2 + 1) / (5 n (n + 1)
    (n - 1) t_g)`` for photon noise and ``12 read**2 / (n (n**2 - 1) t_g**2)``
    for read noise (``n`` groups, ``t_g`` group time; Rauscher et al. 2007, PASP
    119, 768; Robberto 2009, JWST-STScI-001721), which the tests check.

    The law is exact for the model it states: Poisson photo and dark charge, read
    noise independent per read. It omits 1/f noise, nonlinearity and cosmic-ray jumps.
    A pixel that fills up before the last read has no value with a ``full_well_e`` of
    the detector, unless a ``FlaggedPlan`` leaves out its full groups. The law requires
    zero clock-induced charge and unit excess
    noise factor because their per-frame variance is not modeled here. Its
    detector refuses aperture rates (the aperture moments are the co-added law).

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

    @property
    @override
    def label(self) -> str:
        name = f"ramp-g{self.n_groups}-f{self.n_frames_per_group}-d{self.n_drops}"
        return name + (
            f"-w{self.shot_to_read_variance_ratio:g}"
            if self.shot_to_read_variance_ratio
            else ""
        )

    def _coefficients(self):
        return _ramp_weights(
            self.n_groups,
            self.n_frames_per_group,
            self.n_drops,
            self.shot_to_read_variance_ratio,
        )

    def _flagged(self, plan):
        """Coefficients of one slope over all ramps on increments and on read noise.

        Each has the axes (integration, y, x, increment or group). Without flags they
        are those of ``_coefficients``, divided by the number of integrations.
        """
        pattern = (self.n_groups, self.n_frames_per_group, self.n_drops)
        light, read = map(jnp.asarray, _difference_response(*pattern))
        kept = jnp.moveaxis(plan.kept, 1, -1)
        covariance = self.shot_to_read_variance_ratio * light @ light.T + read @ read.T
        # A dropped difference leaves the covariance of the others as it is.
        both = kept[..., None] & kept[..., None, :]
        covariance = jnp.where(both, covariance, jnp.eye(self.n_groups - 1))
        weights = jnp.linalg.solve(covariance, kept[..., None].astype(light.dtype))
        weights = weights[..., 0]
        # The charge of the kept differences, in detector frames, sets the scale.
        spans = (self.n_frames_per_group + self.n_drops) * weights.sum((0, -1))
        weights = weights / jnp.where(spans > 0, spans, jnp.nan)[..., None]
        return weights @ light, weights @ read

    @override
    def variance_per_electron(self, plan):
        if not isinstance(plan, FlaggedPlan):
            _, shot_term, _ = self._coefficients()
            return self.effective_frames**2 * shot_term / self.frames_per_ramp
        light, _ = self._flagged(plan)
        shot_term = len(plan.kept) * jnp.sum(light**2, (0, -1))
        return self.effective_frames**2 * shot_term / self.frames_per_ramp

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
        if isinstance(plan, FlaggedPlan):
            light = jnp.moveaxis(self._flagged(plan)[0], -1, 1)
        else:
            light = jnp.asarray(self._coefficients()[0])[None, :, None, None]
        rows = jnp.stack((light, light**2))
        return rows / jnp.mean(rows, axis=(1, 2), keepdims=True)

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

    def _times(self, plan: FramePlan, like: Array) -> tuple[Array, Array, Array]:
        """Detector frame time, integration count and effective time (s), per band."""
        _refuse_flags(plan)
        frame_time = (
            align_offset(plan.frame_time_s.astype(like.dtype), like.shape)
            / self.frames_per_ramp
        )
        count = align_offset(plan.n_frames.astype(like.dtype), like.shape)
        return frame_time, count, self.effective_frames * frame_time

    @override
    def charge_moments(self, rates, plan, *, dark, cic, excess):
        rate = moment_rate(rates) + jnp.asarray(dark)
        frame_time, count, effective = self._times(plan, rate)
        mean = rate * effective * count
        _, shot_term, _ = self._coefficients()
        variance = (self.effective_frames**2) * shot_term * rate * frame_time * count
        return mean, variance

    @override
    def draw_charge(self, key, rates, plan, *, dark, cic, excess):
        rate = per_pixel_rate(rates) + jnp.asarray(dark)
        frame_time, count, _ = self._times(plan, rate)
        coefficients = jnp.asarray(self._coefficients()[0], dtype=rate.dtype)
        # Integrations are independent, so the increment of a frame summed over
        # them is Poisson with their total mean.
        increments = poisson(
            key, (rate * frame_time * count)[None], coefficients.shape + rate.shape
        ).astype(rate.dtype)
        weights = coefficients.reshape(coefficients.shape + (1,) * rate.ndim)
        return self.effective_frames * jnp.sum(weights * increments, axis=0)

    @override
    def read_variance(self, plan, like, read):
        count = align_offset(plan.n_frames.astype(like.dtype), like.shape)
        if isinstance(plan, FlaggedPlan):
            read_term = len(plan.kept) * jnp.sum(self._flagged(plan)[1] ** 2, (0, -1))
        else:
            _, _, read_term = self._coefficients()
        return (
            (self.effective_frames**2)
            * read_term
            * count
            * jnp.asarray(read, dtype=like.dtype) ** 2
        )
