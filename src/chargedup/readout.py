"""Readout laws: how collected photocharge becomes integrated electrons and noise."""

import abc
import functools
from typing import ClassVar, override

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.leaves import is_concrete
from jaxtyping import Array
from optixstuff import (
    FramePlan,
    Rates,
    align_offset,
    coadded_draw,
    coadded_moments,
    moment_rate,
    per_pixel_rate,
)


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
        return coadded_moments(rates, plan, dark=dark, cic=cic, read=0.0, excess=excess)

    @override
    def draw_charge(self, key, rates, plan, *, dark, cic, excess):
        return coadded_draw(
            key, rates, plan, dark=dark, cic=cic, read=0.0, excess=excess
        )

    @override
    def read_variance(self, plan, like, read):
        return (
            align_offset(plan.n_frames.astype(like.dtype), like.shape)
            * jnp.asarray(read, dtype=like.dtype) ** 2
        )


@functools.cache
def _ramp_weights(
    n_groups: int, n_frames_per_group: int, n_drops: int
) -> tuple[np.ndarray, float, float]:
    """Frame coefficients of the uniform least-squares slope, in frame units.

    A group averages ``n_frames_per_group`` consecutive frames; frame ``m`` holds
    the cumulative charge ``N(m) = sum_{k <= m} dN_k`` of independent Poisson
    increments ``dN_k`` (frame 0 is the reset). The group means are fitted by a
    straight line with a free intercept, equal weights. The slope is
    ``sum_g w_g y_g`` with ``w_g = (u_g - mean u) / sum (u - mean u)**2`` for the
    mean frame index ``u_g`` of each group, so it is a fixed combination
    ``sum_k c_k dN_k`` of the increments. That combination makes the covariance
    between groups exact (a later group contains every earlier increment).

    Args:
        n_groups: Number of groups in the ramp, at least two.
        n_frames_per_group: Frames averaged into each group.
        n_drops: Frames skipped between groups.

    Returns:
        ``c`` of shape ``(n_frames,)`` with ``sum c = 1``, ``sum c**2`` (the shot
        term, in 1 / frame) and ``sum w**2 / n_frames_per_group`` (the read term).
    """
    nf, group_step = n_frames_per_group, n_frames_per_group + n_drops
    n_total = (n_groups - 1) * group_step + nf
    start = np.arange(n_groups) * group_step
    u = start + (nf + 1) / 2.0
    w = (u - u.mean()) / np.sum((u - u.mean()) ** 2)
    # Index zero is the first frame after reset. Each increment contributes
    # to its own read and all later reads, including across dropped frames.
    frame_weights = np.zeros(n_total)
    frame_weights[start[:, None] + np.arange(nf)] = w[:, None] / nf
    c = np.cumsum(frame_weights[::-1])[::-1]
    return c, float(np.sum(c**2)), float(np.sum(w**2) / nf)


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
    noise independent per read. It omits 1/f noise, nonlinearity, saturation and
    cosmic-ray jumps, and requires zero clock-induced charge and unit excess
    noise factor because their per-frame variance is not modeled here. Its
    detector refuses aperture rates (the aperture moments are the co-added law).

    Attributes:
        n_groups: Groups per integration, at least two.
        n_frames_per_group: Frames averaged into one group.
        n_drops: Frames skipped between groups.
    """

    n_groups: int = eqx.field(static=True)
    n_frames_per_group: int = eqx.field(static=True, default=1)
    n_drops: int = eqx.field(static=True, default=0)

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
        return f"ramp-g{self.n_groups}-f{self.n_frames_per_group}-d{self.n_drops}"

    def _coefficients(self):
        return _ramp_weights(self.n_groups, self.n_frames_per_group, self.n_drops)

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
        # them is Poisson with their total mean. JAX's default float32
        # rejection test distorts the variance at high counts.
        increments = jax.random.poisson(
            key,
            (rate * frame_time * count)[None],
            shape=coefficients.shape + rate.shape,
            method="approximate",
        ).astype(rate.dtype)
        weights = coefficients.reshape(coefficients.shape + (1,) * rate.ndim)
        return self.effective_frames * jnp.sum(weights * increments, axis=0)

    @override
    def read_variance(self, plan, like, read):
        count = align_offset(plan.n_frames.astype(like.dtype), like.shape)
        _, _, read_term = self._coefficients()
        return (
            (self.effective_frames**2)
            * read_term
            * count
            * jnp.asarray(read, dtype=like.dtype) ** 2
        )
