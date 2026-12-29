"""Photon counting: every frame of a pixel either passes a threshold or does not.

An electron-multiplying register turns the few electrons of a short frame into thousands
before they are read, so the read noise hardly matters. The gain of one electron is
random, and the threshold removes that randomness: a frame counts once or not at all.
Two electrons in one frame count once too, so the mean count is not linear in the light.
The record is the number of frames that counted, whose law is binomial.
"""

from typing import ClassVar, NamedTuple, override

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.leaves import as_float_leaf, is_concrete, require_range
from hwoutils.precision import require_float64
from hwoutils.status import (
    HEAD_ACCURACY,
    INFEASIBLE_RATE,
    INVALID_SETTING,
    NONFINITE,
    as_status,
    is_unknown,
)
from jax import Array
from jax.scipy.special import log_ndtr, ndtr
from jax.typing import ArrayLike
from optixstuff import FramePlan
from priorities import AbstractLaw, GridNoise

from chargedup._emccd import count_log_prob, count_logs, count_moments, draw_counts
from chargedup.integration import AbstractPixelArray
from chargedup.readout import CoaddedReadout

# Sums over up to 64 electrons, 48 nodes on each panel of the read noise. They reach the
# accuracy from 1e-12 to 35 electrons in a frame, with thresholds up to one gain.
_ELECTRONS, _ORDER = 64, 48
_ACCURACY = 1e-9  # tol: algorithm, relative error of both outcomes of a frame

# The fewest light electrons that add a count in the best frame. Without clock-induced
# charge ever shorter frames are better, and this loses 1 percent of the information.
_LEAST = 0.02  # tol: algorithm, electrons per frame
_STEPS = 24  # Newton steps from the right of the root, which all cases reach by 16.


class CountScore(NamedTuple):
    """The score of recorded counts.

    Attributes:
        log_prob: Log probability of the recorded pixels, a scalar. Negative infinity if
            one of them is not predicted, and NaN if a recorded value is not finite.
        status: Status words of the law and the data, combined over the recorded pixels.
    """

    log_prob: Array
    status: Array


class CountingLaw(AbstractLaw):
    """Independent binomial counts, one per pixel, at fixed unknowns.

    The electrons of a frame are Poisson. The register gives each one an exponential
    gain, Gaussian read noise follows, and the frame counts if the result is above the
    threshold.

    What pixels or exposures share, such as a calibration, a drift or a star image, is
    a free value of the fit: it changes ``electrons``, and its prior is one more term of
    the density. Counts are not Gaussian given the light, so no shared unknown can be
    integrated out in closed form.

    Attributes:
        electrons: Mean electrons per frame that enter the register, for each pixel,
            with the dark current and the clock-induced charge.
        status: Status words of the prediction, which broadcast to that shape.
        frames: Whole number of frames, a scalar.
        em_gain: Mean output electrons per electron, a scalar.
        threshold_e: A frame counts above this many output electrons, a scalar.
        read_noise_e: Read noise in output electrons rms, a scalar.
    """

    electrons: Array = eqx.field(converter=as_float_leaf)
    status: Array = eqx.field(converter=as_status)
    frames: Array = eqx.field(converter=as_float_leaf)
    em_gain: Array = eqx.field(converter=as_float_leaf)
    threshold_e: Array = eqx.field(converter=as_float_leaf)
    read_noise_e: Array = eqx.field(converter=as_float_leaf)

    def __check_init__(self):
        """Refuse status words that are not one per pixel, or one for all."""
        jnp.broadcast_to(self.status, self.electrons.shape)

    def _outcomes(self):
        """Log chances that a frame counts and does not, and the status of both."""
        # A fit may put anything into these, and the constructors do not see it.
        settings = jnp.stack((self.em_gain, self.threshold_e, self.read_noise_e))
        valid = jnp.all(jnp.isfinite(settings) & (settings >= 0)) & (self.em_gain > 0)
        gain = jnp.where(valid, self.em_gain, 1.0)
        broken = ~jnp.isfinite(self.electrons)
        negative = self.electrons < 0
        # So much light is never resolved, and its logs would overflow.
        flooded = self.electrons > 2 * _ELECTRONS
        log_hit, log_miss, unresolved = count_logs(
            jnp.where(broken | negative | flooded, 1.0, self.electrons),
            jnp.where(valid, self.threshold_e, 0.0) / gain,
            jnp.where(valid, self.read_noise_e, 0.0) / gain,
            _ELECTRONS,
            _ORDER,
            _ACCURACY,
        )
        whole = (self.frames >= 0) & (self.frames == jnp.floor(self.frames))
        whole = whole & jnp.isfinite(self.frames)
        words = (
            jnp.where(valid & whole, 0, INVALID_SETTING)
            | jnp.where(broken, NONFINITE, 0)
            | jnp.where(negative, INFEASIBLE_RATE, 0)
            | jnp.where(unresolved | flooded, HEAD_ACCURACY, 0)
        )
        return log_hit, log_miss, self.status | words.astype(jnp.int32)

    def moments(self) -> tuple[Array, Array]:
        """Return the mean and variance of the counts, NaN where unknown."""
        log_hit, log_miss, status = self._outcomes()
        moments = count_moments(self.frames, log_hit, log_miss)
        return tuple(jnp.where(is_unknown(status), jnp.nan, x) for x in moments)

    @override
    def sample(self, key: Array) -> Array:
        """Draw the counts, NaN where the prediction is unknown."""
        log_hit, log_miss, status = self._outcomes()
        counts = draw_counts(key, self.frames, log_hit, log_miss)
        return jnp.where(is_unknown(status), jnp.nan, counts)

    @override
    def log_prob(self, value: Array) -> Array:
        """Return the log probability of counts, all of them good.

        It is minus infinity for a value that is no count. ``given`` leaves out bad
        pixels and says why a score is refused.
        """
        return self.given(value, 0).log_prob

    def given(self, data: Array, status: ArrayLike) -> CountScore:
        """Score recorded counts, as ``priorities.SetLaw.given`` scores a Gaussian.

        Args:
            data: Recorded counts, in the shape of ``electrons``.
            status: Status words of the data, integers that broadcast to that shape. A
                pixel that they call unknown is left out, whatever it holds.

        Returns:
            The log probability and the status.
        """
        if jnp.shape(data) != self.electrons.shape:
            raise ValueError(
                f"data have shape {jnp.shape(data)}, the law {self.electrons.shape}"
            )
        log_hit, log_miss, predicted = self._outcomes()
        words = jnp.broadcast_to(as_status(status), self.electrons.shape)
        recorded = ~is_unknown(words)
        good = recorded & ~is_unknown(predicted)
        broken = jnp.any(recorded & ~jnp.isfinite(data))
        # The logs of a pixel that is left out may be infinite, and so their slopes.
        value = count_log_prob(
            jnp.where(good, data, 0.0),
            self.frames,
            jnp.where(good, log_hit, -1.0),
            jnp.where(good, log_miss, -1.0),
        )
        reason = jnp.bitwise_or.reduce(
            jnp.where(recorded, words | predicted, 0), axis=None
        )
        total = jnp.sum(jnp.where(good, value, 0.0))
        total = jnp.where(is_unknown(reason), -jnp.inf, total)
        return CountScore(
            jnp.where(broken, jnp.nan, total),
            reason | jnp.where(broken, NONFINITE, 0),
        )


class CountingDetector(AbstractPixelArray):
    """An electron-multiplying array whose record is the number of frames that counted.

    ``read_out`` and ``noise`` are the exact mean and variance of that number, and
    ``law`` its binomial law. The light must not change between the frames of a plan.
    Add all light of a pixel before it is counted.

    A Gaussian with that mean and variance is an approximation. In a fit hold the
    variance at a model of the light: taken from the same data or from the trial it
    makes the errors too small at a few counts per pixel. A threshold of five standard
    deviations needs ``law`` below about 1,000 counts in the sum.

    A frame counts once, whatever it holds. So a bright pixel has nothing left to say
    long before it fills up: at 5 electrons and a threshold of 0.3 times the gain all
    but 2 percent of the frames count, and above 35 ``status`` is ``HEAD_ACCURACY``.
    ``full_well_e`` of the hardware matters where it is less than that, as for a
    register that overflows.

    The mean bends where a frame often holds two electrons. ``pull_back`` follows its
    tangent at the given charge, which should hold all the light but the planet's. The
    signal of a planet with ``x`` electrons per frame is then too large by a fraction of
    up to about ``x / 2``.

    Left out are the charge that is lost on its way to the register, the charge that is
    born inside it, the frames that cosmic rays spoil and the finite number of stages.
    The first two are the largest.

    Attributes:
        em_gain: Mean output electrons per electron, a scalar.
        threshold_e: A frame counts above this many output electrons, a scalar.
    """

    gaussian_reads: ClassVar[bool] = False
    em_gain: Array = eqx.field(converter=as_float_leaf, kw_only=True)
    threshold_e: Array = eqx.field(converter=as_float_leaf, kw_only=True)

    def __check_init__(self):
        """Reject what a counted frame cannot carry."""
        h = self.hardware
        require_float64("counting detector", self.em_gain, self.threshold_e)
        scalars = (self.em_gain, self.threshold_e, h.read_noise_e_rms)
        if any(value.ndim for value in scalars):
            raise ValueError(
                "one register needs a scalar gain, threshold and read noise"
            )
        require_range("em_gain", self.em_gain, 0.0, open_low=True)
        require_range("threshold_e", self.threshold_e, 0.0)
        if h.ipc is not None or type(h.readout) is not CoaddedReadout:
            raise ValueError("a register reads uncoupled pixels, frame by frame")
        excess = h.excess_noise_factor_sq
        if is_concrete(excess) and np.any(np.asarray(excess) != 1):
            raise ValueError("the threshold removes the excess noise: leave it at one")

    def best_frame_time_s(self, electrons_per_s: ArrayLike) -> Array:
        """Return the frame time that measures a faint source in the least time.

        A short frame holds mostly clock-induced charge, and each read costs its time
        where it cannot overlap the next frame. A long frame holds two electrons that
        count once. The result is the frame time with the most information about a
        small change of the light in a given stretch of observatory time::

            frame = detector.best_frame_time_s(electrons_per_s)
            plan = FramePlan(frame, jnp.floor(total_s / (frame + read_s)))

        It treats each electron as adding a count on its own, with the chance that it
        passes the threshold through the register and the read noise. That is exact for
        no threshold and no read noise. At the threshold of five read noises that
        counting uses it costs under 1 percent of the noise, and 5 percent where the
        read noise is as much as a fifth of the gain.

        Args:
            electrons_per_s: Photoelectrons per pixel per second from all the light,
                without the dark current, which the detector adds. A scalar, one per
                band, or a map that broadcasts against the dark current.

        Returns:
            Seconds, in the broadcast shape of the rate, the dark current and the
            clock-induced charge. Infinite where no electron arrives.
        """
        h = self.hardware
        rate = jnp.asarray(electrons_per_s)
        require_float64("the best frame time", rate)
        dark = h.dark_current_e_per_pixel_s
        cic = h.clock_induced_charge_e_per_pixel_frame
        total = rate + (self._window(dark, 0) if dark.ndim else dark)
        if cic.ndim:
            cic = self._window(cic, 0)
        noise = h.read_noise_e_rms
        noisy = noise > 0
        scaled = self.threshold_e / jnp.where(noisy, noise, 1.0)
        spread = noise / self.em_gain
        # The chances that read noise alone counts, and that one electron adds a count.
        false = jnp.where(noisy, ndtr(-scaled), 0.0)
        log_pass = spread**2 / 2 - self.threshold_e / self.em_gain
        log_pass += jnp.where(noisy, log_ndtr(scaled - spread), 0.0)
        passes = jnp.exp(log_pass - jnp.log1p(-false))
        # In one frame: c counts that no light makes, and u from the light. A read adds
        # the time in which v would have come.
        c = passes * cic - jnp.log1p(-false)
        per_s = passes * total
        v = per_s * (0.0 if h.overlaps_read else h.read_time_s)

        def residual(u):
            """Zero where the information per time is largest, and concave."""
            counted = -jnp.expm1(-(u + c))
            slope = counted + (u + 2 * v) * jnp.exp(-(u + c)) - 2 * u - v
            return (u + 2 * v) * counted - u * (u + v), slope

        u = jnp.full(jnp.broadcast_shapes(c.shape, v.shape), 2.0, rate.dtype)
        for _ in range(_STEPS):
            value, slope = residual(u)
            u = jnp.maximum(u - value / slope, _LEAST)
        # Each step from the root itself carries one more order of derivatives.
        u = jax.lax.stop_gradient(u)
        for _ in range(2):
            value, slope = residual(u)
            u = u - value / slope
        u = jnp.where(u > _LEAST, u, _LEAST)
        lit = per_s > 0
        return jnp.where(lit, u / jnp.where(lit, per_s, 1.0), jnp.inf)

    def _law(self, total, plan, status):
        frames = plan.n_frames.astype(total.dtype)
        words = jnp.broadcast_to(as_status(status), total.shape)
        words = words | self._well_status(total, plan)
        return CountingLaw(
            # No frames hold no charge, and then no counts.
            (total / jnp.where(frames > 0, frames, 1.0))[None],
            (words | self._settings_status(plan))[None],
            frames,
            self.em_gain,
            self.threshold_e,
            self.hardware.read_noise_e_rms,
        )

    @override
    def law(self, charge: Array, plan: FramePlan, status: ArrayLike) -> CountingLaw:
        """Return the binomial law of the counts.

        A trial may make the photocharge slightly negative. The law holds as long as the
        dark and clock-induced electrons keep the sum positive, and refuses otherwise.
        """
        self._check_charge(charge)
        return self._law(charge + self.dark_charge(plan), plan, status)

    @override
    def draw(
        self,
        key: Array,
        charge: Array,
        plan: FramePlan,
        noise: GridNoise | None = None,
    ) -> Array:
        """Draw the counts from their law, which leaves no room for another noise."""
        if noise is not None:
            raise ValueError("a counting detector draws from its own law only")
        return self.law(charge, plan, 0).sample(key)[0]

    @override
    def status(self, charge: Array, plan: FramePlan) -> Array:
        return self.law(charge, plan, 0)._outcomes()[2][0]

    @override
    def read_out(self, charge: Array, plan: FramePlan) -> Array:
        """Return the mean number of frames that count."""
        return self.law(charge, plan, 0).moments()[0][0]

    @override
    def noise(self, charge: Array, plan: FramePlan) -> GridNoise:
        """Return the variance of the number of frames that count."""
        variance = self.variance(charge, plan)
        return GridNoise(jnp.zeros_like(variance), variance)

    @override
    def variance(self, charge: Array, plan: FramePlan) -> Array:
        return self.law(charge, plan, 0).moments()[1][0]

    @override
    def response_per_electron(self, charge: Array, plan: FramePlan) -> Array:
        """The slope of the counts, since no pixel is coupled to another."""
        return self.push_forward(jnp.ones_like(charge), charge, plan)

    def _tangent(self, charge, plan):
        """Moments of the counts and their slopes in the charge of the same pixel."""
        self._check_charge(charge)
        total = charge + self.dark_charge(plan)

        def moments(total):
            return jnp.concatenate(self._law(total, plan, 0).moments())

        moments, slopes = jax.jvp(moments, (total,), (jnp.ones_like(total),))
        # The moments are NaN where the status is unknown.
        known = ~jnp.isnan(moments[0])
        return total, known, moments, jnp.where(known, slopes, 0.0)

    @override
    def read_terms(self, charge: Array, plan: FramePlan) -> Array:
        """Where the tangents of the mean and the variance cross zero charge.

        They hold the frames that read noise alone makes count, and the bend of the
        moments between no charge and the given one.
        """
        total, known, moments, slopes = self._tangent(charge, plan)
        return jnp.where(known, moments - slopes * total, 0.0)

    @override
    def pull_back(
        self, weights: Array, charge: Array, plan: FramePlan
    ) -> tuple[Array, Array, Array]:
        """Pull an aperture back along the tangents of the moments at the charge.

        The variance falls with more light where more than half of the frames count, so
        its weights can be negative.
        """
        _, known, _, slopes = self._tangent(charge, plan)
        w = self._used_weights(weights, known)
        read = jnp.stack((w, w**2))
        return self._pull_light(slopes * read), slopes * read, read
