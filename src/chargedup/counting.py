"""Photon counting: every frame of a pixel either passes a threshold or does not.

An electron-multiplying register turns the few electrons of a short frame into thousands
before they are read, so the read noise hardly matters. The gain of one electron is
random, and the threshold removes that randomness: a frame counts once or not at all.
Two electrons in one frame count once too, so the mean count is not linear in the light.
The record is the number of frames that counted, whose law is binomial.
"""

from typing import override

import equinox as eqx
import jax
import jax.numpy as jnp
from hwoutils.leaves import as_float_leaf, is_concrete, require_range
from hwoutils.precision import require_float64
from hwoutils.status import NONFINITE, is_unknown
from jax import Array
from jax.typing import ArrayLike
from optixstuff import HEAD_ACCURACY, FramePlan
from optixstuff.status import INFEASIBLE_RATE
from priorities import AbstractLaw, GridNoise

from chargedup._emccd import count_log_prob, count_logs, count_moments, draw_counts
from chargedup.integration import AbstractPixelArray
from chargedup.readout import CoaddedReadout

# Sums over up to 64 electrons, 48 nodes on each panel of the read noise. They reach the
# accuracy from no light to 35 electrons in a frame, with thresholds up to one gain.
_ELECTRONS, _ORDER = 64, 48
_ACCURACY = 1e-9  # tol: algorithm, relative error of both outcomes of a frame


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
        electrons: Mean electrons per frame that enter the register, ``(ny, nx)``, with
            the dark current and the clock-induced charge.
        status: Status words of the prediction, same shape.
        frames: Whole number of frames, a scalar.
        threshold: Threshold in units of the mean gain, a scalar.
        read_noise: Read noise in units of the mean gain, a scalar.
    """

    electrons: Array = eqx.field(converter=as_float_leaf)
    status: Array = eqx.field(converter=lambda words: jnp.asarray(words, jnp.int32))
    frames: Array = eqx.field(converter=as_float_leaf)
    threshold: Array = eqx.field(converter=as_float_leaf)
    read_noise: Array = eqx.field(converter=as_float_leaf)

    def _outcomes(self):
        """Log chances that a frame counts and does not, and the status of both."""
        broken = ~jnp.isfinite(self.electrons)
        negative = self.electrons < 0
        log_hit, log_miss, unresolved = count_logs(
            jnp.where(broken | negative, 1.0, self.electrons),
            self.threshold,
            self.read_noise,
            _ELECTRONS,
            _ORDER,
            _ACCURACY,
        )
        words = (
            jnp.where(broken, NONFINITE, 0)
            | jnp.where(negative, INFEASIBLE_RATE, 0)
            | jnp.where(unresolved, HEAD_ACCURACY, 0)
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
        return self.given(value, 0)[0]

    def given(self, data: Array, status: ArrayLike) -> tuple[Array, Array]:
        """Score recorded counts, as ``priorities.SetLaw.given`` scores a Gaussian.

        Args:
            data: Recorded counts, ``(ny, nx)``.
            status: Status words of the data, which broadcast to that shape. A pixel
                that they call unknown is left out, whatever it holds.

        Returns:
            The log probability, a scalar, and the combined status of the recorded
            pixels. The score is minus infinity if a recorded pixel is not predicted,
            and NaN if a recorded value is not finite.
        """
        if jnp.shape(data) != self.electrons.shape:
            raise ValueError(
                f"data have shape {jnp.shape(data)}, the law {self.electrons.shape}"
            )
        log_hit, log_miss, predicted = self._outcomes()
        words = jnp.asarray(status, jnp.int32)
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
        return (
            jnp.where(broken, jnp.nan, total),
            reason | jnp.where(broken, NONFINITE, 0),
        )


class CountingDetector(AbstractPixelArray):
    """An electron-multiplying array whose record is the number of frames that counted.

    ``read_out`` and ``noise`` are the exact mean and variance of that number, and
    ``law`` its binomial law. The light must not change between the frames of a plan.

    A Gaussian with that mean and variance gives a flux and its error at any count, if
    the variance is held fixed in a fit. The tail that decides a detection is another
    matter: five standard deviations are exceeded 30 times too often at 10 counts in the
    sum, 5 times at 100 and 1.7 times at 1,000 (at 0.05 counts per frame).

    The mean bends where a frame often holds two electrons. ``pull_back`` follows its
    tangent at the given charge, which should hold all the light but the planet's. The
    signal of a planet with ``x`` electrons per frame is then too large by a fraction of
    up to ``x / 2``.

    Attributes:
        em_gain: Mean output electrons per electron, a scalar.
        threshold_e: A frame counts above this many output electrons, a scalar.
    """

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
        if is_concrete(h.excess_noise_factor_sq) and jnp.any(
            h.excess_noise_factor_sq != 1
        ):
            raise ValueError("the threshold removes the excess noise: leave it at one")

    def _law(self, total, plan, status):
        frames = plan.n_frames.astype(total.dtype)
        return CountingLaw(
            total / frames,
            jnp.broadcast_to(status, total.shape),
            frames,
            self.threshold_e / self.em_gain,
            self.hardware.read_noise_e_rms / self.em_gain,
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
    def read_out(self, charge: Array, plan: FramePlan) -> Array:
        """Return the mean number of frames that count."""
        return self.law(charge, plan, 0).moments()[0]

    @override
    def noise(self, charge: Array, plan: FramePlan) -> GridNoise:
        """Return the variance of the number of frames that count."""
        variance = self.law(charge, plan, 0).moments()[1]
        return GridNoise(jnp.zeros_like(variance), variance)

    def _tangent(self, charge, plan):
        """Moments of the counts and their slopes in the charge of the same pixel."""
        self._check_charge(charge)
        total = charge + self.dark_charge(plan)

        def moments(total):
            return jnp.stack(self._law(total, plan, 0).moments())

        return (total, *jax.jvp(moments, (total,), (jnp.ones_like(total),)))

    @override
    def read_terms(self, charge: Array, plan: FramePlan) -> Array:
        """Where the tangents of the mean and the variance cross zero charge.

        They hold the frames that read noise alone makes count, and the bend of the
        moments between no charge and the given one.
        """
        total, moments, slopes = self._tangent(charge, plan)
        return moments - slopes * total

    @override
    def pull_back(
        self, weights: Array, charge: Array, plan: FramePlan
    ) -> tuple[Array, Array, Array]:
        """Pull an aperture back along the tangents of the moments at the charge.

        The variance falls with more light where more than half of the frames count, so
        its weights can be negative.
        """
        w = self._check_weights(weights)
        _, _, slopes = self._tangent(charge, plan)
        read = jnp.stack((w, w**2))
        return self._pull_light(slopes * read), slopes * read, read
