"""Threshold probabilities for a Poisson input and an ideal EM register."""

from functools import lru_cache, partial
from math import lgamma, log, sqrt
from typing import ClassVar, Literal, final

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.scipy.special as jsp
import numpy as np
from hwoutils.leaves import as_float_leaf, require_range
from hwoutils.precision import float_dtype, require_float64
from hwoutils.provenance import build_stamps, check_stamps
from jaxtyping import Array
from optixstuff import (
    HEAD_ACCURACY,
    AbstractFrameDetector,
    align_band,
    check_electrons,
    diagonal_slopes,
    finish_status,
    moment_rate,
    offset_mean,
    per_pixel_rate,
    require_concrete_offset,
)
from optixstuff.information import _DiagonalInformation
from optixstuff.rates import _rate_status


@lru_cache
def _legendre_rule(order):
    """Tabulate a fixed composite rule on [0, 1] before tracing its operands."""
    nodes, weights = np.polynomial.legendre.leggauss(order)
    panels = 4
    nodes = ((nodes + 1) / 2 + np.arange(panels)[:, None]) / panels
    return nodes.ravel(), np.tile(weights / (2 * panels), panels)


def _poisson_masses(mean, cut):
    """Return masses through cut, keeping every Taylor term at an empty register."""
    n = jnp.arange(cut + 1, dtype=mean.dtype)
    x = mean[..., None]
    large = x > 1
    masses = jnp.exp(n * jnp.log(jnp.where(large, x, 1.0)) - x - jsp.gammaln(n + 1))
    # At small x, differentiating exp(n log(x)) twice cancels terms of
    # order 1/x for n=1. The running product x^n / n! has no such terms,
    # and its factors are bounded by one throughout this branch.
    y = jnp.where(large, 0.0, x)
    terms = jnp.concatenate((jnp.ones_like(y), y / jnp.maximum(n[1:], 1.0)), axis=-1)
    return jnp.where(large, masses, jnp.exp(-y) * jnp.cumprod(terms, axis=-1))


def _gamma_tails(x, cut):
    """Both regularized integer gamma tails, accumulated from positive masses."""
    mass = _poisson_masses(x, cut - 1)
    # Gamma(n, 1) > x iff fewer than n events have occurred by Poisson time x.
    survival = jnp.cumsum(mass, axis=-1)
    tail = jsp.gammainc(float(cut), jnp.where(x > 0, x, 1.0))
    tail = jnp.where(x > 0, tail, 0.0)
    following = jnp.concatenate((mass[..., 1:], tail[..., None]), axis=-1)
    cdf = jnp.cumsum(following[..., ::-1], axis=-1)[..., ::-1]
    return survival, cdf


def _read_integral(threshold, sigma, cut, order):
    """Conditional hit/miss tables and an absolute integration error bound."""
    # All register outputs and read noise here are in units of the EM gain.
    noisy = sigma > 0
    split = threshold / jnp.where(noisy, sigma, 1.0)
    boundary = jnp.clip(split, -14.0, 14.0)
    width = boundary + 14.0
    upper_width = 14.0 - boundary
    nodes, weights = _legendre_rule(order)
    z = -14.0 + width[..., None] * nodes
    weight = width[..., None] * weights * jnp.exp(-0.5 * z**2) / np.sqrt(2 * np.pi)
    x = jnp.maximum(threshold[..., None] - sigma[..., None] * z, 0.0)
    survival, cdf = _gamma_tails(x, cut)
    false_hit = jsp.ndtr(-split)
    false_miss = jsp.ndtr(split)
    # Above the split every nonempty register counts. The integrand on
    # that piece is just the Gaussian density of the read noise.
    upper_z = boundary[..., None] + upper_width[..., None] * nodes
    read_only = (
        upper_width
        * jnp.sum(weights * jnp.exp(-0.5 * upper_z**2), axis=-1)
        / np.sqrt(2 * np.pi)
    )
    register_hit = jnp.sum(weight[..., None] * survival, axis=-2)
    hit = read_only[..., None] + register_hit
    miss = jnp.sum(weight[..., None] * cdf, axis=-2)

    # The smooth integrands extend to the complex plane. On a radius-r
    # circle about each real abscissa, |normal density| <= exp(r^2/2)
    # and |gamma survival| <= exp(2*r*sigma), by the finite Poisson sum.
    # Cauchy's derivative bound in the order-m Gauss-Legendre remainder
    # gives the following bound summed over four equal panels. The two
    # Gaussian tails omitted from the smooth integral cost <= 2 Phi(-14).
    r = sqrt(2 * order)
    log_coeff = (
        4 * lgamma(order + 1)
        - 2 * lgamma(2 * order + 1)
        - log(2 * order + 1)
        + log(2)
        + r**2 / 2
    )
    # The two smooth intervals together have length 28 sigma.
    gl_error = 28.0 * jnp.exp(
        log_coeff
        + 2 * r * sigma
        + 2 * order * jnp.log(jnp.maximum(width, upper_width) / (4 * r))
    )
    error = gl_error + 2 * jsp.ndtr(-14.0)

    direct_hit, direct_miss = _gamma_tails(jnp.maximum(threshold, 0.0), cut)
    hit = jnp.where(noisy[..., None], hit, direct_hit)
    miss = jnp.where(noisy[..., None], miss, direct_miss)
    atom_hit = jnp.where(noisy, false_hit, threshold < 0)
    atom_miss = jnp.where(noisy, false_miss, threshold >= 0)
    return (
        jnp.concatenate((atom_hit[..., None], hit), axis=-1),
        jnp.concatenate((atom_miss[..., None], miss), axis=-1),
        jnp.where(noisy, error, 0.0),
        jnp.where(
            noisy,
            register_hit[..., 0],
            jnp.where(threshold >= 0, direct_hit[..., 0], 0.0),
        ),
    )


def _scaled_log(value):
    """Log of a positive value whose derivatives stay finite when it is tiny.

    The value is multiplied by its own detached reciprocal before the log, so
    the squared reciprocal that reverse and forward differentiation form for a
    plain log never underflows at a probability of 1e-175 or less.
    """
    reciprocal = jax.lax.stop_gradient(1.0 / value)
    return jnp.log(value * reciprocal) - jnp.log(reciprocal)


def _log_fraction(mass, other):
    """Log of a normalized positive sum, preserving log masses near zero."""
    safe = jnp.where(mass > 0, mass, 1.0)
    total = jnp.where(mass + other > 0, mass + other, 1.0)
    log_small = _scaled_log(safe) - _scaled_log(total)
    large = mass >= other
    # In the inactive branch reverse AD must not form 0 / tiny_mass**2.
    log_large = -jnp.log1p(jnp.where(large, other, 0.0) / jnp.where(large, safe, 1.0))
    return jnp.where(mass > 0, jnp.where(mass < other, log_small, log_large), -jnp.inf)


def _subnormal(value):
    """Exponent-field test that survives flush-to-zero comparisons."""
    bits = jax.lax.bitcast_convert_type(value, jnp.int64)
    magnitude = bits & jnp.int64(0x7FFFFFFFFFFFFFFF)
    return (magnitude != 0) & (magnitude < jnp.int64(0x0010000000000000))


@partial(jax.jit, static_argnames=("cut", "order"))
def count_logs(lam, threshold, sigma, cut, order, accuracy):
    """Evaluate bracketed Poisson mixtures for both binomial outcomes.

    Args:
        lam: Nonnegative mean number of input electrons.
        threshold: Output threshold in register gains.
        sigma: Gaussian output noise in register gains rms.
        cut: Final electron multiplicity in the explicit sum.
        order: Gauss-Legendre order per panel.
        accuracy: Relative budget on the hit and miss probabilities.

    Returns:
        Log hit probability, log miss probability and an accuracy-failure mask.
    """
    threshold, sigma = jnp.broadcast_arrays(threshold, sigma)
    hits, misses, error, first_increment = _read_integral(threshold, sigma, cut, order)
    masses = _poisson_masses(lam, cut)
    omitted = jsp.gammainc(float(cut + 1), jnp.where(lam > 0, lam, 1.0))
    omitted = jnp.where(lam > 0, omitted, 0.0)
    # Clamp the omitted electron counts to cut. This gives a lower hit
    # bound and an upper miss bound, with the same absolute bracket width.
    hit = jnp.sum(masses * hits, axis=-1) + omitted * hits[..., -1]
    miss = jnp.sum(masses * misses, axis=-1) + omitted * misses[..., -1]
    precision = jnp.finfo(float_dtype())
    # XLA may flush subnormal summands even when their sum is normal.
    # Count the positive gamma/Poisson terms on all read-noise nodes.
    underflow = (cut + 1) * (4 * order + 2) * precision.tiny
    radius = omitted * misses[..., -1] + 2 * (-jnp.expm1(-lam)) * error + underflow
    smaller = jnp.minimum(hit, miss)
    # The lower end of either interval is >= smaller - radius. Allow
    # roundoff in the positive sums and in their common normalization.
    rounding = (8 * cut + 16 * order) * precision.eps
    lower = smaller - radius
    # The Poisson derivative is the average of S[n+1]-S[n]. Clamping drops
    # all increments starting at n=cut, each bounded by the miss at cut.
    # Its first retained term alone bounds the true slope from below. Use
    # the integral for S[1]-S[0] directly to keep a small increment intact.
    slope_lower = masses[..., 0] * (first_increment - error)
    slope_radius = (masses[..., -1] + omitted) * misses[..., -1] + 4 * error + underflow
    relative_error = 2 * radius / jnp.where(
        lower > 0, lower, 1.0
    ) + 2 * slope_radius / jnp.where(slope_lower > 0, slope_lower, 1.0)
    failed = ~(
        (lower > 0) & (slope_lower > 0) & (relative_error + rounding <= accuracy)
    )
    log_hit, log_miss = _log_fraction(hit, miss), _log_fraction(miss, hit)

    # With no read noise, a nonpositive threshold leaves just the input
    # atom. Its missed-frame log mass remains representable at any rate.
    simple = (sigma == 0) & (threshold <= 0)
    any_electron = -jnp.expm1(-lam)
    log_any = jnp.log(jnp.where(any_electron > 0, any_electron, 1.0))
    # expm1(-lam) rounds to -1 at high occupancy. Keep the log and its
    # derivative via the ratio of the two positive masses there.
    empty = jnp.exp(-lam)
    log_any = jnp.where(
        lam > 1, -jnp.log1p(empty / jnp.where(lam > 1, any_electron, 1.0)), log_any
    )
    strict_hit = jnp.where(threshold < 0, 0.0, jnp.where(lam > 0, log_any, -jnp.inf))
    strict_miss = jnp.where(threshold < 0, -jnp.inf, -lam)
    log_hit = jnp.where(simple, strict_hit, log_hit)
    log_miss = jnp.where(simple, strict_miss, log_miss)
    forced_miss = (sigma == 0) & (lam == 0) & (threshold >= 0)
    analytic_failed = (
        (threshold == 0)
        & (lam > 0)
        & ((empty < precision.tiny) | (accuracy < 8 * precision.eps))
    )
    # A subnormal rate compares equal to zero on flushing hardware, so its
    # hit probability would be certified as exactly zero. Refuse it.
    unresolved = _subnormal(lam)
    return (
        log_hit,
        log_miss,
        unresolved | jnp.where(simple, analytic_failed, failed & ~forced_miss),
    )


_STIRLING = (
    1.0 / 12.0,
    -1.0 / 360.0,
    1.0 / 1260.0,
    -1.0 / 1680.0,
    1.0 / 1188.0,
)


def _stirling_error(n):
    """Log n! - log(sqrt(2 pi n) (n / e)^n), by series above 15 and exactly below."""
    small = n <= 15.0
    safe = jnp.where(small, 15.5, n)
    inverse = 1.0 / safe
    square = inverse * inverse
    series = inverse * sum(
        coefficient * square**power for power, coefficient in enumerate(_STIRLING)
    )
    exact_n = jnp.where(small, n, 1.0)
    exact = (
        jsp.gammaln(exact_n + 1.0)
        - (exact_n + 0.5) * jnp.log(exact_n)
        + exact_n
        - 0.5 * np.log(2 * np.pi)
    )
    return jnp.where(small, exact, series)


def _deviance(x, mean, log_mean):
    """X log(x / mean) + mean - x, by series where the two are close.

    The far branch takes ``log_mean`` so that a mean far below the count never
    forms the quotient, whose derivative overflows.
    """
    close = jnp.abs(x - mean) < 0.1 * (x + mean)
    safe_x = jnp.where(close, x, 1.0)
    safe_mean = jnp.where(close, mean, 1.0)
    v = (safe_x - safe_mean) / (safe_x + safe_mean)
    square = v * v
    series = (safe_x - safe_mean) * v
    term = 2.0 * safe_x * v
    for j in range(1, 14):
        term = term * square
        series = series + term / (2 * j + 1)
    far_x = jnp.where(close, 1.0, x)
    far_mean = jnp.where(close, 1.0, mean)
    far_log_mean = jnp.where(close, 0.0, log_mean)
    far = far_x * (jnp.log(far_x) - far_log_mean) + far_mean - far_x
    return jnp.where(close, series, far)


def binomial_log_mass(count, frames, log_p, log_q):
    """Log binomial mass from the saddle-point form, stable at long exposures.

    The mass is exp(-N KL) times a Stirling prefactor. The deviance terms
    cancel at the mode where the plain sum of a log coefficient and two weighted
    logs loses the whole value: 1e-12 at 2000 frames, order one beyond 1e16.

    Args:
        count: Whole number of hit frames, at least two and at most frames - 2.
        frames: Whole number of frames.
        log_p: Log hit probability per frame.
        log_q: Log miss probability per frame.

    Returns:
        Log mass of the interior counts. Entries with a smaller count or miss
        count, or with a probability below 1e-300, are not meaningful.
    """
    misses = frames - count
    p, q = jnp.exp(log_p), jnp.exp(log_q)
    log_frames = jnp.log(frames)
    saddle = (
        _stirling_error(frames)
        - _stirling_error(count)
        - _stirling_error(misses)
        - _deviance(count, frames * p, log_frames + log_p)
        - _deviance(misses, frames * q, log_frames + log_q)
    )
    prefactor = 0.5 * (
        jnp.log(frames) - jnp.log(count) - jnp.log(misses) - np.log(2 * np.pi)
    )
    return saddle + prefactor


def count_log_prob(count, frames, log_p, log_q):
    """Log probability of counts, minus infinity off the lattice of 0 to frames.

    Args:
        count: Number of hit frames, any real value.
        frames: Whole number of frames.
        log_p: Log hit probability per frame.
        log_q: Log miss probability per frame.
    """
    whole = jnp.rint(count)
    support = (count == whole) & (whole >= 0) & (whole <= frames)
    count = jnp.where(support, whole, 0.0)
    misses = frames - count
    # C(N, k) = 1 / [r B(r, N-r+1)], r=min(k,N-k), for the cases where a
    # probability is too small for the saddle-point form, which needs
    # both frame probabilities as numbers.
    r = jnp.minimum(count, misses)
    safe_r = jnp.where(r > 0, r, 1.0)
    log_choose = jnp.where(
        frames < 4096,
        jsp.gammaln(frames + 1) - jsp.gammaln(count + 1) - jsp.gammaln(misses + 1),
        -jnp.log(safe_r) - jsp.betaln(safe_r, jnp.maximum(count, misses) + 1),
    )
    log_choose = jnp.where(r == 0, 0.0, jnp.where(r == 1, jnp.log(frames), log_choose))
    direct = (
        log_choose
        + count * jnp.where(count > 0, log_p, 0.0)
        + misses * jnp.where(misses > 0, log_q, 0.0)
    )
    # Away from the end counts the saddle-point mass has no cancellation.
    # Either probability near the underflow threshold keeps the direct sum,
    # which has none to lose there.
    interior = (r >= 2) & (log_p > -690.0) & (log_q > -690.0)
    saddle = binomial_log_mass(
        jnp.where(interior, count, 2.0),
        jnp.where(interior, frames, 4.0),
        jnp.where(interior, log_p, -1.0),
        jnp.where(interior, log_q, -1.0),
    )
    return jnp.where(support, jnp.where(interior, saddle, direct), -jnp.inf)


def count_moments(frames, log_p, log_q):
    """Mean and variance of the number of hit frames."""
    # exp(log_p) alone loses the right derivative at the empty-register
    # atom. The miss log resolves small hit probabilities down to zero.
    p = jnp.where(log_p < log_q, -jnp.expm1(log_q), jnp.exp(log_p))
    return frames * p, frames * p * jnp.exp(log_q)


def draw_counts(key, frames, log_p, log_q):
    """Draw the number of hit frames in every pixel, in the shape of log_p."""
    # Sample the rarer outcome to retain misses even when exp(log_p)
    # rounds to unity.
    rare_p = jnp.exp(jnp.minimum(log_q, log_p))
    rare = jax.random.binomial(key, frames, rare_p, dtype=float_dtype())
    return jnp.where(log_q < log_p, frames - rare, rare)


@final
class EMCCDDetector(AbstractFrameDetector):
    """Count frames whose amplified charge plus read noise exceeds a threshold.

    Frames are independent with identical illumination. Rates must be constant
    over the frames of one Observation. Bind each constant segment separately
    for time-varying illumination. Input electrons are Poisson with mean
    (rate + dark) * frame_time + CIC, with CIC referred to the register input.
    An ideal high-gain register produces Gamma(n, scale=em_gain) output for
    n electrons and exactly zero for an empty register. Independent Gaussian
    output read noise precedes strict thresholding. The model excludes charge
    generated partway through the multiplication register. See Basden, Haniff
    and Mackay (2003) and Hirsch et al. (2013).

    The default float64 rule covers 0.01 to 2 input electrons per frame,
    thresholds from 0 to 50 gains and read noise from 0 to 1 gain rms. Other
    settings are accepted when the probability and rate-derivative bounds
    meet accuracy. These include the remaining Poisson tail, Gaussian read
    tails, Gauss-Legendre remainder and floating-point summation allowance.
    HEAD_ACCURACY marks an unresolved probability or rate derivative.
    A deterministic count has a point mass and undefined Fisher information.
    An electronic pedestal translates the count lattice and is held fixed
    for information.

    Attributes:
        observable: Number of frames counted at each pixel.
        law: Exact binomial within the probability accuracy domain.
        aperture_reducible: Thresholding acts on each pixel before summation.
        count_law: Frame counts live on a lattice.
        has_information: The count law supplies expected information.
        has_factor: The count law supplies an information factor.
        em_gain: Mean output electrons per input electron.
        threshold_e: Strict count threshold in output electrons.
        accuracy: Relative error budget for both frame probabilities.
        max_electrons: Last input electron count retained explicitly.
        quadrature_order: Static Gauss-Legendre order on each read-noise panel.
    """

    observable: ClassVar[str] = "counted frame"
    law: ClassVar[Literal["exact"]] = "exact"
    aperture_reducible: ClassVar[bool] = False
    count_law: ClassVar[bool] = True
    has_information: ClassVar[bool] = True
    has_factor: ClassVar[bool] = True
    em_gain: Array
    threshold_e: Array
    accuracy: Array
    max_electrons: int = eqx.field(static=True)
    quadrature_order: int = eqx.field(static=True)

    def __init__(
        self,
        *,
        pixel_scale_arcsec,
        shape,
        em_gain=1000.0,
        threshold_e=100.0,
        accuracy=1e-9,
        max_electrons=64,
        quadrature_order=48,
        **hardware,
    ):
        """Set the register properties and the numerical accuracy domain.

        Args:
            pixel_scale_arcsec: Pixel size in arcsec.
            shape: Pixel dimensions (ny, nx).
            em_gain: Positive register multiplication gain.
            threshold_e: Count threshold in output electrons.
            accuracy: Relative budget for the hit and miss probabilities.
            max_electrons: Positive integer cutoff of the Poisson mixture.
            quadrature_order: Positive integer order of the read integral.
            **hardware: Frame detector QE, registration, timing,
                dark current, input CIC and output read noise settings.
        """
        if "excess_noise_factor_sq" in hardware:
            raise TypeError(
                "EMCCDDetector fixes excess_noise_factor_sq at 2, the ideal "
                "register value, and does not accept it"
            )
        super().__init__(
            pixel_scale_arcsec=pixel_scale_arcsec,
            shape=shape,
            excess_noise_factor_sq=2.0,
            **hardware,
        )
        self.em_gain = as_float_leaf(em_gain)
        self.threshold_e = as_float_leaf(threshold_e)
        require_range("em_gain", self.em_gain, 0.0, open_low=True)
        require_range("threshold_e", self.threshold_e)
        self.accuracy = as_float_leaf(accuracy)
        if self.accuracy.ndim:
            raise ValueError("accuracy must be a scalar")
        require_range(
            "accuracy", self.accuracy, 0.0, 1.0, open_low=True, open_high=True
        )
        for name, value in (
            ("max_electrons", max_electrons),
            ("quadrature_order", quadrature_order),
        ):
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, np.integer))
                or value < 1
            ):
                raise ValueError(f"{name} must be a positive integer")
        self.max_electrons = int(max_electrons)
        self.quadrature_order = int(quadrature_order)

    def count_log_probabilities(self, lam):
        """Compute log hit and miss probabilities for a single frame per pixel.

        Args:
            lam: Expected input electrons per frame, including dark and CIC.

        Returns:
            Log hit probability, log miss probability and an accuracy-failure
            mask, broadcast to the common pixel shape.
        """
        require_float64("EMCCD probability")
        dtype = float_dtype()
        lam = jnp.asarray(lam, dtype=dtype)
        gain = self.em_gain.astype(dtype)
        noise = self.read_noise_e_rms.astype(dtype)
        threshold = self.threshold_e.astype(dtype)
        hardware_ok = (
            jnp.isfinite(gain)
            & (gain > 0)
            & jnp.isfinite(noise)
            & (noise >= 0)
            & jnp.isfinite(threshold)
        )
        ok = jnp.isfinite(lam) & (lam >= 0)
        gain = jnp.where(hardware_ok, gain, 1.0)
        log_p, log_q, failed = count_logs(
            jnp.where(ok, lam, 0.0),
            jnp.where(hardware_ok, threshold, 0.0) / gain,
            jnp.where(hardware_ok, noise, 0.0) / gain,
            self.max_electrons,
            self.quadrature_order,
            self.accuracy,
        )
        return log_p, log_q, failed | ~ok | ~hardware_ok

    def _unresolved_source(self, rates, total):
        """Detect a tiny source whose lost components may exceed its budget."""
        subnormal = jnp.asarray(False)
        for name in rates.component_names():
            component = getattr(rates, name)
            if component.dtype == float_dtype():
                subnormal |= align_band(_subnormal(component), total.ndim)
        # Each flushed component can lose up to the smallest normal rate.
        # A source safely larger than that combined error remains resolved.
        bound = len(rates.component_names()) * jnp.finfo(total.dtype).tiny
        return subnormal & (jnp.abs(total) * self.accuracy <= bound)

    def _scoring_inputs(self, observation, rates, offset, *, diagnostic=False):
        """Check the raw source bits before the scoring total loses subnormals."""
        # A persisted count lattice belongs to the class that bound it.
        cls = type(self)
        check_stamps(
            observation.built_at,
            build_stamps(detector_class=f"{cls.__module__}.{cls.__qualname__}"),
            labels=("detector_class",),
            what="obsolete EMCCDDetector binding (rebuild the observation)",
        )
        # Even diagnostic moments require float64. Widen before summation so
        # a representable float32 subnormal survives the count law.
        prepared, observed, offset, bits, active = super()._scoring_inputs(
            observation, rates, offset
        )
        unresolved = self._unresolved_source(rates, prepared.planet)
        bits = bits | jnp.where(unresolved, jnp.int32(HEAD_ACCURACY), jnp.int32(0))
        return prepared, observed, offset, bits, active

    def _frame_input(self, rates, plan, *, sampling=False, offset=None):
        """Apply dark current during collection and input CIC once per frame."""
        check_electrons(rates)
        require_float64("EMCCD count law")
        if rates.n_pix is not None or rates.variance is not None:
            raise ValueError("EMCCD thresholding requires per-pixel rates")
        if sampling or (offset is not None and jnp.ndim(offset) >= 2):
            rates = self._pixel_rates(rates)
        dtype = float_dtype()
        rate = (
            per_pixel_rate(rates, dtype=dtype)
            if sampling
            else moment_rate(rates, dtype=dtype)
        )
        _, frames = plan._for_bands(rates.bands, rate.ndim, rate)
        time = align_band(plan.frame_time_s.astype(rate.dtype), rate.ndim)
        lam = (
            rate + self.dark_current_e_per_pixel_s
        ) * time + self.clock_induced_charge_e_per_pixel_frame
        lam = jnp.where(self._unresolved_source(rates, rate), jnp.nan, lam)
        return lam, time, frames

    def _pixel_score(self, observation, rates, observed, offset):
        """Score the binomial count on its translated finite support."""
        lam, _, frames = self._frame_input(rates, observation.plan)
        log_p, log_q, failed = self.count_log_probabilities(lam)
        count = jnp.rint(observed - offset)
        # Compare with the pedestal added: subtracting it may round.
        count = jnp.where(observed == count + offset, count, -1.0)
        value = count_log_prob(count, frames, log_p, log_q)
        return value, jnp.where(failed, jnp.int32(HEAD_ACCURACY), jnp.int32(0))

    def mean_and_variance(
        self, rates, plan, *, offset=None, variance=None, sum_bands=False
    ):
        """Return the moments of the translated number of counted frames.

        Args:
            rates: Input electron/s per pixel.
            plan: Frame integration plan.
            offset: Additive pedestal in counted frames.
            variance: Reserved for delivered-variance laws.
            sum_bands: Sum independent band moments along the leading axis.

        Returns:
            Counted-frame mean and variance.
        """
        require_concrete_offset(self, offset)
        if variance is not None:
            raise ValueError("variance is supplied by this detector's model")
        lam, _, frames = self._frame_input(rates, plan, offset=offset)
        log_p, log_q, failed = self.count_log_probabilities(lam)
        mean, variance = count_moments(frames, log_p, log_q)
        # Where scoring sets HEAD_ACCURACY the probabilities are unresolved, so
        # the moments are undefined rather than an ordinary-looking number.
        mean = offset_mean(jnp.where(failed, jnp.nan, mean), offset)
        variance = jnp.where(failed, jnp.nan, variance)
        variance = jnp.broadcast_to(align_band(variance, mean.ndim), mean.shape)
        if sum_bands:
            return mean.sum(axis=0), variance.sum(axis=0)
        return mean, variance

    def draw(self, key, rates, plan, *, offset=None, variance=None):
        """Draw a binomial count at each pixel from the threshold probability.

        Args:
            key: JAX random key.
            rates: Input electron/s per pixel.
            plan: Frame integration plan.
            offset: Electronic pedestal in counted frames.
            variance: Reserved for delivered-variance laws.

        Returns:
            Sampled counts plus the pedestal.
        """
        require_concrete_offset(self, offset)
        if variance is not None:
            raise ValueError("variance is supplied by this detector's model")
        lam, _, frames = self._frame_input(rates, plan, sampling=True, offset=offset)
        log_p, log_q, failed = self.count_log_probabilities(lam)
        # Unresolved probabilities draw NaN, as the moments are NaN there and
        # scoring reports HEAD_ACCURACY.
        count = draw_counts(
            key,
            frames,
            jnp.where(failed, jnp.log(0.5), log_p),
            jnp.where(failed, jnp.log(0.5), log_q),
        )
        return offset_mean(jnp.where(failed, jnp.nan, count), offset)

    def simulate_frames(self, key, lam):
        """Simulate physical register outputs and threshold one frame per entry.

        Args:
            key: JAX random key.
            lam: Expected input electron counts including dark and CIC.

        Returns:
            Boolean hit for each independently realized frame.
        """
        require_float64("EMCCD frame simulation")
        lam, gain, noise, threshold = jnp.broadcast_arrays(
            jnp.asarray(lam, dtype=float_dtype()),
            self.em_gain,
            self.read_noise_e_rms,
            self.threshold_e,
        )
        input_key, gain_key, read_key = jax.random.split(key, 3)
        electrons = jax.random.poisson(input_key, lam)
        output = (
            jax.random.gamma(gain_key, jnp.maximum(electrons, 1), dtype=lam.dtype)
            * gain
        )
        read = noise * jax.random.normal(read_key, shape=lam.shape, dtype=lam.dtype)
        return jnp.where(electrons > 0, output, 0.0) + read > threshold

    def information(self, observation, rates, *, offset=None):
        """Return the binomial information factor with the pedestal held fixed.

        Args:
            observation: Bound counted-frame exposure.
            rates: Input electron/s per pixel.
            offset: Fixed count pedestal.

        Returns:
            Rate information with a status bit at deterministic probabilities.
        """
        prepared, _, _, bits, active = self._scoring_inputs(observation, rates, offset)
        lam, time, frames = self._frame_input(prepared, observation.plan)

        def logs(value):
            log_p, log_q, failed = self.count_log_probabilities(value)
            return (log_p, log_q), failed

        (log_p, log_q), (dlog_p, dlog_q), failed = diagonal_slopes(
            logs, lam, has_aux=True
        )
        interior = jnp.isfinite(log_p) & jnp.isfinite(log_q)
        bits = (
            bits
            | _rate_status(~interior)
            | jnp.where(failed, jnp.int32(HEAD_ACCURACY), jnp.int32(0))
        )
        use, status = finish_status(bits, 0, observation.valid, rates.status)
        # Differentiate the smaller probability to avoid loss of significance
        # at either end of the binomial parameter interval.
        delta = jnp.where(interior, log_p - log_q, 0.0)
        slope = jnp.where(delta <= 0, dlog_p, -dlog_q) * jnp.exp(-0.5 * jnp.abs(delta))
        weight = jnp.where(
            use & active,
            jnp.sqrt(frames) * time * slope,
            0.0,
        )
        return _DiagonalInformation(weight, None, None, status=status, count_law=True)
