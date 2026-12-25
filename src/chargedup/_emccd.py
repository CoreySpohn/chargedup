"""Threshold probabilities for a Poisson input and an ideal EM register.

The model is that of Basden, Haniff and Mackay (2003) and Hirsch et al. (2013).
"""

from functools import lru_cache, partial
from math import lgamma, log, sqrt

import jax
import jax.numpy as jnp
import jax.scipy.special as jsp
import numpy as np
from hwoutils.precision import float_dtype
from hwoutils.quadrature import gauss_legendre_rule
from jax.custom_derivatives import SymbolicZero


@lru_cache
def _legendre_rule(order):
    """Tabulate a fixed composite rule on [0, 1] before tracing its operands."""
    low = np.arange(4)[:, None] / 4
    nodes, weights = gauss_legendre_rule(low, low + 0.25, order)
    return nodes.ravel(), weights.ravel()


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


@jax.custom_jvp
def _poisson_sum(rate, table):
    """Sum of ``table[n]`` times the mass of n at a Poisson rate, over the table.

    Horner's rule keeps one number for each rate where a sum of masses keeps one for
    each mass, and positive terms add up without cancellation. The slope in the rate is
    the sum over the steps of the table, so no derivative stores the terms either.
    """
    each = 1.0 / jnp.arange(1, len(table), dtype=rate.dtype)

    def step(total, term):
        entry, inverse = term
        return entry + total * rate * inverse, None

    start = jnp.broadcast_to(
        table[-1], jnp.broadcast_shapes(rate.shape, table.shape[1:])
    )
    # Many steps in one pass over the pixels: fewer passes through memory.
    total, _ = jax.lax.scan(step, start, (table[:-1], each), reverse=True, unroll=32)
    return jnp.exp(-rate) * total


@partial(_poisson_sum.defjvp, symbolic_zeros=True)
def _poisson_sum_jvp(primals, tangents):
    (rate, table), (d_rate, d_table) = primals, tangents
    value = _poisson_sum(rate, table)
    slope = jnp.zeros_like(value)
    if type(d_rate) is not SymbolicZero:
        steps = jnp.diff(table, axis=0, append=jnp.zeros_like(table[-1:]))
        slope = slope + d_rate * _poisson_sum(rate, steps)
    if type(d_table) is not SymbolicZero:
        slope = slope + _poisson_sum(rate, d_table)
    return value, slope


def _beyond(rate, cut):
    """Chance that a Poisson number exceeds cut, by the side that does not cancel."""
    high = rate > cut
    n = jnp.arange(3 * cut + 1)
    above = _poisson_sum(jnp.where(high, cut, rate), (n > cut).astype(rate.dtype))
    up_to = _poisson_sum(rate, jnp.ones(cut + 1, rate.dtype))
    return jnp.where(high, 1.0 - up_to, above)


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
    omitted = _beyond(lam, cut)
    # Clamp the omitted electron counts to cut. This gives a lower hit
    # bound and an upper miss bound, with the same absolute bracket width.
    hit, miss = (
        _poisson_sum(lam, jnp.moveaxis(t, -1, 0)) + omitted * t[..., -1]
        for t in (hits, misses)
    )
    last = cut * jnp.log(jnp.where(lam > 0, lam, 1.0)) - lam - lgamma(cut + 1)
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
    slope_lower = jnp.exp(-lam) * (first_increment - error)
    slope_radius = (jnp.exp(last) + omitted) * misses[..., -1] + 4 * error + underflow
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
    logs loses the whole value: 1e-12 at 2000 frames, order one beyond 1e16. The form is
    that of Loader (2000).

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
