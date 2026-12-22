"""Up-the-ramp readout (T8): the slope law against closed forms, an independent
covariance oracle and Monte Carlo draws."""

import equinox as eqx
import ineedvalidation as vv
import jax
import jax.numpy as jnp
import numpy as np
import optixstuff as ox
import pytest
from hwoutils.testing import ulps
from optixstuff import FramePlan, Rates

from chargedup import (
    CoaddedReadout,
    IntegratingDetector,
    InterpixelCapacitance,
    RampReadout,
)

BAND = ox.Band(400.0, 800.0)
FRAME_S = 10.0
PATTERNS = [(3, 2, 1), (5, 4, 0), (4, 1, 3), (10, 1, 0)]  # groups, frames, drops


def _rates(value, shape=(1, 1)):
    return Rates((BAND,), "electron", planet=jnp.full((1, *shape), value))


def _detector(pattern, shape=(1, 1), read=0.0, dark=0.0, ipc=None):
    groups, frames, drops = pattern
    return IntegratingDetector(
        pixel_scale_arcsec=0.02,
        shape=shape,
        read_noise_e_rms=read,
        dark_current_e_per_pixel_s=dark,
        ipc=ipc,
        readout=RampReadout(groups, frames, drops),
    )


def _plan(pattern, n_int=1):
    groups, frames, drops = pattern
    total = (groups - 1) * (frames + drops) + frames
    return FramePlan(total * FRAME_S, n_int)


def _oracle(pattern):
    """Slope variance per unit rate and per unit read variance, from first principles.

    Frame values are the cumulative Poisson process (covariance ``r t min(m, m')``);
    a group is the mean of its frames; the slope row is the pseudo-inverse of the
    straight-line design ``[1, tau_g]``. No shortcut through the increments is used.
    Returns ``(shot, read, effective_time)`` with the shot term in
    (electron/s)**2 per electron/s and the read term in (electron/s)**2 per electron**2.
    """
    groups, frames, drops = pattern
    step = frames + drops
    total = (groups - 1) * step + frames
    average = np.zeros((groups, total + 1))
    for g in range(groups):
        average[g, g * step + 1 : g * step + frames + 1] = 1.0 / frames
    times = FRAME_S * np.arange(total + 1)
    cumulative = FRAME_S * np.minimum.outer(np.arange(total + 1), np.arange(total + 1))
    tau = average @ times
    slope = np.linalg.pinv(np.stack([np.ones(groups), tau], axis=1))[1]
    shot = slope @ (average @ cumulative @ average.T) @ slope
    read = slope @ (average @ average.T) @ slope
    return shot, read, (groups - 1) * step * FRAME_S


@vv.case("detector-ramp", "code-verification")
@pytest.mark.parametrize("n_int", [1, 3])
@pytest.mark.parametrize("pattern", PATTERNS)
def test_t8_slope_law_equals_the_group_covariance_oracle(precision, pattern, n_int):
    """T8a: mean and variance of the reported electrons equal the explicit oracle.

    The oracle builds the covariance of the group means from the cumulative
    Poisson process (a later group contains every earlier increment) plus the
    averaged read noise, and takes the equally weighted least-squares slope row
    from the pseudo-inverse. The reported electrons are the slope times the
    effective integration time, summed over ``n_int`` independent integrations.
    Tolerance: 64 rounding operations (a short exact sum), no sampling.

    Fails if the inter-group Poisson covariance is dropped (the shot term of the
    10-group ramp is off by a large factor, checked in T8c), if group reads are not
    averaged over their frames, or if integrations are not summed.

    Args:
        precision: Active floating-point dtype.
        pattern: Groups, frames per group and drops between groups.
        n_int: Number of integrations in the plan.
    """
    rate, read = 2.5, 3.0
    shot, read_term, effective = _oracle(pattern)
    detector = _detector(pattern, read=read)
    mean, var = detector.mean_and_variance(_rates(rate), _plan(pattern, n_int))
    span = _plan(pattern, n_int).live_time_s * detector.effective_time_fraction
    np.testing.assert_allclose(mean / span, rate, rtol=ulps(64, 1.0), atol=0)
    expected_var = n_int * effective**2 * (rate * shot + read**2 * read_term)
    np.testing.assert_allclose(
        np.asarray(mean), n_int * rate * effective, rtol=ulps(64, 1.0), atol=0
    )
    np.testing.assert_allclose(
        np.asarray(var), expected_var, rtol=ulps(64, 1.0), atol=0
    )


@vv.case("detector-ramp", "code-verification")
@pytest.mark.parametrize("groups", [2, 3, 5, 10])
def test_t8_single_frame_groups_reduce_to_the_published_closed_forms(precision, groups):
    """T8b: one frame per group and no drops give the standard closed forms.

    Slope variance with ``n`` groups at group time ``t``: photon
    ``r * 6 (n**2 + 1) / (5 n (n + 1) (n - 1) t)`` and read
    ``12 sigma**2 / (n (n**2 - 1) t**2)`` (Rauscher et al. 2007; Robberto 2009).
    Two groups are correlated double sampling: read variance ``2 sigma**2 / t**2``
    and photon variance ``r / t``. Tolerance: 64 rounding operations.

    Fails with the co-added law (read variance ``n sigma**2`` of integrated
    electrons, photon variance equal to the mean), which is checked against the
    same numbers in ``test_t8_the_coadded_law_and_the_dropped_covariance_are_wrong``.

    Args:
        precision: Active floating-point dtype.
        groups: Number of groups.
    """
    pattern = (groups, 1, 0)
    rate, read = 4.0, 2.0
    detector = _detector(pattern, read=read)
    _mean, var = detector.mean_and_variance(_rates(rate), _plan(pattern))
    t = FRAME_S
    effective = (groups - 1) * t
    photon = rate * 6 * (groups**2 + 1) / (5 * groups * (groups + 1) * (groups - 1) * t)
    readout = 12 * read**2 / (groups * (groups**2 - 1) * t**2)
    np.testing.assert_allclose(
        np.asarray(var), effective**2 * (photon + readout), rtol=ulps(64, 1.0), atol=0
    )
    if groups == 2:
        np.testing.assert_allclose(
            effective**2 * photon, rate * effective, rtol=ulps(8, 1.0)
        )
        np.testing.assert_allclose(
            effective**2 * readout, 2 * read**2, rtol=ulps(8, 1.0)
        )


def _sample_band(draws, expected_var):
    """Relative half-width of five standard errors on a sample variance."""
    centred = draws - draws.mean()
    kurtosis = np.mean(centred**4) / np.mean(centred**2) ** 2 - 3.0
    return 5.0 * np.sqrt((2.0 + kurtosis) / draws.size)


CASES = {
    "shot": dict(rate=30.0, read=0.0),
    "read": dict(rate=0.0, read=25.0),
    "both": dict(rate=30.0, read=25.0),
}


@eqx.filter_jit
def _ramp_exposure(detector, key, rates, plan):
    """Share the same ramp program across signal and read noise levels."""
    return detector.mean_and_variance(rates, plan), detector.draw(key, rates, plan)


@vv.case("detector-ramp", "code-verification")
@pytest.mark.parametrize("ipc", [False, True])
@pytest.mark.parametrize("case", list(CASES))
def test_t8_draws_follow_the_law_and_the_mutants_do_not(precision, case, ipc):
    """T8c: Monte Carlo ramps match the stated variance; two wrong laws do not.

    One draw of a 200 by 200 uniform field gives 40 000 independent ramps of a
    4-group pattern (2 frames per group, 1 drop). Cumulative Poisson charge and
    read noise per read are drawn by the readout; the sample mean must lie within
    five standard errors of the law and the sample variance within five standard
    errors of it, with the standard error of a variance taken from the sample
    kurtosis, ``sqrt((2 + kurtosis) / N)``. With coupling the marginal variance
    is ``K**2`` times the shot term plus the uncoupled read term.

    Recorded failing mutants, each outside the band (asserted here): shot term with
    the inter-group Poisson covariance dropped (groups treated as independent), and
    the co-added law of the same plan. The shot and both cases fail the first, the
    read case is its control (the covariance does not enter it).

    Args:
        precision: Active floating-point dtype.
        case: Which noise terms are active.
        ipc: Whether coupling is installed.
    """
    pattern = (4, 2, 1)
    n = 200
    rate, read = CASES[case]["rate"], CASES[case]["read"]
    taps = np.array([[0.0, 0.04, 0.0], [0.03, 0.0, 0.02], [0.0, 0.05, 0.0]])
    coupling = InterpixelCapacitance(taps) if ipc else None
    detector = _detector(pattern, shape=(n, n), read=read, ipc=coupling)
    plan = _plan(pattern)
    rates = _rates(rate, (n, n))
    (mean, var), sample = _ramp_exposure(detector, jax.random.key(11), rates, plan)
    draws = np.asarray(sample, dtype=np.float64)[0]
    inner = (slice(5, -5), slice(5, -5)) if ipc else (slice(None), slice(None))
    patch = draws[inner]
    mean_law, var_law = float(mean[0, 100, 100]), float(var[0, 100, 100])
    assert abs(patch.mean() - mean_law) < 5 * np.sqrt(var_law / patch.size)
    band = _sample_band(patch, var_law)
    assert abs(patch.var() / var_law - 1) < band

    # Mutant 1: independent groups, so only the diagonal of the shot covariance.
    groups, frames, drops = pattern
    step = frames + drops
    total = (groups - 1) * step + frames
    average = np.zeros((groups, total + 1))
    for g in range(groups):
        average[g, g * step + 1 : g * step + frames + 1] = 1.0 / frames
    tau = average @ (FRAME_S * np.arange(total + 1))
    slope = np.linalg.pinv(np.stack([np.ones(groups), tau], axis=1))[1]
    cumulative = FRAME_S * np.minimum.outer(np.arange(total + 1), np.arange(total + 1))
    full = average @ cumulative @ average.T
    diagonal_only = slope @ np.diag(np.diag(full)) @ slope
    effective = (groups - 1) * step * FRAME_S
    kernel_sq = np.sum(np.asarray(coupling.kernel) ** 2) if ipc else 1.0
    shot_law = effective**2 * rate * _oracle(pattern)[0] * kernel_sq
    shot_mutant = effective**2 * rate * diagonal_only * kernel_sq
    read_law = effective**2 * read**2 * _oracle(pattern)[1]
    np.testing.assert_allclose(var_law, shot_law + read_law, rtol=ulps(64, 1.0))
    mutant_var = shot_mutant + read_law
    if case == "read":
        assert mutant_var == pytest.approx(var_law)
    else:
        assert abs(patch.var() / mutant_var - 1) > band

    # Mutant 2: the co-added law of the same plan.
    coadded = IntegratingDetector(
        pixel_scale_arcsec=0.02,
        shape=(1, 1),
        read_noise_e_rms=read,
        readout=CoaddedReadout(),
    )
    _m, coadded_var = coadded.mean_and_variance(_rates(rate), plan)
    assert abs(patch.var() / float(coadded_var[0, 0, 0]) - 1) > band


@vv.case("detector-ramp", "code-verification")
def test_high_count_ramp_draw_moments():
    """Fails if float32 rejection sampling suppresses bright ramp shot noise.

    Two single-frame groups isolate one Poisson increment. Test both moments
    within five standard errors, using the same kurtosis estimate as T8c.
    """
    pattern = (2, 1, 0)
    shape = (200, 200)
    mean = 1e7
    detector = _detector(pattern, shape=shape)
    rates = _rates(mean / FRAME_S, shape)
    _, sample = _ramp_exposure(detector, jax.random.key(0), rates, _plan(pattern))
    draws = np.asarray(sample, dtype=np.float64)
    assert abs(draws.mean() - mean) < 5 * np.sqrt(mean / draws.size)
    assert abs(draws.var(ddof=1) / mean - 1) < _sample_band(draws, mean)


@vv.case("detector-ramp", "code-verification")
def test_t8_bands_integrations_and_dark_current_align(precision):
    """T8d: per-band plans, integration counts and dark current enter as stated.

    Two bands with different ramp durations and integration counts must equal two
    single-band evaluations; dark current adds to the rate (mean and shot term)
    and nothing else. Tolerance: 16 rounding operations.

    Fails if the band axis of the plan is misaligned (the bands swap) or the dark
    current is added to the variance as a constant.

    Args:
        precision: Active floating-point dtype.
    """
    pattern = (5, 2, 0)
    detector = _detector(pattern, read=4.0, dark=0.7)
    two = Rates(
        (BAND, ox.Band(800.0, 900.0)), "electron", planet=jnp.array([[[3.0]], [[9.0]]])
    )
    plan = FramePlan(jnp.array([FRAME_S * 10, FRAME_S * 20]), jnp.array([1, 4]))
    mean, var = detector.mean_and_variance(two, plan)
    for b, (rate, duration, n_int) in enumerate([(3.0, 10, 1), (9.0, 20, 4)]):
        m1, v1 = detector.mean_and_variance(
            _rates(rate), FramePlan(FRAME_S * duration, n_int)
        )
        np.testing.assert_allclose(
            np.asarray(mean[b]), np.asarray(m1[0]), rtol=ulps(16, 1.0)
        )
        np.testing.assert_allclose(
            np.asarray(var[b]), np.asarray(v1[0]), rtol=ulps(16, 1.0)
        )
    # Dark current equals the same rate in the photocharge.
    same = _detector(pattern, read=4.0)
    m2, v2 = same.mean_and_variance(_rates(3.7), FramePlan(FRAME_S * 10, 1))
    m3, v3 = detector.mean_and_variance(_rates(3.0), FramePlan(FRAME_S * 10, 1))
    np.testing.assert_allclose(np.asarray(m3), np.asarray(m2), rtol=ulps(16, 1.0))
    np.testing.assert_allclose(np.asarray(v3), np.asarray(v2), rtol=ulps(16, 1.0))
    # A source rounding left negative (5e-5 of the peak, inside the floor) is
    # floored before dark current is added, by the detector and by the readout
    # on its own: the draw equals that of a zero source, and the pixel still
    # collects its dark charge. Flooring source plus dark instead draws zero.
    plan = _plan(pattern)
    key = jax.random.key(3)
    negative = Rates((BAND,), "electron", planet=jnp.array([[[1e6, -50.0]]]))
    zero = Rates((BAND,), "electron", planet=jnp.array([[[1e6, 0.0]]]))
    lit = _detector(pattern, shape=(1, 2), dark=50.0)
    noise = dict(dark=50.0, cic=0.0, excess=1.0)
    for draw in (
        lambda rates: lit.draw(key, rates, plan),
        lambda rates: lit.readout.draw_charge(key, rates, plan, **noise),
    ):
        drawn = np.asarray(draw(negative))
        np.testing.assert_array_equal(drawn, np.asarray(draw(zero)))
        assert drawn[..., 1] != 0.0


def test_ramp_refuses_what_it_does_not_model(precision):
    """The pattern, CIC, excess noise and aperture rates are refused loudly.

    Args:
        precision: Active floating-point dtype.
    """
    with pytest.raises(ValueError, match="n_groups must be at least 2"):
        RampReadout(1)
    with pytest.raises(ValueError, match="n_drops must be at least 0"):
        RampReadout(3, 1, -1)
    with pytest.raises(ValueError, match="integer"):
        RampReadout(3.0)
    with pytest.raises(ValueError, match="clock-induced"):
        IntegratingDetector(
            pixel_scale_arcsec=0.02,
            shape=(1, 1),
            clock_induced_charge_e_per_pixel_frame=0.01,
            readout=RampReadout(3),
        )
    with pytest.raises(ValueError, match="excess noise"):
        IntegratingDetector(
            pixel_scale_arcsec=0.02,
            shape=(1, 1),
            excess_noise_factor_sq=1.2,
            readout=RampReadout(3),
        )
    aperture = Rates((BAND,), "electron", planet=jnp.ones((1,)), n_pix=1)
    ramp = _detector((3, 1, 0))
    # Fails if the ramp silently clips a source below the rate floor.
    with pytest.raises(eqx.EquinoxRuntimeError, match="band rate is negative"):
        ramp.draw(jax.random.key(0), _rates(-1.0), _plan((3, 1, 0))).block_until_ready()
    assert not ramp.aperture_reducible
    with pytest.raises(ValueError, match="aperture_reducible"):
        ox.exposure_time(
            aperture,
            ramp,
            7.0,
            frame_time_s=30.0,
            post_processing=ox.PostProcessing(background_variance_factor=1.0),
        )


@vv.case("detector-ramp", "code-verification")
def test_t8_gradient_of_the_law_in_rate(precision):
    """T8e: mean and variance are differentiable and linear in the rate.

    The derivative of each with respect to the rate equals the oracle slope of the
    law (effective time, and shot term times effective time squared). Tolerance:
    64 rounding operations.

    Fails if the rate is detached or the variance is not linear in it.

    Args:
        precision: Active floating-point dtype.
    """
    pattern = (4, 2, 1)
    detector = _detector(pattern, read=3.0)
    plan = _plan(pattern)

    def moments(rate):
        mean, var = detector.mean_and_variance(_rates(rate), plan)
        return mean[0, 0, 0], var[0, 0, 0]

    rate = jnp.asarray(5.0)
    d_mean, d_var = (
        jax.jacfwd(lambda r: moments(r)[0])(rate),
        jax.jacfwd(lambda r: moments(r)[1])(rate),
    )
    shot, _read, effective = _oracle(pattern)
    np.testing.assert_allclose(float(d_mean), effective, rtol=ulps(64, 1.0))
    np.testing.assert_allclose(float(d_var), effective**2 * shot, rtol=ulps(64, 1.0))
