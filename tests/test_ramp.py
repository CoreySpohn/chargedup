"""Up-the-ramp readout (T8): the slope law against closed forms, an independent
covariance oracle and Monte Carlo draws."""

import equinox as eqx
import ineedvalidation as vv
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.testing import ulps
from optixstuff import FramePlan

from chargedup import (
    CoaddedReadout,
    IntegratingDetector,
    InterpixelCapacitance,
    RampReadout,
)
from chargedup.integration import IntegratingDetector as Recorder

pytestmark = pytest.mark.float64_only(reason="a recorded frame requires float64")

FRAME_S = 10.0
PATTERNS = [(3, 2, 1), (5, 4, 0), (4, 1, 3), (10, 1, 0)]  # groups, frames, drops


def _detector(pattern, shape=(1, 1), read=0.0, dark=0.0, ipc=None):
    groups, frames, drops = pattern
    hardware = IntegratingDetector(
        pixel_scale_arcsec=0.02,
        shape=shape,
        read_noise_e_rms=read,
        dark_current_e_per_pixel_s=dark,
        ipc=ipc,
        readout=RampReadout(groups, frames, drops),
    )
    return Recorder(hardware, 1)


def _charge(rate, plan, shape=(1, 1)):
    """Electrons a steady rate leaves in the live time of the plan."""
    return jnp.broadcast_to(rate, shape) * plan.live_time_s


def _moments(detector, rate, plan):
    charge = _charge(rate, plan, detector.grid.shape)
    return detector.read_out(charge, plan), detector.variance(charge, plan)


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
    mean, var = _moments(detector, rate, _plan(pattern, n_int))
    reported = detector.hardware.readout.effective_time_fraction
    span = _plan(pattern, n_int).live_time_s * reported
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
    _mean, var = _moments(detector, rate, _plan(pattern))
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
def _ramp_exposure(detector, key, charge, plan):
    """Share the same ramp program across signal and read noise levels."""
    moments = detector.read_out(charge, plan), detector.variance(charge, plan)
    return moments, detector.draw(key, charge, plan)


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
    charge = _charge(rate, plan, (n, n))
    (mean, var), sample = _ramp_exposure(detector, jax.random.key(11), charge, plan)
    draws = np.asarray(sample, dtype=np.float64)
    inner = (slice(5, -5), slice(5, -5)) if ipc else (slice(None), slice(None))
    patch = draws[inner]
    mean_law, var_law = float(mean[100, 100]), float(var[100, 100])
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
    coadded = Recorder(
        IntegratingDetector(
            pixel_scale_arcsec=0.02,
            shape=(1, 1),
            read_noise_e_rms=read,
            readout=CoaddedReadout(),
        ),
        1,
    )
    _m, coadded_var = _moments(coadded, rate, plan)
    assert abs(patch.var() / float(coadded_var[0, 0]) - 1) > band


@vv.case("detector-ramp", "code-verification")
def test_high_count_ramp_draw_moments():
    """Fails if rejection sampling suppresses bright ramp shot noise.

    Two single-frame groups isolate one Poisson increment. Test both moments
    within five standard errors, using the same kurtosis estimate as T8c.
    """
    pattern = (2, 1, 0)
    shape = (200, 200)
    mean = 1e7
    detector = _detector(pattern, shape=shape)
    plan = _plan(pattern)
    charge = _charge(mean / plan.live_time_s, plan, shape)
    mean = mean * detector.hardware.readout.effective_time_fraction
    _, sample = _ramp_exposure(detector, jax.random.key(0), charge, plan)
    draws = np.asarray(sample, dtype=np.float64)
    assert abs(draws.mean() - mean) < 5 * np.sqrt(mean / draws.size)
    assert abs(draws.var(ddof=1) / mean - 1) < _sample_band(draws, mean)


def test_dark_current_enters_as_light_does():
    """Fails if the dark current is added to the variance as a constant.

    A dark current of 0.7 e/s beside 3 e/s of light gives the mean and the
    variance of 3.7 e/s. Tolerance: 16 rounding operations.
    """
    pattern = (5, 2, 0)
    plan = _plan(pattern)
    dark = _moments(_detector(pattern, read=4.0, dark=0.7), 3.0, plan)
    light = _moments(_detector(pattern, read=4.0), 3.7, plan)
    for found, wanted in zip(dark, light, strict=True):
        np.testing.assert_allclose(found, wanted, rtol=ulps(16, 1.0))


def test_ramp_refuses_what_it_does_not_model(precision):
    """The pattern, CIC and excess noise are refused loudly.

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
        mean, var = _moments(detector, rate, plan)
        return mean[0, 0], var[0, 0]

    rate = jnp.asarray(5.0)
    d_mean, d_var = (
        jax.jacfwd(lambda r: moments(r)[0])(rate),
        jax.jacfwd(lambda r: moments(r)[1])(rate),
    )
    shot, _read, effective = _oracle(pattern)
    np.testing.assert_allclose(float(d_mean), effective, rtol=ulps(64, 1.0))
    np.testing.assert_allclose(float(d_var), effective**2 * shot, rtol=ulps(64, 1.0))
