"""IntegratingDetector: gain provenance, calculator inverse and base contract."""

import ineedvalidation as vv
import jax
import jax.numpy as jnp
import numpy as np
import optixstuff as ox
import pytest
from hwoutils.constants import arcsec2rad
from hwoutils.conversions import jy_to_photons_per_nm_per_m2
from hwoutils.provenance import StampMismatchError
from hwoutils.testing import ulps
from optixstuff import FramePlan, Rates

from chargedup import (
    ChargeResponse,
    CoaddedReadout,
    IntegratingDetector,
    InterpixelCapacitance,
    RampReadout,
)

PIXEL_ARCSEC = 0.02
OMEGA_SR = (PIXEL_ARCSEC * arcsec2rad) ** 2
BAND = ox.Band(400.0, 800.0)
NODES = np.array([[420.0, 520.0, 700.0]])
WEIGHTS = np.array([[50.0, 120.0, 90.0]])
TAU = np.array(
    [0.8, 0.5, 0.35]
)  # throughput at the nodes: unequal, so QE and tau cannot cancel
QE_AT_NODES = np.array([0.55, 0.9, 0.7])
FRACTION = np.array(
    [0.7, 0.8, 0.9]
)  # encircled fraction in the finite reference aperture
MODE = "coadded"  # the label of the default readout
ELECTRONS = 391.0  # one second of the pixel under test


def _detector(gain, *, shape=(4, 4), **kwargs):
    return IntegratingDetector(
        pixel_scale_arcsec=PIXEL_ARCSEC,
        shape=shape,
        gain_e_per_dn=gain,
        **kwargs,
    )


def _zero_point(gain, *, finite, stamped=True):
    """Header calibration at a fixed electron yield: the PHOTMJSR follows the gain.

    The infinite-aperture rate and the encircled fraction come from primitives (the
    node response, the quadrature and the reference fractions), and the zero point
    must agree with them or the build refuses.
    """
    response = TAU * QE_AT_NODES
    photons = np.asarray(jy_to_photons_per_nm_per_m2(1.0, NODES[0]))
    r_inf = float(np.sum(photons * response * WEIGHTS[0]))
    fraction = FRACTION if finite else np.ones(3)
    encircled = float(np.sum(photons * response * WEIGHTS[0] * fraction) / r_inf)
    aperture = ox.ReferenceAperture(
        kind="circular" if finite else "infinite",
        radius_arcsec=0.1 if finite else None,
        annulus_arcsec=None,
        configuration="cfg",
    )
    data_scale = 1e-6 / (r_inf * OMEGA_SR)  # MJy/sr per electron/s per pixel
    zero_point = ox.ZeroPoint.build(
        band=BAND,
        aperture=aperture,
        nodes_nm=NODES[0],
        weights_nm=WEIGHTS[0],
        response=response,
        reference_node_fractions=fraction,
        pixel_solid_angle_sr=OMEGA_SR,
        electron_rate_per_jy_infinite=r_inf,
        photmjsr=data_scale * gain if stamped else None,
        gain=float(_detector(gain).gain_e_per_dn) if stamped else None,
        encircled_fraction=encircled,
        readout=MODE if stamped else "",
    )
    return zero_point, data_scale


@vv.case("detector-gain", "code-verification")
@pytest.mark.parametrize("finite", [False, True], ids=["infinite", "finite"])
def test_t3_gain_provenance_and_both_routes(finite, precision):
    """T3: 391 electrons are 230 and 170 counts at gains 1.7 and 2.3, on both routes.

    The electron yield is fixed and the PHOTMJSR is rebuilt with the gain, so the
    calibrated surface brightness must not move while the counts do. Q=3 nodes
    with unequal throughput, a QE curve and a finite-aperture fraction keep any of
    them from cancelling. Expected values are 391 / gain and 391 * data_scale
    from primitives; tolerance 8 ulps (a division and a product).

    Fails if the gain is applied twice (135 and 74 counts), omitted (391), applied
    to the variance once (variance over mean is 1 / gain, not 1 / gain squared), or
    if a zero point stamped with another gain or readout is accepted.

    Args:
        finite: Whether the reference aperture is finite.
        precision: Active floating-point dtype.
    """
    counts = []
    for gain in (1.7, 2.3):
        zero_point, data_scale = _zero_point(gain, finite=finite)
        detector = _detector(gain)
        detector.check_zero_point(zero_point)
        dn = ELECTRONS / float(detector.gain_e_per_dn)
        surface = float(zero_point.to_data(ELECTRONS))
        np.testing.assert_allclose(
            surface, ELECTRONS * data_scale, rtol=ulps(8, 1.0), atol=0
        )
        # The header route: counts times PHOTMJSR give the same surface brightness.
        np.testing.assert_allclose(
            dn * float(zero_point.data_per_electron_rate * gain),
            surface,
            rtol=ulps(8, 1.0),
            atol=0,
        )
        counts.append(dn)
        assert abs(dn - ELECTRONS / gain / gain) > 50  # the twice-applied mutant is far
        assert abs(dn - ELECTRONS) > 100  # the omitted mutant is far
        with pytest.raises(StampMismatchError):
            _detector(gain * 1.01).check_zero_point(zero_point)
    np.testing.assert_allclose(counts, [230.0, 170.0], rtol=ulps(8, 1.0), atol=0)


@vv.case("detector-gain", "code-verification")
def test_t3_readout_stamp_and_variance_in_counts(precision):
    """Gain acts on integrated counts: the variance converts by the gain squared.

    A Poisson pixel of 391 electrons has variance 391; in counts, mean 391 / g and
    variance 391 / g**2, so variance over mean is 1 / g. Tolerance 16 ulps (the
    moment arithmetic of one frame). A readout label that differs from the stamp is
    refused.

    Fails if the variance is divided by the gain once (ratio 1, not 1 / g).

    Args:
        precision: Active floating-point dtype.
    """
    gain = 2.3
    detector = _detector(gain)
    zero_point, _ = _zero_point(gain, finite=False)
    rates = Rates(
        (BAND,), "electron", planet=jnp.full((1, 4, 4), ELECTRONS, dtype=precision)
    )
    mean, var = detector.mean_and_variance(rates, FramePlan(1.0, 1))
    np.testing.assert_allclose(mean, ELECTRONS, rtol=ulps(16, 1.0), atol=0)
    np.testing.assert_allclose(var, ELECTRONS, rtol=ulps(16, 1.0), atol=0)
    mean_dn = mean / gain
    var_dn = var / gain**2
    np.testing.assert_allclose(var_dn / mean_dn, 1 / gain, rtol=ulps(16, 1.0), atol=0)
    assert abs(float((var / gain / mean_dn)[0, 0, 0]) - 1.0) < 1e-6
    wrong = _detector(gain, readout=RampReadout(3))
    with pytest.raises(StampMismatchError):
        wrong.check_zero_point(zero_point)
    unstamped, _ = _zero_point(gain, finite=False, stamped=False)
    with pytest.raises(ValueError, match="does not stamp"):
        detector.check_zero_point(unstamped)


@vv.case("detector-exposure-time", "code-verification")
def test_t4_exposure_time_inverse_with_read_noise(precision):
    """T4: 2 e/s, 10 s frames, read noise 5 e: S/N 7 needs 55.125 s, six whole frames.

    ``t = S^2 b / (p^2 - S^2 f2)`` with the planet shot noise ``p`` per second
    and the read variance ``n r^2 / T`` per second: 49 * (2 + 2.5) / 4. Tolerance
    16 ulps (closed form). Five frames reach S/N 6.7 and six reach 7.3.

    Fails if read noise is left out of the aperture variance (24.5 s) or accrues
    per second instead of per frame (the answer moves by the frame time).

    Args:
        precision: Active floating-point dtype.
    """
    detector = _detector(2.0, read_noise_e_rms=5.0)
    rates = Rates(
        (BAND,),
        "electron",
        planet=jnp.full((1,), 2.0, dtype=precision),
        n_pix=1,
    )
    kwargs = dict(
        frame_time_s=10.0,
        post_processing=ox.PostProcessing(background_variance_factor=1.0),
    )
    solved = ox.exposure_time(rates, detector, 7.0, **kwargs)
    np.testing.assert_allclose(solved.time_s, 55.125, rtol=ulps(16, 1.0), atol=0)
    five = float(ox.snr(rates, detector, 50.0, **kwargs)[0])
    six = float(ox.snr(rates, detector, 60.0, **kwargs)[0])
    assert five < 7.0 < six
    np.testing.assert_allclose(five**2, 10000.0 / 225.0, rtol=1e-5)
    quiet = _detector(2.0, read_noise_e_rms=0.0)
    assert (
        abs(float(ox.exposure_time(rates, quiet, 7.0, **kwargs).time_s[0]) - 24.5)
        < 1e-3
    )


@pytest.mark.parametrize("what", ["flat", "ipc", "ramp", "diffusion"])
def test_aperture_rates_refused_for_pixel_laws(what, precision):
    """The calculator and direct moments require an aperture-reducible detector.

    Fails if either path silently uses ordinary coadds for a flat, IPC or ramp.

    Args:
        what: Which detector effect is installed.
        precision: Active floating-point dtype.
    """
    if what == "diffusion":
        response = ChargeResponse(4.0)
        pitch = (10.0, 20.0)
        # The characteristic function of a Gaussian at a quarter cycle/pixel.
        # The first omitted moment at order 20 contributes less than 1e-12.
        offsets, weights = response.displacements(pitch)
        actual = weights @ jnp.cos(offsets * (jnp.pi / 2))
        expected = np.exp(-0.5 * (np.pi / 2 * np.array([0.4, 0.2])) ** 2)
        np.testing.assert_allclose(actual, expected, rtol=1e-12)
        kwargs = dict(response=response, pixel_pitch_um=pitch)
    elif what == "flat":
        kwargs = dict(flat=jnp.ones((1, 1), dtype=precision))
    elif what == "ipc":
        kwargs = dict(ipc=InterpixelCapacitance([[0.0, 0.0, 0.1]]))
    else:
        kwargs = dict(readout=RampReadout(4))
    detector = _detector(1.0, shape=(1, 1), **kwargs)
    rates = Rates(
        (BAND,), "electron", planet=jnp.full((1,), 2.0, dtype=precision), n_pix=1
    )
    plain = _detector(1.0, shape=(1, 1))
    assert plain.aperture_reducible
    plan = FramePlan(1.0, 1)
    mean, var = plain.mean_and_variance(rates, plan)
    assert mean[0] == var[0] == 2.0
    assert not detector.aperture_reducible
    with pytest.raises(ValueError, match="aperture_reducible"):
        detector.mean_and_variance(rates, plan)
    with pytest.raises(ValueError, match="aperture_reducible"):
        ox.exposure_time(
            rates,
            detector,
            7.0,
            frame_time_s=10.0,
            post_processing=ox.PostProcessing(background_variance_factor=1.0),
        )


@pytest.mark.float64_only(reason="Gaussian information requires float64")
@vv.case("detector-gradient", "code-verification")
def test_information_matches_dense_jacobian(precision):
    """Fails if IPC drops a neighbor, squares the wrong taps or misses an adjoint.

    Allow four ulps for whitening the impulse and 32 at the peak for the two
    differently ordered sums of products in the joint rate and offset action.
    """
    impulse = jnp.zeros((1, 3, 3), dtype=precision).at[0, 1, 1].set(1.0)
    rates = Rates((BAND,), "electron", planet=impulse)
    observation = ox.Observation(
        observed=impulse,
        valid=jnp.ones_like(impulse, dtype=bool),
        variance=None,
        plan=FramePlan(1.0, 1),
        observable="electron",
        variance_source="model",
        built_at=(),
        bands=(BAND,),
    )
    flat = jnp.linspace(0.6, 1.4, 9, dtype=precision).reshape(3, 3)
    ipc = InterpixelCapacitance([[0.0, 0.0, 0.1]])
    kwargs = dict(shape=(3, 3), read_noise_e_rms=1.0, ipc=ipc, flat=flat)
    detector = _detector(1.0, **kwargs)
    factor = detector.information(observation, rates).factor(impulse)
    assert detector.has_information and detector.has_factor
    # The center flat is one. The neighbor has unit read variance plus 0.1**2.
    expected = 0.1 / np.sqrt(1.01)
    np.testing.assert_allclose(
        factor[0, 0, 1, 2], expected, rtol=0, atol=ulps(4, expected)
    )

    # A ramp gives distinct mean and shot slopes even at unit excess noise.
    ramp = _detector(1.0, readout=RampReadout(4), **kwargs)
    base = jnp.stack((1.0 + impulse, jnp.full_like(impulse, 0.25)))

    def moments(point):
        inputs = Rates((BAND,), "electron", planet=point[0])
        return ramp.mean_and_variance(inputs, observation.plan, offset=point[1])

    variance = moments(base)[1].ravel()
    mean_jac, var_jac = jax.jacfwd(moments)(base)
    mean_jac = mean_jac.reshape(variance.size, base.size)
    var_jac = var_jac.reshape(variance.size, base.size)
    fisher = mean_jac.T @ (mean_jac / variance[:, None])
    fisher += 0.5 * var_jac.T @ (var_jac / variance[:, None] ** 2)

    rates = Rates((BAND,), "electron", planet=base[0])
    info = ramp.information(observation, rates, offset=base[1])
    assert info.status == 0
    directions = jax.random.normal(jax.random.key(0), (3, *base.shape), dtype=precision)
    directions = directions.at[0, 1].set(0.0)
    actual = jnp.stack(
        jax.vmap(info.product)(directions[:, 0], directions[:, 1]), axis=1
    )
    reference = directions.reshape(3, -1) @ fisher.T
    np.testing.assert_allclose(
        actual.reshape(reference.shape),
        reference,
        rtol=0,
        atol=ulps(32, jnp.max(jnp.abs(reference))),
    )


def test_plain_detector_matches_the_optixstuff_head(precision):
    """With no response, flat or coupling the moments equal ``optixstuff.Detector``.

    The integrating detector adds effects; with none installed it must not move
    the numbers of the base detector. Tolerance 4 ulps (the same arithmetic).

    Fails if the readout, flat or coupling path changes the unit case.

    Args:
        precision: Active floating-point dtype.
    """
    kwargs = dict(
        pixel_scale_arcsec=PIXEL_ARCSEC,
        shape=(4, 4),
        read_noise_e_rms=3.0,
        dark_current_e_per_pixel_s=0.05,
        clock_induced_charge_e_per_pixel_frame=0.01,
        excess_noise_factor_sq=1.3,
    )
    plan = FramePlan(5.0, 4)
    rate = jnp.asarray(np.linspace(0.5, 9.0, 16).reshape(1, 4, 4), dtype=precision)
    rates = Rates((BAND,), "electron", planet=rate, thermal=0.25)
    mine = IntegratingDetector(**kwargs).mean_and_variance(rates, plan)
    base = ox.Detector(**kwargs).mean_and_variance(rates, plan)
    for a, b in zip(mine, base, strict=True):
        np.testing.assert_allclose(a, b, rtol=ulps(4, 1.0), atol=0)


def test_coadded_subclass_gets_total_photocharge():
    """Fails if plain pixels bypass a custom readout or give it only planet flux."""

    class DoubleCharge(CoaddedReadout):
        def charge_moments(self, rates, plan, **noise):
            charge = rates.planet * plan.live_time_s
            return 2 * charge, 4 * charge

    detector = _detector(1.0, readout=DoubleCharge(), read_noise_e_rms=1.0)
    rates = Rates((BAND,), "electron", planet=[2.0], thermal=3.0)
    mean, var = detector.mean_and_variance(rates, FramePlan(1.0, 1))
    np.testing.assert_array_equal(mean, [10.0])
    np.testing.assert_array_equal(var, [21.0])
