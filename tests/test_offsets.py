"""Joint Gaussian offset noise on native rate images."""

from dataclasses import replace

import equinox as eqx
import ineedvalidation as vv
import jax
import jax.numpy as jnp
import numpy as np
import optixstuff as ox
import pytest
from hwoutils.epoch import Epoch
from hwoutils.precision import PrecisionError
from hwoutils.provenance import build_stamps, stamp_tree
from hwoutils.testing import ulps
from scipy.stats import chi2, norm

import chargedup
from chargedup import OffsetNoiseDetector, ReadOffsets
from chargedup.offsets import _whitening_correction

BANDS = (ox.Band(400, 800),)
PRODUCT = dict(product_level="native", readout_pattern="uniform", resampled=False)
CONVERSION = stamp_tree(("MJy/sr", np.array(2.0)))
RECORDED = PRODUCT | {"zero_point_conversion": CONVERSION}
FLOAT64 = pytest.mark.float64_only(reason="bound detector likelihoods require float64")


def make_detector(
    shape=(2, 3),
    *,
    row_rms=0.875,
    column_rms=0.625,
    alternating_rms=0.0,
    fast_axis=-1,
    **changes,
):
    parameters = dict(
        variance_floor=0.75,
        variance_slope=0.5,
        offsets=ReadOffsets(row_rms, column_rms, alternating_rms, fast_axis),
        readout_pattern=PRODUCT["readout_pattern"],
        product_level=PRODUCT["product_level"],
        built_at=build_stamps(zero_point_conversion=CONVERSION),
    )
    return OffsetNoiseDetector(
        pixel_scale_arcsec=0.1, shape=shape, **(parameters | changes)
    )


def rates(values, **kwargs):
    return ox.Rates(BANDS, "electron", planet=jnp.asarray(values), **kwargs)


def measurement(det, values, plan, *, facts=None, valid=None, **kwargs):
    image = ox.Image(
        jnp.asarray(values), det.grid, ("band",), ox.Measure.integral(), det.observable
    )
    exposure = ox.Exposure(
        0.0, ox.Pointing(0.0), plan, epoch=Epoch(), instrument="synthetic", bands=BANDS
    )
    return ox.ExposureData(
        image,
        exposure,
        valid=valid,
        built_at=build_stamps(**(RECORDED if facts is None else facts)),
        **kwargs,
    )


def test_joint_detector_declarations():
    """Fails if the detector advertises a factor or independent pixels."""
    cls = OffsetNoiseDetector
    assert issubclass(cls, ox.AbstractDetector)
    assert {"OffsetNoiseDetector", "ReadOffsets"} <= set(chargedup.__all__)
    assert (cls.observable, cls.law, cls.plan_type, cls.variance_sources) == (
        "electron/s",
        "exact",
        ox.RampPlan,
        ("model",),
    )
    assert (
        cls.pixels_independent,
        cls.aperture_reducible,
        cls.count_law,
        cls.has_information,
        cls.has_factor,
    ) == (False, False, False, True, False)


@FLOAT64
def test_detector_contract():
    """Fails if binding or joint scoring violates the single-band contract."""
    det = make_detector()
    plan = ox.RampPlan(1.0, 2, 3)
    data = measurement(
        det, np.ones((1, *det.shape)), plan, variance=np.full((1, *det.shape), 99.0)
    )
    obs = det.bind(data, plan)
    rate = rates(obs.observed)
    assert obs.observable == det.observable and obs.variance_source == "model"
    assert obs.variance is None and np.all(data.variance == 99)
    assert obs.valid.dtype == np.bool_ and obs.observed.dtype == np.float64
    for value in (
        *det.mean_and_variance(rate, plan),
        det.draw(jax.random.key(0), rate, plan),
    ):
        assert value.shape == obs.observed.shape and np.all(np.isfinite(value))

    @eqx.filter_jit
    def evaluate(detector, observation, rate):
        info = detector.information(observation, rate)
        return (
            detector.log_prob(observation, rate),
            detector.status(observation, rate),
            info,
            info.product(observation.observed),
        )

    score, status, info, product = evaluate(det, obs, rate)
    assert score.shape == status.shape == ()
    assert score.dtype == np.float64 and np.isfinite(score)
    assert status.dtype == np.int32 and status == 0
    assert isinstance(info, ox.AbstractInformation)
    assert info.status == 0
    assert all(x.shape == obs.valid.shape for x in product)
    with pytest.raises(NotImplementedError):
        info.factor(obs.observed)
    with pytest.raises(NotImplementedError):
        det.pixel_log_prob(obs, rate)


def test_model_variance_source():
    """Fails if a delivered variance can override the calibrated white law."""
    det = make_detector()
    plan = ox.RampPlan(1.0, 2, 1)
    rate = rates(jnp.ones((1, *det.shape)))
    with pytest.raises(ValueError, match="variance"):
        det.mean_and_variance(rate, plan, variance=1.0)
    with pytest.raises(ValueError, match="variance"):
        det.draw(jax.random.key(0), rate, plan, variance=1.0)


@FLOAT64
def test_normalization():
    """Fails if the Gaussian determinant or density normalization is missing."""
    det = make_detector((1, 1))
    plan = ox.RampPlan(1.0, 3, 2)
    obs = det.bind(measurement(det, [[[2.0]]], plan), plan)
    rate = rates([[[1.0]]])
    mean, var = [x.item() for x in det.mean_and_variance(rate, plan)]
    density = jax.jit(
        jax.vmap(
            lambda y: jnp.exp(
                det.log_prob(replace(obs, observed=y.reshape(1, 1, 1)), rate)
            )
        )
    )
    errors = []
    for n in (1025, 2049):
        grid = np.linspace(mean - 12 * np.sqrt(var), mean + 12 * np.sqrt(var), n)
        errors.append(abs(np.trapezoid(density(grid), grid) - 1))
    # Float64 trapezoid reductions over up to 2049 points, tails past 12 sigma.
    assert max(errors) <= 1e-12


@FLOAT64
def test_joint_mask_and_empty():
    """Fails if a masked pixel changes the score, status or gradient."""
    det = make_detector((1, 3))
    plan = ox.RampPlan(1.0, 2, 2)
    obs = det.bind(
        measurement(det, [[[2.0, np.nan, 3.0]]], plan, valid=[[[True, False, True]]]),
        plan,
    )
    assert obs.observed[0, 0, 1] == 0
    dirty = replace(obs, observed=obs.observed.at[0, 0, 1].set(jnp.nan))
    clean = jnp.array([[[0.25, 0.0, 1.5]]])
    masked = clean.at[0, 0, 1].set(jnp.nan)
    score = jax.jit(jax.value_and_grad(lambda x, o: det.log_prob(o, rates(x))))
    value, grad = score(masked, dirty)
    expected, expected_grad = score(clean, obs)
    assert np.isfinite(value) and np.all(np.isfinite(grad))
    np.testing.assert_array_equal(value, expected)
    np.testing.assert_array_equal(grad, expected_grad)
    assert grad[0, 0, 1] == 0
    empty = replace(dirty, valid=jnp.zeros_like(obs.valid))
    value, grad = score(masked, empty)
    assert value == 0
    np.testing.assert_array_equal(grad, jnp.zeros_like(grad))
    for bright in (0.0, 1e12):
        rate = rates([[[-1e-3, bright, 1.5]]])
        assert det.status(obs, rate) == ox.INFEASIBLE_RATE
        assert det.log_prob(obs, rate) == -np.inf
    # A masked bright pixel neither creates a wall nor moves the score.
    faint = rates([[[0.25, 0.0, 1.5]]])
    for bright in (1e12, 1e300):
        rate = rates([[[0.25, bright, 1.5]]])
        assert det.status(obs, rate) == 0
        np.testing.assert_array_equal(det.log_prob(obs, rate), det.log_prob(obs, faint))


@FLOAT64
def test_walls_and_vmap_lanes():
    """Fails if an invalid trial corrupts a neighboring value or gradient."""
    det = make_detector((1, 1))
    plan = ox.RampPlan(1.0, 2, 1)
    obs = det.bind(measurement(det, [[[1.0]]], plan), plan)

    def lane(x, floor, upstream):
        d = eqx.tree_at(lambda t: t.variance_floor, det, floor)

        def score(v):
            r = rates(v.reshape(1, 1, 1), status=upstream)
            return d.log_prob(obs, r), d.status(obs, r)

        return jax.value_and_grad(score, has_aux=True)(x)

    (values, words), grads = jax.jit(jax.vmap(lane))(
        jnp.array([1.0, -1.0, 0.0, 0.0, 2.0, 1.0, 1.0, 1.0]),
        jnp.array([1.0, 1.0, 0.0, -1.0, 1.0, 1.0, np.inf, np.nan]),
        jnp.array([0, 0, 0, 0, 0, ox.OUT_OF_LINEAR_RANGE, 0, 0], dtype=jnp.int32),
    )
    np.testing.assert_array_equal(
        words,
        [
            0,
            ox.INFEASIBLE_RATE,
            ox.INFEASIBLE_RATE,
            ox.INFEASIBLE_RATE,
            0,
            ox.OUT_OF_LINEAR_RANGE,
            ox.INFEASIBLE_RATE,
            ox.INFEASIBLE_RATE,
        ],
    )
    good = words == 0
    assert np.all(np.isfinite(values[good])) and np.all(np.isfinite(grads[good]))
    assert np.all(np.isneginf(values[~good])) and np.all(grads[~good] == 0)


@FLOAT64
def test_binding_refusals():
    """Fails if an incompatible acquisition can use the calibration."""
    det = make_detector((1, 1))
    plan = ox.RampPlan(1.0, 2, 1)
    data = measurement(det, [[[0.0]]], plan)
    with pytest.raises(ValueError, match="plan"):
        det.bind(data, ox.FramePlan(1.0, 2))
    with pytest.raises(ValueError, match="variance_source"):
        det.bind(data, plan, variance_source="delivered")
    with pytest.raises(ValueError, match="n_integrations"):
        det.bind(data, ox.RampPlan(1.0, 2, 0))
    with pytest.raises(ValueError, match="offset"):
        det.bind(data, plan, pedestal=1.0)
    with pytest.raises(ValueError, match="variance"):
        measurement(
            det,
            [[[0.0]]],
            plan,
            variance=replace(data.image, quantity="standard_deviation"),
        )
    with pytest.raises(ValueError, match="zero_point_conversion"):
        det.bind(measurement(det, [[[0.0]]], plan, facts=PRODUCT), plan)
    for field, value in (
        ("readout_pattern", "grouped"),
        ("product_level", "rate"),
        ("resampled", True),
    ):
        for facts in (
            PRODUCT | {field: value},
            {k: v for k, v in PRODUCT.items() if k != field},
        ):
            with pytest.raises(ValueError, match=field):
                det.bind(measurement(det, [[[0.0]]], plan, facts=facts), plan)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("variance_floor", 0.0),
        ("variance_floor", -1.0),
        ("variance_slope", -1.0),
        ("row_rms", np.nan),
        ("column_rms", -1.0),
        ("alternating_rms", -1.0),
        ("alternating_rms", [1.0]),
        ("fast_axis", 2),
        ("built_at", ()),
    ],
)
def test_calibration_fields(field, value):
    """Fails if an invalid calibration passes the construction checks."""
    with pytest.raises(ValueError, match=field):
        make_detector(**{field: value})


@pytest.mark.float32_only(reason="checks the binding precision guard")
def test_binding_precision():
    """Fails if a float32 observation can be bound for inference."""
    det = make_detector((1, 1))
    plan = ox.RampPlan(1.0, 2, 1)
    with pytest.raises(PrecisionError):
        det.bind(measurement(det, [[[0.0]]], plan), plan)


@FLOAT64
def test_calibration_conversion():
    """Fails if a gain change leaves the old rate conversion usable."""
    plan = ox.RampPlan(1.0, 2, 1)
    point = _point(2.0)
    det = make_detector(
        (1, 1), built_at=build_stamps(zero_point_conversion=point.conversion_digest())
    )
    native = measurement(det, [[[2.0]]], plan, facts=PRODUCT)
    delivered = ox.ExposureData(
        replace(native.image, quantity="MJy", measure=ox.Measure.density("sr")),
        native.exposure,
        built_at=native.built_at,
    )
    obs = det.bind(delivered, plan, zero_point=point)
    assert (
        dict(obs.built_at)["zero_point_conversion"]
        == dict(det.built_at)["zero_point_conversion"]
    )
    np.testing.assert_array_equal(obs.observed, [[[1.0]]])
    other = eqx.tree_at(
        lambda z: z.data_per_electron_rate, point, point.data_per_electron_rate * 2
    )
    for data in (native, delivered):
        with pytest.raises(ValueError, match="zero_point_conversion"):
            det.bind(data, plan, zero_point=other)
    converted_elsewhere = measurement(
        det,
        [[[2.0]]],
        plan,
        facts=PRODUCT | {"zero_point_conversion": other.conversion_digest()},
    )
    with pytest.raises(ValueError, match="zero_point_conversion"):
        det.bind(converted_elsewhere, plan, zero_point=point)


def _point(gain):
    return ox.ZeroPoint.build(
        band=BANDS[0],
        aperture=ox.ReferenceAperture(
            kind="infinite",
            radius_arcsec=None,
            annulus_arcsec=None,
            configuration="native",
        ),
        nodes_nm=jnp.array([400.0, 600.0, 800.0]),
        weights_nm=jnp.array([1.0, 1.0, 1.0]),
        response=jnp.ones(3),
        reference_node_fractions=jnp.ones(3),
        pixel_solid_angle_sr=1.0e-13,
        photmjsr=4.0,
        gain=gain,
    )


@FLOAT64
def test_bound_record_keeps_the_verified_conversion():
    """Fails if binding loses the conversion needed to detect a gain change."""
    point, other = _point(2.0), _point(4.0)
    det = make_detector(
        (1, 1), built_at=build_stamps(zero_point_conversion=point.conversion_digest())
    )
    plan = ox.RampPlan(1.0, 2, 1)
    facts = PRODUCT | {"zero_point_conversion": point.conversion_digest()}
    obs = det.bind(
        measurement(det, [[[2.0]]], plan, facts=facts), plan, zero_point=point
    )
    assert "zero_point_conversion" in dict(obs.built_at)
    with pytest.raises(ValueError, match="zero_point_conversion"):
        obs.check_zero_point(other)


@FLOAT64
def test_plan_and_band_agree_with_the_exposure():
    """Fails if the ramp plan or calibration band can differ from the data."""
    det = make_detector((1, 1))
    plan = ox.RampPlan(1.0, 2, 1)
    data = measurement(det, [[[1.0]]], plan)
    for other in (ox.RampPlan(1.0, 2, 20), ox.RampPlan(1.0, 3, 1)):
        with pytest.raises(ValueError, match="plan"):
            det.bind(data, other)
    point = _point(2.0)
    sky = ox.ExposureData(
        replace(data.image, quantity="MJy", measure=ox.Measure.density("sr")),
        replace(data.exposure, bands=(ox.Band(1000, 2000),)),
        built_at=data.built_at,
    )
    with pytest.raises(ValueError, match="band"):
        det.bind(sky, plan, zero_point=point)


@FLOAT64
def test_traced_parameters_outside_their_domain_are_a_wall():
    """Fails if traced calibration values bypass the domain checks."""
    det = make_detector((1, 1))
    plan = ox.RampPlan(1.0, 2, 1)
    obs = det.bind(measurement(det, [[[1.0]]], plan), plan)
    rate = rates([[[2.0]]])

    @jax.jit
    def word(floor, slope, row, alternating):
        d = eqx.tree_at(
            lambda t: (
                t.variance_floor,
                t.variance_slope,
                t.offsets.row_rms,
                t.offsets.alternating_rms,
            ),
            det,
            (floor, slope, row, alternating),
        )
        return d.status(obs, rate)

    assert word(0.75, 0.5, 0.875, 0.0) == 0
    for args in (
        (-1.0, 0.5, 0.875, 0.0),
        (0.75, -0.5, 0.875, 0.0),
        (0.75, 0.5, -1.0, 0.0),
        (0.75, 0.5, 0.875, -1.0),
        (0.75, 0.5, 0.875, np.nan),
    ):
        assert word(*args) == ox.INFEASIBLE_RATE


@FLOAT64
def test_singular_capacitance_is_a_finite_gradient_wall():
    """Fails if a singular capacitance gives a finite score or a bad gradient."""
    det = make_detector(
        (1, 1),
        variance_floor=2.0**-54,
        variance_slope=0.0,
        row_rms=1.0,
        column_rms=1.0,
    )
    plan = ox.RampPlan(1.0, 2, 1)
    obs = det.bind(measurement(det, [[[1.0]]], plan), plan)
    value, grad = jax.jit(jax.value_and_grad(lambda x: det.log_prob(obs, rates(x))))(
        jnp.ones((1, 1, 1))
    )
    assert value == -np.inf and np.all(grad == 0)
    assert det.status(obs, rates([[[1.0]]])) == ox.INFEASIBLE_RATE


@FLOAT64
def test_singular_capacitance_has_finite_information():
    """Fails if a singular capacitance leaves information feasible or nonfinite."""
    det = make_detector(
        (1, 1),
        variance_floor=2.0**-54,
        variance_slope=0.0,
        row_rms=1.0,
        column_rms=1.0,
    )
    plan = ox.RampPlan(1.0, 2, 1)
    unit = jnp.ones((1, 1, 1))
    obs = det.bind(measurement(det, unit, plan), plan)

    info = det.information(obs, rates(unit))
    assert info.status == ox.INFEASIBLE_RATE
    assert jnp.all(jnp.isfinite(info.inverse))
    for part in info.product(unit):
        np.testing.assert_array_equal(part, 0.0)


@FLOAT64
def test_whiten_gradient_is_finite_at_repeated_capacitance_eigenvalues():
    """Fails if repeated unit eigenvalues corrupt the whitened energy gradient."""
    det = make_detector((3, 4), alternating_rms=0.75)
    plan = ox.RampPlan(1.0, 2, 1)
    base = jnp.arange(1.0, 13.0).reshape(1, *det.shape)
    residual = jnp.linspace(-2.0, 1.0, base.size).reshape(base.shape)
    valid = np.ones(base.shape, dtype=bool)
    valid[0, 0, :] = False
    valid[0, :, -1] = False
    obs = det.bind(measurement(det, base, plan, valid=valid), plan)

    whitened = det.whiten(obs, residual, rates(base))
    assert np.all(whitened[~valid] == 0)
    grad = jax.jit(
        jax.grad(lambda x: jnp.sum(det.whiten(obs, residual, rates(x)) ** 2))
    )(base)
    assert np.all(np.isfinite(grad))
    assert np.all(grad[~valid] == 0)

    retained = valid.ravel()
    cov = covariance(det, np.asarray(base), 1)[np.ix_(retained, retained)]
    # For q = C^-1 r, the derivative of the energy is -q.T (dC) q.
    q = np.linalg.solve(cov, residual[valid])
    expected = -float(det.variance_slope) / plan.n_integrations.item() * q**2
    # tol: allow 32 condition-scaled float64 epsilons for the solves and reductions.
    tol = 32 * np.linalg.cond(cov) * np.finfo(float).eps
    np.testing.assert_allclose(grad[valid], expected, atol=tol, rtol=tol)


@FLOAT64
def test_whiten_singular_capacitance_is_a_zero_placeholder():
    """Fails if a rounded singular capacitance leaves a nonzero image or gradient."""
    det = make_detector(
        (1, 1),
        variance_floor=2.0**-55,
        variance_slope=2.0**-55,
        row_rms=1.0,
        column_rms=1.0,
    )
    plan = ox.RampPlan(1.0, 2, 1)
    residual = jnp.ones((1, 1, 1), dtype=jnp.float64)
    x = jnp.ones_like(residual)
    obs = det.bind(measurement(det, x + residual, plan), plan)
    # One integration at unit rate gives white variance (2**-55 + 2**-55) / 1
    # = 2**-54. The row and column block of the capacitance rounds
    # to 2**54 in float64, including the diagonal entries 1 + 2**54.
    assert int(det.status(obs, rates(x))) & ox.INFEASIBLE_RATE
    whitened = det.whiten(obs, residual, rates(x))
    grad = jax.jit(jax.grad(lambda x: det.whiten(obs, residual, rates(x)).sum()))(x)
    np.testing.assert_array_equal(whitened, np.zeros_like(residual))
    assert np.all(np.isfinite(grad))
    np.testing.assert_array_equal(grad, np.zeros_like(x))


@FLOAT64
@pytest.mark.parametrize("swap_axis", [False, True])
def test_whiten_is_equivariant_under_transposition(swap_axis):
    """Fails if exchanging the row and column modes changes the whitened pixels."""
    det = make_detector((3, 4), alternating_rms=0.75 if swap_axis else 0.0)
    if swap_axis:
        transposed_det = make_detector(
            det.shape[::-1], fast_axis=0, alternating_rms=0.75
        )
    else:
        transposed_det = make_detector(
            det.shape[::-1],
            row_rms=det.offsets.column_rms,
            column_rms=det.offsets.row_rms,
        )
    plan = ox.RampPlan(1.0, 2, 1)
    rng = np.random.default_rng(0)
    base = rng.uniform(0.5, 2.0, size=(1, *det.shape))
    residual = rng.uniform(0.25, 1.5, size=base.shape)
    valid = np.ones(base.shape, dtype=bool)
    valid[0, 1, 2] = False
    obs = det.bind(measurement(det, base + residual, plan, valid=valid), plan)
    axes = (0, 2, 1)
    base_t, residual_t, valid_t = (x.transpose(axes) for x in (base, residual, valid))
    obs_t = transposed_det.bind(
        measurement(transposed_det, base_t + residual_t, plan, valid=valid_t), plan
    )

    if swap_axis:
        forward = det.information(obs, rates(base)).product(residual)
        rotated = transposed_det.information(obs_t, rates(base_t)).product(residual_t)
        for value, transposed in zip(forward, rotated, strict=True):
            np.testing.assert_allclose(
                transposed, value.transpose(axes), atol=ulps(64, 1.0), rtol=0
            )
        key = jax.random.key(0)
        np.testing.assert_array_equal(
            transposed_det.draw(key, rates(base_t), plan),
            det.draw(key, rates(base), plan).transpose(axes),
        )
    whitened = det.whiten(obs, residual, rates(base))
    whitened_t = transposed_det.whiten(obs_t, residual_t, rates(base_t))
    # tol: allow 64 float64 epsilons for both evaluations with up to eight modes and
    # order-one inputs.
    tol = 64 * np.finfo(np.float64).eps
    np.testing.assert_allclose(whitened_t, whitened.transpose(axes), atol=tol, rtol=0)


@FLOAT64
def test_whiten_matches_the_symmetric_standardization():
    """Fails if whitening rotates the symmetrically standardized residual."""
    det = make_detector((3, 4))
    white_det = make_detector(det.shape, row_rms=0.0, column_rms=0.0)
    plan = ox.RampPlan(1.0, 2, 1)
    rng = np.random.default_rng(0)
    base = rng.uniform(0.5, 2.0, size=(1, *det.shape))
    residual = rng.normal(size=base.shape)
    valid = np.ones(base.shape, dtype=bool)
    valid[0, 1, 2] = False
    obs = det.bind(measurement(det, base + residual, plan, valid=valid), plan)
    rate = rates(base)

    _, white_variance = white_det.mean_and_variance(rate, plan)
    inv_std = 1 / np.sqrt(np.asarray(white_variance)[valid])
    row, col = np.nonzero(valid[0])
    row_rms = float(det.offsets.row_rms)
    column_rms = float(det.offsets.column_rms)
    # C - D is the readout covariance. One integration leaves its RMS unscaled.
    readout_cov = row_rms**2 * (row[:, None] == row) + column_rms**2 * (
        col[:, None] == col
    )
    scaled_cov = np.eye(row.size) + inv_std[:, None] * readout_cov * inv_std
    eigenvalues, eigenvectors = np.linalg.eigh(scaled_cov)
    standardized = inv_std * residual[valid]
    expected = eigenvectors @ ((eigenvectors.T @ standardized) / np.sqrt(eigenvalues))

    # tol: allow 64 condition-scaled float64 epsilons for the small eigensolve
    # and matrix-vector products.
    tol = 64 * (eigenvalues[-1] / eigenvalues[0]) * np.finfo(np.float64).eps
    np.testing.assert_allclose(
        det.whiten(obs, residual, rate)[valid], expected, atol=tol, rtol=0
    )


@FLOAT64
@pytest.mark.parametrize("shape", [(3, 4), (6, 5)])
def test_whiten_is_finite_where_eigh_rounds_below_the_identity(shape):
    """Fails if a feasible capacitance near 1 / eps gives a NaN whitened image.

    The capacitance is the identity plus a Gram matrix, so its eigenvalues are at
    least 1. At a white variance of 2**-51 the gauge eigenvalue 1 sits below the
    rounding of ``eigh``, which returns it as zero or negative for some draws,
    while the Cholesky flag still reports a feasible rate.

    Args:
        shape: Detector shape.
    """
    det = make_detector(
        shape,
        variance_floor=2.0**-51,
        variance_slope=2.0**-51,
        row_rms=1.0,
        column_rms=1.0,
    )
    plan = ox.RampPlan(1.0, 2, 1)

    def energy(x, obs, residual):
        return jnp.sum(det.whiten(obs, residual, rates(x)) ** 2)

    evaluate = jax.jit(jax.value_and_grad(energy))
    status = jax.jit(lambda o, x: det.status(o, rates(x)))
    obs = det.bind(measurement(det, np.ones((1, *shape)), plan), plan)
    rng = np.random.default_rng(0)
    for trial in range(8):
        base = jnp.asarray(rng.uniform(0.5, 2.0, size=(1, *shape)))
        residual = jnp.asarray(rng.normal(size=base.shape))
        assert not int(status(obs, base)) & ox.INFEASIBLE_RATE
        value, grad = evaluate(base, obs, residual)
        assert np.isfinite(value), trial
        assert np.all(np.isfinite(grad)), trial


@FLOAT64
def test_whiten_jvp_matches_a_central_difference_per_pixel():
    """Fails if a whitened pixel's tangent disagrees with its finite difference."""
    det = make_detector((3, 4))
    plan = ox.RampPlan(1.0, 2, 1)
    rng = np.random.default_rng(0)
    base = jnp.asarray(rng.uniform(0.5, 2.0, size=(1, *det.shape)))
    residual = jnp.asarray(rng.normal(size=base.shape))
    direction = jnp.asarray(rng.normal(size=base.shape))
    obs = det.bind(measurement(det, base + residual, plan), plan)

    @jax.jit
    def whitened(x):
        return det.whiten(obs, residual, rates(x))

    _, tangent = jax.jvp(whitened, (base,), (direction,))
    step = 1e-5
    central = (
        whitened(base + step * direction) - whitened(base - step * direction)
    ) / (2 * step)
    # tol: the central difference has O(step**2) truncation and O(eps / step)
    # rounding, both far below 1e-7 for this smooth, order-one map.
    np.testing.assert_allclose(tangent, central, rtol=0, atol=1e-7)


@FLOAT64
@pytest.mark.parametrize("gap", [1.5, 1e-9, 0.0])
def test_whitening_correction_jvp_matches_a_central_difference(gap):
    """Fails if the divided-difference JVP is wrong at distinct or close eigenvalues.

    Args:
        gap: Separation of the second and third capacitance eigenvalues.
    """
    rng = np.random.default_rng(0)
    basis, _ = np.linalg.qr(rng.normal(size=(5, 5)))
    eigenvalues = np.array([1.0, 2.5, 2.5 + gap, 4.0, 7.0])
    cap = (basis * eigenvalues) @ basis.T
    cap = 0.5 * (cap + cap.T)
    noise = rng.normal(size=cap.shape)
    d_cap = 0.5 * (noise + noise.T)

    def reference(matrix):
        values, vectors = np.linalg.eigh(matrix)
        return (vectors / (values + np.sqrt(values))) @ vectors.T

    _, tangent = jax.jvp(
        _whitening_correction,
        (jnp.asarray(cap),),
        (jnp.asarray(d_cap),),
    )
    step = 1e-5
    central = (reference(cap + step * d_cap) - reference(cap - step * d_cap)) / (
        2 * step
    )
    # tol: the matrix function is smooth even where eigenvalues meet, so the
    # central difference is accurate to O(step**2) plus O(eps / step).
    np.testing.assert_allclose(tangent, central, rtol=0, atol=1e-8)


@FLOAT64
def test_components_sum_at_scoring_precision():
    """Fails if components are summed before conversion to scoring precision."""
    det = make_detector((1, 1))
    plan = ox.RampPlan(1.0, 2, 1)
    big = jnp.full((1, 1, 1), 2.0**24, dtype=jnp.float32)
    one = jnp.ones_like(big)
    split = rates(big, star_leakage=one, thermal=-big)
    mean, _ = det.mean_and_variance(split, plan)
    assert mean.item() == 1.0
    key = jax.random.key(0)
    np.testing.assert_array_equal(
        det.draw(key, split, plan), det.draw(key, rates(one), plan)
    )


@FLOAT64
def test_offset_reads_the_same_in_draw_and_score():
    """Fails if a band offset vector is applied along the column axis."""
    det = make_detector((1, 2))
    plan = ox.RampPlan(1.0, 2, 1)
    rate = rates(jnp.ones((1, 1, 2)))
    with pytest.raises(ValueError, match="offset"):
        det.draw(jax.random.key(0), rate, plan, offset=jnp.array([1.0, 2.0]))
    with pytest.raises(ValueError, match="offset"):
        det.mean_and_variance(rate, plan, offset=jnp.array([1.0, 2.0]))


def covariance(det, base, count):
    """Construct the dense covariance directly from shared row and column indices."""
    row, col = np.indices(det.shape).reshape(2, -1)
    white = float(det.variance_floor) + float(det.variance_slope) * np.maximum(
        base.ravel(), 0
    )
    pattern = (-1.0) ** col
    return (
        np.diag(white)
        + float(det.offsets.alternating_rms) ** 2 * np.outer(pattern, pattern)
        + float(det.offsets.row_rms) ** 2 * (row[:, None] == row)
        + float(det.offsets.column_rms) ** 2 * (col[:, None] == col)
    ) / count


@pytest.fixture(scope="module")
def density_case():
    det = make_detector((12, 12))
    plan = ox.RampPlan(2.0, 4, 3)
    rng = np.random.default_rng(0)
    base = rng.uniform(0.05, 6.0, (1, *det.shape))
    observed = rng.normal(size=base.shape)
    offset = 0.375
    obs = det.bind(measurement(det, observed, plan), plan)
    valid = np.ones(base.size, bool)
    valid[rng.choice(base.size, base.size // 3, replace=False)] = False
    return det, obs, base, offset, valid.reshape(base.shape)


def dense_score(matrix, residual, valid):
    keep = valid.ravel()
    cov = matrix[np.ix_(keep, keep)]
    delta = residual.ravel()[keep]
    sign, log_det = np.linalg.slogdet(cov)
    assert sign == 1
    return -0.5 * (
        delta @ np.linalg.solve(cov, delta) + log_det + len(delta) * np.log(2 * np.pi)
    )


@FLOAT64
def test_density_against_dense(density_case):
    """Fails if the full precision is masked instead of the covariance.

    Allow a pixel reduction and two triangular solves of modal order.
    """
    det, obs, base, offset, mask = density_case
    matrix = covariance(det, base, 3)
    residual = np.asarray(obs.observed) - base - offset
    score = jax.jit(
        lambda valid: det.log_prob(
            replace(obs, valid=valid), rates(base), offset=offset
        )
    )
    for valid in (np.ones_like(mask), mask):
        ref = dense_score(matrix, residual, valid)
        error = abs(float(score(valid)) - ref)
        tol = float(ulps(base.size + 2 * sum(det.shape), ref))
        assert error <= tol
    keep = mask.ravel()
    delta = residual.ravel()[keep]
    restricted = np.linalg.inv(matrix)[np.ix_(keep, keep)]
    mutant_gap = abs(
        0.5
        * (
            delta @ restricted @ delta
            - delta @ np.linalg.solve(matrix[np.ix_(keep, keep)], delta)
        )
    )
    assert mutant_gap > tol


@FLOAT64
def test_two_masks_compile_once(density_case):
    """Fails if a new mask of the same shape retraces or reuses old weights."""
    det, obs, base, offset, _ = density_case
    matrix = covariance(det, base, 3)
    residual = np.asarray(obs.observed) - base - offset
    rng = np.random.default_rng(0)
    masks = []
    for fraction in (4, 2):
        valid = np.ones(base.size, bool)
        valid[rng.choice(base.size, base.size // fraction, replace=False)] = False
        masks.append(valid.reshape(base.shape))
    assert masks[0].shape == masks[1].shape and (masks[0] != masks[1]).any()
    traces = 0

    @jax.jit
    def score(valid):
        nonlocal traces
        traces += 1
        return det.log_prob(replace(obs, valid=valid), rates(base), offset=offset)

    for valid in masks:
        ref = dense_score(matrix, residual, valid)
        error = abs(float(score(valid)) - ref)
        assert error <= float(ulps(base.size + 2 * sum(det.shape), ref))
    assert traces == 1


@FLOAT64
@pytest.mark.parametrize(
    "alternating_rms", [0.0, 0.75], ids=["row_column_only", "alternating"]
)
@pytest.mark.medium(reason="compiles information, score derivatives and whitening")
def test_joint_law_against_dense_fisher(alternating_rms):
    """Fails if the zero-amplitude limit or signed covariance changes the law.

    Compare rate and pedestal directions with the Gaussian Fisher trace.
    The alternating case omits a whole row, an interior column and a pixel.
    """
    det = make_detector((3, 4), alternating_rms=alternating_rms)
    plan = ox.RampPlan(0.75, 4, 3)
    base = np.linspace(0.2, 1.8, 12).reshape(1, *det.shape)
    rng = np.random.default_rng(0)
    keep = rng.permutation([True] * 8 + [False] * 4)
    if alternating_rms:
        keep = np.array([[0, 0, 0, 0], [1, 0, 1, 1], [1, 0, 0, 1]], bool).ravel()
    obs = det.bind(measurement(det, base, plan, valid=keep.reshape(base.shape)), plan)
    full = covariance(det, base, 3)
    cov = full[np.ix_(keep, keep)]
    precision = np.linalg.inv(cov)
    condition = np.linalg.cond(cov)
    n = base.size
    flat = np.eye(2 * n)
    flux = np.r_[base.ravel(), np.zeros(n)]
    background = np.r_[np.ones(n), np.zeros(n)]
    p, q = next(
        (i, j)
        for i in np.flatnonzero(keep)
        for j in np.flatnonzero(keep)
        if i // 4 != j // 4 and i % 4 != j % 4
    )
    dirs = np.vstack(
        [flux, background, flat[p], flat[q], flat, rng.normal(size=(3, 2 * n))]
    )
    d_mean = (dirs[:, :n] + dirs[:, n:])[:, keep]
    d_cov = np.stack(
        [np.diag(d[:n][keep] * float(det.variance_slope) / 3) for d in dirs]
    )
    weighted = precision @ d_cov
    variance_term = 0.5 * np.einsum("iab,jba->ij", weighted, weighted)
    ref = d_mean @ precision @ d_mean.T + variance_term
    info = det.information(obs, rates(base), offset=0.5)
    assert info.status == 0
    residual = np.full(base.shape, -0.5)
    expected = dense_score(full, residual, keep)
    score = det.log_prob(obs, rates(base), offset=0.5)
    # One pixel reduction and two triangular solves at the active modal order.
    order = sum(det.shape) + int(alternating_rms > 0)
    assert abs(float(score) - expected) <= ulps(n + 2 * order, expected)

    def product(direction):
        return jnp.stack(info.product(*direction.reshape(2, *base.shape))).ravel()

    actual = np.asarray(jax.jit(jax.vmap(product))(dirs)) @ dirs.T
    error = np.max(abs(actual - ref))
    tol = 32 * condition * np.finfo(float).eps
    assert error <= tol * np.linalg.norm(ref, np.inf)
    # Subtract the pure mean block for the two disjoint pixels. The variance
    # contribution alone detects an implementation that drops their coupling.
    cross = actual[2, 3] - actual[2, 4 + n + q]
    assert variance_term[2, 3] > 0
    assert abs(cross - variance_term[2, 3]) <= tol * abs(ref[2, 3])
    # Differentiate the actual score at the same base. The Gaussian score
    # has one mean term and a diagonal covariance derivative.
    dr, do = jax.jit(
        jax.grad(lambda x, o: det.log_prob(obs, rates(x), offset=o), argnums=(0, 1))
    )(jnp.asarray(base), jnp.full(base.shape, 0.5))
    projected = precision @ np.full(keep.sum(), -0.5)
    rate_score = projected + (0.5 * float(det.variance_slope) / 3) * (
        projected**2 - np.diag(precision)
    )
    np.testing.assert_allclose(
        np.asarray(dr).ravel()[keep], rate_score, atol=tol, rtol=tol
    )
    np.testing.assert_allclose(
        np.asarray(do).ravel()[keep], projected, atol=tol, rtol=tol
    )
    assert np.all(np.asarray(dr).ravel()[~keep] == 0)
    assert np.all(np.asarray(do).ravel()[~keep] == 0)

    def whiten(v):
        return det.whiten(
            obs, jnp.where(obs.valid, v.reshape(base.shape), jnp.nan), rates(base)
        ).ravel()

    transform = np.asarray(jax.jit(jax.vmap(whiten))(np.eye(n))).T
    assert np.all(transform[~keep] == 0) and np.all(transform[:, ~keep] == 0)
    w = transform[np.ix_(keep, keep)]
    whitening_error = np.max(abs(w @ cov @ w.T - np.eye(keep.sum())))
    assert whitening_error <= tol
    np.testing.assert_allclose(w.T @ w, precision, rtol=tol, atol=tol)


@FLOAT64
def test_independent_limit(density_case):
    """Fails if a zero offset amplitude still adds covariance or shifts the mean."""
    _, obs, base, offset, valid = density_case
    det = make_detector(base.shape[1:], row_rms=0.0, column_rms=0.0)
    obs = replace(obs, valid=jnp.asarray(valid))
    rate = rates(base)
    mean, variance = det.mean_and_variance(rate, obs.plan, offset=offset)
    diag = (0.75 + 0.5 * base) / 3
    np.testing.assert_array_max_ulp(mean, base + offset, maxulp=1)
    np.testing.assert_array_max_ulp(variance, diag, maxulp=2)
    e = np.asarray(obs.observed)[valid] - (base[valid] + offset)
    ref = -0.5 * np.sum(e**2 / diag[valid] + np.log(2 * np.pi * diag[valid]))
    error = abs(
        float(jax.jit(lambda r: det.log_prob(obs, r, offset=offset))(rate)) - ref
    )
    assert error <= ulps(len(e) + 6, ref)
    with pytest.raises(ValueError, match="sum_bands"):
        det.mean_and_variance(rate, obs.plan, sum_bands=True)


def test_zero_alternating_draw_uses_the_same_three_streams():
    """Fails if enabling the fourth stream changes a row-plus-column draw."""
    det = make_detector()
    plan = ox.RampPlan(1.0, 4, 4)
    rate = rates(jnp.ones((1, *det.shape)))
    key = jax.random.key(0)
    pixel, row, column = jax.random.split(key, 3)
    expected = (
        1.25
        + jnp.sqrt(1.25 / 4) * jax.random.normal(pixel, (1, 2, 3))
        + (0.875 / 2) * jax.random.normal(row, (2, 1))
        + (0.625 / 2) * jax.random.normal(column, (1, 3))
    )
    np.testing.assert_array_equal(det.draw(key, rate, plan, offset=0.25), expected)


@eqx.filter_jit
def _draw(det, keys, rate, plan, offset):
    return jax.vmap(lambda k: det.draw(k, rate, plan, offset=offset))(keys)


def _limits(count, statistics):
    """Split a family error probability of 1e-4 between statistics and tails."""
    tail = 1e-4 / (2 * statistics)
    df = count - 1
    return norm.isf(tail), chi2.ppf(tail, df) / df, chi2.isf(tail, df) / df


def test_draw_variances():
    """Fails if offsets are drawn per pixel or shared along the wrong axis.

    Use 20000 draws and two-sided chi-square bounds for every row mean,
    column mean and pixel. Dropping shared terms must fail in each family.
    """
    n = 20000
    ny, nx = 3, 4
    det = make_detector((ny, nx))
    plan = ox.RampPlan(1.0, 4, 3)
    base = np.arange(1.0, ny * nx + 1).reshape(1, ny, nx)
    keys = jax.random.split(jax.random.key(0), n)
    samples = np.asarray(
        _draw(det, keys, rates(base), plan, jnp.asarray(0.25)), dtype=float
    )[:, 0]
    white = (0.75 + 0.5 * base[0]) / 3
    row, col = 0.875**2 / 3, 0.625**2 / 3
    _, lower, upper = _limits(n, ny + nx + ny * nx)
    for values, incomplete, missing in (
        (samples.mean(axis=2), white.mean(1) / nx + row, col / nx),
        (samples.mean(axis=1), white.mean(0) / ny + col, row / ny),
        (samples, white, row + col),
    ):
        variance = values.var(axis=0, ddof=1)
        ratio = variance / (incomplete + missing)
        assert np.all((lower <= ratio) & (ratio <= upper))
        assert np.any(variance / incomplete > upper)


@pytest.mark.slow(reason="131072 draws in each of 24 Gaussian moment cells")
def test_moment_grid():
    """Fails if a zero noise term or a pedestal changes another noise source.

    Use normal and chi-square intervals with 1e-4 family error across the
    48 means and variances. A 0.1 sigma bias or a factor-two variance error
    must leave its interval.
    """
    n = 2**17
    plan = ox.RampPlan(1.0, 4, 3)
    critical, lower, upper = _limits(n, 48)
    assert 0.1 * np.sqrt(n) > critical
    assert 0.5 < lower < upper < 2
    key = jax.random.key(0)
    for changes in ({}, {"variance_slope": 0.0}, {"row_rms": 0.0}, {"column_rms": 0.0}):
        det = make_detector((1, 1), **changes)
        for signal in (0.0, 1.0, 16.0):
            rate = rates([[[signal]]])
            for offset in (None, 0.25):
                key, subkey = jax.random.split(key)
                electronic = None if offset is None else jnp.asarray(offset)
                mean, variance = det.mean_and_variance(rate, plan, offset=electronic)
                reference = (
                    0.75
                    + changes.get("variance_slope", 0.5) * signal
                    + changes.get("row_rms", 0.875) ** 2
                    + changes.get("column_rms", 0.625) ** 2
                ) / 3
                assert abs(variance.item() - reference) <= ulps(6, variance)
                assert abs(mean.item() - (signal + (offset or 0.0))) <= ulps(2, mean)
                draws = np.asarray(
                    _draw(det, jax.random.split(subkey, n), rate, plan, electronic),
                    dtype=float,
                )
                m, v = mean.item(), variance.item()
                assert abs(draws.mean() - m) <= critical * np.sqrt(v / n)
                assert lower <= draws.var(ddof=1) / v <= upper


@pytest.mark.slow(reason="full signed covariance across 65536 independent draws")
def test_alternating_draws_against_dense_covariance():
    """Fails if even and odd columns do not share one signed amplitude.

    Use 65536 draws and a six-sigma band per mean and covariance entry.
    For Gaussian draws the unbiased sample covariance has variance
    (C_ii C_jj + C_ij**2) / (n - 1).
    """
    n = 2**16
    det = make_detector((3, 5), alternating_rms=0.75)
    plan = ox.RampPlan(1.0, 4, 3)
    base = np.linspace(0.25, 3.0, 15).reshape(1, *det.shape)
    cov = covariance(det, base, 3)
    diagonal = np.diag(cov)
    rate = rates(base)
    mean, variance = det.mean_and_variance(rate, plan, offset=0.25)
    np.testing.assert_allclose(
        variance.ravel(), diagonal, atol=ulps(8, variance.max()), rtol=0
    )
    keys = jax.random.split(jax.random.key(0), n)
    samples = np.asarray(
        _draw(det, keys, rate, plan, jnp.asarray(0.25)), dtype=float
    ).reshape(n, -1)
    expected = base.ravel() + 0.25
    np.testing.assert_allclose(mean.ravel(), expected, atol=ulps(2, mean.max()), rtol=0)
    assert np.all(abs(samples.mean(0) - expected) <= 6 * np.sqrt(diagonal / n))
    error = np.abs(np.cov(samples, rowvar=False) - cov)
    sigma = np.sqrt((np.outer(diagonal, diagonal) + cov**2) / (n - 1))
    assert np.all(error <= 6 * sigma)


@eqx.filter_jit
def _mode_scores(detector, obs, rate, offset):
    """Test-only copy of the former solve and normalization for a regular fit."""
    base = detector._retained(obs, rate, offset)

    def solve(gram, projected):
        lower = jnp.linalg.cholesky(jnp.eye(gram.shape[0], dtype=gram.dtype) + gram)
        modes = jax.scipy.linalg.cho_solve((lower, True), projected)
        return modes, modes @ modes, 2 * jnp.log(jnp.diag(lower)).sum()

    modes, penalty, log_cap = base.readout._on_modes(
        solve, base.gram, base.readout.project(base.weight * base.residual)
    )
    fitted = base.readout.expand(modes, base.n_rows)
    delta = base.residual - jnp.where(base.weight > 0, fitted, 0.0)
    quadratic = jnp.sum((jnp.sqrt(base.weight) * delta) ** 2) + penalty
    log_det = jnp.log(base.diagonal).sum() + log_cap
    old = -0.5 * (quadratic + log_det + obs.valid.sum() * np.log(2 * np.pi))
    return detector.log_prob(obs, rate, offset=offset), old


@FLOAT64
@vv.regression
def test_mode_solve_parity(density_case):
    """Fails if the Gram matrix gains the identity twice or the mode penalty moves."""
    detector, obs, base, offset, mask = density_case
    for rms in (0.0, 0.75):
        trial = eqx.tree_at(
            lambda d: d.offsets.alternating_rms, detector, jnp.asarray(rms)
        )
        actual, previous = _mode_scores(
            trial, replace(obs, valid=mask), rates(base), jnp.asarray(offset)
        )
        np.testing.assert_array_equal(actual, previous)
