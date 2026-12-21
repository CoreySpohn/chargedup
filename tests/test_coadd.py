"""Independent pixel-space references for row coadds."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.testing import ulps

from chargedup import RowCoadd


def test_mask_overlap(precision):
    """Equal counts need not imply shared offsets. Include an empty row."""
    w = np.array(
        [[[1, 1, 0, 2, 0], [0] * 5], [[0, 0, 1, 1, 0], [0] * 5]], dtype=precision
    )
    variances = np.where(w > 0, np.arange(1, 21).reshape(w.shape), np.nan).astype(
        precision
    )
    h = np.array([[1, 0], [1, 0], [0, 1], [2 / 3, 1 / 3]])
    d = np.array([1, 2, 13, (4 * 4 + 14) / 9])
    cov = np.diag(d) + 3 * h @ h.T
    x = np.full((2, 5), np.nan, dtype=precision)
    x[0, :4] = [1, 2, -1, 3]
    data = x[0, :4]
    unit = np.eye(10, dtype=precision).reshape(10, 2, 5)

    @eqx.filter_jit
    def evaluate(w, variances, x, unit, key):
        law = RowCoadd.from_integrations(w, variances, 3)
        factor = law.factor(unit).reshape(10, 10).T
        grad = jax.grad(law.log_prob)(x)
        draws = jax.vmap(law.draw)(jax.random.split(key, 8192))
        return (
            law.failed,
            law.weights[:, 0, :4].T,
            law.variance[0, :4],
            factor.T @ factor,
            law.inverse(x),
            law.logdet,
            law.log_prob(x),
            law.mean(variances)[0, :4],
            grad,
            draws[:, 0, :4],
        )

    failed, weights, diagonal, product, inverse, ld, value, mean, grad, draws = (
        jax.device_get(evaluate(w, variances, x, unit, jax.random.key(7)))
    )
    dense = np.zeros((10, 10))
    dense[:4, :4] = np.linalg.inv(cov)
    logdet = np.linalg.slogdet(cov)[1]
    score = -(data @ dense[:4, :4] @ data + logdet + 4 * np.log(2 * np.pi)) / 2
    assert not failed
    # Allow 96 peak roundings for whitening twice and the dense solve.
    for result, expected in [
        (weights, h),
        (diagonal, d),
        (product, dense),
        (inverse.ravel(), dense[:, :4] @ data),
        (ld, logdet),
        (value, score),
        (mean, [1, 2, 13, 22 / 3]),
    ]:
        peak = precision.type(np.max(np.abs(expected)))
        np.testing.assert_allclose(result, expected, atol=float(ulps(96, peak)), rtol=0)
    np.testing.assert_allclose(
        grad, -inverse, atol=float(ulps(96, precision.type(1))), rtol=0
    )
    empirical = np.cov(draws.T)
    # Six Wishart standard errors per covariance entry.
    error = np.sqrt((cov**2 + np.outer(np.diag(cov), np.diag(cov))) / 8191)
    assert np.all(np.abs(empirical - cov) < 6 * error)


def test_common_mask(precision):
    """A common mean reduces both white and row variance by the same count."""

    @eqx.filter_jit
    def evaluate(weights):
        law = RowCoadd.from_integrations(weights, 6, 3)
        residual = jnp.ones_like(weights[0])
        empty = RowCoadd(jnp.zeros_like(weights), np.nan, 2)
        return law.inverse(residual), empty.log_prob(residual)

    inverse, value = evaluate(np.ones((3, 1, 4), dtype=precision))
    np.testing.assert_allclose(
        inverse, 1 / 6, atol=float(ulps(24, precision.type(1))), rtol=0
    )
    assert value == 0
