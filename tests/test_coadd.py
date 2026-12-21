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
    law = RowCoadd.from_integrations(w, variances, 3)
    h = np.array([[1, 0], [1, 0], [0, 1], [2 / 3, 1 / 3]])
    d = np.array([1, 2, 13, (4 * 4 + 14) / 9])
    cov = np.diag(d) + 3 * h @ h.T
    x = np.full((2, 5), np.nan, dtype=precision)
    x[0, :4] = [1, 2, -1, 3]
    data = x[0, :4]
    unit = np.eye(10, dtype=precision).reshape(10, 2, 5)
    factor = eqx.filter_jit(RowCoadd.factor)(law, unit).reshape(10, 10).T
    dense = np.zeros((10, 10))
    dense[:4, :4] = np.linalg.inv(cov)
    logdet = np.linalg.slogdet(cov)[1]
    score = -(data @ dense[:4, :4] @ data + logdet + 4 * np.log(2 * np.pi)) / 2
    assert not law.failed
    # Allow 96 peak roundings for whitening twice and the dense solve.
    for result, expected in [
        (law.weights[:, 0, :4].T, h),
        (law.variance[0, :4], d),
        (factor.T @ factor, dense),
        (law.inverse(x).ravel(), dense[:, :4] @ data),
        (law.logdet, logdet),
        (law.log_prob(x), score),
        (law.mean(variances)[0, :4], [1, 2, 13, 22 / 3]),
    ]:
        peak = precision.type(np.max(np.abs(expected)))
        np.testing.assert_allclose(result, expected, atol=float(ulps(96, peak)), rtol=0)
    grad = jax.grad(law.log_prob)(jnp.asarray(x))
    np.testing.assert_allclose(
        grad, -law.inverse(x), atol=float(ulps(96, precision.type(1))), rtol=0
    )
    draws = jax.vmap(law.draw)(jax.random.split(jax.random.key(7), 8192))
    empirical = np.cov(np.asarray(draws[:, 0, :4]).T)
    # Six Wishart standard errors per covariance entry.
    error = np.sqrt((cov**2 + np.outer(np.diag(cov), np.diag(cov))) / 8191)
    assert np.all(np.abs(empirical - cov) < 6 * error)


def test_common_mask(precision):
    """A common mean reduces both white and row variance by the same count."""
    law = RowCoadd.from_integrations(np.ones((3, 1, 4), dtype=precision), 6, 3)
    residual = jnp.ones((1, 4), dtype=precision)
    np.testing.assert_allclose(
        law.inverse(residual), 1 / 6, atol=float(ulps(24, precision.type(1))), rtol=0
    )
    empty = RowCoadd(np.zeros((2, 1, 4), dtype=precision), np.nan, 2)
    assert empty.log_prob(residual) == 0
