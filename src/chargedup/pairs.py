"""Estimate detector variance from disjoint pairs of reduced ramps."""

import numpy as np
from scipy.optimize import minimize

_FIT_TOL = 1e-10  # tol: algorithm, change in the mean of -2 log likelihood


def fit_pair_variance(diff_e, good, read_e2, shot_e2, row_e2):
    """Fit a shot multiplier and an extra variance to Gaussian ramp differences.

    Each pixel has independent variance read_e2 + multiplier * shot_e2 + floor.
    Each row of each difference also has its own zero-mean Gaussian offset
    of known variance. The likelihood integrates out those offsets. Both fitted
    parameters are nonnegative. This is a host-side float64 calibration.

    Args:
        diff_e: Independent differences in electrons, shape (pairs, ny, nx).
            To calibrate the variance of a mean of n equal integrations, divide
            each disjoint difference of two integrations by sqrt(2 n).
        good: Boolean (ny, nx) mask common to all pairs. False pixels are ignored.
        read_e2: Positive read variance of the mean, (ny, nx), electrons squared.
        shot_e2: Nonnegative shot variance proxy for that mean, same shape and units.
        row_e2: Nonnegative row variance of the mean in electrons squared,
            a scalar or (ny, 1).

    Returns:
        ((multiplier, floor_e2), (multiplier_error, floor_error_e2)). Errors
        are standard deviations from the inverse expected Fisher information,
        conditional on the mask and the supplied variances. A parameter at its
        lower bound has no symmetric error and its entry is None.

    Raises:
        ValueError: Invalid samples, a singular design, or a failed fit.
    """
    good = np.asarray(good)
    if good.ndim != 2 or good.dtype != bool or not good.any():
        raise ValueError("good must be a 2D boolean mask with retained pixels")
    if any(np.iscomplexobj(a) for a in (diff_e, read_e2, shot_e2, row_e2)):
        raise ValueError("differences and variances must be real")
    diff, read, shot, row = (
        np.asarray(a, dtype=float) for a in (diff_e, read_e2, shot_e2, row_e2)
    )
    if diff.ndim != 3 or not len(diff) or diff.shape[1:] != good.shape:
        raise ValueError("diff_e needs at least one pair and the same grid as good")
    if read.shape != good.shape or shot.shape != good.shape:
        raise ValueError("read_e2 and shot_e2 must match good")
    if row.shape not in ((), (len(good), 1)):
        raise ValueError("row_e2 must be scalar or (ny, 1)")
    diff = np.where(good, diff, 0.0)
    read = np.where(good, read, 1.0)
    shot = np.where(good, shot, 0.0)
    if not all(np.isfinite(a).all() for a in (diff, read, shot, row)):
        raise ValueError("retained differences and variances must be finite")
    if np.any(read <= 0) or np.any(shot < 0) or np.any(row < 0):
        raise ValueError("read_e2 must be positive and shot_e2 and row_e2 nonnegative")
    if np.ptp(shot[good]) == 0:
        raise ValueError("singular design: retained shot_e2 must vary")

    n = len(diff)
    count = n * good.sum()
    scale = max(float(np.median(read[good])), 1.0)
    squares = np.sum(diff**2, axis=0)

    def precision(multiplier, floor):
        variance = np.where(good, read + multiplier * shot + floor, 1.0)
        weight = good / variance
        # One rank-one update per row. Its determinant factor also enters the fit.
        determinant = 1 + row * weight.sum(axis=1, keepdims=True)
        return variance, weight, determinant, row / determinant

    def objective(parameters):
        variance, w, determinant, t = precision(parameters[0], parameters[1] * scale)
        sums = (diff * w).sum(axis=2, keepdims=True)
        solved = w * (diff - t * sums)
        value = (
            n * (np.log(variance).sum() + np.log(determinant).sum())
            + (squares * w).sum()
            - (t * sums**2).sum()
        )
        score = n * (w - t * w**2) - (solved**2).sum(axis=0)
        gradient = np.array([(score * shot).sum(), scale * score.sum()])
        return value / count, gradient / count

    result = minimize(
        objective, [1.0, 1.0], jac=True, bounds=[(0, None)] * 2, tol=_FIT_TOL
    )
    if not result.success:
        raise ValueError(f"pair variance fit failed: {result.message}")
    fitted = result.x * [1.0, scale]
    _, w, _, t = precision(*fitted)
    # Fisher information contracts the two designs with the elementwise
    # square of the precision. Keep the off-diagonal terms within each row.
    design = np.stack([shot, good])
    product = w**2 * design
    applied = (1 - 2 * t * w) * product + (w * t) ** 2 * product.sum(
        axis=2, keepdims=True
    )
    info = (n / 2) * np.einsum("iyx,jyx->ij", design, applied)
    if np.linalg.matrix_rank(info) < 2:
        raise ValueError("singular Fisher information for shot and floor")
    errors = np.sqrt(np.diag(np.linalg.inv(info)))
    return tuple(fitted), tuple(
        None if x == 0 else e for x, e in zip(fitted, errors, strict=True)
    )
