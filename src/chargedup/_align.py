"""Alignment of band vectors and pedestals with images."""

import jax.numpy as jnp


def align_band(value, ndim, *, vector_only=False, xp=jnp):
    """Align a band vector with an image while leaving scalar values alone.

    Args:
        value: Array, a ``(W,)`` band vector or anything else.
        ndim: Number of dimensions of the image it is aligned with.
        vector_only: Refuse spatial arrays for a scalar or per-band parameter.
        xp: Array backend, NumPy for concrete binding.

    Returns:
        ``value`` with trailing unit axes added when it is a band vector.
    """
    value = xp.asarray(value)
    if vector_only and value.ndim > 1:
        raise ValueError("per-band inputs must be scalar or shape (W,)")
    if value.ndim == 1 and ndim > 1:
        return value.reshape(value.shape + (1,) * (ndim - 1))
    return value


def align_offset(offset, shape: tuple[int, ...], *, xp=jnp):
    """Align a pedestal to a fixed output shape, keeping band first.

    Args:
        offset: Scalar, band vector, spatial plane or band image in observable units.
        shape: Target shape with band first, including aperture axes if applicable.
        xp: Array backend. Use NumPy for concrete binding before tracing.

    Returns:
        The offset broadcast to exactly the target shape.

    Raises:
        ValueError: If the pedestal would enlarge or misalign the target.
    """
    value = align_band(offset, len(shape), xp=xp)
    try:
        return xp.broadcast_to(value, shape)
    except ValueError:
        raise ValueError(
            f"offset of shape {value.shape} would enlarge or misalign target {shape}"
        ) from None
