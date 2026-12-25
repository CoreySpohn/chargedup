"""The static margin of the hardware and the flat window."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from chargedup import ChargeResponse, IntegratingDetector, InterpixelCapacitance

PIXEL = 0.02  # arcsec
PITCH_UM = (18.0, 18.0)
SIGMA_UM = 12.0  # 2/3 of a pixel: margin ceil(5 * 2/3) = 4, plus one coupling pixel
SHAPE = (12, 14)
# Asymmetric and strong: a transposed kernel or a dropped neighbour differs.
TAPS = np.array([[0.0, 0.10, 0.0], [0.02, 0.0, 0.01], [0.0, 0.03, 0.01]])


def _flat():
    flat = 1.0 + 0.2 * np.sin(np.arange(np.prod(SHAPE)) * 0.9).reshape(SHAPE)
    return flat / flat.mean()


def _detector(**kwargs):
    base = dict(
        pixel_scale_arcsec=PIXEL,
        shape=SHAPE,
        response=ChargeResponse(SIGMA_UM),
        pixel_pitch_um=PITCH_UM,
        ipc=InterpixelCapacitance(TAPS),
        flat=_flat(),
    )
    base.update(kwargs)
    return IntegratingDetector(**base)


def test_margin_is_static_and_counts_diffusion_and_coupling():
    """The margin is the diffusion widths plus the kernel reach, from declared bounds.

    Sigma 12 um over an 18 um pitch is 2/3 pixel: ceil(5 * 2/3) = 4, plus one
    coupling pixel. A larger declared bound raises it; no response or coupling
    removes its share. Fails if the margin reads the fitted width or drops either part,
    if it takes the coarser of two pitches, or if a width beyond it passes.
    """
    assert _detector().margin_px() == 4 + 1
    assert _detector(pixel_pitch_um=(18.0, 36.0)).margin_px() == 4 + 1
    assert _detector(response=ChargeResponse(SIGMA_UM, 3 * SIGMA_UM)).margin_px() == 11
    assert _detector(ipc=None).margin_px() == 4
    assert _detector(response=None, pixel_pitch_um=None).margin_px() == 1
    assert _detector(response=None, pixel_pitch_um=None, ipc=None).margin_px() == 0
    # The bound is static: a fit that moves the width does not move the margin.
    moved = eqx.tree_at(
        lambda d: d.response.diffusion_sigma_um, _detector(), jnp.asarray(1.0)
    )
    assert moved.margin_px() == 5
    wide = eqx.tree_at(
        lambda r: r.diffusion_sigma_um, ChargeResponse(1.0), jnp.array(1.5)
    )
    with pytest.raises(eqx.EquinoxRuntimeError, match="margin is too small"):
        eqx.filter_jit(wide.multiplier)(jnp.zeros(1), jnp.zeros(1), PITCH_UM)
    with pytest.raises(ValueError, match="exceeds max_sigma_um"):
        ChargeResponse(SIGMA_UM, SIGMA_UM / 2)
    traced = jax.jit(
        lambda s: IntegratingDetector(
            pixel_scale_arcsec=PIXEL,
            shape=SHAPE,
            response=ChargeResponse(s),
            pixel_pitch_um=PITCH_UM,
        ).margin_px()
    )
    with pytest.raises(ValueError, match="traced diffusion width needs max_sigma_um"):
        traced(1.0)


def test_impossible_hardware_is_refused():
    """Fails if a gain takes noise away, taps move more charge than there is, or a flat
    is judged where its support says that it means nothing."""
    with pytest.raises(ValueError, match="excess_noise_factor_sq"):
        _detector(excess_noise_factor_sq=0.9)
    with pytest.raises(ValueError, match="at most one"):
        InterpixelCapacitance([[0.6, 0.0, 0.6]])
    support = np.broadcast_to(np.arange(SHAPE[1]) < 5, SHAPE)
    flat = np.where(support, 1.0, 0.2)
    _detector(flat=flat, flat_support=support)
    with pytest.raises(ValueError, match="average to one"):
        _detector(flat=flat)


def test_a_measured_efficiency_ends_with_its_table():
    """Fails if light beyond the table is counted, or a constant hides the table."""
    detector = _detector(qe_curve=([500.0, 600.0], [0.5, 0.8]))
    found = detector.quantum_efficiency(jnp.array([499.0, 500.0, 550.0, 600.0, 601.0]))
    np.testing.assert_allclose(found, [0.0, 0.5, 0.65, 0.8, 0.0], rtol=1e-14)


def test_the_flat_window_slices_the_flat_and_zeros_off_the_detector(precision):
    """The window is the flat at the crop and zero where no pixel exists.

    Fails if the origin or margin offsets the slice, the outside is not zero,
    or a crop beyond the detector is accepted.
    """
    detector = _detector()
    flat = np.asarray(detector.flat)
    window = np.asarray(detector.flat_window((3, 4), (6, 7), 2))
    assert window.shape == (10, 11)
    np.testing.assert_array_equal(window, flat[1:11, 2:13])
    corner = np.asarray(detector.flat_window((0, 0), (3, 3), 2))
    np.testing.assert_array_equal(corner[:2], 0.0)
    np.testing.assert_array_equal(corner[:, :2], 0.0)
    np.testing.assert_array_equal(corner[2:, 2:], flat[:5, :5])
    unit = _detector(flat=None).flat_window((0, 0), (2, 2), 1, dtype=precision)
    np.testing.assert_array_equal(np.asarray(unit), _unit_window())
    assert unit.dtype == jnp.dtype(precision)
    for bad in ((10, 0), (0, 13), (-1, 0)):
        with pytest.raises(ValueError, match="not inside"):
            detector.flat_window(bad, (3, 3), 0)


def _unit_window():
    out = np.zeros((4, 4))
    out[1:, 1:] = 1.0
    return out
