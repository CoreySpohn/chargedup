"""The native-rate call: crop edges, the static margin, the flat window, gradients."""

import equinox as eqx
import ineedvalidation as vv
import jax
import jax.numpy as jnp
import numpy as np
import optixstuff as ox
import pytest
from hwoutils.testing import ulps
from jax.test_util import check_grads
from optixstuff import FramePlan, Image, Measure, PixelGrid, Rates

import chargedup
from chargedup import (
    ChargeResponse,
    IntegratingDetector,
    InterpixelCapacitance,
)

PIXEL = 0.02  # arcsec
PITCH_UM = (18.0, 18.0)
SIGMA_UM = 12.0  # 2/3 of a pixel: margin ceil(5 * 2/3) = 4, plus one coupling pixel
SHAPE = (12, 14)
# Asymmetric and strong: a transposed kernel or a dropped neighbour differs.
TAPS = np.array([[0.0, 0.10, 0.0], [0.02, 0.0, 0.01], [0.0, 0.03, 0.01]])
SOURCES = (
    (3.1, 4.3, 3.0e3),
    (8.4, 10.2, 2.0e3),
    (0.6, 1.1, 3.0e3),
)  # (row, column, peak)
SOURCE_SIGMA = 1.5  # native pixels: band-limited far below the fine Nyquist
CUTOFF = (0.4, 0.4)  # cycles per fine sample, above every retained frequency
EDGE_ATOL = (
    1e-5  # of the peak: measured 3e-9 (float64) and 3e-7 (float32); mutants lose 1e-2
)
Q = 2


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


def _detector_grid(origin, shape):
    """The crop grid: the same physical axes as the full detector."""
    c = (SHAPE[1] - 1) / 2, (SHAPE[0] - 1) / 2
    basis = ((PIXEL, 0.0), (0.0, PIXEL))
    return PixelGrid(shape, c[0] - origin[1], c[1] - origin[0], basis, "arcsec")


def _field(fine, precision):
    """Gaussians of the detector, sampled on any fine grid at their physical place."""
    ny, nx = fine.shape
    step = fine.basis[0][0]
    cx0, cy0 = (SHAPE[1] - 1) / 2, (SHAPE[0] - 1) / 2
    x = (np.arange(nx) - fine.center_x) * step / PIXEL + cx0
    y = (np.arange(ny) - fine.center_y) * step / PIXEL + cy0
    data = sum(
        peak
        * np.exp(
            -((x[None, :] - col) ** 2 + (y[:, None] - row) ** 2) / (2 * SOURCE_SIGMA**2)
        )
        for row, col, peak in SOURCES
    )
    return Image(
        jnp.asarray(data, dtype=precision),
        fine,
        (),
        Measure.density("grid"),
        "electron/s",
        "band_limited",
        cutoff_cycles_per_sample=CUTOFF,
    )


def _rate(detector, origin, shape, precision, margin=None):
    grid = _detector_grid(origin, shape)
    margin = detector.margin_px() if margin is None else margin
    image = _field(grid.refined(Q, margin), precision)
    return detector.native_rate(image, grid, crop_origin=origin)


def _full(detector, precision):
    return np.asarray(_rate(detector, (0, 0), SHAPE, precision).data)


@vv.case("detector-pixel-scale", "code-verification")
@pytest.mark.parametrize(
    ("origin", "shape"),
    [((3, 4), (6, 7)), ((0, 0), (7, 8)), ((5, 6), (7, 8))],
    ids=["interior", "touching the detector corner", "touching the far edges"],
)
def test_crop_edge_pixels_match_the_full_frame(origin, shape, precision):
    """A crop holds what the same pixels hold in a full-frame computation.

    The full frame is computed once with the detector's own zero fill at its
    physical edge; each crop is built from the field on its own padded fine grid
    and read with its own flat window. Sources sit within two pixels of the
    interior crop's edges. Tolerance: 2e-4 of the brightest pixel, the field
    truncated at 4.5 widths on the crop's padded array (measured 4e-5).

    Fails if the coupling is zero-filled at the crop edge (the lost tap times
    the edge pixel, about 1e-1 of the peak), the flat is read at the wrong
    origin, or the pixels that lie off the detector keep charge.

    Args:
        origin: Crop first pixel on the detector.
        shape: Crop shape.
        precision: Active floating-point dtype.
    """
    detector = _detector()
    full = _full(detector, precision)
    crop = np.asarray(_rate(detector, origin, shape, precision).data)
    r, c = origin
    want = full[r : r + shape[0], c : c + shape[1]]
    atol = EDGE_ATOL * full.max()
    np.testing.assert_allclose(crop, want, rtol=0, atol=atol)

    # Mutant: no coupling pad, as the collect-then-charge_rate route on a crop.
    grid = _detector_grid(origin, shape)
    bare = grid.refined(Q, detector.margin_px() - 1)
    collected = ChargeResponse(SIGMA_UM)
    edge = chargedup.sample_pixels(_field(bare, precision), grid, collected, PITCH_UM)
    flat = detector.flat_window(origin, shape, 0, dtype=edge.data.dtype)
    zero_fill = np.asarray(detector.ipc.couple(edge.data * flat))
    assert np.abs(zero_fill - want).max() > 20 * atol
    # Mutant: the flat read at the wrong origin.
    wrong = np.asarray(
        _rate(detector, (r + 1 if r < 5 else 0, c), shape, precision).data
    )
    assert np.abs(wrong - want).max() > 20 * atol


def test_a_pad_that_keeps_charge_off_the_detector_fails(precision, monkeypatch):
    """Fails if pixels beyond the detector edge hold charge that couples inward.

    The corner crop's padded ring is off the detector; with a unit flat there
    instead of zero the edge pixels gain the outside neighbours' charge.
    """
    detector = _detector()
    real = IntegratingDetector.flat_window
    good = np.asarray(_rate(detector, (0, 0), (7, 8), precision).data)

    def ones_outside(self, origin, shape, margin=0, *, dtype=None):
        window = real(self, origin, shape, margin, dtype=dtype)
        return jnp.where(window == 0, 1.0, window)

    monkeypatch.setattr(IntegratingDetector, "flat_window", ones_outside)
    bad = np.asarray(_rate(detector, (0, 0), (7, 8), precision).data)
    assert np.abs(bad - good).max() > 20 * EDGE_ATOL * good.max()


def test_margin_is_static_and_counts_diffusion_and_coupling():
    """The margin is the diffusion widths plus the kernel reach, from declared bounds.

    Sigma 12 um over an 18 um pitch is 2/3 pixel: ceil(5 * 2/3) = 4, plus one
    coupling pixel. A larger declared bound raises it; no response or coupling
    removes its share. Fails if the margin reads the fitted width or drops either part.
    """
    assert _detector().margin_px() == 4 + 1
    assert _detector(max_diffusion_sigma_um=3 * SIGMA_UM).margin_px() == 10 + 1
    assert _detector(ipc=None).margin_px() == 4
    assert _detector(response=None, pixel_pitch_um=None).margin_px() == 1
    assert _detector(response=None, pixel_pitch_um=None, ipc=None).margin_px() == 0
    # The bound is static: a fit that moves the width does not move the margin.
    moved = eqx.tree_at(
        lambda d: d.response.diffusion_sigma_um, _detector(), jnp.asarray(1.0)
    )
    assert moved.margin_px() == 5
    with pytest.raises(ValueError, match="exceeds max_diffusion_sigma_um"):
        _detector(max_diffusion_sigma_um=SIGMA_UM / 2)
    with pytest.raises(ValueError, match="needs a response"):
        _detector(response=None, pixel_pitch_um=None, max_diffusion_sigma_um=1.0)
    traced = jax.jit(
        lambda s: IntegratingDetector(
            pixel_scale_arcsec=PIXEL,
            shape=SHAPE,
            response=ChargeResponse(s),
            pixel_pitch_um=PITCH_UM,
        ).margin_px()
    )
    with pytest.raises(ValueError, match="traced response needs max_diffusion"):
        traced(1.0)


def test_a_fine_image_with_too_little_margin_is_refused(precision):
    """Fails if a fine image short of ``margin_px()`` is read with zero fill."""
    detector = _detector()
    grid = _detector_grid((3, 4), (6, 7))
    need = detector.margin_px()
    ok = _field(grid.refined(Q, need), precision)
    assert detector.native_rate(ok, grid, crop_origin=(3, 4)).grid == grid
    short = _field(grid.refined(Q, need - 1), precision)
    with pytest.raises(ValueError, match=f"margin_px..={need}"):
        detector.native_rate(short, grid, crop_origin=(3, 4))
    more = _field(grid.refined(Q, need + 2), precision)
    np.testing.assert_allclose(
        detector.native_rate(more, grid, crop_origin=(3, 4)).data,
        detector.native_rate(ok, grid, crop_origin=(3, 4)).data,
        rtol=0,
        atol=EDGE_ATOL * float(ok.data.max()) * PIXEL**2,
    )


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


def test_native_rate_without_a_response_is_the_area_overlap_route(precision):
    """With no response and no coupling, native_rate is charge_rate of the collect.

    Fails if the flat window or the crop changes the plain route.
    """
    detector = _detector(response=None, pixel_pitch_um=None, ipc=None)
    grid = _detector_grid((2, 3), (6, 7))
    image = _field(grid.refined(Q, 0), precision)
    got = detector.native_rate(image, grid, crop_origin=(2, 3))
    flat = detector.flat_window((2, 3), (6, 7), 0, dtype=got.data.dtype)
    want = detector.collect(image, grid).data * flat
    np.testing.assert_array_max_ulp(np.asarray(got.data), np.asarray(want), maxulp=4)


@vv.case("detector-gradient", "code-verification")
def test_gradient_through_the_diffusion_width_under_jit(precision):
    """The native rate differentiates in the diffusion width with a static margin.

    The width is a traced leaf under ``jit`` and ``grad``; the margin comes from
    the declared bound, so the grid shape is static. The gradient of a weighted
    sum of the crop is nonzero and, in float64, agrees with a central difference
    (tolerance 1e-5 relative, the error of the step 1e-6 on a smooth function).

    Fails if the margin reads the traced width (a concretization error), or the
    width is cut from the graph (an exactly zero gradient).

    Args:
        precision: Active floating-point dtype.
    """
    detector = _detector(max_diffusion_sigma_um=1.5 * SIGMA_UM)
    grid = _detector_grid((3, 4), (6, 7))
    image = _field(grid.refined(Q, detector.margin_px()), precision)
    weights = jnp.asarray(np.linspace(0.5, 2.0, 42).reshape(6, 7), dtype=precision)

    def value(sigma):
        d = eqx.tree_at(lambda x: x.response.diffusion_sigma_um, detector, sigma)
        return jnp.sum(weights * d.native_rate(image, grid, crop_origin=(3, 4)).data)

    sigma = jnp.asarray(SIGMA_UM, dtype=precision)
    slope = jax.jit(jax.grad(value))(sigma)
    assert float(jnp.abs(slope)) > 1e-3
    if precision == jnp.float64:
        check_grads(value, (sigma,), order=1, modes=("rev",), rtol=1e-5, atol=1e-8)
    # A width above the declared bound raises instead of reading a thin margin.
    with pytest.raises(Exception, match="exceeds max_diffusion_sigma_um"):
        jax.jit(value)(jnp.asarray(SIGMA_UM * 2.0, dtype=precision)).block_until_ready()


def test_charge_rate_is_the_mean_of_the_frame_law_without_dark_and_cic(precision):
    """The collected charge rate times the frame gives ``mean_and_variance``'s mean.

    A flat, a coupling and read noise are on; dark current and clock-induced
    charge are off, which is the case the ``charge_rate`` contract states.
    Tolerance 16 ulps (a product and nine coupled taps).

    Fails if the flat or the coupling acts in one route and not the other.

    Args:
        precision: Active floating-point dtype.
    """
    detector = _detector(response=None, pixel_pitch_um=None, read_noise_e_rms=4.0)
    rate = jnp.asarray(np.linspace(1.0, 20.0, 168).reshape(SHAPE), dtype=precision)
    grid = _detector_grid((0, 0), SHAPE)
    image = Image(rate, grid, (), Measure.integral(), "electron/s", "nearest")
    charge = np.asarray(detector.charge_rate(image).data)
    plan = FramePlan(3.0, 2)
    rates = Rates((ox.Band(400.0, 800.0),), "electron", planet=rate[None])
    mean, _ = detector.mean_and_variance(rates, plan)
    np.testing.assert_allclose(
        np.asarray(mean[0]), charge * 6.0, rtol=ulps(16, 1.0), atol=0
    )


@pytest.mark.parametrize("what", ["flat", "ipc"])
def test_plain_detector_head_with_flat_or_coupling(what, precision):
    """The moments equal the optixstuff head with the one added effect applied by hand.

    The flat multiplies the rate before the head's frame law; the coupling mixes
    the head's mean, and its variance through ``couple_variance``, with read
    noise off so the variance is the shot term alone. Tolerance 8 ulps (the same
    arithmetic plus the coupling sum).

    Fails if the flat or the coupling acts after, or twice in, the integrating law.

    Args:
        what: Which effect is installed.
        precision: Active floating-point dtype.
    """
    kwargs = dict(
        pixel_scale_arcsec=PIXEL,
        shape=(4, 4),
        dark_current_e_per_pixel_s=0.05,
        clock_induced_charge_e_per_pixel_frame=0.01,
        excess_noise_factor_sq=1.3,
    )
    plan = FramePlan(5.0, 4)
    rate = jnp.asarray(np.linspace(0.5, 9.0, 16).reshape(1, 4, 4), dtype=precision)
    flat = jnp.asarray(np.linspace(0.8, 1.2, 16).reshape(4, 4), dtype=precision)
    flat = flat / flat.mean()
    ipc = InterpixelCapacitance(TAPS)
    extra = dict(flat=flat) if what == "flat" else dict(ipc=ipc)
    mine = IntegratingDetector(**kwargs, **extra).mean_and_variance(
        Rates((ox.Band(400.0, 800.0),), "electron", planet=rate), plan
    )
    seen = rate * flat if what == "flat" else rate
    base = ox.Detector(**kwargs).mean_and_variance(
        Rates((ox.Band(400.0, 800.0),), "electron", planet=seen), plan
    )
    if what == "ipc":
        base = (ipc.couple(base[0]), ipc.couple_variance(base[1]))
    for a, b in zip(mine, base, strict=True):
        np.testing.assert_allclose(a, b, rtol=ulps(8, 1.0), atol=0)


def test_charge_rate_and_collect_refusals(precision):
    """Fails if a flat of another shape or a density image reaches ``charge_rate``.

    ``charge_rate`` acts on a collected integral image of the flat's own shape;
    the crop route is ``native_rate``, which slices the flat itself.
    """
    detector = _detector(response=None, pixel_pitch_um=None)
    grid = _detector_grid((0, 0), (6, 7))
    crop = Image(
        jnp.ones((6, 7), dtype=precision),
        grid,
        (),
        Measure.integral(),
        "e/s",
        "nearest",
    )
    with pytest.raises(ValueError, match="slice the detector to the crop"):
        detector.charge_rate(crop)
    density = Image(
        jnp.ones(SHAPE, dtype=precision),
        _detector_grid((0, 0), SHAPE),
        (),
        Measure.density("grid"),
        "e/s",
        "nearest",
    )
    with pytest.raises(ValueError, match="integral"):
        detector.charge_rate(density)
    # The crop route needs no pre-slicing and agrees with the full frame.
    full = _detector_grid((0, 0), SHAPE)
    fine = _field(full.refined(Q, detector.margin_px()), precision)
    assert detector.native_rate(fine, full).data.shape == SHAPE
