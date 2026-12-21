"""Pixel integration of a band-limited field: absolute scale, closed form and edges."""

import math

import equinox as eqx
import ineedvalidation as vv
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.testing import ulps
from optixstuff import Image, Measure, PixelGrid

from chargedup import ChargeResponse
from chargedup import response as response_module
from chargedup.response import sample_pixels

_collect = eqx.filter_jit(sample_pixels)

AREA_BASIS = (0.031, 0.047)  # native pixel size, arcsec: anisotropic, area not one
PITCH_UM = (18.0, 15.0)


def _native(shape, centre, basis=AREA_BASIS):
    return PixelGrid(
        shape, centre[0], centre[1], ((basis[0], 0.0), (0.0, basis[1])), "arcsec"
    )


def _fine(native, q, phase=(0.0, 0.0), margin=0):
    """Fine grid of the padded native grid whose pixel centres sit at ``phase``."""
    padded = native.padded(margin)
    shape = (padded.shape[0] * q, padded.shape[1] * q)
    basis = tuple(tuple(v / q for v in row) for row in native.basis)
    # Native index k sits at fine index q (k - c) + c_fine: c_fine follows the phase.
    cx = q * (native.center_x + margin) + phase[0]
    cy = q * (native.center_y + margin) + phase[1]
    return PixelGrid(shape, cx, cy, basis, "arcsec")


def _image(fine, data, measure=None, cutoff=(0.2, 0.2)):
    return Image(
        jnp.asarray(data),
        fine,
        (),
        measure or Measure.density("grid"),
        "photon/s",
        "band_limited",
        cutoff_cycles_per_sample=cutoff,
    )


@vv.case("detector-pixel-scale", "code-verification")
@pytest.mark.parametrize("q", [2, 3, 4])
@pytest.mark.parametrize("measure", ["density", "energy"])
def test_t1_absolute_uniform_illumination(q, measure, precision):
    """T1: a uniform field integrates to its density times the native pixel area.

    Fails if fine-cell energies are decimated instead of integrated (values low by
    q squared: 4, 9, 16) or the native pixel area is not restored on the density
    path (wrong by the area, 1.4e-3), or the inverse FFT assumes an even width
    for the 21-column fine grid. Expected value from primitives, I0 times
    the product of the two basis lengths. Tolerance: floating-point, 16 ulps (the
    FFT pair of a one-bin spectrum), measured below 6 in both lanes.
    """
    native = _native((8, 7), (3.5, 2.5))
    fine = _fine(native, q)
    i0 = 3.7
    expected = i0 * AREA_BASIS[0] * AREA_BASIS[1]
    density = np.full(fine.shape, i0, dtype=precision)
    data = density if measure == "density" else density * fine.pixel_area
    kind = Measure.density("grid") if measure == "density" else Measure.integral()
    out = _collect(
        _image(fine, data, kind),
        native,
        ChargeResponse(2.0),
        jnp.asarray(PITCH_UM, dtype=precision),
    )
    assert out.grid == native and out.measure == Measure.integral()
    np.testing.assert_allclose(
        out.data, expected, rtol=0, atol=ulps(16, expected), err_msg="T1"
    )
    # Mutants: decimation of the fine energies, and no area restoration.
    energy = i0 * fine.pixel_area
    for mutant in (energy, i0):
        assert abs(mutant - expected) > 100 * ulps(16, expected)
    assert expected / energy == pytest.approx(q**2)
    assert fine.relation_to(native).factor_xy == (q, q)


# T2 -------------------------------------------------------------------------

SIGMA_PX = (0.20, 0.25)  # diffusion width in native pixels, x then y
SIGMA_UM = 2.0
T2_PITCH = (SIGMA_UM / SIGMA_PX[0], SIGMA_UM / SIGMA_PX[1])
# (fx, fy, amplitude, phase): whole cycles over the 20-pixel period.
T2_TERMS = ((0.4, 0.15, 1.0, 0.3), (0.05, -0.1, 0.4, 1.1), (0.2, 0.3, 0.25, -0.7))
T2_PEDESTAL = 2.0


def _transfer(fx, fy, sigma=SIGMA_PX):
    return (
        np.sinc(fx)
        * np.sinc(fy)
        * np.exp(-2 * np.pi**2 * ((sigma[0] * fx) ** 2 + (sigma[1] * fy) ** 2))
    )


def _field(u, v):
    out = T2_PEDESTAL + 0 * u
    for fx, fy, amplitude, phi in T2_TERMS:
        out = out + amplitude * np.cos(2 * np.pi * (fx * u + fy * v) + phi)
    return out


def _t2_oracle(native, sigma=SIGMA_PX):
    """Closed-form pixel integral at the native pixel centres."""
    ny, nx = native.shape
    u = np.arange(nx) - native.center_x
    v = np.arange(ny) - native.center_y
    uu, vv_ = np.meshgrid(u, v)
    out = T2_PEDESTAL + 0 * uu
    for fx, fy, amplitude, phi in T2_TERMS:
        out = out + amplitude * _transfer(fx, fy, sigma) * np.cos(
            2 * np.pi * (fx * uu + fy * vv_) + phi
        )
    return out * native.pixel_area


def _t2_fine(native, q, phase):
    fine = _fine(native, q, phase)
    ny, nx = fine.shape
    u = (np.arange(nx) - fine.center_x) / q
    v = (np.arange(ny) - fine.center_y) / q
    return fine, _field(*np.meshgrid(u, v))


def _ladder(m, f, sigma, u0, nodes=48):
    """Brute-force pixel integral of exp(2 pi i f u) diffused by Gaussian quadrature."""
    x, w = np.polynomial.hermite.hermgauss(nodes)
    t = (np.arange(m) + 0.5) / m - 0.5
    arg = u0 + t[:, None] + np.sqrt(2) * sigma * x[None, :]
    return (np.exp(2j * np.pi * f * arg) * w).sum() / (np.sqrt(np.pi) * m)


@vv.case("detector-pixel-scale", "solution-verification", refined_parameter="subpixels")
def test_t2_oracle_ladder():
    """T2 oracle: the closed form is the limit of a brute-force subpixel ladder.

    Fails if the sinc-times-Gaussian oracle is not the pixel integral. The ladder
    integrates the diffused fringe numerically (midpoint over 16, 32 and 64
    subpixels, Gauss-Hermite diffusion), so it checks the oracle itself, not the
    library. Basis: observed order in [1.9, 2.1] and a Richardson value within
    1e-6 of the closed form.
    """
    fx, fy, _amplitude, phi = T2_TERMS[0]
    u0, v0 = 1.3, -2.1
    closed = _transfer(fx, fy) * np.cos(2 * np.pi * (fx * u0 + fy * v0) + phi)
    values = []
    for m in (16, 32, 64):
        z = _ladder(m, fx, SIGMA_PX[0], u0) * _ladder(m, fy, SIGMA_PX[1], v0)
        values.append((z * np.exp(1j * phi)).real)
    errors = [abs(value - closed) for value in values]
    orders = [math.log2(errors[i] / errors[i + 1]) for i in range(2)]
    assert all(1.9 <= order <= 2.1 for order in orders), orders
    richardson = (4 * values[2] - values[1]) / 3
    assert abs(richardson - closed) < 1e-6


def _t2_runs(q, response=None, pitch=T2_PITCH):
    """Max error over the 25 phases against the closed form, per phase."""
    native = _native((20, 20), (9.5, 9.5), basis=(0.8, 1.3))
    response = response or ChargeResponse(SIGMA_UM)
    amplitude = T2_TERMS[0][2] * native.pixel_area
    worst = []
    for sx in np.linspace(0, q - 1, 5):
        for sy in np.linspace(0, q - 1, 5):
            fine, data = _t2_fine(native, q, (sx, sy))
            out = sample_pixels(
                _image(fine, data, cutoff=(0.4 / q, 0.4 / q)), native, response, pitch
            )
            worst.append(np.abs(np.asarray(out.data) - _t2_oracle(native)).max())
    return np.asarray(worst) / amplitude


@pytest.mark.float64_only(reason="1e-12 of the fringe amplitude needs binary64")
@vv.case("detector-pixel-scale", "code-verification")
@pytest.mark.parametrize("q", [2, 3])
def test_t2_pixel_integral_at_a_discriminating_frequency(q, monkeypatch):
    """T2: pixel values equal the closed-form integral at 25 sample phases.

    The field is periodic over 20 pixels with a pedestal and whole-cycle
    cosines, the strongest at (0.4, 0.15) cycles per pixel; the diffusion is 0.20
    by 0.25 pixel and the fine grid has an independent offset. Tolerance:
    floating-point, 1e-12 of the strongest fringe amplitude (FFT round-off over
    this size is near 1e-15). Fails if the pixel box is a block sum (6.9 percent
    of the amplitude at q = 2, 3.0 at q = 3), the diffusion is 0.22 for 0.20
    (2.6 percent), the half-sample phase of an even factor is dropped (0.1 cycle
    at q = 2) or the axes are swapped; each is asserted below.
    """
    good = _t2_runs(q)
    assert good.max() < 1e-12, good.max()
    # Mutant: widths 0.22 for 0.20 (and 0.275 for 0.25).
    wide = _t2_runs(q, ChargeResponse(SIGMA_UM * 1.1))
    assert wide.max() > 1e-2
    # Mutant: x and y pitch swapped.
    assert _t2_runs(q, pitch=T2_PITCH[::-1]).max() > 1e-2
    # Mutant: no sampling phase, as if the pixel centres sat on fine samples.
    real = PixelGrid.relation_to
    monkeypatch.setattr(
        PixelGrid,
        "relation_to",
        lambda fine, native: real(fine, native)._replace(phase_xy=(0.0, 0.0)),
    )
    assert _t2_runs(q).max() > 1e-2
    monkeypatch.undo()
    # Mutant: block mean of the fine samples (the pixel box without the sinc).
    native = _native((20, 20), (9.5, 9.5), basis=(0.8, 1.3))
    s = (q - 1) / 2
    _fine_grid, data = _t2_fine(native, q, (s, s))
    blocks = data.reshape(20, q, 20, q).mean(axis=(1, 3)) * native.pixel_area
    block_error = np.abs(blocks - _t2_oracle(native)).max()
    assert block_error / (T2_TERMS[0][2] * native.pixel_area) > {2: 0.06, 3: 0.025}[q]


# T6 -------------------------------------------------------------------------

SOURCE_SIGMA = 1.5  # native pixels, so the field is band-limited at both factors
DIFFUSION_PX = 1.0
MARGIN_SLACK = 2  # native pixels: DIFFUSION_MARGIN_WIDTHS keeps one width of slack


def _gauss_edge_case(q, margin, zero_margin=False):
    """Bright Gaussian on the first column of a 12 by 12 crop: kept values and truth."""
    native = _native((12, 12), (5.5, 5.5), basis=(1.0, 1.0))
    fine = _fine(native, q, ((q - 1) / 2, (q - 1) / 2), margin)
    ny, nx = fine.shape
    u = (np.arange(nx) - fine.center_x) / q
    v = (np.arange(ny) - fine.center_y) / q
    u0, v0 = -5.5, 0.5  # native pixel 0 of the columns, between the middle rows
    data = 1e5 * np.exp(
        -((u[None, :] - u0) ** 2 + (v[:, None] - v0) ** 2) / (2 * SOURCE_SIGMA**2)
    )
    if zero_margin and margin:
        keep = np.zeros(fine.shape, dtype=bool)
        keep[margin * q : -margin * q, margin * q : -margin * q] = True
        data = np.where(keep, data, 0.0)
    out = _collect(
        _image(fine, data, cutoff=(0.4, 0.4)),
        native,
        ChargeResponse(DIFFUSION_PX),
        jnp.ones(2),
    )
    # Closed form: Gaussian * Gaussian is Gaussian, then the unit box.
    big = math.sqrt(SOURCE_SIGMA**2 + DIFFUSION_PX**2)
    cdf = np.vectorize(lambda x: 0.5 * (1 + math.erf(x / math.sqrt(2))))

    def per_axis(centre):
        # Unit-box integral of the diffused Gaussian along one axis: the
        # Gaussian of width ``big`` times its peak factor sigma / big.
        k = np.arange(12) - 5.5
        return (
            SOURCE_SIGMA
            * math.sqrt(2 * math.pi)
            * (cdf((k + 0.5 - centre) / big) - cdf((k - 0.5 - centre) / big))
        )

    truth = 1e5 * per_axis(v0)[:, None] * per_axis(u0)[None, :]
    return np.asarray(out.data), truth


def _flux_and_centroid(values):
    total = values.sum()
    columns = np.arange(values.shape[1])
    return total, (values.sum(axis=0) * columns).sum() / total


@pytest.mark.float64_only(reason="the edge tolerances are below float32 resolution")
@vv.case("detector-pixel-scale", "code-verification")
@pytest.mark.parametrize("q", [2, 3])
def test_t6_edges(q):
    """T6: a bright source at the crop edge converges with margin, fails without.

    The source is a Gaussian (sigma 1.5 pixels, peak 1e5) centred on the first
    column of the crop, diffused by one pixel; the closed form is the Gaussian
    box integral. Flux must be flat to 1e-5 and the centroid to 1e-4 pixel. The
    smallest margin that meets both is printed by ``-s`` and bounds
    ``DIFFUSION_MARGIN_WIDTHS``. Fails if the margin is zero-filled (the lost half
    of the source) or too thin.
    """
    outcomes = {}
    for margin in range(0, 6):
        kept, truth = _gauss_edge_case(q, margin)
        flux, centroid = _flux_and_centroid(kept)
        flux0, centroid0 = _flux_and_centroid(truth)
        outcomes[margin] = (abs(flux / flux0 - 1), abs(centroid - centroid0))
    converged = min(m for m, (f, c) in outcomes.items() if f < 1e-5 and c < 1e-4)
    needed = response_module.DIFFUSION_MARGIN_WIDTHS * DIFFUSION_PX
    print(f"T6 q={q}: smallest converged margin {converged} px; errors {outcomes}")
    assert converged <= needed
    # The margin the response asks for converges; the pixel-wise error is small too.
    margin = response_module.diffusion_margin_px(DIFFUSION_PX, (1.0, 1.0))
    kept, truth = _gauss_edge_case(q, margin)
    assert np.abs(kept - truth).max() < 1e-5 * truth.max()
    # The edge case has to discriminate: zero margin fails, and the margin the
    # response asks for is not wasteful beyond the declared slack.
    assert converged >= 1, outcomes
    assert margin - converged <= MARGIN_SLACK, (margin, converged)
    # A margin one pixel short of convergence fails the tolerance.
    short = outcomes[converged - 1]
    assert short[0] > 1e-5 or short[1] > 1e-4
    # Mutant: zero-filled margin.
    zeroed, truth = _gauss_edge_case(q, margin, zero_margin=True)
    flux, centroid = _flux_and_centroid(zeroed)
    flux0, centroid0 = _flux_and_centroid(truth)
    assert abs(flux / flux0 - 1) > 1e-2 and abs(centroid - centroid0) > 1e-2


@vv.regression
def test_refinement_parity():
    """Fails if the new grid relation reverses axes or rounds a fractional phase."""
    native = _native((8, 7), (3.5, 2.5))
    fine = PixelGrid(
        (28, 20),
        10.25,
        9.0,
        ((AREA_BASIS[0] / 2, 0.0), (0.0, AREA_BASIS[1] / 3)),
        "arcsec",
    )
    # Test-only copy of the former refinement arithmetic for valid grids.
    factor = np.rint(
        np.linalg.norm(native.basis, axis=0) / np.linalg.norm(fine.basis, axis=0)
    )
    first = (fine.center_x, fine.center_y) - factor * (native.center_x, native.center_y)
    start = np.floor(first)
    assert fine.relation_to(native) == (
        tuple(factor),
        tuple(start),
        tuple(first - start),
    )
