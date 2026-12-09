"""Readout laws: how collected photocharge becomes integrated electrons and noise."""

import abc
from typing import override

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array
from optixstuff import Detector, FramePlan, Rates


def _per_band(value: Array, like: Array) -> Array:
    """Align a scalar or ``(W,)`` plan field with an array whose axis zero is band."""
    value = jnp.asarray(value, dtype=like.dtype)
    return (
        value.reshape(value.shape + (1,) * (like.ndim - value.ndim))
        if value.ndim
        else value
    )


class AbstractReadout(eqx.Module):
    """The part of the electron statistics that does not depend on the pixels' coupling.

    A detector owns the order of operations: the flat multiplies the photocharge
    (outside), the readout realizes the charge and its shot noise
    (``charge_moments``, ``draw_charge``), the detector couples that charge once,
    and the readout adds read noise last, uncoupled (``read_variance``,
    ``draw_read``). The noise leaves belong to the detector and arrive as
    arguments.
    """

    @abc.abstractmethod
    def charge_moments(
        self, rates: Rates, plan: FramePlan, *, dark, cic, excess
    ) -> tuple[Array, Array]:
        """Mean and shot variance of the integrated charge before coupling.

        Args:
            rates: Per-pixel photocharge rates in electron/s, flat applied.
            plan: Frame time and count per band.
            dark: Dark current in electron per pixel per second.
            cic: Clock-induced charge in electron per pixel per frame.
            excess: Variance multiplier F2 of the gain, at least one.

        Returns:
            Charge mean and the variance of its realization, each ``(W, ...)``.
        """

    @abc.abstractmethod
    def draw_charge(
        self, key: Array, rates: Rates, plan: FramePlan, *, dark, cic, excess
    ) -> Array:
        """Sample the integrated charge before coupling, one value per pixel.

        Args:
            key: JAX PRNG key.
            rates: Per-pixel photocharge rates in electron/s, flat applied.
            plan: Frame time and count per band.
            dark: Dark current in electron per pixel per second.
            cic: Clock-induced charge in electron per pixel per frame.
            excess: Variance multiplier F2 of the gain, at least one.

        Returns:
            Sampled charge of shape ``(W, ...)``.
        """

    @abc.abstractmethod
    def read_variance(self, plan: FramePlan, like: Array, read: Array) -> Array:
        """Variance the read adds to every pixel, uncorrelated.

        Args:
            plan: Frame time and count per band.
            like: Array of shape ``(W, ...)`` whose layout and dtype the result takes.
            read: Read noise in electron rms per pixel per frame.

        Returns:
            Variance broadcastable to ``like``.
        """

    def draw_read(self, key: Array, plan: FramePlan, like: Array, read: Array) -> Array:
        """Sample the read noise, independent per pixel.

        Args:
            key: JAX PRNG key.
            plan: Frame time and count per band.
            like: Array of shape ``(W, ...)`` whose layout and dtype the result takes.
            read: Read noise in electron rms per pixel per frame.

        Returns:
            Gaussian noise with the variance of ``read_variance``, shape of ``like``.
        """
        sigma = jnp.sqrt(self.read_variance(plan, like, read))
        return sigma * jax.random.normal(key, shape=like.shape, dtype=like.dtype)


class CoaddedReadout(AbstractReadout):
    """Independent frames summed: Poisson shot, dark, CIC and per-frame read noise.

    This is the electron law of ``optixstuff.Detector``, reused as it stands:
    the charge is the detector law with the read noise switched off, so the two
    never drift apart. The variance of the charge is F2 times its mean. Read
    noise adds ``n_frames * read**2``.
    """

    @staticmethod
    def _law(dark, cic, excess) -> Detector:
        """The optixstuff frame law with every term but the charge switched off."""
        return Detector(
            pixel_scale_arcsec=1.0,
            shape=(1, 1),
            qe=None,
            dark_current_e_per_pixel_s=dark,
            clock_induced_charge_e_per_pixel_frame=cic,
            excess_noise_factor_sq=excess,
        )

    @override
    def charge_moments(self, rates, plan, *, dark, cic, excess):
        return self._law(dark, cic, excess).mean_and_variance(rates, plan)

    @override
    def draw_charge(self, key, rates, plan, *, dark, cic, excess):
        return self._law(dark, cic, excess).draw(key, rates, plan)

    @override
    def read_variance(self, plan, like, read):
        return _per_band(plan.n_frames, like) * jnp.asarray(read, dtype=like.dtype) ** 2
