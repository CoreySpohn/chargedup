# chargedup

Detector physics for coronagraph simulation: pixel response, inter-pixel capacitance, flat
field, gain and readout.

New here? [From a data sheet to a frame](from_a_data_sheet_to_a_frame.md) builds a detector, draws
a frame and checks it by hand.

```{toctree}
:maxdepth: 1
:hidden:

from_a_data_sheet_to_a_frame
```

## The hardware and the laws

`DetectorHardware` holds the pixels and the electronics: size, quantum
efficiency, dark current, clock-induced charge, read noise, response,
inter-pixel capacitance (IPC), flat, gain and the readout, `CoaddedReadout` for
whole frames or `RampReadout` for a fitted slope. It computes nothing about a
frame.

A detector below takes the charge and a plan, an `optixstuff.FramePlan` of the
frame time in seconds and the number of frames. It gives the record, the pixels
that the camera reports, and its law, the probability distribution of the record.

- `chargedup.integration.IntegratingDetector` reads electrons from the light:
  `gather` integrates it over the pixels and applies the flat, `read_out` and
  `variance` give the recorded pixels, `law` the Gaussian law of one read with
  the covariance of coupled neighbors, and `draw` a sample. Read noise is added
  after the coupling.
- `chargedup.counting.CountingDetector` counts frames in which the amplified signal
  plus read noise strictly exceeds the output threshold. It reads uncoupled
  pixels frame by frame, so it refuses an `ipc`, a `RampReadout`, an
  `excess_noise_factor_sq` other than one, and a map of read noise. The light
  must not change between the frames of a plan. Its `best_frame_time_s` gives
  the frame time for a rate of electrons.

Both detectors require float64: call
`jax.config.update("jax_enable_x64", True)` before any array is made.

`InterpixelCapacitance(neighbours)` takes the coupling coefficients of the
neighbors as an odd-by-odd array, and the center tap is one minus their sum.
`InterpixelCapacitance.from_kernel` takes a whole kernel that sums to one, and
`from_deconvolution_kernel` inverts a kernel that removes the coupling. Nothing
in `chargedup` fits a kernel. When a fit of your own changes the taps, pass
`fitted_taps` to `InterpixelCapacitance` as a boolean mask matching the neighbor
coefficients.

## API Reference

```{toctree}
:maxdepth: 2

autoapi/index
```
