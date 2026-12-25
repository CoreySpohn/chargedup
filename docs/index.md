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

`IntegratingDetector` holds the pixels and the electronics: size, quantum
efficiency, dark current, clock-induced charge, read noise, response,
inter-pixel capacitance (IPC), flat, gain and the readout, `CoaddedReadout` for
whole frames or `RampReadout` for a fitted slope. It computes nothing about a
frame.

- `chargedup.integration.IntegratingDetector` reads electrons from the light:
  `gather` integrates it over the pixels and applies the flat, `read_out` and
  `variance` give the recorded pixels, `law` the Gaussian law of one read with
  the covariance of coupled neighbours, and `draw` a sample. Read noise is added
  after the coupling.
- `chargedup.counting.CountingDetector` counts frames in which the amplified signal
  plus read noise strictly exceeds the output threshold. Counts require float64, and
  the light must not change between the frames of a plan. Its
  `best_frame_time_s` gives the frame time for a rate of electrons.

When fitting an IPC kernel, pass `fitted_taps` to `InterpixelCapacitance` as a
boolean mask matching the neighbor coefficients.

## API Reference

```{toctree}
:maxdepth: 2

autoapi/index
```
