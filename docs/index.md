# chargedup

Detector physics for coronagraph simulation: pixel response, inter-pixel capacitance, flat
field, gain and readout, built on the `AbstractDetector` contract from optixstuff.

## Detector laws

- `IntegratingDetector` returns electrons. It applies the flat before inter-pixel
  capacitance (IPC) and adds read noise after coupling. Choose `CoaddedReadout`
  for whole frames or `RampReadout` for a fitted slope. The Gaussian score uses
  marginal variances. Simulated draws include correlations between neighbors.
- `OffsetNoiseDetector` returns a single band in electrons per second. It uses
  a recorded ramp plan and a joint Gaussian law for shared read offsets.
- `EMCCDDetector` counts frames in which the amplified signal plus read noise
  strictly exceeds the output threshold. Counts require float64. Bind each
  constant-illumination segment separately. Rebind observations created with
  an earlier detector class before scoring them with `chargedup.EMCCDDetector`.

## Pixel rates and masks

A band vector supplied to `draw` represents uniform illumination. Each pixel
gets its own sample on the detector grid, with shape `(band, row, column)`.
Image offsets must fit that grid. A band vector offset always indexes bands.

Counting, uncoupled charge and additive read offsets need rates only at scored
pixels. IPC also needs every input that can send charge to a scored pixel.
The detector uses those inputs to set the rate floor. A missing or nonfinite
required input invalidates the affected outputs. When fitting an IPC kernel,
pass `fitted_taps` to `InterpixelCapacitance` as a boolean mask matching the
neighbor coefficients. Mark each free tap so its input contributes to the
derivative even at zero coupling. Fixed kernels use just their nonzero taps.

## API Reference

```{toctree}
:maxdepth: 2

autoapi/index
```
