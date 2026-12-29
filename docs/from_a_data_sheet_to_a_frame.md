# From a data sheet to a frame

A detector comes with a data sheet: so many pixels, so much dark current, so much noise in a
read. This page turns one into a detector that draws frames, checks its numbers by hand, and
compares the two ways to read a faint pixel.

## The data sheet

`chargedup.DetectorHardware` holds what the sheet says, and nothing more. The numbers here are
round ones, like those of the sensors that are planned for faint light.

```python
import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np
from chargedup import DetectorHardware

chip = DetectorHardware(
    pixel_scale_arcsec=0.007,  # what one pixel sees on the sky, in arcsec and not in mas
    shape=(100, 100),  # rows, columns
    qe=0.9,  # electrons for each photon
    dark_current_e_per_pixel_s=3e-5,
    clock_induced_charge_e_per_pixel_frame=1e-3,
    read_noise_e_rms=2.0,  # of one read
)
```

A quantum efficiency that changes with the wavelength goes into `qe_curve`, as wavelengths in nm
and values between 0 and 1.

## A reader for the chip

The chip says nothing about how its frames are made. That is the job of a second object, which
takes the chip. `chargedup.integration.IntegratingDetector` adds up all electrons of a pixel, as
a normal camera does:

```python continuation
from chargedup.integration import IntegratingDetector

camera = IntegratingDetector(chip)
```

This object, and not the chip, goes into an observatory of
[coronagraphoto](https://coronagraphoto.readthedocs.io/en/latest/).

## Electrons that are not light

An exposure is a number of frames of some length. Here it is an hour in 36 frames of 100 s:

```python continuation
from optixstuff import FramePlan

plan = FramePlan(frame_time_s=100.0, n_frames=36)
dark = camera.dark_charge(plan)
```

The dark current runs all the time, and the clock-induced charge comes once in each frame. By
hand that is 3e-5 x 3600 = 0.108 and 1e-3 x 36 = 0.036 electrons, 0.144 in all:

```python continuation
by_hand = 3e-5 * 3600 + 1e-3 * 36
assert abs(float(dark[0, 0]) - by_hand) < 1e-12
```

## A frame and its noise

`draw` takes the mean number of electrons that the light leaves in each pixel, and draws what the
camera reports. Give every pixel 5 electrons in the hour:

```python continuation
light = jnp.full((100, 100), 5.0)
frame = camera.draw(jax.random.key(0), light, plan)
```

The ten thousand pixels scatter for two reasons. Electrons come at random, so a mean of $N$
scatters by $\sqrt N$. And each of the 36 reads adds a noise of 2 electrons. The variances add up
to 5.144 + 36 x 4 = 149, a scatter of 12.2 electrons:

```python continuation
scatter = np.sqrt(5.144 + 36 * 2.0**2)
assert abs(float(frame.std()) / scatter - 1) < 0.03
assert np.isclose(float(camera.variance(light, plan)[0, 0]), scatter**2)
```

The light is 5 electrons and its noise is 12. Nearly all of this noise comes from the reads.

## Fewer reads, or none that matter

One way out is to read less often. One frame of an hour has one read, and a scatter of
$\sqrt{5.109 + 4} = 3$ electrons:

```python continuation
once = FramePlan(frame_time_s=3600.0, n_frames=1)
assert np.isclose(float(camera.variance(light, once)[0, 0]), 5 + 0.108 + 0.001 + 4.0)
```

In space a frame of an hour is hit by many cosmic rays. The other way out multiplies the electrons
in front of the read, a thousand times here, so that a single one stands far above the noise. Then a
frame is only asked whether it holds an electron: does the pixel pass a threshold?

```python continuation
from chargedup.counting import CountingDetector

multiplying = DetectorHardware(
    pixel_scale_arcsec=0.007,
    shape=(100, 100),
    qe=0.9,
    dark_current_e_per_pixel_s=3e-5,
    clock_induced_charge_e_per_pixel_frame=1e-3,
    read_noise_e_rms=60.0,  # behind the register, where one electron has become a thousand
)
counter = CountingDetector(multiplying, em_gain=1000.0, threshold_e=300.0)
counts = counter.draw(jax.random.key(0), light, plan)
```

The record is now a number of frames that counted. Some electrons are lost, because the gain of a
single one is random and stays below 300 in a quarter of all cases, $1 - e^{-0.3} = 0.26$. A second
electron in a frame adds nothing. What is left is still far better. Compare the light over the
noise, with the slope of the counts for the counter:

```python continuation
def signal_to_noise(detector, plan):
    """Five electrons of light over the scatter of one pixel."""
    mean = detector.read_out(light, plan) - detector.read_out(0 * light, plan)
    return float((mean / jnp.sqrt(detector.variance(light, plan)))[0, 0])


print(f"36 frames, read noise of 2 electrons: {signal_to_noise(camera, plan):.2f}")
print(f"1 frame, read noise of 2 electrons:   {signal_to_noise(camera, once):.2f}")
print(f"36 frames, each one counted:          {signal_to_noise(counter, plan):.2f}")
assert signal_to_noise(counter, plan) > signal_to_noise(camera, once)
```

No detector can beat $\sqrt 5 = 2.24$ for five electrons.

How long should a frame of a counter be? A short one holds mostly clock-induced charge, and a long
one two electrons that count once. `best_frame_time_s` finds the length between the two for a rate
of light, here that of our pixel:

```python continuation
best_s = float(counter.best_frame_time_s(5.0 / 3600.0))
print(f"best frame: {best_s:.0f} s")
```

## Change a number

Do not change a chip with `dataclasses.replace`, which stops with an error about `_qe`. Make a new
one, or put a value into a copy:

```python continuation
import equinox as eqx

noisier = eqx.tree_at(lambda c: c.hardware.read_noise_e_rms, camera, jnp.array(3.0))
assert noisier.variance(light, plan)[0, 0] > camera.variance(light, plan)[0, 0]
```

## Which one to take

| Light in a pixel | Take |
|---|---|
| many electrons in a frame, such as a bright star | `integration.IntegratingDetector` |
| far less than one electron in a frame, such as an Earth in a spectrograph | `counting.CountingDetector` |
| an infrared array that is read many times before each reset | `integration.IntegratingDetector` with `readout=RampReadout(...)` in the chip |

Set `full_well_e` to the charge capacity between resets. The detector checks the mean
charge per frame, so a random fluctuation above the limit does not change the status.
For a flagged ramp the check stops at the last group used. Without a capacity the
detector skips this check.
