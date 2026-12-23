# Bump or dent? A habit learned from the light

A shaded disc can be a bump lit from above or a dent lit from below: the two pictures are the same, pixel for pixel. People
mostly see it as if the light came from above, so many bumps turn into dents when the picture is turned upside down.
Small networks pick up such a habit from the world they practise in.

- **The pictures**: 32x32 gray pixels, one round or irregular shape that rises from a flat plate or sinks into it.
  Lambert shading, no cast shadows, varied size, steepness, paint and noise.
- **Three networks**: two small convolutions and 32 units, 19,816 weights, the same starting weights and the same 48,000
  shapes. The light comes from around above, from around below, or from anywhere.
- **The test**: 1,000 new pictures, and the same pictures turned by 180 degrees.

| seed | above: right in its world | answers that flip when turned | below: right in its world | flip | the two disagree | from anywhere: right |
|---|---|---|---|---|---|---|
| 1 | 993 | 996 | 997 | 999 | 996 | 495 |
| 2 | 994 | 997 | 996 | 995 | 998 | 496 |
| 3 | 993 | 998 | 998 | 998 | 995 | 504 |
| 4 | 993 | 997 | 998 | 1000 | 997 | 492 |

**Why.** A shape and its opposite have opposite slopes, and Lambert shading only sees the slope against the light. So the
pictures alone cannot tell who is right, and in 1,000 such pairs not one pixel differs. The first two networks see the same
kind of pictures with swapped answers. The third one's light says nothing, so it stays at chance.

The program prints such a pair as text, then trains and tests the three networks.

## Run

```bash
LightFromAbove [SEED [UPDATES]]
```

`UPDATES` is the number of training steps of 32 pictures (1500). About 75 seconds on one CPU core.

A YouTube Short was made from this experiment:
[count-the-bumps](https://github.com/bpsa2/video-projects/tree/main/count-the-bumps).

Reference for people: V. S. Ramachandran (1988), [*Perception of shape from shading*](https://doi.org/10.1038/331163a0),
Nature 331, 163-166.
