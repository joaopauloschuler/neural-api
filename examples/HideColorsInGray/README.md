# Two networks hide colours in a gray picture

One small network turns a colourful parrot gray. A second one sees only that gray picture and brings the colours back.
That should be impossible: at every brightness, the five colours have exactly the same gray. Trained together, the first
network hides a faint pattern in the gray, a code for the colours. Nothing in the program asks for that; it only rewards
restored colours, and allows no pixel to end more than 3 of 255 gray levels away from the true gray.

Colours right in 1,000 new parrots of five parts each (luck is 20 %), after 14,000 training pictures:

| seed | gray from the hider | honest gray, same network | twin trained on honest gray only | pattern moved onto another parrot: colours that follow it | mean change, of 255 | largest |
|---|---|---|---|---|---|---|
| 1 | 99.4 % | 19.0 % | 20.1 % | 99.4 % | 0.44 | 3 |
| 2 | 99.8 % | 19.7 % | 20.2 % | 99.7 % | 0.29 | 3 |
| 3 | 98.7 % | 19.6 % | 20.1 % | 98.6 % | 0.42 | 3 |

Every part has its own random brightness, so brightness gives nothing away either. The program also repaints each test
parrot four times in other colours and compares the honest gray pictures byte by byte: no difference.

Both networks are small U-shaped convolution networks (44,043 and 121,640 weights) with `TNNetPixelShuffle` and skip
connections. The gradient of the colour error goes back through the restorer, into its input, and from there into the hider;
between them the gray picture is rounded to whole numbers, as in a file. The allowed change starts at 64 gray levels and
shrinks to 3 during the first 60 % of the training.

## Run

```bash
HideColorsInGray [SEED [PICTURES]]
```

The full run takes about 20 minutes on one CPU core. `HideColorsInGray 1 800` checks in under 2 minutes that everything
works, but with so few pictures no code appears and all scores stay at luck.

[CycleGAN](../CycleGAN) also sends a gradient through two networks; that networks trained in this way can hide a picture in
another one is known from the CycleGAN method (see the reference).

A YouTube Short was made from this experiment:
[gray-parrot-secret](https://github.com/bpsa2/video-projects/tree/main/gray-parrot-secret).

Reference: Chu, Zhmoginov and Sandler (2017),
[*CycleGAN, a Master of Steganography*](https://arxiv.org/abs/1712.02950).
