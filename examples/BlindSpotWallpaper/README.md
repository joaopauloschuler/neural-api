# Wallpaper in the blind spot

An eye with a hole in it, like the blind spot of ours, and a network that learns to paint over it. Nobody tells it that there is a hole, or where, or what the hole
hides. Then a doll puts its head into the hole, and the network reports wallpaper.

![The page: a doll with its head in the hole of the eye, what the eye sees, and the wallpaper that the network reports](BlindSpotWallpaper.png)

The program writes this page, `BlindSpotWallpaper.html`. The visitor drags the doll, and the network runs in the browser for every glance. The page also shows
where the network paints at seven moments of its training, and helps the visitors to find the blind spot of their own eyes.

- **The world**: walls with stripes, checks or dots, or plain ones, with loose objects in front. A glance is 128 x 128 pixels of it. An ellipse of
  34 x 46 pixels, always at the same place of the glance, is grey.
- **The lesson is the next glance**: the gaze jumps, the network predicts what will be seen, and what was hidden a moment ago is often seen now. The error is counted
  where the two glances overlap, except in the hole of the second one. So the training program knows of the hole; the network gets no mask and no hint.
- **The network** (101,452 weights), only from layers of neural-api:
  - `TNNetRealFFT2D`, 1x1 convolutions, `TNNetInverseRealFFT2D`: a pattern that repeats is a few strong waves, and a wave crosses the hole. Plain 3x3 convolutions
    learn this far more slowly.
  - `TNNetDotProducts` and `TNNetHyperConv` as brushes: a softmax over all pixels picks the colour of each of four brushes from the glance, a softmax over the
    brushes says which one paints a pixel. This keeps the colours flat and the edges sharp.
  - `TNNetCellMul`, one number per pixel and colour: how much to paint there instead of believing the eye. It starts at 1 everywhere and ends as a map of the hole.
- **The loss** is the absolute error, rounded off near zero. It goes in through the target of `Backpropagate`; pixels that do not count get the network's own output.

```
A network with 101452 weights, 6000 glances. The error in the hole, in percent, on 50 new walls each:
                            plain  stripes   checks     dots
          average colour     0.00    17.33    16.06    14.77
       untrained network     1.82    17.45    16.20    14.99
            1000 glances     1.69     8.65     9.60     9.33
            2000 glances     0.56     5.24     6.71     5.99
            3000 glances     0.49     4.13     5.67     5.21
            4000 glances     0.49     3.28     4.77     4.56
            5000 glances     0.49     3.15     4.30     4.29
            6000 glances     0.52     3.03     4.26     4.20

                   What is there                   What the eye sees            What the network reports
....||||....||||....||||....||||    ....||||....||||...????|....||||    ....||||....||||....o|||....||||
....||||....||||....||||....||||    ....||||....||||??????????..||||    ....||||....||||....o|||....||||
....||||....||||....||||....||||    ....||||....||?????????????.||||    ....||||....||||....o|||....||||
....||||....||||ooooooooo...||||    ....||||....|???????????????||||    ....||||....||||....||||....||||
....||||....||||ooooooooo...||||    ....||||....|????????????????|||    ....||||....||||....||||....||||
....||||....||||ooooooooo...||||    ....||||....?????????????????|||    ....||||....||||....||||....||||
....||||....|||#oooooooooo..||||    ....||||....?????????????????|||    ....||||....||||....||||....||||
....||||....|||ooo#ooo#ooo..||||    ....||||....?????????????????|||    ....||||....||||....||||....||||
....||||....|||#oooooooooo..||||    ....||||....|???????????????||||    ....||||....||||....||||....||||
....||||....||||ooooooooo...||||    ....||||....||??????????????||||    ....||||....||||....||||....||||
....||||....||||....||||....||||    ....||||....|||???????????..||||    ....||||....||||....||||....||||
....||||....||||..ooooo|....||||    ....||||....||||..??????....||||    ....||||....||||....||||....||||
....||||....|ooooooooooooooo||||    ....||||....|ooooooooooooooo||||    ....||||....|ooooooooooooooo||||
....||||....||ooooooooooooo.||||    ....||||....||ooooooooooooo.||||    ....||||....||ooooooooooooo.||||
```

That the head vanishes is no achievement: with the head all in the hole, the glance is the same with and without it. What the network has learned is the wall,
and where its hole is. With 20,000 glances the error is 1.6 to 1.7 % for stripes, 2.8 to 2.9 % for checks and 2.6 to 2.8 % for dots, over five seeds and 1,000 new scenes of
each kind; a twin raised on plain walls stays at 16.5 to 17.0 % for stripes.

## Run

```bash
BlindSpotWallpaper [SEED [BATCHES]]
```

A bit over 3 minutes on one CPU core. It writes the page and the three pictures of its last test in colour, `blindspot.png`, into the current folder. Floating-point rounding differs between compilers and CPUs and can
change the trained network.

## Files

- `blindspot.pas`: the world, the eye with its hole, the network, the training.
- `BlindSpotWallpaper.lpr`: trains one network, prints the tests and writes the page.
- `blindview.js`, `blindview.css`: draw the page and compute the network, with the parts of [examples/shared](../shared). `blindview.rc` puts them into `blindview.res`.

See also [LaMaInpaint](../LaMaInpaint) and [Inpainting](../Inpainting), which are told where the hole is.

References:

- Suvorov et al. (2021), [*Resolution-robust Large Mask Inpainting with Fourier Convolutions*](https://arxiv.org/abs/2109.07161).
- Raman and Sarkar (2016), [*Predictive Coding: A Possible Explanation of Filling-In at the Blind Spot*](https://doi.org/10.1371/journal.pone.0151194).
