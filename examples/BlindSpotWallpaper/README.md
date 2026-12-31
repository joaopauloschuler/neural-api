# The hole in your eye that you never see

Each of your eyes has a hole in its picture: the blind spot. If the hole stayed grey, you would see a grey spot on every wall. If it is painted over, whatever is in the hole
disappears, and nothing warns you.

Here a small neural network gets the pictures of an eye with such a hole and has to report what is there. Nobody tells it where the hole is. After its training it paints over
the hole and only there, and continues the pattern of the wall across it. Then a doll puts its head into the hole, and the network reports only wall. It cannot do better: with
the head and without it, the eye sends the same picture.

![The page: a doll with its head in the hole of the eye, what the eye sees, and the wall that the network reports](BlindSpotWallpaper.png)

The program writes this page, `BlindSpotWallpaper.html`. The visitor drags the doll, and the network runs in the browser for every picture. The page also shows
what the network paints over at seven moments of its training, and helps the visitors to find the blind spot of their own eyes.

## What the program prints

One run with the usual settings:

```
The problem
  Each of your eyes has a hole in its picture: the blind spot. If the hole stayed grey,
  you would see a grey spot on every wall. If it is painted over, whatever is in the hole
  disappears, and nothing warns you.

The network
  A small neural network (101452 weights) gets the pictures of an eye with such a hole and
  has to report what is there. Nobody tells it where the hole is.
  It learns from 6000 jumps of the eye: it gets one picture and has to predict the next
  one. The hole jumps with the eye, so the next picture often shows what the hole had covered.

Does it paint the wall in the hole correctly?
  A test on 50 new walls of each kind, with nothing in front of them. The numbers say how
  wrong the colours in the hole are, in percent: 0 is perfect. The table grows while the
  network learns.

                                      plain  stripes   checks     dots
  one average colour, no network       0.00    17.33    16.06    14.77
  network before the training          1.82    17.45    16.20    14.99
  network after  1000 jumps            1.69     8.65     9.60     9.33
  network after  2000 jumps            0.56     5.24     6.71     5.99
  network after  3000 jumps            0.49     4.13     5.67     5.21
  network after  4000 jumps            0.49     3.28     4.77     4.56
  network after  5000 jumps            0.49     3.15     4.30     4.29
  network after  6000 jumps            0.52     3.03     4.26     4.20
  (A plain wall has only one colour, so there the average colour is always right.)

  Yes, it continues the pattern across the hole.
  On walls with a pattern it is wrong by 3.8 % on average, one average colour by 16.1 %.

Does it find the hole?
  Yes. It paints over 100 % of the hole and less than 1 % of the rest of the picture.
  Before the training it painted over everything.

Now a doll stands in front of a wall, with its head in the hole
  . and |  the two colours of the wall     o  the doll, or a colour that the wall does not have
  ?        the hole                        #  something dark, such as the eyes of the doll

What is there                  What the eye sees              What the network reports
||||....||||....||||....||||   ||||....||||....||||....||||   ||||....||||....||||....||||
||||....||||....||||....||||   ||||....||||....||||....||||   ||||....||||....||||....||||
||||....||||....||||....||||   ||||....||||...????|....||||   ||||....||||....o|||....||||
||||....||||....||||....||||   ||||....||||??????????..||||   ||||....||||....o|||....||||
||||....||||....||||....||||   ||||....||?????????????.||||   ||||....||||....o|||....||||
||||....||||ooooooooo...||||   ||||....|???????????????||||   ||||....||||....||||....||||
||||....||||ooooooooo...||||   ||||....|????????????????|||   ||||....||||....||||....||||
||||....||||ooooooooo...||||   ||||....?????????????????|||   ||||....||||....||||....||||
||||....|||#oooooooooo..||||   ||||....?????????????????|||   ||||....||||....||||....||||
||||....|||ooo#ooo#ooo..||||   ||||....?????????????????|||   ||||....||||....||||....||||
||||....|||#oooooooooo..||||   ||||....|???????????????||||   ||||....||||....||||....||||
||||....||||ooooooooo...||||   ||||....||??????????????||||   ||||....||||....||||....||||
||||....||||....||||....||||   ||||....|||???????????..||||   ||||....||||....||||....||||
||||....||||..ooooo|....||||   ||||....||||..??????....||||   ||||....||||....||||....||||
||||....|ooooooooooooooo||||   ||||....|ooooooooooooooo||||   ||||....|ooooooooooooooo||||
||||....||ooooooooooooo.||||   ||||....||ooooooooooooo.||||   ||||....||ooooooooooooo.||||
||||....||ooooooooooooo.||||   ||||....||ooooooooooooo.||||   ||||....||ooooooooooooo.||||
||||....|ooooooooooooooo||||   ||||....|ooooooooooooooo||||   ||||....|ooooooooooooooo||||

  The head is still there, but the network reports only wall. It cannot do better: with
  the head and without it, the eye sends the same picture.
  The three pictures in colour: blindspot.png

What follows
  A picture can look complete and still have a hole. That is why you never see the hole
  in your own eye. The page helps you to find it.
```

## How it works

- **The world**: walls with stripes, checks or dots, or plain ones, with loose objects in front. A picture of the eye is 128 x 128 pixels of it. The hole is an ellipse of
  34 x 46 pixels, always grey and always at the same place of the picture.
- **How it learns: it predicts the next picture.** The eye jumps, and what was hidden a moment ago is often seen now. The error is counted where the two pictures
  overlap, except in the hole of the second one. So the training program knows of the hole; the network gets no mask and no hint.
- **The network** (101,452 weights), only from layers of neural-api:
  - `TNNetRealFFT2D`, 1x1 convolutions, `TNNetInverseRealFFT2D`: a pattern that repeats is a few strong waves, and a wave crosses the hole. Plain 3x3 convolutions
    learn this far more slowly.
  - `TNNetDotProducts` and `TNNetHyperConv` as brushes: a softmax over all pixels picks the colour of each of four brushes from the picture of the eye, a softmax over the
    brushes says which one paints a pixel. This keeps the colours flat and the edges sharp.
  - `TNNetCellMul`, one number per pixel and colour: how much to paint over what the eye sees there; 0 copies it. It starts at 1 everywhere and ends as a map of the hole.
- **The loss** is the absolute error, rounded off near zero. It goes in through the target of `Backpropagate`; pixels that do not count get the network's own output.

In five trainings with 20,000 jumps the wall in the hole is wrong by 1.6 to 1.7 % for stripes, 2.8 to 2.9 % for checks and 2.6 to 2.8 % for dots, on 1,000 new scenes of
each kind. A second network, trained only on plain walls, stays at 16.5 to 17.0 % for stripes.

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
