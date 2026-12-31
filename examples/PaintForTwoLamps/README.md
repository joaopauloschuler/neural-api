# Can a painted fish vanish when you change the lamp?

![The page: under the pointed lamp the bowl is empty, and the cat wonders where the fish is](PaintForTwoLamps.png)

A goose wants to tease her cat with a painting. Under the round lamp, it should show a goldfish in its bowl. Under the pointed lamp, the bowl should be
empty. But both lamps look equally white, and ordinary paint looks almost the same under both. How can one dot of paint be orange here and look like
water there?

A small neural network mixes the paint of each dot from eight special inks. It is told two colours, one for each lamp, and learns from its colour errors.
It practises with random pairs of colours, never with the fish. After the practice the fish is there under the round lamp and gone under the pointed one.

The program writes `PaintForTwoLamps.html`, which tells this step by step and shows the light of both lamps and what the paint swallows of it. At the end
visitors paint a picture for each lamp, and the trained network mixes the paint in the browser.

- **The lamps** are simulated. Each mixes its white from three narrow bands of light: 442, 506 and 596 nm in the round lamp, 474, 542 and 638 nm in the
  pointed one. Their strengths are solved so that white paper has the same colour under both (CIE 1931 standard observer).
- **The inks** absorb in bell-shaped bands, 40 nm wide. Light goes through them to white paper and back (Beer-Lambert). A narrow ink can take a colour from
  one lamp and spare its neighbour from the other. Bands of 40 nm are narrower than those of ordinary pigments; the ordinary inks here have 120 nm.
- **The network**: two wanted colours in Lab, three layers of 128 ReLU units, eight ink amounts, 34,560 weights. It is a 1x1 convolution over a row of
  dots, so one `Compute()` mixes 64 of them.
- **The gradient** of the colour error goes back through eye, lamp and ink by hand and enters the network at its last layer (`OutputError`). The program
  first compares it with nudged values and warns if they differ.
- **The error** is the distance in Lab (CIE76); about 2 is just visible.

The program prints:

```
Can a painted fish vanish when you change the lamp?

The problem
  A goose wants to tease her cat with a painting. Under the round lamp, it should show a
  goldfish in its bowl. Under the pointed lamp, the bowl should be empty. But both lamps
  look equally white, and ordinary paint looks almost the same under both. How can one dot
  of paint be orange here and look like water there?

The practice (about two minutes)
  A small neural network mixes the paint of each dot from eight special inks. It is told
  two colours, one for each lamp. The program computes how the dot would look, and the
  network learns from its errors. It practises with random pairs of colours, never with
  the fish. For a shorter try, write 1 4000 after the program name.

  Colour error of the picture with the fish (0: perfect, about 2: just visible):

    after         0 pairs    27.7
    after   128,000 pairs     3.5
    after   512,000 pairs     1.1
    after 2,560,000 pairs     0.6

  Two more networks practise, a quarter as long: one with the round lamp only, one with
  ordinary inks.

The test
  The finished picture. Each letter is what a dot looks like: f fish, o its eye, w water,
  g glass, a point is the wall.

    under the round lamp    under the pointed lamp
    ...ggggggggggg...        ...ggggggggggg...
    ..g...........g..        ..g...........g..
    .gwwwwwwwwwwwwwg.        .gwwwwwwwwwwwwwg.
    .gwffwwffffwwwwg.        .gwwwwwwwwwwwwwg.
    .gwfffffffoffwwg.        .gwwwwwwwwwwwwwg.
    .gwffwffffffwwwg.        .gwwwwwwwwwwwwwg.
    .gwwwwwffwwwwwwg.        .gwwwwwwwwwwwwwg.
    ..gwwwwwwwwwwwg..        ..gwwwwwwwwwwwg..
    ...ggggggggggg...        ...ggggggggggg...

  How many of the 26 dots of the fish have the wanted colour, and the colour error of the
  whole picture:

                                                round lamp  pointed lamp  colour error
    ordinary inks, fish wanted under both               26            26           2.0
    ordinary inks, fish wanted under one lamp           26             1           6.2
    special inks, practice with one lamp only           26             0          23.0
    special inks, practice with both lamps              26            26           0.6

  With 4,096 new random pairs of colours, the colour error is 52.4 before the practice and
  1.5 after it.

Why it can work
  Each lamp mixes its white from three narrow bands of light: the round one from violet,
  sea green and orange, the pointed one from blue, yellow-green and red. A special ink
  swallows a narrow band, so it can take a colour from one lamp and spare its neighbour
  from the other lamp. An ordinary ink takes both.

What follows
  One dot of paint can have two colours, because two lamps that look equally white need
  not send the same light. It takes inks that swallow narrow bands of light: with ordinary
  inks the trick failed. And the network must practise with both lamps: when it practised
  with the round lamp only, the pointed lamp did not hide the fish.

Open this page in a browser: PaintForTwoLamps.html
Press ENTER to quit
```

The ordinary paint of the first step comes from the network with ordinary inks, asked for the fish under both lamps. The two whites are equal to the standard
observer of 1931; to the standard observers that the CIE has defined since they are 2 to 4 CIEDE2000 apart, a faint tint. The bands of the lamps were chosen
for that.

## Run

```bash
PaintForTwoLamps [SEED [STEPS]]
```

`STEPS` is the number of training steps with 64 pairs of colours each (40000). About 2 minutes on one CPU core.

## Files

- `PaintForTwoLamps.lpr`: lamps, inks and eye, the training, the test and the data of the page. `cie1931.inc`: the table of the eye.
- `lampview.js`, `lampview.css`: draw the page and compute the colours there, with the parts of [examples/shared](../shared). `lampview.rc` puts them into
  `lampview.res`.

See also [ClearGlassPicture](../ClearGlassPicture), another gradient through physics, and [HideColorsInGray](../HideColorsInGray).

References:

- Bala, Braun and Loce (2009), [*Watermark encoding and detection using narrowband illumination*](https://doi.org/10.2352/CIC.2009.17.1.art00026).
- Yamaguchi et al. (2024), [*Controlling the color appearance of objects by optimizing the illumination spectrum*](https://arxiv.org/abs/2407.09511): dresses that change colour in white light.
- Shi et al. (2018), [*Deep multispectral painting reproduction via multi-layer, custom-ink printing*](https://doi.org/10.1145/3272127.3275057).
- CIE, [*CIE 1931 colour-matching functions, 2 degree observer*](https://doi.org/10.25039/CIE.DS.xvudnb9b), the table in `cie1931.inc`.
