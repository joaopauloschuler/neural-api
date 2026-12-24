# Paint that keeps two promises: a fish under one lamp, no fish under the other

Two lamps give the same white, but they mix it from different narrow bands of light. A small network mixes eight inks so that one dot of paint
has one wanted colour under lamp A and another one under lamp B. It practises with random pairs of colours. Then it paints a goldfish in a bowl
that is there under one lamp and gone under the other.

- **The lamps** have three bands each: 442, 506, 596 nm and 474, 542, 638 nm. Their strengths are solved so that white paper has the same colour
  under both (CIE 1931 standard observer).
- **The inks** absorb in bell-shaped bands. Light goes through them to white paper and back (Beer-Lambert). Everything is a spectrum in steps of 5 nm.
- **The network**: two wanted colours in Lab, three layers of 128 ReLU units, eight ink amounts. It is a 1x1 convolution over a row of dots, so one
  `Compute()` mixes 64 of them.
- **The gradient** of the colour error goes back through eye, lamp and ink by hand and enters the network at its last layer (`OutputError`). It is
  checked against nudged values.
- **The controls**: the untrained network; the same network that only has to be right under lamp A; and inks as broad as ordinary pigments.

```
Slopes by hand against nudged values: at most 2.7E-007 apart
White paper under lamp A: Lab 95.996769 0.000000 0.000000
White paper under lamp B: Lab 95.996769 0.000000 0.000000

Two promises, inks 40 nm wide
  mean error on 4096 new random pairs: 1.5   (34560 weights, 2560000 pairs practised, 77 s)
  lamp A             lamp B
  ...ggggggggggg...  ...ggggggggggg...
  ..g...........g..  ..g...........g..
  .gwwwwwwwwwwwwwg.  .gwwwwwwwwwwwwwg.
  .gwffwwffffwwwwg.  .gwwwwwwwwwwwwwg.
  .gwfffffffoffwwg.  .gwwwwwwwwwwwwwg.
  .gwffwffffffwwwg.  .gwwwwwwwwwwwwwg.
  .gwwwwwffwwwwwwg.  .gwwwwwwwwwwwwwg.
  ..gwwwwwwwwwwwg..  ..gwwwwwwwwwwwg..
  ...ggggggggggg...  ...ggggggggggg...
  mean error of the dots: 0.6
```

Each letter is the paint that comes nearest to what the lamp shows: fish, its eye (o), water, glass, wall (.). The error is the distance in Lab
(CIE76); about 2 is just visible.

| | new random pairs | the bowl | under lamp B |
|---|---|---|---|
| two promises, inks 40 nm wide | 1.5 | 0.6 | no fish |
| one promise, lamp A only | 48.5 | 23.0 | the fish is still there, the colours go wrong |
| two promises, inks 120 nm wide | 22.6 | 6.2 | a brown shape where the fish should be gone |
| not trained | 52.4 | 27.7 | no picture under either lamp |

Lamps and inks are simulated. Bands of 40 nm are narrower than those of ordinary pigments. The two whites are equal to the standard observer of
1931; to the standard observers that the CIE has defined since they are 2 to 4 CIEDE2000 apart, a faint tint. The bands of the lamps were chosen
for that ([choose_lamps.py](https://github.com/bpsa2/video-projects/blob/main/x-who-ate-the-fish/capture/choose_lamps.py)).

A whole painting with a guilty cat, more widths and seeds, the best mixture found by a search, and a short film:
[x-who-ate-the-fish](https://github.com/bpsa2/video-projects/tree/main/x-who-ate-the-fish).

## Run

```bash
PaintForTwoLamps [SEED [STEPS]]
```

About 2 minutes on one CPU core.

See also [ClearGlassPicture](../ClearGlassPicture), another gradient through physics, and [HideColorsInGray](../HideColorsInGray).

References:

- Bala, Braun and Loce (2009), [*Watermark encoding and detection using narrowband illumination*](https://doi.org/10.2352/CIC.2009.17.1.art00026).
- Yamaguchi et al. (2024), [*Controlling the color appearance of objects by optimizing the illumination spectrum*](https://arxiv.org/abs/2407.09511): dresses that change colour in white light.
- Shi et al. (2018), [*Deep multispectral painting reproduction via multi-layer, custom-ink printing*](https://doi.org/10.1145/3272127.3275057).
- CIE, [*CIE 1931 colour-matching functions, 2 degree observer*](https://doi.org/10.25039/CIE.DS.xvudnb9b), the table in `cie1931.inc`.
