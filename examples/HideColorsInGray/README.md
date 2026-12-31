# Can a gray picture tell you the colours?

![The page: the walrus's fax machine has printed a gray parrot, and the penguin's network has painted all its colours from it](HideColorsInGray.png)

A walrus has lost his colourful parrot, and faxes its picture to a police penguin across the sea. But the fax prints only gray, and a red feather comes out
exactly like a green one. How can the penguin find out which colours to look for?

Two small neural networks go into the two fax machines. The walrus's network makes the gray picture. The penguin's network sees only this fax and paints
the colours. They practise together, and both are corrected when the colours are wrong. The fax must stay gray like an ordinary one: no dot may be more than
3 of 255 steps away from it. The networks then hide a faint pattern in the gray, a code for the colours. Nothing in the program asks for that.

The program writes `HideColorsInGray.html`, which tells this step by step: first the visitor guesses the colours, then the networks paint them, and the
difference to an ordinary fax, made 40 times stronger, shows why it works. At the end visitors colour a parrot themselves, and both trained networks run in the browser.

- **The parrots** are drawn by the program, 64 x 64 dots, each in a new pose. Every part has its own random brightness. The five colours have, at every
  brightness, exactly the same gray, so an ordinary fax says nothing about them. The test repaints every parrot four times and warns if its ordinary gray changes.
- **The networks** are two small U-shaped convolution networks (44,043 and 121,640 weights) with `TNNetPixelShuffle` and skip connections.
- **The gradient** of the colour error goes back through the penguin's network into its input, and from there into the walrus's network. Between them the gray
  picture is rounded to whole numbers, as in a file. The allowed change starts at 64 steps of gray and shrinks to 3 during the first 60 % of the practice.
- **The page** holds each weight in one byte.

The program prints:

```
Can a gray picture tell you the colours?

The problem
  A walrus has lost his colourful parrot, and faxes its picture to a police penguin across
  the sea. But the fax prints only gray, and a red feather comes out exactly like a green
  one. How can the penguin find out which colours to look for?
  Tail, body, head, hat and wing of the parrot are each red, gold, green, blue or purple.
  The fax prints only how bright a dot is, and every colour can be equally bright. So
  whoever guesses gets one part in five right.

The practice (about 20 minutes)
  (To see in two minutes how it runs, write 1 800 after the program name. That is too
  short to learn it.)
  Two small neural networks go into the two fax machines. The walrus's network makes the
  gray picture. The penguin's network sees only this gray picture and paints the colours.
  They practise together with 14,000 parrots, and both are corrected when the colours are
  wrong.
  In the end, no dot may be more than 3 of 255 steps lighter or darker than in an ordinary
  gray picture. At first, 64 steps are allowed.
  A third network practises to paint the colours from ordinary gray pictures.

  Colours right in 50 new parrots (large is good, luck gives 20 %):
    after  2,000 parrots    99 %    a dot may change by up to 31 steps
    after  4,000 parrots    94 %    a dot may change by up to 15 steps
    after  6,000 parrots   100 %    a dot may change by up to 7 steps
    after  8,000 parrots    98 %    a dot may change by up to 3 steps
    after 10,000 parrots    99 %    a dot may change by up to 3 steps
    after 12,000 parrots    99 %    a dot may change by up to 3 steps

The test
  A new parrot, and what the penguin's network paints:
                                        tail    body    head     hat    wing
    the parrot                          gold     red   green  purple    blue
    from the ordinary gray             green   green   green   green   green
    from the walrus's network's gray    gold     red   green  purple    blue

  Colours right in 1,000 new parrots, in % (large is good, luck gives 20):
    ordinary gray, third network                    20.1
    ordinary gray, penguin's network                19.0
    walrus's network's gray, penguin's network      99.4
  The walrus's network changed a dot by 0.4 of 255 steps of gray on average, and at most
  by 3.

Where are the colours?
  In these small changes. They form a faint pattern, a code for the colours.
  The proof: the program takes the pattern of one parrot and adds it to the ordinary gray
  picture of another one. The penguin's network then paints 99.4 % of the parts in the
  colours of the first parrot.

What follows
  A picture that looks like any gray picture can carry its colours, in a pattern of at
  most 3 of 255 steps of gray. Nobody asked the networks to hide something. They were only
  corrected when the colours were wrong. So when a network does what seems impossible,
  look for a way that nobody thought of.

Open this page in a browser: HideColorsInGray.html
Press ENTER to quit
```

Other seeds, colours right in 1,000 new parrots:

| seed | ordinary gray, third network | ordinary gray, penguin's network | gray of the walrus's network, penguin's network | colours that follow a moved pattern | mean change of a dot, of 255 |
|---|---|---|---|---|---|
| 2 | 20.2 % | 19.7 % | 99.8 % | 99.7 % | 0.29 |
| 3 | 20.1 % | 19.6 % | 98.7 % | 98.6 % | 0.42 |

## Run

```bash
HideColorsInGray [SEED [PICTURES]]
```

`PICTURES` is the number of parrots in the practice (14000), about 20 minutes on one CPU core. `HideColorsInGray 1 800` shows in two minutes how the program runs, but with so few parrots no
pattern appears and all scores stay at luck.

## Files

- `HideColorsInGray.lpr`: the parrots, the networks, the practice, the test and the data of the page.
- `grayview.js`, `grayview.css`: draw the page and run both networks there, with the parts of [examples/shared](../shared).
  `grayview.rc` puts them into `grayview.res`.

[CycleGAN](../CycleGAN) also sends a gradient through two networks. That networks trained in this way can hide a picture in another one is known from it:
Chu, Zhmoginov and Sandler (2017), [*CycleGAN, a Master of Steganography*](https://arxiv.org/abs/1712.02950). See also [PaintForTwoLamps](../PaintForTwoLamps).
