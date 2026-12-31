# How do bugs get the colours of bark, if nobody paints them?

![The page: nine bugs of generation 60 on bark, dashed rings around the six that were missed, and below them two rows of bugs](CamouflageEvolution.png)

A bright bug on brown bark is soon eaten. But a bug cannot choose its colours, and it cannot see its own back. So how does it get
the colours of the bark?

Here 80 bugs start with random colours. In every generation a green bird eats the 50 that it is surest of. The other 30 live on and have
young, a mix of both parents with small random changes. After some dozens of generations the bugs are brown, flat and hard to
find, for people too. If chance picks the 50 that are eaten, the bugs stay gaudy.

Two birds look for the bugs. Both are the same small convolutional network, trained to tell *a bug on bark* from *bare bark*:

- **The blue bird**, with the graduate's hat, eats none. It learns on generation 1 and then stops learning, so it shows how well the bugs are
  hidden from a bird that knows only the first ones.
- **The green bird**, with the yellow crest, eats the bugs and goes on learning in every generation.

## Details

- **A bug** is drawn from 21 genes between 0 and 1: three colours, the pattern's size, stretch, direction, sharpness and
  balance, spots, cracks, grain, relief, how high it stands (with its gloss, legs and shadow), a ragged outline, bold eyes.
  The two halves of a back differ, unlike a real beetle's, and every back has some fine grain.
- **The bark** is procedural noise: wavy ridges, cracks, lichen, one light from the top left (`bugworld.pas`).
- **A bird** sees squares of 32x32 pixels in colour: two convolutions and 32 units, 31,172 weights. The green bird practises on
  the bugs of the day, on memories of all generations and on random bugs.
- **The test**: nine bugs on bark that no bird has practised on. A bird searches the whole picture and pecks nine times. It must peck a
  little closer to a bug than the visitor of the page.

Bugs found, of 9 (mean of 5 pictures). A small number means that the bugs are well hidden from this bird:

| run | generation | 1 | 10 | 20 | 30 | 40 | 50 | 60 | 60, if chance picks who is eaten |
|---|---|---|---|---|---|---|---|---|---|
| first | blue bird (learned only generation 1) | 8.8 | 6.4 | 0.6 | 1.8 | 0.6 | 1.2 | 0.8 | 8.8 |
| first | green bird (goes on learning) | 9.0 | 9.0 | 7.8 | 8.0 | 8.0 | 7.6 | 7.6 | |
| second | blue bird (learned only generation 1) | 9.0 | 7.6 | 2.0 | 0.4 | 0.4 | 0.0 | 0.6 | 9.0 |
| second | green bird (goes on learning) | 9.0 | 9.0 | 9.0 | 8.4 | 9.0 | 8.0 | 8.4 | |

**Why.** Only the bugs that the green bird is less sure of have young, and what they share is a likeness to the bark. Where chance
picks who is eaten, the same small changes give no camouflage: it is the choice of the bird that makes it. The blue bird knows only
the bugs of generation 1; the green bird goes on learning and still finds most of the new ones.

Two details matter. The green bird learns with the logistic loss, so "surer" has no ceiling and even bugs that are all found can
be ranked. And it remembers old generations: otherwise an odd new colour is enough to escape for a while.

## Run

```bash
CamouflageEvolution [SEED [GENERATIONS [FOLDER]]]
```

60 generations take about 5 minutes on one CPU core. With a `FOLDER` that exists, the pictures are saved there
(PPM, 1080x1920).

The program prints:

```
How do bugs get the colours of bark, if nobody paints them?

A bright bug on brown bark is soon eaten. But a bug cannot choose its colours, and it
cannot see its own back.

Here 80 bugs start with random colours. A green bird eats the 50 that it sees best, the
others have young, and so on for 60 generations. The young look like their parents, with
small changes by chance.

Two birds look for the bugs. Each is a neural network with 31172 weights:
  the green bird   eats the bugs, and goes on learning in every generation
  the blue bird    eats none; it learns on generation 1, then stops learning. It shows
                   how well the bugs are hidden from a bird that knows only the first ones

How many bugs does each bird find?
  In a picture with 9 bugs it pecks 9 times. The numbers are the bugs it finds, of 9,
  average of 5 pictures. A small number means: the bugs are well hidden from this bird.

  generation   blue bird   green bird
           1         8.8          9.0
          10         6.4          9.0
          20         0.6          7.8
          30         1.8          8.0
          40         0.6          8.0
          50         1.2          7.6
          60         0.8          7.6

The same again, but chance picks the 50 that are eaten. The blue bird finds:
          60         8.8

What follows
  Nobody chose these colours. The green bird ate the bugs that it saw best, and the others
  had young like themselves. So the bugs became harder to find.
  Where chance picked, the blue bird finds clearly more of them. So it is the choice of
  the bird that makes the camouflage.
  In generation 60 the green bird, which went on learning, finds more bugs than the blue
  bird.
```

It also writes `CamouflageEvolution.html` into the current folder. On this page you hunt the bugs of up to four generations
yourself, with nine pecks and 20 seconds, on the same pictures that both birds have searched. After the last generation the page
shows one bug and its ancestors, where the green bird picked who is eaten and where chance did.

## Files

- `CamouflageEvolution.lpr`: the birds, the breeding and the test.
- `bugworld.pas`: draws bark and bugs.
- `bugpage.pas`: puts the bark, the bugs and the pecks of both birds into the page, and chooses the sentences about the result.
- `bugview.js`, `bugview.css`: draw the page with the parts of [examples/shared](../shared). After a change to one of them, run
  `fpcres -of res -o bugview.res bugview.rc` and build with `lazbuild -B` or `fpc -B`.

Reference for people: A. B. Bond and A. C. Kamil (2002),
[*Visual predators select for crypticity and polymorphism in virtual prey*](https://doi.org/10.1038/415609a),
Nature 415, 609-613: real blue jays hunted digital moths on a screen, and the moths became harder to find.
