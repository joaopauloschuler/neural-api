# Camouflage that nobody designed

![The page: nine bugs of generation 60 on bark, dashed rings around those that were missed, and two families of bugs](CamouflageEvolution.png)

Bugs with random, gaudy colours sit on tree bark. A "bird", a small convolutional network, learns to tell *a bug on bark*
from *bare bark*. In every generation the 50 of 80 bugs that it is surest of are eaten; the others have babies, a mix of both
parents with small random changes. No bug is ever told what bark looks like, but after some dozens of generations they are
brown, flat, striped along the grain and hard to find, for people too.

- **A bug** is drawn from 21 genes between 0 and 1: three colours, the pattern's size, stretch, direction, sharpness and
  balance, spots, cracks, grain, relief, how high it stands (with its gloss, legs and shadow), a ragged outline, bold eyes.
  The two halves of a back differ, unlike a real beetle's, and every back has some fine grain.
- **The bark** is procedural noise: wavy ridges, cracks, lichen, one light from the top left (`bugworld.pas`).
- **The bird** sees squares of 32x32 pixels in colour: two convolutions and 32 units, 31,172 weights. It practises in every
  generation, on the bugs of the day, on memories of all generations and on random bugs.
- **The test**: nine bugs on bark that no bird has practised on. The bird searches the whole picture and pecks nine times.

Bugs found with nine pecks (mean of 5 pictures, 60 generations):

| seed | generation | 1 | 10 | 20 | 30 | 40 | 50 | 60 | 60, if chance picks who is eaten |
|---|---|---|---|---|---|---|---|---|---|
| 1 | a bird that only knows generation 1 | 8.8 | 6.4 | 0.6 | 1.8 | 0.6 | 1.2 | 0.8 | 8.8 |
| 1 | the bird that has practised all along | 9.0 | 9.0 | 7.8 | 8.0 | 8.0 | 7.6 | 7.6 | |
| 2 | a bird that only knows generation 1 | 9.0 | 7.6 | 2.0 | 0.4 | 0.4 | 0.0 | 0.6 | 9.0 |
| 2 | the bird that has practised all along | 9.0 | 9.0 | 9.0 | 8.4 | 9.0 | 8.0 | 8.4 | |

**Why.** Only the bugs that the bird is less sure of leave babies, and what they share is a likeness to the bark. With the
same changes but luck in place of the bird, the bugs stay gaudy. The bird that keeps practising keeps up with most of them.

Two details matter. The bird learns with the logistic loss, so "surer" has no ceiling and even bugs that are all found can
be ranked. And it remembers old generations: otherwise an odd new colour is enough to escape for a while.

## Run

```bash
CamouflageEvolution [SEED [GENERATIONS [FOLDER]]]
```

60 generations take about 5 minutes on one CPU core. With a `FOLDER` that exists, the pictures are saved there
(PPM, 1080x1920).

The program also writes `CamouflageEvolution.html` into the current folder. On this page you are the bird: nine pecks and 20
seconds for the bugs of up to four generations, on the same pictures that the two birds of the program have searched. Below, one
family of bugs shows how its look changed, and another one what happened where chance picked who was eaten: a bug that was
alive at the end, and its forebears.

## Files

- `CamouflageEvolution.lpr`: the bird, the breeding and the test.
- `bugworld.pas`: draws bark and bugs.
- `bugpage.pas`: puts the bark, the bugs and the pecks of both birds into the page.
- `bugview.js`, `bugview.css`: draw the page with the parts of [examples/shared](../shared). After a change to one of them, run
  `fpcres -of res -o bugview.res bugview.rc` and build with `lazbuild -B` or `fpc -B`.

Reference for people: A. B. Bond and A. C. Kamil (2002),
[*Visual predators select for crypticity and polymorphism in virtual prey*](https://doi.org/10.1038/415609a),
Nature 415, 609-613: real blue jays hunted digital moths on a screen, and the moths became harder to find.
