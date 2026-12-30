# Still wheels that turn: a network paints a picture that never moves, and another one sees it move

Four grays in the right order, repeated round a circle, and a wheel seems to turn although it stands still. Akiyoshi Kitaoka's [Rotating Snakes](http://www.psy.ritsumei.ac.jp/akitaoka/rotsnakee.html) made this kind of picture famous.
Here nobody tells the painter which grays, or in which order. It finds them by itself, because it is paid by a network that sees movement.

**The eye** (17,456 weights) gets six looks at a small patch in the first 40 ms after a jump of the eye, and says which way and how fast the patch moves. It learns from random clouds, mosaics, bars and leaves, moving or still. It never gets a wheel or anything that repeats.
Two things in front of it are built in, not learned:

- *The gate.* Strong contrast arrives sooner than weak contrast: a time constant of 8 ms for full contrast, 32 ms for none. That it is so is measured: in the visual cortex of monkeys, black and white bars are answered 10 to 20 ms before gray ones
  ([Conway, Kitaoka, Yazdanbakhsh, Pack and Livingstone, 2005](https://doi.org/10.1523/JNEUROSCI.1084-05.2005)).
- *The fields.* Behind the gate, large overlapping receptive fields. [Backus and Oruç (2005)](https://doi.org/10.1167/5.11.10) explain why this order matters: the delay has to come first, the coarse look at movement after it.

Its answer is what it says minus what it says to the mirror image, detectors for right against detectors for left. So a pattern that is its own mirror image gets 0 by design; which order of the grays wins is not designed.

**The painter** (180 weights) gets a place within the pattern and gives a gray for it. The gradient of the eye's answer goes backwards through the frozen network, the fields and the gate to the four grays, and from there into the painter. It only wants one thing: that the eye says "this moves to
the right".

It arrives at black, dark gray, white, light gray. This is the order that makes people see such a wheel turn, in the direction in which they see it.

## The page

At the end the program writes `StillWheelsThatTurn.html`, a page that works in any browser without a network connection:

![The page: six still wheels of blue, black, gold and white tiles, and an eye that says 8.6 % to the right](StillWheelsThatTurn.png)

The wheels stand still, and the first eye of the program says how fast its row of tiles seems to move. You can turn the order round, choose the four grays yourself, or let a new painter learn from random grays. The eye and the painter's learning run
in the browser, with the same jumps of the eye as in the program. The colours are decoration, each as bright as its gray; both networks get the grays.

`wheelview.js` and `wheelview.css` make the page, with the parts that all pages of the examples [share](../shared). After a change to one of them, run `fpcres -of res -o wheelview.res wheelview.rc` and build with `fpc -B` or `lazbuild -B`.

## Run

```bash
StillWheelsThatTurn [ROUNDS]
```

A little over a minute on 4 cores. Four eyes with two painters each:

```
Grays of four tiles that repeat (0 black, 1 white), and what the eye says to them:
  eye 1, painter 1   random 0.66 0.44 0.34 0.56   -3.5     after 200 rounds 0.99 0.72 0.01 0.30    8.6
  eye 1, painter 2   random 0.43 0.41 0.57 0.59    0.0     after 200 rounds 0.01 0.29 0.99 0.70    8.0
  eye 2, painter 1   random 0.33 0.59 0.67 0.41   -1.4     after 200 rounds 0.40 0.98 0.83 0.02    9.7
  ...

What the four eyes say to still tiles. + is to the right.
black, dark, white, light                             8.3    8.0    6.1    9.9
light, white, dark, black: mirrored                  -9.2   -8.3   -6.3  -10.0
every second group of four mirrored                  -0.5    0.1    0.1    0.4
black, gray, white, gray                              0.2    0.3    0.1    0.8
black, dark, light, white                            -1.7    4.0    1.3   -3.0
```

Answers are in % of the fastest movement that an eye knows. So it is a weak movement, but all still.

A longer version of this experiment, not in this folder, has five eyes, 15 painters, a comparison with the published answers of 11 people, and the
controls. An eye whose gate is equally slow for every contrast is hardly fooled, and one that takes 80 ms instead of 40 not at all.
