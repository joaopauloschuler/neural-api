# Why do these still wheels seem to turn?

![The page: six still wheels of blue, black, gold and white tiles, and the blue eye, which says 8.6 % to the right](StillWheelsThatTurn.png)

Nothing in this picture moves, and yet many people see the wheels turn. Akiyoshi Kitaoka's [Rotating Snakes](http://www.psy.ritsumei.ac.jp/akitaoka/rotsnakee.html) made this kind of picture famous.
Here a network that learned to see movement, the blue eye, is fooled in the same way. A second network, the painter, chooses four grays that repeat and is trained only to make the blue eye say "this moves to the right".
It arrives at black, dark gray, white, light gray: the order in which many people see such wheels turn, in the direction in which they see it.

One possible reason is a delay: black and white arrive a little sooner than grays. So after each jump of the eye, dark grows from the black tile into the dark gray one beside it, and bright from white into light gray, both to the right.
The delay is built into the blue eye. That it is a reason in people, too, is possible, but this program cannot prove it.

**The blue eye** (17,456 weights) gets six looks at a small part of a picture in the first 40 ms after a jump of the eye, and says which way and how fast it moves. It learns from random clouds, mosaics, bars and leaves, moving or still. It never gets a wheel or anything that repeats.
Three things are built in, not learned:

- *The delay.* A time constant of 8 ms for full contrast, 32 ms for none. In the visual cortex of monkeys, black and white bars are answered 10 to 20 ms before gray ones
  ([Conway, Kitaoka, Yazdanbakhsh, Pack and Livingstone, 2005](https://doi.org/10.1523/JNEUROSCI.1084-05.2005)).
- *The blur.* Behind the delay, each input is the mean of a large area of the picture, and these areas overlap (receptive fields). [Backus and Oruç (2005)](https://doi.org/10.1167/5.11.10) explain why this order matters: the delay has to come first, the coarse look at movement after it.
- *The mirror.* Its answer is what it says minus what it says to the mirror image. So a row that looks the same in a mirror gets 0, apart from chance. Which order of the grays wins is not built in.

**The painter** (180 weights) gets a place within the pattern and gives a gray for it. The gradient of the blue eye's answer goes backwards through the frozen network, the blur and the delay to the four grays, and from there into the painter.

**The test.** Three more eyes learn from other random pictures, and two painters practise with each eye. All eyes also judge new ordinary pictures:

```
Why do these still wheels seem to turn?

The problem
  Some pictures stand still, and yet many people see them move: for example wheels of
  black, dark gray, white and light gray tiles. Why? One possible reason: black and white
  reach the brain a little sooner than grays. This was measured in monkeys. Is a neural
  network with such a delay fooled, too?

The two networks
  The blue eye looks at a picture and says how fast it moves to the right or to the left.
  Black and white reach it sooner than grays: this delay is built in.
  The painter chooses the grays of four tiles, which repeat in a still row, as on a wheel.
  It learns only one thing: to make the blue eye say "this moves to the right".

The practice (up to about seven minutes)
  The blue eye learns from 40,000 looks at random pictures, moving or still. It never sees
  a wheel or anything that repeats. Three more eyes learn from other pictures: is it luck?
  .................... done.
  Then 2 painters practise with each eye. They start with random grays.
  ........ done.

The test
  The answers are in %: 0 = nothing moves, 100 = the fastest movement that the eyes know,
  + to the right, - to the left. Each is the average of 300 looks.

  1. Ordinary new pictures: 10 move, 10 stand still
                                           blue  eye 2  eye 3  eye 4
  right or left is correct, of 10            10     10     10     10
  the speed is wrong by                     9.4    7.0    7.6    8.2
  still pictures seem to move by            1.1    1.2    1.5    0.8
  So the eyes see which ordinary pictures move, and that the others stand nearly still.

  2. The still rows of the painters (grays: 0 is black, 1 is white)
                         before    after    the four grays that repeat
  blue eye, painter 1     -3.5      8.6     0.01  0.30  0.99  0.72
  blue eye, painter 2      0.0      8.0     0.01  0.29  0.99  0.70
  eye 2, painter 1        -1.4      9.7     0.02  0.40  0.98  0.83
  eye 2, painter 2         2.7      9.3     0.02  0.34  0.99  0.87
  eye 3, painter 1        -2.2      6.0     0.01  0.34  0.99  0.83
  eye 3, painter 2        -2.0      5.7     0.01  0.31  0.99  0.79
  eye 4, painter 1        -2.1      9.5     0.01  0.21  0.98  0.70
  eye 4, painter 2         4.1      9.8     0.01  0.25  0.98  0.63
  All 8 painters found the same order: black, dark gray, white, light gray. Nobody told
  them. In this order many people see such wheels turn.

  3. Other still rows: does the order of the grays matter?
                                           blue  eye 2  eye 3  eye 4
  black, dark gray, white, light gray       8.3    8.0    6.1    9.9  to the right
  the same, reversed                       -9.2   -8.3   -6.3  -10.0  to the left
  the same, every second four reversed     -0.5    0.1    0.1    0.4  nearly still
  black, gray, white, gray                  0.2    0.3    0.1    0.8  nearly still
  black, dark gray, light gray, white      -1.7    4.0    1.3   -3.0  the eyes do not agree
  Rows 3 and 4 look the same in a mirror: the eyes are built to say 0, apart from chance.

What follows
  The order of the grays decides whether a still row seems to move, and in which
  direction. Eyes that judge ordinary still pictures well make this mistake, as many people
  do. The delay may be a reason in people, too, but this program cannot prove it.
```

## The page

The program writes `StillWheelsThatTurn.html` into the current folder. The visitor looks at the wheels, sees how the blue eye judges two ordinary pictures and then the still wheels, and why it may be fooled. Then a new painter learns from random grays, and at the end the visitor changes the grays and their order.
The blue eye and the painter run in the browser, with the same jumps of the eye as in the program. The colours are decoration, each as bright as its gray; both networks get the grays.

`wheelview.js` and `wheelview.css` make the page, with the parts that all pages of the examples [share](../shared). After a change to one of them, run `fpcres -of res -o wheelview.res wheelview.rc` and build with `fpc -B` or `lazbuild -B`.

## Run

```bash
StillWheelsThatTurn [ROUNDS]
```

About two minutes on 4 cores. ROUNDS are the lessons of each eye, 16 looks each; 2500 without it.

A longer version of this experiment, not in this folder, has five eyes, 15 painters, a comparison with the published answers of 11 people, and the
controls. An eye whose delay is the same for every contrast is hardly fooled, and one that takes 80 ms instead of 40 not at all.
