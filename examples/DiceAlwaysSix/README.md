# A die that is thrown and never rolls

![Two dice on green tables, one thrown by the network and one by an ordinary hand; below each, how many of 100 throws gave a six, and the 100 results](DiceAlwaysSix.png)

A network of 100 weights throws an honest simulated die and is paid for a six near a mark. Nothing in its pay mentions spin or grip. It finds a throw in which the die never rolls: six up in the hand, spun flat like a top, and the
six that was on top is still on top on the table. Gamblers know it as the [whip shot](https://www.merriam-webster.com/dictionary/whip%20shot).

- **The die** is a rigid cube of 16 mm with round corners. In the air it falls and turns on. The felt is soft: each corner that sinks in is pushed back by a spring that gives less on the way out, and is held by dry friction. All of
  this is written out in `TDie.Move`; nobody tells the die which face is up.
- **The task**: how far the mark is, how high the hand, how much the felt grips and bounces.
- **The network** turns these 4 numbers into 10: how the die is held (a quaternion, any way at all), its speed, and its spin about any axis. As a 1x1 convolution over a row of 96 tasks one `Compute()` answers for all of them.
- **The hand is shaky**: 3 % in the speed, 10 % in the spin, 3 degrees in how it is turned.
- **The training** is evolution without a gradient: the best of 4,000 untaught networks, then a hand-written sep-CMA-ES with 48 copies a round.

```
960 new throws a line              sixes   six always on top     from the mark
                                             (in these)
after round 1                       32.5 %               23.4 %           29.9 cm
after round 25                      45.5 %               36.6 %           12.7 cm
after round 50                      57.8 %               36.0 %           11.5 cm
after round 75                      71.1 %               65.6 %            7.1 cm
after round 100                     83.4 %               86.6 %            6.2 cm
after round 125                     85.4 %               89.3 %            5.4 cm
after round 150                     86.9 %               91.7 %            4.6 cm
after round 175                     92.5 %               95.5 %            4.7 cm
after round 200                     92.5 %               94.9 %            4.2 cm

the network                         92.5 %               94.9 %            4.2 cm
an untaught network                 15.7 %                6.6 %           75.0 cm
its throw, any side up in the hand  17.3 %               32.5 %            5.6 cm
its throw without the spin          72.3 %               99.0 %            9.5 cm
as fast, but tumbling               15.5 %               20.8 %            8.6 cm

One throw: height of the middle of the die, how far the six leans from straight up, turns a second, way
  0.00 s   42.5 mm     3 degrees   28.1      0.0 cm
  0.04 s   37.0 mm     5 degrees   28.1      5.0 cm
  0.08 s   15.9 mm    11 degrees   28.1     10.0 cm
  0.12 s   10.5 mm    20 degrees   23.0     14.2 cm
  0.16 s   10.4 mm    32 degrees   21.2     17.9 cm
  0.20 s   10.3 mm    34 degrees   19.0     21.2 cm
  0.24 s   10.1 mm    17 degrees   17.9     24.1 cm
  0.28 s    9.9 mm    21 degrees   14.7     26.8 cm
  0.32 s    9.5 mm    10 degrees   11.6     29.1 cm
  0.36 s    9.0 mm     4 degrees    9.1     31.1 cm
  0.40 s    8.6 mm     3 degrees    6.9     32.8 cm
  0.44 s    8.1 mm     1 degrees    3.7     34.2 cm
  0.48 s    8.1 mm     0 degrees    2.0     35.1 cm
  0.52 s    8.0 mm     0 degrees    0.7     35.6 cm
  0.56 s    8.0 mm     0 degrees    0.0     35.7 cm
```

It does not make sixes, it keeps what is on top: held at random, the same throw gives one six in six. For the sixes alone one fixed flat throw would do; the network also hits its marks.

After 400 rounds, seven of eight networks got a six in at least 97.9 % of 2,016 new throws, and all eight had found the flat spin.

## Run

```bash
DiceAlwaysSix [SEED [ROUNDS]]
```

The program also writes `DiceAlwaysSix.html` into the current folder: a page for the browser on which the trained network throws beside an ordinary hand, at normal speed and in slow motion, once or a hundred times. It can be asked for any number, because the same throw keeps whatever side is up in the hand. The page computes every throw with the same rules as the program.

`diceview.js` and `diceview.css` draw the page with the parts of [examples/shared](../shared). After a change to one of them, run `fpcres -of res -o diceview.res diceview.rc` and build with `lazbuild -B` or `fpc -B`.

About 10 minutes on one CPU core. Floating-point rounding differs between compilers and CPUs and can change the evolved network.

See also [LateHandBalance](../LateHandBalance), the same kind of evolution, and [FallingCat](../FallingCat), another body in the air.

References:

- J. Scarne (1974), *Scarne on Dice*: such throws and how to spot them.
- M. Kapitaniak et al. (2012), [*The three-dimensional dynamics of the die throw*](https://doi.org/10.1063/1.4746038).
- K. H. Hunt and F. R. E. Crossley (1975), [*Coefficient of restitution interpreted as damping in vibroimpact*](https://doi.org/10.1115/1.3423596).
- Ros and Hansen (2008), [*A simple modification in CMA-ES achieving linear time and space complexity*](https://doi.org/10.1007/978-3-540-87700-4_30).
