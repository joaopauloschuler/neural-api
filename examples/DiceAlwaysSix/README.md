# How do you get a six when you need one?

![The page after 100 throws of each hand: the robot hand has thrown nearly only sixes, the human hand only a few](DiceAlwaysSix.png)

You need a six. But a fair die that rolls shows it only once in six throws. It helps only a little to hold the six up in your hand,
because the die still rolls over on the table.

Here a robot hand must throw a simulated fair die. The die must also stop near a mark, so the hand cannot just put it down. A
small neural network decides how the robot hand holds, throws and spins the die. It gets a reward for each six, and a higher one
near the mark. Nobody tells it how to throw. It learns to hold the six up and to spin the die flat, like a coin that lies on a
table and turns, so that the die hardly ever rolls over: 92.5 % sixes. Gamblers call this a
[whip shot](https://www.merriam-webster.com/dictionary/whip%20shot).

On the page a human hand throws first, then the robot hand, then one throw of the robot hand is shown in slow motion. After that
you choose another number. The page computes every throw with the same rules as the program.

- **The die** is a rigid cube of 16 mm with round corners. In the air it falls and turns on. The table has soft felt: each corner that sinks in is pushed back by a spring that gives less on the way out, and is held by dry friction. All of
  this is written out in `TDie.Move`; the network is not told which side is up.
- **The task**: how far the mark is, how high the robot hand, how much the felt grips and bounces.
- **The network** has 100 weights. It turns these 4 numbers into 10: how the die is held (a quaternion, any way at all), its speed, and its spin about any axis. As a 1x1 convolution over a row of 96 tasks one `Compute()` answers for all of them.
- **Every hand is shaky**: 3 % in the speed, 10 % in the spin, 3 degrees in how it is turned.
- **The human hand** throws as fast and spins the die as much as the robot hand, but holds any side up and spins the die about any axis.
- **The training** is evolution without a gradient: the best of 4,000 untaught networks, then a hand-written sep-CMA-ES with 48 copies a round.

```
How do you get a six when you need one?

The problem
  You need a six. But a fair die that rolls shows it only once in six throws. It helps
  only a little to hold the six up in your hand, because the die still rolls over on the
  table. Can a hand throw it so that the six comes nearly every time?

The practice (200 rounds, about 18 minutes)
  A robot hand throws a simulated fair die. The die must also stop near a mark, 20 to 55
  cm away, so the hand cannot just put it down. A small neural network decides how the
  robot hand holds, throws and spins the die. It gets a reward for each six, and a higher
  one near the mark. Nobody tells it how to throw.
  Now and then the robot hand is tested with 960 new throws. This is how many of them give
  a six:

    after round 1                    32.5 %
    after round 50                   57.8 %
    after round 100                  83.4 %
    after round 150                  86.9 %
    after round 200                  92.5 %

The test
  Each hand throws the same fair die 960 times. The human hand throws as fast and spins
  the die as much as the robot hand, but holds any side up and spins the die in any
  direction. This is how many throws give a six:

    by chance                        16.7 %
    human hand                       15.5 %
    robot hand before practice       15.7 %
    robot hand after practice        92.5 %
    the same without spin            72.3 %

  How the robot hand does it: it holds the six up and throws so that the die does not roll
  over. In 87.8 % of all its throws the six stayed on top from the hand until the die lay
  still. The spin helps: without it there are fewer sixes.
  On average the die of the robot hand stopped 4.2 cm from the mark.

What follows
  A fair die is fair only if it rolls. A hand that keeps it from rolling over decides
  which side comes up.

This took 18.1 minutes.
Open this page in a browser: DiceAlwaysSix.html
```

The throw keeps the side on top that is up in the hand, so on the page it works for the other numbers, too. For the sixes alone one fixed flat throw would do; the network also stops the die near its marks.

After 400 rounds, seven of eight networks got a six in at least 97.9 % of 2,016 new throws, and all eight had found the flat spin.

## Run

```bash
DiceAlwaysSix [SEED [ROUNDS]]
```

The program also writes the page `DiceAlwaysSix.html` into the current folder.

`diceview.js` and `diceview.css` draw the page with the parts of [examples/shared](../shared). After a change to one of them, run `fpcres -of res -o diceview.res diceview.rc` and build with `lazbuild -B` or `fpc -B`.

The 200 rounds take 10 to 20 minutes on one CPU core; 100 rounds take half the time and give fewer sixes. Floating-point rounding differs between compilers and CPUs and can change the evolved network.

See also [LateHandBalance](../LateHandBalance), the same kind of evolution, and [FallingCat](../FallingCat), another body in the air.

References:

- J. Scarne (1974), *Scarne on Dice*: such throws and how to spot them.
- M. Kapitaniak et al. (2012), [*The three-dimensional dynamics of the die throw*](https://doi.org/10.1063/1.4746038).
- K. H. Hunt and F. R. E. Crossley (1975), [*Coefficient of restitution interpreted as damping in vibroimpact*](https://doi.org/10.1115/1.3423596).
- Ros and Hansen (2008), [*A simple modification in CMA-ES achieving linear time and space complexity*](https://doi.org/10.1007/978-3-540-87700-4_30).
