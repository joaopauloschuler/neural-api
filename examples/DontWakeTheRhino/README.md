# Don't wake the rhino: which brick can go?

A rhino sleeps on a wall of 39 loose bricks, and a hamster wants the bricks. Many can go, but one wrong brick brings the wall down. And which bricks are needed changes with every brick that goes.

A calculation of all forces in the wall can tell whether the wall stands without a brick. Here a small network sees in a picture of the wall which bricks are needed, without calculating a force. The calculation is its teacher, and the judge of every game.

```
Don't wake the rhino: which brick can go?

The problem
  A rhino sleeps on a wall of 39 loose bricks, and a hamster wants the bricks. Many can
  go, but one wrong brick brings the wall down. And which bricks are needed changes with
  every brick that goes.

Who chooses the bricks?
  A calculation of all forces in the wall can tell whether the wall stands without a
  brick. Can a small neural network see in a picture of the wall which bricks are needed,
  without calculating a force?

The practice: walls with holes (some minutes)
  The calculation is the teacher: it says for each brick of each wall whether it can go.
  Walls calculated: 500 1000 1500 2000 2500 3000 3500 4000 4500 5000 5500 6000 6500
  The network learns from 6000 of them ...
  On the other 500 walls, which are new to it, it is right for 97.9 % of the bricks.

The game: how many of the 39 bricks come out before the wall falls?
  The calculation is also the judge: it decides when the wall falls. 20 walls for each
  line. More bricks are better.

  Bricks out                     average   fewest     most
  Any brick, by lot                  3.0        0        7
  A brick that can go, by lot       18.2       13       21
  The network's choice              17.8       12       21

  In the second line the calculation says which bricks can go, and one of them is drawn by
  lot. So no brick is wrong, but nobody plans ahead: the game is over when every brick
  that is left is needed.
  The network chooses the brick of which it is surest. Only its first two bricks are drawn
  by lot from those that can go, so that no two games are alike.

The network's last wall, just before it fell
  [__] is a brick, [] is half a brick. The rhino lies on top.

    []        [__]        []
    [__]    [__]        [__]
    []        [__]        []
    [__]    [__]        [__]
    []        [__]        []
    [__]    [__]        [__]

  The network made no mistake here: the calculation says that every brick that is left is
  needed.

What follows
  The network gets about as far as the calculation that taught it, and it only looks at
  the picture.
```

No network is needed for this: whoever calculates the forces before every brick does as well.

## The page

![The page: a rhino sleeps at night on a wall with many holes, and a hamster has the bricks](DontWakeTheRhino.png)

The program writes `DontWakeTheRhino.html` into the current folder, a page that works in any browser without a network connection. You pull the bricks out yourself. After your first brick the page shows which bricks have become needed. Then the network tries from the same start and shows what it thinks of every brick. When the wall falls, you see which brick was needed. The page runs the calculation and the network for every wall that you make; how the bricks tumble is only drawn.

## The parts

- **The calculation of the forces** is the teacher and the judge. Bricks touch at their horizontal joints; at both ends of every joint a force acts that can push, never pull, and that leans sideways as far as friction allows. The wall stands if there are such forces that hold every brick and the rhino in balance, also when everything is tilted by 3 degrees to either side. That is a linear program, solved by a simplex method of 40 lines. When a brick is taken away, the solution is carried on instead of starting again.
- **The walls**: games in which a brick that can go is drawn by lot. The calculation judges every wall on the way, brick by brick: 6,000 walls to learn from and 500 for the test.
- **The network**: the wall as a picture of 12 x 7 points with 5 channels (brick, left half, right half, half brick, rhino), two `TNNetConvolutionReLU` with 16 features, one `TNNetFullConnectReLU` with 96 units, and one number for every brick: 135,792 weights. A few seconds of learning.
- **The page**: `rhinoview.js` and `rhinoview.css` have the scene, the calculation and the game; [examples/shared](../shared) has the parts that all pages use. After a change to them, run `fpcres -of res -o rhinoview.res rhinoview.rc` here and build with `lazbuild -B`.
- **How it is done with neural-api**: a brick that is not there must teach nothing, so the error is written by hand (the sigmoid of the output minus the label, 0 for a missing brick) and goes in with `BackpropagateFromOutputError`. `SetBatchUpdate(true)`, `CalcAdamDelta` and `UpdateWeightsAdam` make one step of 32 walls.

That a network can see in a picture whether blocks will stand is known: [Li and others, 2016](https://arxiv.org/abs/1604.00066), [Lerer, Gross and Fergus, 2016](https://arxiv.org/abs/1603.01312).

## Run it

```
lazbuild DontWakeTheRhino.lpi
../../bin/x86_64-linux/bin/DontWakeTheRhino 1
```

The number is a random seed. About three minutes on one core, no data needed; most of it is the calculation of the forces.

Floating-point rounding differs between compilers and CPUs and can change the numbers a little.
