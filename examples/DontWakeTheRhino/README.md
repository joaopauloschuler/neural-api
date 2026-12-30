# Don't wake the rhino

A rhino sleeps on a wall of 39 loose bricks. A hamster needs those bricks and takes them out from under him, one after another. A small network sees only the picture of the wall and says for every brick whether everything still stands without it.

At the end the program writes one page, `DontWakeTheRhino.html`:

![The page: a rhino sleeps at night on a wall with many holes, and a hamster has the bricks](DontWakeTheRhino.png)

You pull the bricks out yourself, ask the network for hints, or let it play on from the same start. When the wall falls, the page shows which brick was needed and which one tips without it. The page calculates the statics and the network for every wall that you make; how the bricks tumble is only drawn.

The parts:

- **The statics** is the teacher. Bricks touch at their horizontal joints; at both ends of every joint a force acts that can push, never pull, and that leans sideways as far as friction allows. The wall stands if there are such forces that hold every brick and the rhino in balance, also when everything is tilted by 3 degrees to either side. That is a linear program, solved by a simplex method of 40 lines. When a brick is taken away, the solution is carried on instead of starting again.
- **The walls**: games in which any brick is taken that can go. Every wall on the way, 6,000 of them, is judged brick by brick.
- **The network**: the wall as a picture of 12 x 7 points with 5 channels (brick, left half, right half, half brick, rhino), two `TNNetConvolutionReLU` with 16 features, one `TNNetFullConnectReLU` with 96 units, and one number for every brick. A few seconds of learning.
- **The page**: `rhinoview.js` and `rhinoview.css` have the scene, the statics and the game; [examples/shared](../shared) has the parts that all pages use. After a change to them, run `fpcres -of res -o rhinoview.res rhinoview.rc` here and build with `lazbuild -B`.
- **How it is done with neural-api**: a brick that is not there must teach nothing, so the error is written by hand (the sigmoid of the output minus the label, 0 for a missing brick) and goes in with `BackpropagateFromOutputError`. `SetBatchUpdate(true)`, `CalcAdamDelta` and `UpdateWeightsAdam` make one step of 32 walls.

```
6500 walls judged by the statics, 155 seconds
135792 weights, 4 seconds of learning; on walls that it has never seen it judges 97.9 % of the bricks right
any brick                         3.0 bricks of 39 (0 to 7)
any that the statics allows      18.2 bricks of 39 (13 to 21)
the network, from the picture    17.8 bricks of 39 (12 to 21)
The last game, before the last theft:
   []        [__]        []
   [__]    [__]        [__]
   []        [__]        []
   [__]    [__]        [__]
   []        [__]        []
   [__]    [__]        [__]
```

The network gets as far as the calculation that taught it, from the picture alone, and in the end he sleeps on three crooked legs. No network is needed for this: whoever calculates the statics before every theft does as well.

That a network can see in a picture whether blocks will stand is known: [Li and others, 2016](https://arxiv.org/abs/1604.00066), [Lerer, Gross and Fergus, 2016](https://arxiv.org/abs/1603.01312).

## Run it

```
lazbuild DontWakeTheRhino.lpi
../../bin/x86_64-linux/bin/DontWakeTheRhino 1
```

The number is a random seed. About three minutes on one core, no data needed; most of it is the statics.

Floating-point rounding differs between compilers and CPUs and can change the numbers a little.

A wall of 60 bricks, ten networks, and the same thefts in a rigid-body engine: that is the experiment behind the film *Don't wake the rhino*.
