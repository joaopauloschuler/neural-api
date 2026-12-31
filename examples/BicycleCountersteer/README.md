# How does a bicycle turn left without falling over?

A bicycle must lean into a curve. If it steers left while it stands upright, the curve throws it over to the right. So it has to
lean left first. But the rider here is a robot that cannot move its body: it has only the handlebar. How can it make the bicycle
lean left?

A small neural network moves the handlebar. It practised by trial and error, and nobody told it how to turn. To turn left, it
steers right first, by about 8 degrees for 0.4 seconds. That makes the bicycle lean left, and then it can steer left without
falling. Cyclists do the same and hardly ever notice it; it is called countersteering. When this first move is blocked, the
network completes only 110 of 200 turns, instead of 198.

![A robot on a bicycle has the order to turn left, and its handlebar points to the right; the same moment from above](BicycleCountersteer.png)

## The page

The program writes `BicycleCountersteer.html` into the current folder. The page runs the bicycle and the trained network in the
browser. The visitor orders a left turn and sees its start in slow motion, then blocks the first move and orders the turn again.

## What the program prints

```
The problem
  A bicycle must lean into a curve. If it steers left while it stands upright, the curve
  throws it over to the right. So it has to lean left first. But the rider here is a robot
  that cannot move its body: it has only the handlebar. How can it make the bicycle lean
  left?

The rider
  A small neural network moves the handlebar. It feels how far the bicycle leans, how fast
  that changes, where the handlebar points, and how far it still has to turn.
  It learns by trial and error. In each of 100 rounds it gets 12 copies with small changes,
  and the best copy goes on. Points are given for staying up, facing the ordered way and
  steering gently. Nobody tells it how to turn.

    after round    falls so far    completed, of 40 trial turns
             20            1175            22
             40            1575            38
             60            2109            39
             80            2490            40
            100            2760            40

  The test: 200 new turns of 90 degrees, half to the left, half to the right. A turn is
  completed if the bicycle is still up after 6 seconds and rides the ordered way.
    completed after the training:     198 of 200
    completed before the training:      0 of 200

One left turn, moment by moment
  The order comes at 0.0 seconds. Angles are in degrees: plus is left, minus is right. In
  the picture, O shows where the handlebar points, and | is straight on.

 seconds  handlebar    lean  direction   left                                 right
     0.0       -0.3     0.0        2.0                      O
     0.1       -3.4     0.2        1.4                      | O
     0.2       -7.9     1.1       -0.4                      |   O
     0.3       -6.7     3.0       -2.7                      |  O
     0.4       -2.1     5.0       -4.0                      |O
     0.5        3.1     7.0       -3.8                    O |
     0.6        8.1     8.8       -2.0                  O   |
     0.7       11.6    10.1        1.1                O     |
     0.8       12.7    11.1        4.9                O     |
     1.0       14.5    12.9       13.1               O      |
     1.5       15.8    14.8       37.1              O       |
     2.0       18.3    12.8       65.0             O        |
     2.5        7.7     6.6       83.0                  O   |

  The handlebar goes right first, by 8 degrees for 0.4 seconds. That makes the bicycle lean
  left, and then it can steer left without falling.

Does every turn begin like this?
  Which way does the handlebar move first, in the 200 test turns?
    away from the turn:    200   (on average by 7.7 degrees, for 0.4 seconds)
    into the turn:           0
  The same rides without an order: 102 times to the one side, 97 times to the other. So
  the order makes the difference, not the bumps in the road.

Is this first move needed?
  Now the first move is blocked: until half of the turn is done, the handlebar cannot point
  away from the turn.
    completed with a free handlebar:          198 of 200
    completed with the first move blocked:    110 of 200

  Bumps can make the bicycle lean, too. In the blocked turns, when the order came:
    it already leaned into the turn:   108 turns,  91 of them completed
    it did not:                         92 turns,  19 of them completed

  Does practice help? A second network learns with the first move blocked from the beginning.

    after round    falls so far    completed, of 40 trial turns
             20            2464             0
             40            4186             2
             60            5699             1
             80            7333             2
            100            8876             7

    completed by the second network:           13 of 200   Practice did not help.

What follows
  To turn left, a bicycle must lean left, and steering right for a moment makes it lean
  left. Nobody told the network: it found this first move by itself. Without the first move
  it completed only 110 of 200 turns, instead of 198.
```

## How it works

- **The bicycle** is the simple second-order model of Åström, Klein and Lennartsson: an inverted pendulum on two wheels at a
  constant 10.8 km/h. Gravity pulls it over, the curve throws it outwards, and turning the handlebar swings the wheels sideways
  under the rider. The road shakes it a little.
- **The network** has 49 weights. Its 4 inputs are the lean, how fast the lean changes, the handlebar and the way still to turn.
  After 8 tanh units, its output says how fast the handlebar turns, at most 60 degrees a second.
- **The training**: `TEvolutionary` makes 12 copies in each round (generation), changes every weight a little and keeps the best
  copy if it is no worse. The score says nothing about how to turn.
- **The first move** is the first 2 degrees that the handlebar moves after the order.
- **The block**: from the order until half of the turn is done, the handlebar cannot point away from the turn.

The result does not depend on one lucky training. In 12 separate trainings, all 2,400 turns with a free handlebar began with a
move away from the turn:

| network | handlebar | completed of 200, in 12 trainings |
|---|---|---|
| trained | free | 196 to 200 |
| the same network | first move blocked | 97 to 112 |
| trained with the block | first move blocked | 0 to 111 |
| before the training | free | 0 |

Real riders also lean with their bodies, and at walking speed the first move drowns in the wobble.

`bicycleview.js` and `bicycleview.css` draw the page with the parts of [examples/shared](../shared); `bicycleview.js` also
repeats the bicycle of the program. After a change to one of them, run
`fpcres -of res -o bicycleview.res bicycleview.rc` and build with `lazbuild -B` or `fpc -B`.

## Run it

```bash
BicycleCountersteer [SEED]
```

About a minute on one CPU core. Floating-point rounding differs between compilers and CPUs and can change the numbers.

See also [PhantomTrafficJam](../PhantomTrafficJam) and [EvolvedRaceCars](../EvolvedRaceCars), other uses of `TEvolutionary`.

References:

- Åström, Klein and Lennartsson (2005), [*Bicycle dynamics and control*](https://doi.org/10.1109/MCS.2005.1499389): the model.
- Fajans (2000), [*Steering in bicycles and motorcycles*](https://doi.org/10.1119/1.19504): why the first move goes away from the turn.
- [*Path following and stabilisation of a bicycle model using a reinforcement learning approach*](https://arxiv.org/abs/2407.17156)
  (2024): other learning agents that found it.
