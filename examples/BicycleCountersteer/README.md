# To turn left, steer right first

![The page: a robot on a bicycle has the order to turn, and its handlebar goes the other way first; the same moment from above](BicycleCountersteer.png)

A network of 49 weights learns to ride a simulated bicycle by falling over. Then it is told to turn left, and the handlebar
goes to the right first: by 8 degrees, for 0.4 s. That tips the bicycle to the left, and only then can it steer left without
falling out of the curve. Cyclists call it countersteering and hardly ever notice that they do it. The score of the training does
not mention it, and every trained rider begins every turn like this.

- **The bicycle** is the simple second-order model of Åström, Klein and Lennartsson: an inverted pendulum on two wheels at a
  constant 10.8 km/h. Gravity pulls it over, the curve throws it outwards, and turning the handlebar swings the wheels sideways
  under the rider. The road shakes it a little. The rider does not move its body.
- **The network**: lean, lean rate, handlebar and the way still to turn in, 8 tanh units, how fast the handlebar turns out
  (at most 60 degrees a second).
- **The training**: `TEvolutionary` makes 12 copies, changes every weight a little and keeps the best copy, for 100 generations.
  The score: stay up, face the wanted way, steer gently.
- **The peg**: from the order until half of the turn is done, the handlebar cannot go beyond straight the wrong way.

200 turns of 90 degrees with new bumps, half of them to the left; the first move is the first 2 degrees of the handlebar:

| rider, seed 1 | first move away from the turn | towards it | succeeded | succeeded, seeds 1 to 12 |
|---|---|---|---|---|
| trained | 200 | 0 | 198 | 196 to 200 |
| trained, no order to turn | 102 | 97 | | |
| trained, now with the peg | 23 | 101 | 110 | 97 to 112 |
| trained with the peg | 66 | 95 | 13 | 0 to 111 |
| untrained | 0 | 0 | 0 | 0 |

In the seeds 1 to 12, all of the 2,400 turns began the wrong way. With the peg about half of the turns succeed, mostly
those in which the bumps have already tipped the bicycle the right way.

The program also prints one left turn as text, a line every 0.1 s; `O` is the handlebar:

```
  time handlebar    lean  heading  left                 |               right
   0.0      -0.3     0.0      2.0                      O
   0.1      -3.4     0.2      1.4                      | O
   0.2      -7.9     1.1     -0.4                      |   O
   0.3      -6.7     3.0     -2.7                      |  O
   0.4      -2.1     5.0     -4.0                      |O
   0.5       3.1     7.0     -3.8                    O |
   0.6       8.1     8.8     -2.0                  O   |
   0.7      11.6    10.1      1.1                O     |
```

The program then writes `BicycleCountersteer.html` into the current folder. The page runs the bicycle and the trained network
in the browser: the visitor orders a turn with a button or an arrow key, sees its start in slow motion, and can block the
first move.

Real riders also lean with their bodies, and at walking speed the first move drowns in the wobble. Floating-point rounding
differs between compilers and CPUs and can change the evolved network.

## Run

```bash
BicycleCountersteer [SEED]
```

About a minute on one CPU core.

`bicycleview.js` and `bicycleview.css` draw the page with the parts of [examples/shared](../shared); `bicycleview.js` also
repeats the bicycle of the program. After a change to one of them, run
`fpcres -of res -o bicycleview.res bicycleview.rc` and build with `lazbuild -B` or `fpc -B`.

See also [PhantomTrafficJam](../PhantomTrafficJam) and [EvolvedRaceCars](../EvolvedRaceCars), other uses of `TEvolutionary`.

References:

- Åström, Klein and Lennartsson (2005), [*Bicycle dynamics and control*](https://doi.org/10.1109/MCS.2005.1499389): the model.
- Fajans (2000), [*Steering in bicycles and motorcycles*](https://doi.org/10.1119/1.19504): why the first move goes the wrong way.
- [*Path following and stabilisation of a bicycle model using a reinforcement learning approach*](https://arxiv.org/abs/2407.17156)
  (2024): other learning agents that found it.
