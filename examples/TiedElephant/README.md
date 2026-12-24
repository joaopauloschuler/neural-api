# The tied elephant: an agent that gave up does not notice that the world has changed

A small policy network lives beside a peg. For some days a rope holds it: pulling costs a little and never helps. Then the rope
is cut, in plain view. Three pulls on one day would now lead to a pond that is worth a lot. The longer the network was tied, the longer
it stays: it hardly ever pulls, so it never finds out.

**The world.** A day has 20 moments. In each one the elephant pulls, eats, looks around or dozes. A pull costs 1. After the cut
every pull is a step, and the third step of a day brings 20. The network sees a picture of 16 x 10 pixels with its foot, the
rope and the peg.

**The learning.** REINFORCE with a baseline for every moment of the day, plain gradient steps, after every day of its life. The actions are always drawn from
the network's own probabilities. No exploration is switched off, but the probability of a pull falls with every useless pull.

**The push.** An elephant that is still there after 1,000 days is made to walk for one day, and learns from it. Then it has a day of its
own. This is repeated until it walks by itself.

## Run

```bash
TiedElephant [ELEPHANTS [LEARNING_RATE]]
```

About 10 seconds on one CPU core:

```
days on   wish, rope   wish, rope   gone in   gone in     pushes that the
the rope    whole        cut         a week  1000 days   others needed
     0       23.90 %      23.76 %       10         10
    10        8.59 %      10.43 %        8          9      2
    30        3.78 %       5.54 %        5          7      2 3 2
   100        1.24 %       2.17 %        0          2      2 2 2 3 2 3 1 2
   300        0.43 %       0.92 %        0          0      3 3 2 3 3 2 3 2 3 2
```

"Wish" is the probability of a pull. The sight of the cut rope doubles it, which is not enough. Two or three days with success undo 300 days
without, because giving up is slow learning: whoever rarely pulls rarely gets the lesson.

Whoever learns more slowly also gives up more slowly: with `TiedElephant 10 0.0003`, 9 of the 10 elephants tied for 300 days leave within
1,000 days, and it takes a longer childhood to hold them. If one step were enough, all would leave. The runs for this, more controls and the
sweeps are in the project of the YouTube Short that was made from this experiment:
[x-elephant-is-free](https://github.com/bpsa2/video-projects/tree/main/x-elephant-is-free).

References: Williams (1992), [*Simple statistical gradient-following algorithms for connectionist reinforcement learning*](https://doi.org/10.1007/BF00992696).
