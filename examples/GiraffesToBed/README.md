# How can one dog bring 40 giraffes to bed?

![The page: a dog behind forty giraffes that run to the open barn, and beside it how often each way to run works](GiraffesToBed.png)

It is bedtime, and 40 giraffes must go into the barn. But they run away from the dog. If he runs straight at them, they do not run into the barn, and if he waits at the barn, they do not come.

A small neural network learns by trial and error to run behind them, and brings all forty home. Then comes a giraffe with a heart: she is not afraid of the dog, she follows him. He runs behind her as always, and both get farther and farther from the barn. If somebody calls him and he just walks to the barn, she comes along.

**Why**: he runs to her far side, to drive her to the barn. She follows him there. Now the door is behind her, so he runs farther. In practice every giraffe was afraid of him: what he learned works with giraffes that run away, and fails with one that follows him.

The page `GiraffesToBed.html` tells this step by step, with a yellow button for the next step. It runs the trained network and the giraffes in the browser. `giraffeview.js` and `giraffeview.css` draw it, with the parts of [shared](../shared).

## The numbers

100 new evenings, the same for every way to run:

| | good evenings: all in the barn | average time |
|---|---|---|
| 40 giraffes, he runs straight at them | 0 (at the end 3 of 40 are in) | |
| 40 giraffes, he waits at the barn | 0 (at the end none is in) | |
| 40 giraffes, the network moves him | 100 | 19.8 s |
| 1 giraffe that is afraid of him, the network moves him | 100 | 5.8 s |
| **the giraffe with the heart, from the same places**, the network moves him | **0** (20 m from the door at the start, **174 m** after 30 s) | |
| the giraffe with the heart, he just walks to the barn | 100 | 8.0 s |

A rule written by hand instead of the network, Strömbom's shepherd, brings the 40 home on 100 evenings, in 29.3 s, and the giraffe with the heart on none. It goes behind the giraffe that is furthest out until all are together, then behind the middle of the herd, seen from the door. Its three numbers were tuned for these giraffes.

## How it works

All in a plane and ten steps a second:

- **The giraffes** move by the rules of Strömbom and others ([*Solving the shepherding problem*](https://pmc.ncbi.nlm.nih.gov/articles/PMC4191104), J. R. Soc. Interface, 2014): away from the dog, towards the others, not too near to anybody, and on in the old direction.
- **The barn** has walls and one door. Two fences lead to it like a funnel and go on to both sides. The dog fits under a fence, a giraffe does not. Who is through the door stays inside.
- **The dog**: 12 tanh units, 182 weights. He sees where the middle of the herd is, where the giraffe is that is furthest from it, and where the door is, all from his own place. The network says where he runs and how fast.
- **Practice**: 6 to 18 giraffes, new places every evening. Every second that a giraffe is outside costs, and more if it is far from the door. All of them are afraid of him.
- **How he learns**: an evolution strategy (Salimans and others, 2017): 24 random changes of the weights, tried forwards and backwards on the same six evenings, ranked, and averaged into one step; 300 rounds of this.
- **How it is done with neural-api**: the weights are written to `Neurons[].Weights` and `BiasWeight`; after that `FlushWeightCache` is needed. For speed only the two layers with weights are computed (`ComputeCPU`).

## The output

```
How can one dog bring 40 giraffes to bed?

It is bedtime, and 40 giraffes must go into the barn. But they run away from the dog. How
should he run, so that they all go in?

TWO SIMPLE IDEAS
  Each one gets the same 100 evenings of two minutes. An evening is good when all 40 are
  in the barn.
                                             good evenings
  He runs straight at them:                    0 of 100  (at the end 3 of 40 are in)
  He waits at the barn:                        0 of 100  (at the end 0 of 40 are in)

A SMALL NEURAL NETWORK MOVES THE DOG
  It learns by trial and error: nobody tells it how to run. It practises with 6 to 18
  giraffes, and all of them are afraid of the dog. An evening of practice ends when all
  are in the barn, or after 60 s.
  300 rounds of practice, please wait some minutes:
  Round   1:   0 of 100 giraffes get into the barn; an evening takes 60.0 s.
  Round  75: 100 of 100 giraffes get into the barn; an evening takes 15.5 s.
  Round 150: 100 of 100 giraffes get into the barn; an evening takes 15.4 s.
  Round 225: 100 of 100 giraffes get into the barn; an evening takes 15.4 s.
  Round 300: 100 of 100 giraffes get into the barn; an evening takes 13.9 s.
  Now the test, again with 100 new evenings:
                                             good evenings
  40 giraffes:                               100 of 100, after 19.8 s on average
  1 giraffe, afraid of him like the others:  100 of 100, after 5.8 s on average
  Most of the time he is behind them. They run away from him, and that is the way to the
  barn.

SOMETHING NEW: A GIRAFFE WITH A HEART
  She is not afraid of the dog. She follows him.
                                             good evenings
  The network moves him, as before:            0 of 100
    From the barn door to her: 20 m at the start, 174 m after 30 s.
    He runs behind her, as always. But she follows him, so both get farther from the barn.
  He is called and just walks to the barn:   100 of 100, after 8.0 s on average

  One evening from above. #: barn, / \: fences, D: the dog at the start, .: his way,
  o: the giraffe with the heart at the start, *: her way
                                 #       #
                                 ###   ###
                                 ///   \\\
                                //       \\
                              ///       D \\\
                             //          .  \\
                           ///       o****   \\\
                           /             **    \
                                          **
                                           **
                                            **
                                             **
                                               **
                                                **
                                                  **
                                                   ***
                                                     ***
                                                       ***
                                                         ****
                                                            ***
                                                              .***
                                                                 .***
                                                                    ****

WHAT FOLLOWS
  In practice every giraffe was afraid of the dog. What he learned there works with
  giraffes that run away from him, and fails with one that follows him.
  For comparison, a rule written by hand (run behind them) instead of the network: 40
  giraffes 100 of 100, after 29.3 s on average; the giraffe with the heart 0 of 100.
```

## Run it

```
lazbuild GiraffesToBed.lpi
../../bin/x86_64-linux/bin/GiraffesToBed                       # some minutes on one core
../../bin/x86_64-linux/bin/GiraffesToBed seed=5 rounds=200
```

Floating-point rounding differs between compilers and CPUs and can change the numbers a little.
