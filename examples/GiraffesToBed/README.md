# 40 giraffes. One small dog. Bedtime.

![The page: a dog drives forty giraffes over a meadow to the open barn, and three evenings to choose from](GiraffesToBed.png)

A corgi with a small network brings forty giraffes to bed. Then he meets one that is not afraid of him: she follows him, and the harder he works, the further they get from the barn. In the end he simply walks home, and she comes along.

The parts, all in a plane and ten steps a second:

- **The giraffes** move by the rules of Strömbom and others ([*Solving the shepherding problem*](https://pmc.ncbi.nlm.nih.gov/articles/PMC4191104), J. R. Soc. Interface, 2014): away from the dog, towards the others, not too near to anybody, and on in the old direction.
- **The barn** has walls and one door. Two fences lead to it like a funnel and go on to both sides. The dog fits under a fence, a giraffe does not. Who is through the door stays inside.
- **The dog**: 12 tanh units, 182 weights. He sees where the middle of the herd is, where the giraffe is that is furthest from it, and where the door is, all from his own place. He says where to run and how fast.
- **School**: small herds of 6 to 18, new places every evening. Every second that a giraffe is outside costs, and more if it is far from the door. All of them are afraid of him.
- **How he learns**: an evolution strategy (Salimans and others, 2017): 24 random changes of the weights, tried forwards and backwards on the same six evenings, ranked, and averaged into one step.
- **How it is done with neural-api**: the weights are written to `Neurons[].Weights` and `BiasWeight`; after that `FlushWeightCache` is needed. For speed only the two layers with weights are computed (`ComputeCPU`).

The same 100 new evenings for everybody, after 300 rounds with seed 3:

| | the network | a plain rule |
|---|---|---|
| 40 giraffes: all in bed | 100 %, in 19.8 s | 100 %, in 29.3 s |
| one giraffe that is afraid of him: in bed | 100 %, in 5.8 s | 100 %, in 5.8 s |
| **one that is not, from the same places**: in bed | **0** | **0** |
| 20 m from the door at first, after 30 s | **174 m** | **174 m** |
| he simply walks home: she is in bed | 100 %, in 8.0 s | |

**The rule** is Strömbom's shepherd: go behind the one that is furthest out until all are together, then behind the middle of the herd, seen from the door. Its three numbers were tuned for these giraffes. It is as reliable as the network, only slower, and it makes the same mistake with the one who is not afraid. As printed in the paper it stands still when it is near an animal; then it brings all forty home on fewer evenings, and never gets anywhere with her.

The program writes `GiraffesToBed.html`. The page runs the trained network and the giraffes in the browser: choose the herd, the giraffe that likes the dog, or the dog that walks home, and tap the meadow or the barn to put the dog somewhere else. `giraffeview.js` and `giraffeview.css` draw it, with the parts of [shared](../shared).

The program also draws two evenings from above, first the herd (`o`: giraffes, `D`: the dog, `.`: his first six seconds):

```
                               #       #
                               ###   ###
                               ///   \\\
                              //       \\
                            ///         \\\
                           //             \\
                         ///               \\\
                      o  /                   \
                               o
                                  o
                                 o  o
                             oo   o  D
                         o o   o   oo. o
                        o   oo o o o..
                            o    o  . o
                          .ooo  oo ..       o
                          .        .o
                          ....   ..    o
                         o   .....
                          o   o
                         o
```

Then the one who is not afraid (`o`: she, `*`: her way, `D`: the dog):

```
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
```

**Why**: he runs to her far side to drive her home. She follows him there. Now the door is behind her, so he runs further.

## Run it

```
lazbuild GiraffesToBed.lpi
../../bin/x86_64-linux/bin/GiraffesToBed                       # three minutes on one core
../../bin/x86_64-linux/bin/GiraffesToBed seed=5 rounds=200
```

Floating-point rounding differs between compilers and CPUs and can change the numbers a little.
