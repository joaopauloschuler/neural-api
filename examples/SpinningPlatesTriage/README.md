# Twelve spinning plates and one pair of hands: which ones to give up

![The page: two jugglers with twelve plates on poles, white flags at the plates that were given up, and the results of the test as bars](SpinningPlatesTriage.png)

Twelve plates spin on poles. They slow down, wobble and fall, and one pair of hands cannot keep them all. Whoever always runs to the plate that
wobbles most ends with two or three. A network of 109 weights learns to let some fall and keeps six spinning.

- **A plate** gets about 3 turns a second and loses 0.45 of them every second. Below 1.5 its wobble grows, faster and faster, until it leans by
  35 degrees and falls. Untouched, a fresh plate lasts about 6 s.
- **The hands** need 0.3 s to spin a plate up again and move at 0.9 m/s along a row of 2.75 m.
- **The network** is a scheduling rule: every plate gets a score, and the hands go to the highest. Seven numbers go in for each plate (its spin and wobble, the way
  to it, its neighbours, how many stand), then 12 tanh units. The twelve plates are a row of points and the layers are 1x1 convolutions, so one
  `Compute()` scores them all.
- **The training**: no gradient goes through "take the highest", so an evolution strategy does it. In each of 150 generations, 40 random changes of
  all weights are tried forwards and backwards on the same 16 games, and the weights move towards the changes that did better, by rank. A `TNNet`
  serves as the vector: `CopyWeights` and `MulAddWeights` are all it takes. The only reward: every standing plate pays, all the time.
- **The test**: 300 new games of a minute, the same for every player.

```
practised in 192000 games, 38 s

Mean of 300 new games                            stand at 60 s   never touched
                                          random       1.8             8.9
                    to the one that wobbles most       2.6             8.7
  soonest to fall, a second of way counts double       4.8             5.1
     five neighbours only, soonest to fall first       4.9             7.1
                               untrained network       1.1             8.0
                                 trained network       5.9             4.9

seconds     to the one that wobbles most     the trained network
      0     O O O O O O O O O O O O          O O O O O O O O O O O O
     10     O . . O . . . . . . . .          . . . O O O O O O . . .
     20     O . . O . . . . . . . .          . . . O O O O O O . . .
     30     O . . O . . . . . . . .          . . . O O O O O O . . .
     40     O . . O . . . . . . . .          . . . O O O O O O . . .
     50     O . . O . . . . . . . .          . . . O O O O O O . . .
     60     O . . O . . . . . . . .          . . . O O O O O O . . .
```

With seeds 1 to 4 the trained network keeps 5.9, 5.9, 5.8 and 5.7 plates. Nobody told it to give plates up, but it never touches about five
of the twelve.

Most of the gain is in giving up at all, not in the network: two rules written by hand, one that counts the way double and one that picks five
neighbours at the start, already keep almost five.

The program then writes `SpinningPlatesTriage.html` into the current folder. The visitor sends a juggler from plate to plate with taps, clicks or
the arrow keys, and beside him the trained network plays the same game in the browser. A white flag marks a plate that was given up:
the juggler went to one that wobbled less, and this one fell.

## Run

```bash
SpinningPlatesTriage [SEED [GENERATIONS]]
```

About 40 seconds on 4 CPU cores.

`plateview.js` and `plateview.css` draw the page with the parts of [examples/shared](../shared); `plateview.js` also repeats the plates and the
players of the program. After a change to one of them, run `fpcres -of res -o plateview.res plateview.rc` and build with `lazbuild -B` or `fpc -B`.

See also [ThreeHundredPendulums](../ThreeHundredPendulums) and [FallingCat](../FallingCat), trained in the same way with Adam on top.

Reference: Salimans, Ho, Chen, Sidor and Sutskever (2017),
[*Evolution Strategies as a Scalable Alternative to Reinforcement Learning*](https://arxiv.org/abs/1703.03864).
