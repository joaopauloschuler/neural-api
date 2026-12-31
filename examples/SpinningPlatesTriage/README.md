# How can one juggler keep as many plates spinning as possible?

![The page: the orange and the blue juggler, each with twelve plates on poles, and white flags at the plates that the blue juggler let fall](SpinningPlatesTriage.png)

Twelve plates spin on poles. A plate that nobody touches falls after about 6 seconds, but one juggler needs almost 7 seconds to walk along the row and
spin all twelve once. So he cannot save them all. The orange juggler always runs to the plate that wobbles most, and keeps two or three.
The blue juggler is led by a small neural network. It learns, only by trial and error, to let some plates fall, and he keeps about six.

- **A plate** gets about 3 turns a second and loses 0.45 of them every second. Below 1.5 its wobble grows, faster and faster, until it leans by
  35 degrees and falls. Untouched, a fresh plate lasts about 6 s.
- **The juggler** needs 0.3 s to spin a plate up again and moves at 0.9 m/s along a row of 2.75 m.
- **The network** (109 weights) gives every plate a score, and the blue juggler goes to the highest. Seven numbers go in for each plate (its spin and wobble, the way
  to it, its neighbours, how many stand), then 12 tanh units. The twelve plates are a row of points and the layers are 1x1 convolutions, so one
  `Compute()` scores them all.
- **The training**: no gradient goes through "take the highest", so an evolution strategy does it. In each of 150 generations, 40 random changes of
  all weights are tried forwards and backwards on the same 16 games, and the weights move towards the changes that did better, by rank. A `TNNet`
  serves as the vector: `CopyWeights` and `MulAddWeights` are all it takes. The only reward: every standing plate pays, all the time.
- **The test**: 300 new games of a minute, the same for every way to choose the next plate.

```
How can one juggler keep as many plates spinning as possible?

The problem
  Twelve plates spin on poles. A plate that nobody touches falls after about 6 seconds,
  but one juggler needs almost 7 seconds to walk along the row and spin all twelve once.
  So he cannot save them all. Which plate should he go to next?

The two jugglers
  The orange juggler always runs to the plate that wobbles most.
  The blue juggler is led by a small neural network. It sees how fast each plate spins,
  how much it wobbles, how far away it is and what spins near it. It gives each plate a
  score, and he goes to the highest.

The practice of the network (up to about five minutes)
  It learns by trial and error: small random changes make new versions, and it moves
  towards those that keep more plates. Nobody tells it to let plates fall.
  192,000 games of one minute .......... done.

The test: 300 new games of one minute
  How many of the 12 plates still spin at the end? (average; more is better)

  The juggler goes to ...
    any plate, by chance                                            1.8
    the plate that wobbles most (the orange juggler)                2.6
    the plate that falls soonest, but he prefers near ones          4.8
    five neighbouring plates only, and lets the others fall         4.9
    the plate that the network chose before its practice            1.1
    the plate that the network chooses now (the blue juggler)       5.9

One more game, as an example: both jugglers start with the same plates
  O the plate spins    . the plate has fallen

  seconds     the orange juggler         the blue juggler
        0     O O O O O O O O O O O O    O O O O O O O O O O O O
       10     O . . O . . . . . . . .    . . . O O O O O O . . .
       20     O . . O . . . . . . . .    . . . O O O O O O . . .
       30     O . . O . . . . . . . .    . . . O O O O O O . . .
       40     O . . O . . . . . . . .    . . . O O O O O O . . .
       50     O . . O . . . . . . . .    . . . O O O O O O . . .
       60     O . . O . . . . . . . .    . . . O O O O O O . . .

  The orange juggler tries to save every plate, and keeps 2. The blue juggler loses 6 in
  the first 10 seconds, and keeps the other 6.

What follows from the 300 games
  On average, the juggler who tries to save every plate keeps 2.6 of 12. A simple rule
  lets seven plates fall, looks after five neighbouring ones, and keeps 4.9. So most of
  the gain comes from letting plates fall, not from the network. The network keeps a
  little more, 5.9, and nobody told it to let plates fall.
```

In four trainings the network kept 5.9, 5.9, 5.8 and 5.7 plates.

## The page

The program writes `SpinningPlatesTriage.html` into the current folder. First the orange juggler plays alone, then the blue juggler plays beside him with the
same plates, and the trained network runs in the browser. A white flag marks a plate that the blue juggler let fall: he went to one that wobbled less.
Then the visitor leads the orange juggler with taps, clicks or the arrow keys. At the end the page compares all ways to choose the next plate.

## Run

```bash
SpinningPlatesTriage [SEED [GENERATIONS]]
```

About 40 seconds on 4 CPU cores.

`plateview.js` and `plateview.css` draw the page with the parts of [examples/shared](../shared); `plateview.js` also repeats the plates and the
jugglers of the program. After a change to one of them, run `fpcres -of res -o plateview.res plateview.rc` and build with `lazbuild -B` or `fpc -B`.

See also [ThreeHundredPendulums](../ThreeHundredPendulums) and [FallingCat](../FallingCat), trained in the same way with Adam on top.

Reference: Salimans, Ho, Chen, Sidor and Sutskever (2017),
[*Evolution Strategies as a Scalable Alternative to Reinforcement Learning*](https://arxiv.org/abs/1703.03864).
