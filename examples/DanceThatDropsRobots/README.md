# Can a dance make robots fall?

![The page: a dancer in a white suit on a disco floor, and robots that fall over while they copy the odd move](DanceThatDropsRobots.png)

Robots that copy what they see are handy: show them a move, and they do it. But that puts them at the mercy of what they see. Can a dancer
make them fall without touching them?

The robots learn to copy any dance, and in a plain dance all of them stand. Then their network is frozen, and a search changes three of the
eight poses. The dance with this odd move is no wilder than an ordinary dance, but it makes 294 of 500 robots fall. They fall because of what
they see: blindfolded, nobody falls. And the move is not too hard for their bodies: robots that have practised it stay up. Three random poses
in the same place make nobody fall.

The program writes `DanceThatDropsRobots.html`, a page that works without a network connection. It tells this story step by step, with 20 robots
that run on the trained networks. Then you make a dance of your own: tap on a pose to change it.

- **The body**, flat, seen from the front: a small foot plate, legs, a torso with a head, two arms with heavy hands. The foot can tip over its
  edge, and the ankle is weak. A robot has fallen when something other than the foot touches the floor.
- **A dance** is eight poses, one on each beat, again and again.
- **The network** gets the robot's own pose and speed and the pose of the dancer, 60 times a second. It decides how the ankle pushes and which
  pose the body takes. A blindfolded robot gets the pose of a dancer who stands still. The layers are 1x1 convolutions, so one `Compute()`
  steers a whole crowd.
- **The training** is an evolution strategy, without gradients: in each of 400 rounds, 40 random changes of all weights are tried forwards and
  backwards on 16 random dances.

The program prints:

```
Can a dance make robots fall?

The problem
  Robots that copy what they see are handy: show them a move, and they do it. But that
  puts them at the mercy of what they see. Can a dancer make them fall without touching
  them?

The practice (about 40 minutes on one processor core, less on more)
  A small neural network moves the robots. It practises with random dances and learns by
  trial and error to copy what it sees without falling.
  For a quick look at all parts, in a few minutes, start: DanceThatDropsRobots 1 40
  But after so little practice the robots cannot stand yet, and nearly all of them fall.

    round  80 of 400     1.9 minutes
    round 160 of 400     6.2 minutes
    round 240 of 400    12.4 minutes
    round 320 of 400    19.3 minutes
    round 400 of 400    26.3 minutes

  Now the program looks for an odd move that makes the robots fall. It takes a plain dance
  of eight poses, changes three of them, and tries 5,904 such dances. The odd move must
  not be wilder than an ordinary dance.

  Last, a copy of the network practises the dance with the odd move, too.

The test
  500 robots dance for 16 seconds, each alone on its floor. Nobody touches them. This is
  how many fall:

    random dances, another one for each robot          0 of 500
    the plain dance                                    0 of 500
    the plain dance, once with three random poses      0 of 500
    the plain dance, once with the odd move          294 of 500
    the same, robots blindfolded                       0 of 500
    the same, robots that have practised it            0 of 500

  A blindfolded robot does not see the dancer and stands still. A robot that has practised
  the odd move has the same body as the others.

What follows
  Robots that copy what they see can be made to fall without a touch: one odd move is
  enough. They fall because of what they see, not because the move is too hard for them.
  Practice with many other dances did not protect them, practice with this move did.

This took 37.4 minutes.
Open this page in a browser: DanceThatDropsRobots.html
Press ENTER to quit
```

## Run

```bash
DanceThatDropsRobots [SEED [GENERATIONS]]      (1 400)
```

About 40 minutes on one CPU core, 13 on four. `DanceThatDropsRobots 1 40` shows all parts in about three minutes, but after so little practice the
robots cannot stand yet, and nearly all of them fall. Another seed finds another odd move, and a move seldom works on another network.
Floating-point rounding differs between compilers and CPUs and can change the trained network. The number of threads does not.

## Files

- `dancingrobots.pas`: the body with its contacts, the dances, the network, the training, the test, the search. It can also put robots side by
  side, where they hit each other, and break off a head.
- `dancepage.pas`, `danceview.js`, `danceview.css`: the page; [shared](../shared) has the rest.
- `DanceThatDropsRobots.lpr`: trains the network, searches the odd move and tests it.

See also [ThreeHundredPendulums](../ThreeHundredPendulums) and [FallingCat](../FallingCat), trained in the same way, and [AdversarialRobustness](../AdversarialRobustness) for pictures that fool a classifier.

Reference: Gleave, Dennis, Wild, Kant, Levine and Russell (ICLR 2020), [*Adversarial Policies: Attacking Deep Reinforcement Learning*](https://arxiv.org/abs/1905.10615). There an
opponent wins by odd movements alone, and a victim that cannot see it does better.
