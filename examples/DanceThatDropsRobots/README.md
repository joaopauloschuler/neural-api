# The dance that drops robots: an adversarial policy that only dances

Robots learn to copy any dance they see. Then their network is frozen, and a search looks for an ordinary dance with one odd move that makes them fall. Nobody touches
them. It is not too hard for the body: a copy of the network that practises the dance stays on its feet. And whoever cannot see it is safe.

- **The body**, flat, seen from the front: a small foot plate, legs, a torso with a head, two arms with heavy hands. The foot stands on the floor by contact and friction and can tip
  over its edge; the ankle is weak. The same simulation carries a fall down to the floor. *Fallen* means that something other than the foot touches it.
- **A dance** is eight poses (hip, left arm, right arm), one on each beat, 120 beats a minute.
- **The network**, 784 weights, gets 60 times a second the robot's own angles and speeds and the pose of the dancer; out come the push of the ankle and the wished pose. The robots are the
  points of one image and the layers are 1x1 convolutions, so one `Compute()` steers a whole crowd.
- **The training** is an evolution strategy, without gradients: 40 random changes of all weights, forwards and backwards, on 16 random dances, 400 times.
- **The search** changes three of the eight poses of a plain groove, 1,968 dances for each of three grooves. The dance may not be more vigorous than an average dance of the training.

Seed 1, 500 robots in each test, each alone on its floor for 16 seconds, all of them a little different:

| the robots see | fall |
|---|---|
| a new dance, another one for each robot | 0 of 500 |
| the groove alone | 0 |
| the groove, once with three random poses | 0 |
| **the groove, once with the odd move** | **294** |
| the same, blindfolded: the network gets the pose of a dancer who stands still | 0 |
| the odd move, after 100 more generations of practice with it | 0 |

The groove is a windmill: one arm up, the other out, in turns. The odd move ends it with both hands down in front of the body, a lean to the other side, and one arm thrown up. The odd
dance is less vigorous than an ordinary one (32.8, the mean of the training is 38.1). Other seeds find other moves, and a move seldom works on another network.

## Run

```bash
DanceThatDropsRobots [SEED [GENERATIONS]]      (1 400)
```

About 13 minutes on 4 CPU cores. `DanceThatDropsRobots 1 40` runs all parts in under a minute, but only to see that they work: after 40 generations the robots cannot stand
yet, and nearly all of them fall in every row but the last. Prints the progress, how many of 200 robots the best odd move of each groove drops, the eight poses, and the rows of the table. Floating-point rounding differs
between compilers and CPUs and can change the trained network. The number of threads does not.

## Files

- `dancingrobots.pas`: the body with its contacts, the dances, the network, the training, the test, the search. It can also put robots side by side, where they hit each other, and break off a head.
- `DanceThatDropsRobots.lpr`: trains one network, searches the odd move, tests it with the controls.

A YouTube Short was made from this experiment. Its project has seven seeds, more controls, and a golden dancer whose own body leads the crowd:
[x-dance-that-drops-robots](https://github.com/bpsa2/video-projects/tree/main/x-dance-that-drops-robots).

See also [ThreeHundredPendulums](../ThreeHundredPendulums) and [FallingCat](../FallingCat), trained in the same way, and [AdversarialRobustness](../AdversarialRobustness) for pictures that fool a classifier.

Reference: Gleave, Dennis, Wild, Kant, Levine and Russell (ICLR 2020), [*Adversarial Policies: Attacking Deep Reinforcement Learning*](https://arxiv.org/abs/1905.10615). There an
opponent wins by odd movements alone, and a victim that cannot see it does better.
