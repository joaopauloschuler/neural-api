# Can weak motors make 300 wild pendulums stand upright?

![The page: 300 coloured pendulums around one shoulder; some stand upright on top of each other, the network swings the others up; the number of those that stand and the buttons that switch the network off and push the pendulums](ThreeHundredPendulums.png)

A pendulum with a shoulder and an elbow falls over as soon as it stands upright, and its two motors are too weak to lift its arms. And if 300 such
pendulums start almost alike, each swings differently after a few seconds, so the same movements cannot help all of them.

Here one small network looks at each of 300 such pendulums 60 times a second and answers what this one does. It swings them up,
and in four of six training runs all of them stand upright at the end, on top of each other; in the other two at least 2,963 of 3,000.

- **The pendulum**: two weightless arms of 1 m with 1 kg at each end, on one pivot, no friction. A motor in the shoulder and one in
  the elbow, with 1/4 and 1/3 of the torque that would hold the arms out straight: they cannot simply lift the arms.
- **The network** (818 weights): sine and cosine of both angles and the two speeds in, two layers of 24 tanh units, two torques out, 60 times a
  second. Each pendulum is one point of an image and the layers are 1x1 convolutions, so one `Compute()` steers a whole crowd.
- **The training**: an evolution strategy (Salimans et al.), without a gradient through the pendulum. In each of 500 generations 40 random
  changes of all weights are tried forwards and backwards on 24 pendulums, ranked, and averaged into one step (Adam).
- **What helps**: starts near the top first, then wider, up to free chaos; some starts that hang quietly; a small reward
  for height; half of the class are pendulums that did not get up before; and the late network that keeps 300 separate
  pendulums upright longest is taken.
- **The test**: 10 groups of 300 pendulums, half a degree from the first to the last, left alone for 12 s, then 40 s with the network.
  *Upright* means that both arms are within 2 degrees of vertical and stay there until the end.

```
The practice (up to 25 minutes)
  A small neural network moves the motors. 60 times a second it looks at the angles and
  speeds of a pendulum, and answers what this one does.
  It learns by trial and error: small random changes make new versions, and it moves
  towards those that bring the pendulums nearer to standing still and upright. At first
  the pendulums start near upright, later they swing wildly.
  For a quick look start the program with 1 100: a fifth of the practice, but then few
  pendulums stand, if any.
  960000 attempts of a few seconds. The practice is finished after 50 dots:
  .................................................. done.

The test (some minutes)
  3000 new pendulums, in 10 groups of 300. The pendulums of a group start within half a
  degree of each other and swing for 12 s with the motors off. Then the network moves the
  motors for 40 s.
  How many stand upright and stay so until the end? (100 % is best. Upright: both arms are
  within 2 degrees of vertical.)

  after                             5 s     10 s     15 s     20 s     40 s
  motors off                      0.0 %    0.0 %    0.0 %    0.0 %    0.0 %
  network before its practice     0.0 %    0.0 %    0.0 %    0.0 %    0.0 %
  network after its practice     75.7 %   99.4 %  100.0 %  100.0 %  100.0 %

What follows
  All 3000 pendulums stand upright, the last one after 13.0 s. The motors are too weak to
  lift the arms, but they can swing them up.
  One small network is enough for all of them. It has no plan for the whole group: it
  looks at each pendulum and answers what this one does.
```

Six training runs:

| training run | upright after 5 s | after 10 s | after 15 s | after 40 s | groups with all 300 upright | last one upright after |
|---|---|---|---|---|---|---|
| 1 | 75.7 % | 99.4 % | 100.0 % | 3,000 of 3,000 | 10 of 10 | 13.0 s |
| 2 | 73.7 % | 97.2 % | 99.7 % | 3,000 of 3,000 | 10 of 10 | 19.1 s |
| 3 | 64.7 % | 92.2 % | 99.2 % | 2,988 of 3,000 | 1 of 10 | 21.0 s |
| 4 | 69.5 % | 97.4 % | 100.0 % | 3,000 of 3,000 | 10 of 10 | 14.0 s |
| 5 | 66.2 % | 93.9 % | 98.5 % | 2,963 of 3,000 | 0 of 10 | 21.7 s |
| 6 | 70.2 % | 97.4 % | 100.0 % | 3,000 of 3,000 | 10 of 10 | 14.2 s |

With the motors off no pendulum stands upright. With the network before its practice none does in five runs, and 17 of 3,000 in run 4.

- 12 s of free chaos change the energy by about 0.000001 of 29.4 J (Runge-Kutta, 480 steps a second; the training uses 120).
- A pendulum let go near the top has just the energy to stand there again. Pendulums that spin much faster were not in the training,
  and the network has trouble with them.
- Floating-point rounding differs between compilers and CPUs and can change the trained network. The number of threads does not.

## Run

```bash
ThreeHundredPendulums [SEED [GENERATIONS]]
```

The training run of the table is the SEED. On 4 CPU cores about 5 minutes for the training and 2 for the test; on one core about 25 minutes. For a quick look,
`ThreeHundredPendulums 1 100` practises a fifth of that, but then few pendulums stand, if any. The program then
writes `ThreeHundredPendulums.html` into the current folder. The page runs the trained network and 300 pendulums in the browser: they swing apart, the visitor
switches the network on, pushes the pendulums that stand upright, and switches the network off and on.

## Files

- `pendulumcrowd.pas`: the pendulums, the network, the training, the test.
- `ThreeHundredPendulums.lpr`: trains one network, prints the test and writes the page.
- `crowdview.js`, `crowdview.css`: draw the page with the parts of [examples/shared](../shared); `crowdview.js` also repeats the pendulum of `pendulumcrowd.pas`.
  After a change to one of them, run `fpcres -of res -o crowdview.res crowdview.rc` and build with `lazbuild -B` or `fpc -B`.

See also [HamiltonianPendulum](../HamiltonianPendulum), which learns how a pendulum moves, and [EvolvedRaceCars](../EvolvedRaceCars),
which evolves a driver with `TEvolutionary`.

Reference: Salimans, Ho, Chen, Sidor and Sutskever (2017),
[*Evolution Strategies as a Scalable Alternative to Reinforcement Learning*](https://arxiv.org/abs/1703.03864).
