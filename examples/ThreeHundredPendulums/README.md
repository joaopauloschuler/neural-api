# 300 wild pendulums, one tiny brain

![The page: 300 coloured double pendulums around one pivot, the number of those that stand and the button that switches the network on](ThreeHundredPendulums.png)

300 double pendulums start almost alike and soon swing in full chaos. Then one network of 818 weights runs the two weak motors of
each of them and brings all 300 to stand upright, one line on top of the other.

- **The pendulum**: two weightless arms of 1 m with 1 kg at each end, on one pivot, no friction. A motor in the shoulder and one in
  the elbow, with 1/4 and 1/3 of the torque that would hold the arms out straight: they cannot simply lift the arms.
- **The network**: sine and cosine of both angles and the two speeds in, two layers of 24 tanh units, two torques out, 60 times a
  second. Each pendulum is one point of an image and the layers are 1x1 convolutions, so one `Compute()` steers a whole crowd.
- **The training**: an evolution strategy (Salimans et al.), without a gradient through the pendulum. In each of 500 generations 40 random
  changes of all weights are tried forwards and backwards on 24 pendulums, ranked, and averaged into one step (Adam).
- **What helps**: starts near the top first, then wider, up to free chaos; some starts that hang quietly; a small reward
  for height; half of the class are pendulums that did not get up before; and the late network that keeps 300 separate
  pendulums upright longest is taken.
- **The test**: 10 fans of 300 pendulums, half a degree from the first to the last, left alone for 12 s, then 40 s with the network.
  *Standing* means that both arms are within 2 degrees of the upright and stay there until the end.

| seed | up after 5 s | after 10 s | after 15 s | after 40 s | fans with all 300 up | last one up after |
|---|---|---|---|---|---|---|
| 1 | 75.7 % | 99.4 % | 100.0 % | 3,000 of 3,000 | 10 of 10 | 13.0 s |
| 2 | 73.7 % | 97.2 % | 99.7 % | 3,000 of 3,000 | 10 of 10 | 19.1 s |
| 3 | 64.7 % | 92.2 % | 99.2 % | 2,988 of 3,000 | 1 of 10 | 21.0 s |
| 4 | 69.5 % | 97.4 % | 100.0 % | 3,000 of 3,000 | 10 of 10 | 14.0 s |
| 5 | 66.2 % | 93.9 % | 98.5 % | 2,963 of 3,000 | 0 of 10 | 21.7 s |
| 6 | 70.2 % | 97.4 % | 100.0 % | 3,000 of 3,000 | 10 of 10 | 14.2 s |

With the motors off nobody stands. With the untrained network nobody does in five seeds, and 17 of 3,000 in seed 4.

- 12 s of free chaos change the energy by about 0.000001 of 29.4 J (Runge-Kutta, 480 steps a second; the training uses 120).
- The pendulums that stand agree to less than 0.0001 degrees.
- A pendulum let go near the top has just the energy to stand there again. Pendulums that spin much faster were not in the training,
  and the network has trouble with them.
- Floating-point rounding differs between compilers and CPUs and can change the trained network. The number of threads does not.

## Run

```bash
ThreeHundredPendulums [SEED [GENERATIONS]]
```

On 4 CPU cores about 5 minutes for the training and 2 for the test; on one core about 20 minutes. Prints the progress, then the row of the table
above and the two controls. Then it writes `ThreeHundredPendulums.html` into the current folder. The page runs the trained network and 300 pendulums in the browser: the
visitor watches them fall into chaos, switches the network on and off, and pushes those that stand.

## Files

- `pendulumcrowd.pas`: the pendulums, the network, the training, the test.
- `ThreeHundredPendulums.lpr`: trains one network, prints the test and writes the page.
- `crowdview.js`, `crowdview.css`: draw the page with the parts of [examples/shared](../shared); `crowdview.js` also repeats the pendulum of `pendulumcrowd.pas`.
  After a change to one of them, run `fpcres -of res -o crowdview.res crowdview.rc` and build with `lazbuild -B` or `fpc -B`.

See also [HamiltonianPendulum](../HamiltonianPendulum), which learns how a pendulum moves, and [EvolvedRaceCars](../EvolvedRaceCars),
which evolves a driver with `TEvolutionary`.

Reference: Salimans, Ho, Chen, Sidor and Sutskever (2017),
[*Evolution Strategies as a Scalable Alternative to Reinforcement Learning*](https://arxiv.org/abs/1703.03864).
