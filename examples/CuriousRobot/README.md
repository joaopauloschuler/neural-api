# A curious robot finds a TV

![The page at the end: the robot with static sits in front of its TV, the other one has seen the whole house](CuriousRobot.png)

A robot in a house is paid for surprise only: the worse its guess of the next view, the higher the reward. That makes it
explore, until it finds a TV with static. Static cannot be guessed, so it pays forever. This is the "noisy TV problem" of
curiosity-driven learning; the TV stands near the start on purpose.

- **The house**: 40 squares in six rooms, one behind the other. Every square has its own fixed picture of 8x8 random pixels.
  The TV is 2 steps from the start, the last room 20.
- **The predictor**: square and move in, 64 pixels out, trained online. Its squared error is the only reward; 100 is what a
  plain gray guess gets on average.
- **The robot**: a small double DQN picks one of five moves (four directions, sitting still), with 10 % random moves. It
  starts out optimistic about moves it has not tried. The replay memory stores no rewards: a remembered look is paid by what
  it would surprise the predictor today, so an old thrill does not call the robot back.
- **The four robots**: *static* sees fresh random pixels at every look at the TV, *frozen* always sees the first of these
  pictures, *none* has a wall picture there, *random* moves at random. Wall and TV pixels have the same distribution.

"Late" is the share of the second half of the 4,000 steps that is spent in front of the TV; "last room" is the step at which
the robot first enters it.

| seed | static: squares | last room | late at the TV | frozen: squares | last room | late at the TV | none: last room | random: last room |
|---|---|---|---|---|---|---|---|---|
| 1 | 7 | never | 93 % | 40 | 762 | 4 % | 879 | 3368 |
| 2 | 7 | never | 94 % | 40 | 557 | 4 % | 1401 | 2194 |
| 3 | 36 | 2347 | 2 % | 40 | 1411 | 0 % | 3333 | 418 |
| 4 | 40 | 279 | 84 % | 40 | 279 | 9 % | 279 | 2836 |
| 5 | 7 | never | 94 % | 39 | 838 | 2 % | 708 | 296 |
| 6 | 40 | 791 | 76 % | 40 | 791 | 8 % | 791 | 590 |
| 7 | 40 | 708 | 50 % | 40 | 708 | 7 % | 708 | 2924 |
| 8 | 15 | never | 94 % | 40 | 1077 | 0 % | 1227 | 2563 |
| 9 | 14 | never | 73 % | 40 | 1249 | 0 % | 610 | 1649 |
| 10 | 35 | 3250 | 16 % | 40 | 380 | 5 % | 1676 | 756 |

The frozen TV is boring after a few looks. With static, half of the robots never see the last room, and most of those that do
come back to the TV: they have nothing left to learn, except what cannot be learned. A look at static pays about 100 to the
end, a look at the well-known house next to nothing. (The random walker's pay stays at 100: its predictor is not trained.)

Training is chaotic: another compiler or CPU rounds differently and can change single runs.

## Run

```bash
CuriousRobot [SEED [STEPS]]
```

About 35 seconds for the four robots, pure CPU. The program also writes `CuriousRobot.html` into the current folder: a page for
the browser that replays the walks of the robots with static and with a frozen picture side by side, with what each robot
expected, what it saw, and the share of its time spent at the TV. The page counts all steps; "late" counts the second half only.

`robotview.js` and `robotview.css` draw the page with the parts of [examples/shared](../shared). After a change to one of
them, run `fpcres -of res -o robotview.res robotview.rc` and build with `lazbuild -B` or `fpc -B`.

See also [DeepQLearning](../DeepQLearning), the plain DQN with a reward from the environment.

Reference: Burda, Edwards, Pathak, Storkey, Darrell and Efros (2018),
[*Large-Scale Study of Curiosity-Driven Learning*](https://arxiv.org/abs/1808.04355).
