# Will a curious robot see the whole house?

![The page at the end: the orange robot sits in front of its flickering TV, the blue robot has seen the whole house](CuriousRobot.png)

A robot must explore a house that it does not know, and nobody can tell it where to go. So it gets a reward for surprise: the
worse it guesses what it will see next, the higher the reward. What it knows brings hardly any, so it should go on to new
rooms, until it finds a flickering TV. Nobody can guess flicker, so every look at the TV brings a high reward again. In half of
ten runs the robot never got to the farthest room; in the other half it did, but still spent 25 to 52 % of its time in front of
the TV. This is the "noisy TV problem" of curiosity-driven learning. The TV stands near the start on purpose.

| robot | what it has near the start |
|---|---|
| green | no TV |
| orange | a flickering TV: a new picture at every look |
| blue | a TV with a still picture: the same at every look |
| random | no TV; it walks at random |

On the page you watch the green robot first, then the orange and the blue one side by side: what each robot guessed, what it
saw, its reward, and how much of its time it spent in front of the TV.

- **The house**: 40 squares in six rooms, one behind the other. Every square has its own fixed picture of 8x8 random pixels.
  The TV is 2 steps from the start, the farthest room 20.
- **The guess**: a small network gets the square and the move and gives 64 pixels. It learns at every step. Its squared error
  is the only reward: 0 for a perfect guess, 100 on average for a plain grey one.
- **The choice of the next step**: a small double DQN picks one of five moves (four directions, sitting still), with 10 %
  random moves. It starts out optimistic about moves that it has not tried. The replay memory stores no rewards: a remembered
  look counts as much as it would surprise the robot today.

## Ten runs

In 5 of 10 runs the robot with the flickering TV did not reach the farthest room in its 4,000 steps. With the still picture it always did.
The robot that walks at random was faster than the green one in 4 of the 10 runs.

"Farthest room" is the step at which the robot reached it. "Time at the TV" is the share of all steps.

| run | orange: squares seen | farthest room | time at the TV | blue: squares seen | farthest room | time at the TV | green: farthest room | random: farthest room |
|---|---|---|---|---|---|---|---|---|
| 1 | 7 | never | 90 % | 40 | 762 | 2 % | 879 | 3368 |
| 2 | 7 | never | 92 % | 40 | 557 | 2 % | 1401 | 2194 |
| 3 | 36 | 2347 | 41 % | 40 | 1411 | 0 % | 3333 | 418 |
| 4 | 40 | 279 | 42 % | 40 | 279 | 4 % | 279 | 2836 |
| 5 | 7 | never | 88 % | 39 | 838 | 1 % | 708 | 296 |
| 6 | 40 | 791 | 38 % | 40 | 791 | 4 % | 791 | 590 |
| 7 | 40 | 708 | 25 % | 40 | 708 | 3 % | 708 | 2924 |
| 8 | 15 | never | 89 % | 40 | 1077 | 1 % | 1227 | 2563 |
| 9 | 14 | never | 82 % | 40 | 1249 | 2 % | 610 | 1649 |
| 10 | 35 | 3250 | 52 % | 40 | 380 | 3 % | 1676 | 756 |

Another compiler or CPU rounds differently and can change single runs.

## Run it

```bash
CuriousRobot [SEED [STEPS]]      # about 35 seconds on one core, no data needed
```

It prints:

```
Will a curious robot see the whole house?

The problem
  A robot must explore a house that it does not know, and nobody can tell it where to go.
  So it gets a reward for surprise: the worse it guesses what it will see next, the higher
  the reward. What it knows brings hardly any, so it should go on to new rooms. But what
  if it finds a flickering TV, which nobody can guess?

The practice (about half a minute)
  The house has 40 squares in 6 rooms, one behind the other. Each square has its own
  picture of 64 grey pixels. A robot is a pair of small neural networks. One guesses the
  picture that comes next: the worse the guess, the higher the reward. The other picks the
  next step and learns what brings rewards. Both learn while the robot walks.

    green    has no TV
    orange   has a flickering TV near the start: a new picture at every look
    blue     has a TV with a still picture there: the same at every look

  The green robot walks 4000 steps ...
  The orange robot walks 4000 steps ...
  The blue robot walks 4000 steps ...
  A fourth robot walks 4000 steps at random, without a TV ...

The test
  Who has explored the house after 4000 steps, and who sat in front of the TV?

             squares    farthest room    time in front
    robot    seen       reached at       of the TV
    green    40 of 40   step 879         -
    orange   7 of 40    never            90 %
    blue     40 of 40   step 762         2 %
    random   40 of 40   step 3368        -

  Without a TV, the green robot reached the farthest room at step 879. The robot that
  walks at random reached it at step 3368. How soon they get there depends much on luck.

  The reward for a look at the TV (0 is for a perfect guess, about 100 for a plain grey
  one, from a robot that has no idea):
    orange   109 at its first look, 99 on average at its last 10 looks
    blue     109 at its first look, 2 on average at its last 10 looks

  Why the orange robot sat there so long: nobody can guess flicker, so each look brings a
  high reward again. The blue robot learned its still picture, so the TV brings it hardly
  any reward any more.

What follows
  A reward for surprise makes a robot explore, but it also rewards noise that nobody can
  learn. A flickering TV can keep the robot from the rest of the house.

On the page you watch the green robot first, then the orange and the blue one.
```

It then writes `CuriousRobot.html` into the current folder.

`robotview.js` and `robotview.css` draw the page with the parts of [examples/shared](../shared). After a change to one of
them, run `fpcres -of res -o robotview.res robotview.rc` and build with `lazbuild -B` or `fpc -B`.

See also [DeepQLearning](../DeepQLearning), the plain DQN with a reward from the environment.

Reference: Burda, Edwards, Pathak, Storkey, Darrell and Efros (2018),
[*Large-Scale Study of Curiosity-Driven Learning*](https://arxiv.org/abs/1808.04355).
