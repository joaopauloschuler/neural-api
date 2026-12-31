# Keep left or keep right?

![Two robots of different towns have bumped into each other: "We keep left!" "We keep right!"](ConventionsBySelfPlay.png)

Two people walk towards each other in a narrow corridor. Both keep right: they pass. Both keep left: they pass, too. One keeps right
and the other one left: both walk along the same wall and crash. So neither side is better, but they must agree, and nobody can ask.

Here towns of robots learn to pass, each town alone. At home it works. But when a robot of a town that keeps right meets a robot of a
town that keeps left, they crash every time.

All robots of a town share one small neural network, which learns by deep Q-learning and self-play: passing earns 1, a crash
costs 1, a step aside 0.02. A robot knows only its own place across the corridor and the distance to the other one; it cannot see on
which side the other one walks. "Right" always means the walker's own right, so nothing favours a side.

With 40 towns and 1,000 meetings for each pair:

| who meets | meetings | crashes |
|---|---|---|
| two robots of one town | 40,000 | 5 |
| robots of different towns that keep the same side | 768,000 | 31 |
| robots of different towns that keep different sides | 792,000 | 792,000 |

22 of the 40 towns keep right, 18 keep left. A network that practises only with
itself can be perfect there and still fail with a stranger.

If a robot can also see the other's place across the corridor (`SEEN = 3`, and `Result[2] := s.x[1 - k] / WALL` in
`View`), robots of different towns crash in only 833 of 12,000 meetings with the default 4 towns.

## The page

The program writes `ConventionsBySelfPlay.html` into the current folder. The visitor sees two robots of the same town pass, then robots of
different towns crash. Then he is a visitor in a town himself and must find out which side it keeps. The page runs the trained networks in the
browser; the numbers beside it come from the program's test.

`corridorview.js` and `corridorview.css` draw the page with the parts of [examples/shared](../shared); `corridorview.js`
also repeats `Start` and `Step`. After a change to one of them, run `fpcres -of res -o corridorview.res corridorview.rc` and
build with `lazbuild -B` or `fpc -B`.

## Run

```bash
ConventionsBySelfPlay [TOWNS [FIRSTSEED]]
```

A town trains in about half a minute to a minute on one CPU core. `FIRSTSEED` is the random seed of town 1; the next town has the next seed.
The defaults, 4 and 1, print:

```
Keep left or keep right?

The problem
  Two people walk towards each other in a narrow corridor. Both keep right: they pass.
  Both keep left: they pass, too. One keeps right and the other one left: both walk along
  the same wall and crash. So neither side is better, but they must agree, and nobody can
  ask.

The robots
  Robots have this problem, too. Each town of robots has one small neural network. It
  learns to pass by trial and error, but only among robots of its own town.
  A robot knows its own place in the corridor and how far away the other one is, but not
  on which side the other one walks. Passing earns a reward, a crash brings a fine. Nobody
  tells a town which side to keep. Right always means the walker's own right.

Two robots of the same town meet
  Each town practises 6000 meetings, then its robots meet 1000 times in a test. Each line
  below appears when a town is ready.

             practice   test: both    test: both   test:     the town
              crashes   kept right    kept left    crashes   keeps
    town 1       1405         1000            0          0   right
    town 2       1205            0         1000          0   left
    town 3       1307         1000            0          0   right
    town 4       1539            0         1000          0   left

  Every town has found a side that works at home.

Two robots of different towns meet
  Each pair of towns meets 1000 times. The table counts the crashes: 0 is best.

                town 1    town 2    town 3    town 4
    town 1           -      1000         0      1000
    town 2        1000         -      1000         0
    town 3           0      1000         -      1000
    town 4        1000         0      1000         -

    Both towns keep the same side:       0 crashes in 4000 meetings
    The towns keep different sides:   8000 crashes in 8000 meetings

What follows
  A habit that works at home fails in a town with the other habit. A network that
  practises only with itself can be perfect there and still fail with a stranger.
```

[DeepQLearning](../DeepQLearning) is the single-agent version; [SelfPlayBluffing](../SelfPlayBluffing) shows self-play that
has to find a mix of moves instead of one fixed habit.
