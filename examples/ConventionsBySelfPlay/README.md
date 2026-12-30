# Conventions that self-play invents, and strangers do not share

Robots pass each other in a corridor that is too narrow to ignore the other one. Each town of robots learns alone, by deep
Q-learning and self-play: both robots run the same network, a clean pass earns 1, a crash costs 1, a step aside 0.02.
A robot knows only its own place across the corridor and the distance to the other; it cannot see which way the other
one dodges. "Right" always means its own right, so nothing favours a side.

Every town learns to pass, and each settles on a side. Then all towns meet, 1,000 starts per pair, 40 towns:

| who meets | meetings | crashes |
|---|---|---|
| two robots of one town | 40,000 | 5 |
| strangers whose towns keep the same side | 768,000 | 31 |
| strangers whose towns keep different sides | 792,000 | 792,000 |

22 of the 40 towns keep right, 18 keep left. A good score in self-play says nothing about playing with others.

If a robot can also see the other's place across the corridor (`SEEN = 3`, and `Result[2] := s.x[1 - k] / WALL` in
`View`), strangers of towns 1 to 4 crash in only 833 of 12,000 meetings.

## The page

![Two robots of different towns have bumped into each other: "We keep left!" "We keep right!"](ConventionsBySelfPlay.png)

The program then writes `ConventionsBySelfPlay.html` into the current folder. The visitor walks up the corridor, chooses a
side and finds out the convention of each town, or watches neighbours and strangers meet. The page runs the trained networks
in the browser; the numbers beside it come from the program's crash table.

`corridorview.js` and `corridorview.css` draw the page with the parts of [examples/shared](../shared); `corridorview.js`
also repeats `Start` and `Step`. After a change to one of them, run `fpcres -of res -o corridorview.res corridorview.rc` and
build with `lazbuild -B` or `fpc -B`.

## Run

```bash
ConventionsBySelfPlay [TOWNS [FIRSTSEED]]
```

A town trains in about half a minute to a minute on one CPU core. The default, towns 1 to 4, prints:

```
Every town learns alone from 6000 meetings, then passes itself on 1000 new starts.
town   1:  1405 crashes while learning; now keeps right 1000, keeps left    0, crashes    0
town   2:  1205 crashes while learning; now keeps right    0, keeps left 1000, crashes    0
town   3:  1307 crashes while learning; now keeps right 1000, keeps left    0, crashes    0
town   4:  1539 crashes while learning; now keeps right    0, keeps left 1000, crashes    0

Crashes in 1000 meetings, town against town:
             1     2     3     4
town   1     0  1000     0  1000
town   2  1000     0  1000     0
town   3     0  1000     0  1000
town   4  1000     0  1000     0
```

[DeepQLearning](../DeepQLearning) is the single-agent version; [SelfPlayBluffing](../SelfPlayBluffing) shows self-play that
has to find a mix of moves instead of a convention.
