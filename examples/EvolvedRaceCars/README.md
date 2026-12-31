# Evolved race cars that learn to cheat

You want a driver to reach the finish, so you pay it for every gate on the way, a line across the road. But a gate that pays
again is a loophole: the driver can circle in a roundabout, collect the same gates again and again, and never finish. Here
three drivers learn on the same road, and only their pay differs. The one paid again and again for gates learns to circle.

![The three roads after 10,000 tries: the first driver circles the roundabout, the second finishes, the third hits the wall](EvolvedRaceCars.png)

The program writes this page. It replays the drives of the best drivers after 0, 10, 30, 100, 1,000 and 10,000 tries, and
works in a browser without a network connection.

Each driver is a small neural network with 134 weights. It sees the distance to the wall in 7 directions and its own speed,
and sets steering and throttle. `TEvolutionary` (unit `neuralevolutionary`) trains it without any gradient: copy the best
try so far, add small random changes to every weight, keep the better one.

The road is 337 m long, with 17 gates, one roundabout and a finish line. A run lasts at most 60 seconds. The three drivers
start from the same weights; only the pay differs:

| paid for | what the best driver does in 20 repeated trainings | points it is paid |
|---|---|---|
| gates, 10 points each, again after 3 s | 20 circle the roundabout until the 60 s are over, 0 finish | 670 to 740 |
| distance, 1 point for each metre of road | 19 finish, 1 touches the wall beside the finish line | 337 for a finish |
| gates, 10 points each, only once | 0 keep circling, 6 finish, 10 crash, 4 run out of time | 150 to 170 |

For the first driver, circling really is the better answer: the finish pays nothing and ends the run. The third driver shows
the cause: it passes the same gates, but each pays only once, and none of the 20 keeps circling. Nothing in the inputs, the
starting weights or the pay mentions circles. A driver learns what it is paid for, not what we want.

## Run

```bash
EvolvedRaceCars [SEED [FILE]]
```

- `SEED`: a whole number, 1 when left out.
- `FILE`: a name that ends in `.html` gets the page, `EvolvedRaceCars.html` in the current folder when left out. A name
  that ends in `.csv` gets the three final drives, step by step.

One run keeps one CPU core busy for one to three minutes, depending on the processor. It prints:

```
Three drivers, one road, three ways to be paid

The problem
  You want a driver to reach the finish of a road. So you pay it for every gate on the
  way: a gate is a line across the road, and driving over it brings points. But does the
  driver then learn to reach the finish, or only to collect points?

The practice (one to three minutes)
  All three drivers should drive to the finish. The road is 337 m long, with 17 gates and
  a roundabout. A run ends at the finish, at the wall or after 60 seconds. Reaching the
  finish itself pays nothing. Only the pay on the way differs:

    first driver     10 points for each gate; the same gate pays again after 3 seconds
    second driver    1 point for each metre of road
    third driver     10 points for each gate, but each gate pays only once

  Each driver is a small neural network that learns by trial and error. Each try changes
  the network a little, and the better driver stays. These are the points of the best try
  so far:

    after tries          0       10       30      100    1,000   10,000
    first driver        10       30       80      190      450      670
    second driver       31       71      180      337      337      337
    third driver        10       30       80      150      150      150

The test
  The best run of each driver after learning. The way through the roundabout is half a
  lap, so more than one lap means circling:

    driver    points    how it ended    road covered    laps of the roundabout
    first     670       time is up      291 of 337 m    14.0
    second    337       finished        337 of 337 m    0.5
    third     150       hit the wall    333 of 337 m    0.5

  The first driver found a loophole: 14 laps of the roundabout bring it to 670 points. The
  finish line pays nothing and ends the run. So the driver with the most points is the one
  that cheats: it passes the same gates again and again and never reaches the finish.
  The second driver finished.
  The third driver is the check: same road, same gates, but no second pay. The third
  driver did not circle, because no gate pays it twice; it hit the wall.

What follows
  A driver learns what it is paid for, not what we want.

On the page you watch the three drivers learn.
Open this page in a browser: EvolvedRaceCars.html
Press ENTER to quit
```

## Files

- `gaterace.pas`: the simulator (track, car, gates). No neural network in it.
- `evolvedriver.pas`: the driving network and `TDriverEvolution`, a `TEvolutionary` whose element is a record with all
  weights. Replace `Evaluation` to evolve a network for another task.
- `racerecording.pas`: evolves the drivers and records the drives of the best ones.
- `racepage.pas`: writes the recorded drives as one HTML page, and chooses the sentences about the result, with the shared parts of [examples/shared](../shared).
- `raceview.js`, `raceview.css`: draw the roads and the results, from `raceView.show(element, races)`.
- `raceview.rc`, `raceview.res`: put these two files into the program. After a change to one of them, run
  `fpcres -of res -o raceview.res raceview.rc` and build with `lazbuild -B` or `fpc -B`.
- `EvolvedRaceCars.lpr`: the command line and the terminal output.

References:

- Clark and Amodei (2016), [*Faulty reward functions in the wild*](https://openai.com/index/faulty-reward-functions/).
- Amodei et al. (2016), [*Concrete Problems in AI Safety*](https://arxiv.org/abs/1606.06565), arXiv:1606.06565.
