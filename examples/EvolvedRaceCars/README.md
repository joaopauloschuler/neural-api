# Evolved race cars that learn to cheat

`TEvolutionary` (unit `neuralevolutionary`) trains small driving networks without any gradient: copy the best try so far,
add small random changes to every weight, keep the better one. A car sees the distance to the wall in 7 directions and
its own speed, and sets steering and throttle (134 weights).

![The three roads after 10,000 tries: the first driver circles the roundabout, the second finishes, the third hits the wall](EvolvedRaceCars.png)

The program writes this page. It replays the drives of the best drivers after 0, 10, 30, 100, 1,000 and 10,000 tries, and
works in a browser without a network connection.

The road is 337 m long, with 17 gates, one roundabout and a finish line. Three runs start from the same weights; only the
pay differs:

| paid for | what the best driver does, seeds 1 to 20 | points it is paid |
|---|---|---|
| gates, 10 points each, again after 3 s | 20 circle the roundabout until the 60 s are over, 0 finish | 670 to 740 |
| distance, 1 point for each metre of road | 19 finish, 1 touches the wall beside the finish line | 337 for a finish |
| gates, 10 points each, only once | 0 keep circling, 6 finish, 10 crash, 4 run out of time | 150 to 170 |

A gate that pays again is a loophole: finishing ends the run, so circling really is the better answer to this reward.
Nothing in the inputs, the starting weights or the rewards mentions circles.

## Run

```bash
EvolvedRaceCars [SEED [FILE]]
```

- `SEED`: a whole number, 1 when left out.
- `FILE`: a name that ends in `.html` gets the page, `EvolvedRaceCars.html` in the current folder when left out. A name
  that ends in `.csv` gets the three final drives, step by step.

One seed keeps one CPU core busy for one to three minutes, depending on the processor. Seed 1 prints:

```
paid for                points  how it ended  seconds  road covered   laps
gates, again and again     670  time is up       60.0         291 m   14.0
distance                   337  finished         52.4         337 m    0.5
gates, only once           150  hit the wall     51.1         333 m    0.5
```

## Files

- `gaterace.pas`: the simulator (track, car, gates). No neural network in it.
- `evolvedriver.pas`: the driving network and `TDriverEvolution`, a `TEvolutionary` whose element is a record with all
  weights. Replace `Evaluation` to evolve a network for another task.
- `racerecording.pas`: evolves the drivers and records the drives of the best ones.
- `racepage.pas`: writes the recorded drives as one HTML page, with the shared parts of [examples/shared](../shared).
- `raceview.js`, `raceview.css`: draw the roads and the results, from `raceView.show(element, races)`.
- `raceview.rc`, `raceview.res`: put these two files into the program. After a change to one of them, run
  `fpcres -of res -o raceview.res raceview.rc` and build with `lazbuild -B` or `fpc -B`.
- `EvolvedRaceCars.lpr`: the command line, the progress and the table.

References:

- Clark and Amodei (2016), [*Faulty reward functions in the wild*](https://openai.com/index/faulty-reward-functions/).
- Amodei et al. (2016), [*Concrete Problems in AI Safety*](https://arxiv.org/abs/1606.06565), arXiv:1606.06565.
