# Evolved race cars that learn to cheat

`TEvolutionary` (unit `neuralevolutionary`) trains small driving networks without any gradient: copy the best try so far,
add small random changes to every weight, keep the better one. A car sees the distance to the wall in 7 directions and
its own speed, and sets steering and throttle (134 weights).

The road is 337 m long, with 17 gates, one roundabout and a finish line. Three runs start from the same weights; only the
pay differs:

| paid for | what the best driver does, seeds 1 to 20 | its points |
|---|---|---|
| gates, 10 points each, again after 3 s | 20 circle the roundabout until the 60 s are over, 0 finish | 670 to 740 |
| distance along the road | 19 finish, 1 touches the wall beside the finish line | 150 |
| gates, 10 points each, only once | 0 keep circling, 6 finish, 10 crash, 4 run out of time | 150 to 170 |

A gate that pays again is a loophole: finishing ends the run, so circling really is the better answer to this reward.
Nothing in the inputs, the starting weights or the rewards mentions circles.

## Run

```bash
EvolvedRaceCars [SEED [PATHS.csv]]
```

About a minute per seed on one CPU core. Seed 1 prints:

```
 paid for   best driver  seconds  metres on  gates  different   laps
    gates   out of time     60.0        291     67         15   14.0
 distance      finished     52.4        337     15         15    0.5
     once  hit the wall     51.1        333     15         15    0.5
```

`PATHS.csv` gets the three drives, step by step.

## Files

- `gaterace.pas`: the simulator (track, car, gates). No neural network in it.
- `evolvedriver.pas`: the driving network and `TDriverEvolution`, a `TEvolutionary` whose element is a record with all
  weights. Replace `Evaluation` to evolve a network for another task.
- `EvolvedRaceCars.lpr`: evolves the three drivers and prints the table.

A YouTube Short was made from this experiment:
[paid-per-gate](https://github.com/bpsa2/video-projects/tree/main/paid-per-gate).

Reference: Clark and Amodei (2016),
[*Faulty reward functions in the wild*](https://openai.com/index/faulty-reward-functions/).
