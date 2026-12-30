# Dodging the rain

A mouse carries a burning match three metres across a yard, in a cloudburst of 200 mm an hour. A drop that comes closer to the flame than its own width puts it out. The mouse sees where every drop of the next 0.3 seconds will be, and a small network
turns that picture into a push: on, back, left or right, 50 times a second.

The parts:

- **The rain**: sizes and number of the drops after Marshall and Palmer (1948), speeds after Atlas, Srivastava and Sekhon (1973), 1 to 6 mm wide, falling straight down: 8,835 for a square metre and a second. A mouse that just runs, at 1 m/s, comes 39 cm far on average.
- **The network** (`TNNetFullConnect`, tanh, and `TNNetFullConnectLinear`, 3,014 weights): 248 numbers in, 12 units, two pushes out. The input is a picture of what is coming: five moments of the next 0.3 seconds, for each of them 7 x 7 places around the
  point at which the flame will be if the mouse just goes on as it does. The further ahead, the bigger the places.
- **The learning** is a clipped policy gradient (PPO). In a try the mouse does not quite do what it means to. A second network, the critic, learns how many metres are still to come from a moment like this one. What brought the mouse further than that, it does more often; if it has
  already changed its mind by more than 20 %, the moment is left out. The pay is nothing but the metres before the flame goes out.
- **How it is done with neural-api**: a policy has no desired output, so the gradient goes in directly, with `TNNet.BackpropagateFromOutputError`. `SetBatchUpdate(true)` gathers the changes of some hundred moments, and `CalcAdamDelta` and `UpdateWeightsAdam` make one step of them.

```
8835 drops for a square metre and a second. The mouse has 3014 weights.
just runs              0.0 % arrive, 0.39 m on average
after     0 tries      0.0 % arrive, 0.01 m on average
after  2000 tries      0.8 % arrive, 0.48 m on average
after  4000 tries     15.4 % arrive, 1.38 m on average
after  6000 tries     29.8 % arrive, 1.84 m on average
after  8000 tries     47.8 % arrive, 2.11 m on average
after 10000 tries     47.0 % arrive, 2.02 m on average
```

How far it gets differs from seed to seed: with seed 2 it is 72 % after 10,000 tries. With ten times as many tries it brings the flame through in 86 of 100 cloudbursts. A planner written by hand, which knows the exact place of every drop, reaches 91: the network is not needed here, but nobody has told it what a drop means.

The mouse sees every drop without error; splashes, wind and the drizzle under 1 mm are left out.

## The page

![A mouse with a burning match between the drops of a cloudburst](DodgingTheRain.png)

The program then writes `DodgingTheRain.html` into the current folder. The page runs the network and the rain in the browser, ten times slower than real, with all drops at their true places, and rings the drops that are about to hit. The visitor can carry the match, too, with the same legs.

`rainview.js` and `rainview.css` draw the page with the parts of [examples/shared](../shared); `rainview.js` also repeats the rain and the motion of the program. After a change to one of them, run `fpcres -of res -o rainview.res rainview.rc` and build with `lazbuild -B` or `fpc -B`.

## Run it

```
lazbuild DodgingTheRain.lpi
../../bin/x86_64-linux/bin/DodgingTheRain 1
```

The number is a random seed. A minute and a half on one core, no data needed.

Floating-point rounding differs between compilers and CPUs and can change the numbers a little.

The same experiment with more tries moves the mouse in the film *One match. A thousand raindrops.*
