# Catch this fly

![The page: a fly under a glass dome on a cherry, the score of the visitor and of two simulated hands, and a tap in slow motion](CatchThisFly.png)

A fly sits down on a cherry, and a hand wants to catch it under a glass dome. The hand is slow: it sees the landing, and 0.25 to 0.5 seconds later the dome is down (0.2 to 0.3 s for people to react, 0.05 to 0.2 s for a phone). How long may the fly sit? Nobody tells it. It is paid for sugar and fined when it is caught.

The parts:

- **The fly** is a network of 5 inputs, 12 tanh units and one output, the odds for a change: get up, or come down again. It knows whether it sits, and for how long it has been sitting or flying. It decides 30 times a second. A second is worth 1, being caught costs 5, and landing on the closed dome 0.1.
- **How the fly learns**: a clipped policy gradient (PPO), with a second network that learns how much pay is still to come. In the first half of the lessons the fine grows from 1 to 5: a fly that is caught at every landing and fined heavily from the start gets so afraid that it never lands again.
- **The second network** moves a hand whose eyes and fingers are just as late as ours, and it does not know how late. It has one tap in a game. It taps at random moments and learns from what its eyes showed how likely a tap was to hit (cross-entropy). Later it taps as soon as the chance is nearly the best it knows.
- **How it is done with neural-api**: `TNNetFullConnect` and `TNNetFullConnectLinear`; a policy has no desired output, so the gradient goes in directly with `BackpropagateFromOutputError`. `SetBatchUpdate(true)` gathers it, `CalcAdamDelta` and `UpdateWeightsAdam` make one step.

```
a fly against hands like ours,       after 37858 landings it sits 0.23 s and comes back every 0.97 s: 14.5 s of sugar a minute,  0.0 % of 2473 taps hit
against hands 0.25 s slower,         after 32453 landings it sits 0.50 s and comes back every 1.20 s: 24.9 s of sugar a minute,  0.0 % of 1971 taps hit
against hands 0.10 s quicker,        after 32609 landings it sits 0.13 s and comes back every 0.97 s:  8.3 s of sugar a minute,  0.0 % of 2479 taps hit
who waits to see the first fly:        0.0 % of the taps hit
who taps with his eyes shut:          23.8 %
a second network, as late as we are:  96.5 %, after 61440 taps to learn from
```

The fly sits just as long as the hand is slow. Who waits to see it is always too late; who taps with his eyes shut does better, because the fly sits there for nearly a quarter of the time. And the second network finds out what the slow can do: tap before the fly is there. It comes back at regular intervals, because nothing in the practice punished that.

A network is not needed for this: the rule "leave after 0.23 s" does the same. The network only had to find the number, and it finds another one for other hands. With some seeds a fly stays so afraid that it never lands (seed 2, the quick hands).

The program then writes `CatchThisFly.html` into the current folder. The page runs the trained networks in the browser: the visitor drops the dome on the fly with a tap, a click or the space bar, chooses the hands that the fly practised against, and can watch the two simulated hands play. A press counts at once, because the visitor's own hand and screen are already slow.

## Run it

```
lazbuild CatchThisFly.lpi
../../bin/x86_64-linux/bin/CatchThisFly 1
```

The number is a random seed. Two minutes on one core, no data needed.

`flyview.js` and `flyview.css` draw the page with the parts of [examples/shared](../shared); `flyview.js` also repeats the fly, the dome and the two hands of the program. After a change to one of them, run `fpcres -of res -o flyview.res flyview.rc` and build with `lazbuild -B` or `fpc -B`.

Floating-point rounding differs between compilers and CPUs and can change the numbers a little.

Reaction times and delays of phones: J. Nicosia and others, *To BYOD or not: Are device latencies important for bring-your-own-device (BYOD) smartphone cognitive testing?*, Behavior Research Methods, [2022](https://doi.org/10.3758/s13428-022-01925-1).

The same fly plays with the viewer in the film *Catch this fly. One tap.*
