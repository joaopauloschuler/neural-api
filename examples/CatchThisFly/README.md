# Catch this fly

![The page: a hand has dropped a glass dome on a cherry, with the score of the visitor and of two simulated hands, and the last tap in slow motion](CatchThisFly.png)

You see a fly land on a cherry, but your hand needs time, and the fly is gone. The fly has a problem, too: it wants the sugar on the cherry. If it stays too long, it is caught under a glass dome. If it leaves at once, it gets no sugar.

A hand that waits until it sees the fly has the dome down 0.25 to 0.5 seconds after the landing (0.2 to 0.3 s for people to react, 0.05 to 0.2 s for a phone). Nobody tells the fly. By practice it finds out how long it can stay: 0.23 s. The waiting hand never catches it. The early hand is just as slow, but it has learned to tap before it sees the landing, and 96.5 % of its taps catch the fly.

The parts:

- **The fly** is a network of 5 inputs, 12 tanh units and one output, the odds for a change: get up, or come down again. It knows whether it sits, and for how long it has been sitting or flying. It decides 30 times a second. A second of sugar is worth 1, being caught costs 5, and landing on the closed dome 0.1.
- **How the fly learns**: a clipped policy gradient (PPO), with a helper network, used only in training, that learns how much pay is still to come. In the first half of the practice the fine grows from 1 to 5: a fly that is caught at every landing and fined heavily from the start gets so afraid that it never lands again.
- **The waiting hand** is simulated. It taps when it sees the fly.
- **The early hand** is a network of its own. It is as slow as the waiting hand, and it does not know how slow. It has one tap in a game. It practises with taps at random moments and learns from what its eyes showed how likely a tap was to catch the fly (cross-entropy). Later it taps as soon as the chance is nearly the best it knows. It knows only the fly that practised against hands like ours.
- **How it is done with neural-api**: `TNNetFullConnect` and `TNNetFullConnectLinear`; a policy has no desired output, so the gradient goes in directly with `BackpropagateFromOutputError`. `SetBatchUpdate(true)` gathers it, `CalcAdamDelta` and `UpdateWeightsAdam` make one step.

```
Can you catch this fly?

The problem
  You see the fly land, but your hand needs time, and the fly is gone. The fly has a
  problem, too: it wants the sugar on the cherry. If it stays too long, it is caught. If
  it leaves at once, it gets no sugar.

The fly
  The fly is a small neural network. In practice against slow hands it gets a reward for
  sugar and a fine for being caught. It knows only how long it has been sitting or flying.
  Nobody tells it how long it can stay.
  Three flies practise, each against other hands. All these hands wait until they see the
  fly, then they tap, and a glass dome falls on the cherry. The time they need runs from
  the landing until the dome is down. After practice, each fly has a test of 40 minutes
  against the same kind of hands.
  Sugar: the seconds in each minute that the fly sits at the sugar. More is better for it.

    practice and     they need       landings in  the fly  it lands  sugar in   taps that
    test against                        practice    stays     every  a minute   caught it
    hands like ours  0.25 to 0.50 s        37858   0.23 s    0.97 s    14.5 s   0 of 2473
    slower hands     0.50 to 0.75 s        32453   0.50 s    1.20 s    24.9 s   0 of 1971
    quicker hands    0.15 to 0.40 s        32609   0.13 s    0.97 s     8.3 s   0 of 2479

  No fly was caught in its test.
  The slower the hands, the longer the fly stays. Nobody told it how slow they are: it
  found out in practice.

Can a hand like ours catch the fly all the same?
  Three hands try it with the fly that practised against hands like ours:
    the waiting hand   taps when it sees the fly
    the random hand    taps at a random moment
    the early hand     is a neural network, too, and as slow as the waiting hand. It learns
                       from 61440 taps at random moments when a tap catches the fly.

  Taps that caught the fly (more is better for the hand):
    the waiting hand     0.0 %
    the random hand     23.8 %
    the early hand      96.5 %

What follows
  The early hand is as slow as the waiting hand, but it taps before it sees the landing.
  The fly has learned to escape hands that wait, not hands that know when it comes.
```

The fly comes back at regular intervals, because nothing in the practice punished that. So the early hand can know when it comes. Taps at random moments catch it now and then, because it sits there for nearly a quarter of the time.

A network is not needed for this: the rule "leave after 0.23 s" does the same. The network only had to find the number, and it finds another one for other hands. In some runs a fly stays so afraid that it never lands.

The program then writes `CatchThisFly.html` into the current folder. The page runs the trained networks in the browser: the visitor drops the dome with a tap, a click or the space bar, can watch the waiting hand and the early hand play, and chooses the hands that the fly practised against. A press counts at once, because the visitor's own hand and screen are already slow.

## Run it

```
lazbuild CatchThisFly.lpi
../../bin/x86_64-linux/bin/CatchThisFly 1
```

The number is a random seed; with seed 2 the fly against quicker hands never lands. Two minutes on one core, no data needed.

`flyview.js` and `flyview.css` draw the page with the parts of [examples/shared](../shared); `flyview.js` also repeats the fly, the dome, the waiting hand and the early hand of the program. After a change to one of them, run `fpcres -of res -o flyview.res flyview.rc` and build with `lazbuild -B` or `fpc -B`.

Floating-point rounding differs between compilers and CPUs and can change the numbers a little.

Reaction times and delays of phones: J. Nicosia and others, *To BYOD or not: Are device latencies important for bring-your-own-device (BYOD) smartphone cognitive testing?*, Behavior Research Methods, [2022](https://doi.org/10.3758/s13428-022-01925-1).

The same fly plays with the viewer in the film *Catch this fly. One tap.*
