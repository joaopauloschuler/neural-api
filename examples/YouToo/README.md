# You too

"Enjoy your meal!" says the waiter. "You too", says the guest. He is a small network that begins to answer before the last word has arrived, because silence costs. Nearly always that goes well.

The parts:

- **The world**: 36 short sentences and how often each of them comes, chosen by hand. 88 % of those that begin with "Enjoy your" deserve "You too" (evening, weekend, day, holidays); the others are meal, flight and stay. How long the words last is measured on a synthetic voice (Kokoro-82M).
- **The guest** hears word by word. Ten times a second he waits, or he starts one of seven answers. A word is known when its last sound has been heard. From the start until the mouth opens 0.6 seconds go by.
- **The pay**: 1 for the right answer, minus 0.4 for a second of silence and for a second of talking over the other one.
- **The network**: which words it has heard, how long ago the last one ended, and whether the other one has stopped; 24 tanh units; 8 outputs, a softmax over waiting and the answers.
- **How it learns**: a clipped policy gradient (PPO) with a second network that learns how much pay is still to come. In the first half of the talks the price of silence grows from 0: a guest who has to hurry from the start never finds out what comes at the end of a sentence.
- **How it is done with neural-api**: `TNNetFullConnect` and `TNNetFullConnectLinear`; a policy has no desired output, so the gradient goes in directly with `BackpropagateFromOutputError`. `SetBatchUpdate(true)` gathers it, `CalcAdamDelta` and `UpdateWeightsAdam` make one step.

```
silence costs, after 100000 talks
  95 of 100 answers are right
  "Enjoy your evening" "You too"    he has heard 2.0 of 3 words when he starts, and his voice comes -0.03 s after the end
  "Enjoy your meal"    "You too"    he has heard 2.0 of 3 words when he starts, and his voice comes  0.08 s after the end
  "I love your hat"    "Thank you"  he has heard 2.0 of 4 words when he starts, and his voice comes -0.05 s after the end
  "I love you"         "Thank you"  he has heard 2.0 of 3 words when he starts, and his voice comes  0.29 s after the end
silence costs nothing, after 100000 talks
  100 of 100 answers are right
  "Enjoy your evening" "You too"    he has heard 3.0 of 3 words when he starts, and his voice comes  0.65 s after the end
  "Enjoy your meal"    "Thank you"  he has heard 3.0 of 3 words when he starts, and his voice comes  1.45 s after the end
  "I love your hat"    "Thank you"  he has heard 4.0 of 4 words when he starts, and his voice comes  0.75 s after the end
  "I love you"         "Thank you"  he has heard 3.0 of 3 words when he starts, and his voice comes  0.95 s after the end
silence costs, but only 60 % of all "Enjoy your ..." deserve "You too", after 100000 talks
  98 of 100 answers are right
  "Enjoy your evening" "You too"    he has heard 3.0 of 3 words when he starts, and his voice comes  0.65 s after the end
  "Enjoy your meal"    "Thank you"  he has heard 3.0 of 3 words when he starts, and his voice comes  0.65 s after the end
  "I love your hat"    "Thank you"  he has heard 2.0 of 4 words when he starts, and his voice comes -0.05 s after the end
  "I love you"         "Thank you"  he has heard 2.0 of 3 words when he starts, and his voice comes  0.29 s after the end
```

He was told neither the rule "it begins with *enjoy your*: say *you too*" nor the moment. The rule does the same, and the network found it. By calculation it pays not to wait for the last word if more than 79 % of these sentences deserve "You too". Where silence costs nothing he waits and is right.

"I love you" is never said to him while he learns. He says "Thank you", because in his world only hats, scarfs and coats are loved. Waiting does not help there.

## The page

![A penguin has said "Enjoy your meal!" to two moose; the hurried one is red in the face because he said "You too!"](YouToo.png)

The program then writes `YouToo.html` into the current folder. The visitor is the waiter and chooses what to say. The hurried guest and the one whom silence costs nothing hear it at the same moment, and a strip below the picture shows how many words each had heard when he chose his answer. The page runs both networks in the browser, ten times a second as the program does.

`dinnerview.js` and `dinnerview.css` draw the page with the parts of [examples/shared](../shared); `dinnerview.js` also repeats what a guest hears and when he decides. After a change to one of them, run `fpcres -of res -o dinnerview.res dinnerview.rc` and build with `lazbuild -B` or `fpc -B`.

## Run it

```
lazbuild YouToo.lpi
../../bin/x86_64-linux/bin/YouToo 1
```

The number is a random seed. Two minutes on one core, no data needed.

Floating-point rounding differs between compilers and CPUs and can change the numbers a little.

Why 0.6 seconds: gaps between speakers are about 200 ms long, and to plan even one word takes about 600 ms, so people begin before the other one has finished. S. C. Levinson and F. Torreira, *Timing in turn-taking and its implications for processing models of language*, Frontiers in Psychology, [2015](https://www.frontiersin.org/articles/10.3389/fpsyg.2015.00731/full).

The same guest is a moose in the film *"Enjoy your meal!" "You too."*
