# Why do we say "You too!" to "Enjoy your meal!"?

![The page: a penguin has said "Enjoy your meal!" to two moose; the orange moose is red in the face because he said "You too!", and beside the picture stands why](YouToo.png)

Guests say this to waiters by mistake: the waiter does not eat. If you wait for the last word before you choose an answer, there is an awkward silence. If you choose earlier, you must guess the last word.

Here two small neural networks are the guests. Silence costs the orange moose points, and he learns by himself to answer before the last word: right for "Enjoy your evening!", wrong for "Enjoy your meal!". The blue moose can wait for free. He hears every word and is right both times.

On the page you are the waiter: first you say "Enjoy your evening!", then "Enjoy your meal!", then what you like. A strip below the picture shows which words the orange moose had heard when he chose his answer.

- **The sentences**: 36 short ones. How often each of them comes is chosen by hand. "You too" is right for 88 % of those that begin with "Enjoy your" (evening, weekend, day, holidays); the others are meal, flight and stay. How long the words last is measured on a synthetic voice (Kokoro-82M).
- **What a moose does**: he hears the sentence word by word. Ten times a second he waits or chooses one of seven answers. He knows a word when its last sound is over. After the choice, 0.6 seconds pass before he speaks.
- **The points**: 1 for the right answer, minus 0.4 for each second of talking over the waiter. Each second of silence costs the orange moose 0.4 points and the blue moose nothing.
- **The network**: it gets the words heard so far, the time since the last one ended, and whether the waiter has stopped; 24 tanh units; 8 outputs, a softmax over waiting and the answers.
- **The practice**: a clipped policy gradient (PPO) with a second network that learns how many points are still to come. In the first half of the practice the price of silence grows from 0: a guest who has to hurry from the start never finds out what comes at the end of a sentence.
- **With neural-api**: `TNNetFullConnect` and `TNNetFullConnectLinear`; a policy has no desired output, so the gradient goes in directly with `BackpropagateFromOutputError`. `SetBatchUpdate(true)` gathers it, `CalcAdamDelta` and `UpdateWeightsAdam` make one step.

**No network is needed for this.** The rule 'it begins with "Enjoy your": say "You too"' does the same as the orange moose, but nobody told him the rule or the moment. By calculation it pays not to wait for the last word if "You too" is right for more than 79 % of these sentences. A third moose, which the page leaves out, is in a hurry, too, but in his practice it is only 60 %: he waits for the last word.

**Waiting does not always help.** No moose hears "I love you" in his practice. On the page both say "Thank you", because that was right for every sentence with "I love" that they know.

## Run it

```
lazbuild YouToo.lpi
../../bin/x86_64-linux/bin/YouToo           # two minutes on one core, no data needed
../../bin/x86_64-linux/bin/YouToo 2         # another random seed
```

It prints:

```
Why do we say "You too!" to "Enjoy your meal!"?

The problem
  Guests say this to waiters by mistake: the waiter does not eat. If you wait for the last
  word before you choose an answer, there is an awkward silence. If you choose earlier,
  you must guess the last word.

The practice (about two minutes)
  Two guests, an orange moose and a blue moose, learn to answer a waiter. Each is a small
  neural network that hears the sentence word by word. Ten times a second he waits or
  chooses one of 7 answers. After the choice, 0.6 s pass before he speaks.

  A right answer brings 1 point. Each second of talking over the waiter costs 0.4 points.
  Only the price of silence differs:
    orange   Each second of silence before his answer costs him 0.4 points.
    blue     Silence costs him nothing.

  The orange moose practises with 100000 sentences ...
  The blue moose practises with 100000 sentences ...
  A third moose practises with 100000 sentences ...

The test
  Each moose hears all 36 sentences of his practice, at different speeds. A sentence that
  is common in the practice counts more. The orange moose answers 95 of 100 right, the
  blue moose 100 of 100.

  Two of the sentences. "Words heard" counts the words that he knew when he chose his
  answer. "The end" is the end of the waiter's sentence. The times are averages.

    the waiter says      moose    his answer            words heard   he begins to speak
    Enjoy your evening   orange   You too       right   2 of 3        at the end
    Enjoy your evening   blue     You too       right   3 of 3        0.6 s after the end
    Enjoy your meal      orange   You too       WRONG   2 of 3        0.1 s after the end
    Enjoy your meal      blue     Thank you     right   3 of 3        1.4 s after the end

  The orange moose chooses before he hears "meal". "You too" is right for 88 of 100
  sentences that begin with "Enjoy your", but not for "Enjoy your meal". The blue moose
  waits for "meal".

  A third moose is in a hurry like the orange one, but in his practice "You too" is right
  for only 60 of 100 sentences with "Enjoy your". He waits for "meal" and is right.

What follows
  If silence costs something and the guess is nearly always right, it pays to answer
  before the last word. "You too!" to "Enjoy your meal!" is the price for that.

On the page you are the waiter, and the orange and the blue moose answer you.
```

It then writes `YouToo.html` into the current folder. The networks run in the browser, ten times a second as in the program. `dinnerview.js` and `dinnerview.css` draw the page with the parts of [examples/shared](../shared); after a change to one of them, run `fpcres -of res -o dinnerview.res dinnerview.rc` and build with `lazbuild -B` or `fpc -B`.

Floating-point rounding differs between compilers and CPUs and can change the numbers a little.

Why 0.6 seconds: gaps between speakers are about 200 ms long, and to plan even one word takes about 600 ms, so people begin before the other one has finished. S. C. Levinson and F. Torreira, *Timing in turn-taking and its implications for processing models of language*, Frontiers in Psychology, [2015](https://www.frontiersin.org/articles/10.3389/fpsyg.2015.00731/full).
