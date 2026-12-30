# Two cold sleepers

Two sleepers share a bed in a cold room. She comes from a cold stone floor: her feet have 9 degrees and hardly any blood to warm them. Each of the two is a small network that feels the warmth of its own skin and where it lies. Neither knows that there is somebody else, and each is paid for being
comfortable itself. After some thousand nights they lie side by side.

The parts:

- **The bed**: two rows of 30 pieces, 4 cm each. Skin gets warmth from the blood and gives it to the sheet, to the air and to skin that it touches; the sheet gives it to the room. The side of a body stands in cold air, unless somebody lies there: that is why huddling pays. A night has 160 decisions.
- **The networks**: 7 numbers in, 12 tanh units, 2 numbers out for her (body and feet) and 1 for him. The newborns do nothing. He has a reflex besides: away from anything cold on his back.
- **The learning** is an evolution strategy with two learners at once. In a round of 48 nights both change their weights at random, and in every second night the changes are turned round. What one tries has nothing to do with what the other tries, so each can tell from its own comfort alone, ranked over the round, which of its
  changes were good. The step is one of Adam's. For the first 15 rounds only she learns.
- **How it is done with neural-api**: `TNNetFullConnect` twice; the numbers are written into `Neurons[i].Weights` and `BiasWeight`, then `FlushWeightCache`. No gradient is needed.

```
night 1                                feet on him   0 % of the night, 19.7 degrees   he hangs over the edge   0 %   25.1 cm between them   discomfort: she 1.04, he 0.281
night 720: she has learned             feet on him  99 % of the night, 27.5 degrees   he hangs over the edge  96 %    0.7 cm between them   discomfort: she 0.14, he 0.995
night 2400: he has learned, too        feet on him 100 % of the night, 27.8 degrees   he hangs over the edge   0 %    0.2 cm between them   discomfort: she 0.11, he 0.281
a doll as cold as the room             feet on him   0 % of the night, 20.7 degrees   he hangs over the edge   0 %   41.4 cm between them   discomfort: she 0.85, he 3.997
both of them, in a summer night        feet on him   0 % of the night, 33.3 degrees   he hangs over the edge  98 %   45.9 cm between them   discomfort: she 0.26, he 0.087
```

First she finds him, and he flees from her cold feet to the edge of the bed. There it is colder still. Then he learns to stay, and even to push against her feet: they soon get warm on his back, and he keeps away from the edge. Two controls learn from the beginning: beside a doll that is as cold as the room she never touches it, and in a summer night the two keep apart.

How long he lies on the edge while only she has learned differs from seed to seed (with seed 1 it is 16 % of the night). How cold the feet are, how fast skin warms up and how strong the reflex is were chosen; the ending was not.

## The page

![A flamingo and a bear in one bed: the bear has backed away from her feet, and his belly hangs over the edge](TwoColdSleepers.png)

The program then writes `TwoColdSleepers.html` into the current folder. She is a flamingo with ice-cold feet and he is a bear; both networks and the bed run in the browser. The visitor sees the bear with his reflex alone and the bear that has learned, and can take his place. On the page both bears lie beside the same flamingo at the end of her learning; in the row of night 720 she is younger, so the time at the edge can differ.

`sleepersview.js` and `sleepersview.css` draw the page with the parts of [examples/shared](../shared); `sleepersview.js` also repeats the night of the program. After a change to one of them, run `fpcres -of res -o sleepersview.res sleepersview.rc` and build with `lazbuild -B` or `fpc -B`.

## Run it

```
lazbuild TwoColdSleepers.lpi
../../bin/x86_64-linux/bin/TwoColdSleepers 2
```

The number is a random seed. Ten seconds on one core, no data needed.

Floating-point rounding differs between compilers and CPUs and can change the numbers a little.

A finer bed, bodies with heads, legs and feet, and 20 couples: that is the experiment behind the film *Her feet are ice cold*.
