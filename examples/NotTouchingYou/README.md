# I'm not touching you.

A sister on the back seat of a car holds the tip of an arm next to her brother's face. The road is bumpy, he ducks, and the tip stays about one centimetre away. Two small networks learn against each other what Mum punishes, and what she cannot see.

The parts, all on one line:

- **The sister**: 12 tanh units, 133 weights. She sees the gap, her own speed, the speed of his head and the road half a second ahead, and says thirty times a second how fast the tip moves. Her arm is soft: gravel makes it tremble, a bump kicks it, and nobody knows to which side.
- **Her pay**: his annoyance, `Exp(-gap / 2 cm)` for every second.
- **Mum**: when the tip touches him, the one whose hand it was pays a fine of 1 and has three seconds with her hands in her lap. Mum does not see who moved.
- **The brother**: another 133 weights. He sees the gap, how far he leans, both speeds and the road, and says how fast his heavy head moves. He pays for being annoyed, and a little for leaning.
- **Three lessons**: she learns with a brother who only ducks away. Then he learns against her. Then she learns again, against him, a ducking and a leaning head.
- **How they learn**: an evolution strategy (Salimans and others, 2017): 24 random changes of the weights, tried forwards and backwards on the same four drives, ranked, and averaged into one step.
- **How it is done with neural-api**: the weights are read from and written to `Neurons[].Weights` and `BiasWeight`; after that `FlushWeightCache` is needed. For speed only the two layers with weights are computed (`ComputeCPU`).

300 new drives of 20 seconds each, after 150 rounds with seeds 1 to 3:

| | gap | just before a bump | touches a minute | of these his doing |
|---|---|---|---|---|
| **1. she has learned**, he ducks | 0.7, 0.7, 0.8 cm | 1.1, 1.4, 1.4 cm | 0.2, 0.1, 0.1 | |
| **2. he has learned against her** | | | **15, 13, 15** | 85, 6, 73 % |
| **3. she has learned again**, he does the same | 1.0, 0.9, 0.9 cm | 1.4, 1.5, 1.7 cm | 0.5, 0.0, 0.9 | |
| he leans across the whole seat | 1.1, 0.8, 1.0 cm | 1.4, 1.4, 1.9 cm | 0.1, 0.4, 0.1 | |
| twin of 1 (seed 1): Mum says nothing | she touches him 98 % of the time | | | |
| twin of 1 (seed 1): she does not see the road | 1.2 cm | 1.1 cm | 2.4 | |
| twin of 2 (seed 1): Mum scolds both | 0.8 cm | 0.9 cm | 0.5 | |

**His trick**: he leans away from her as fast as he can, and her finger follows. The door throws him back, and he runs into it at full speed. The program prints one such drive. "His doing" means that he came closer than she did in the last fifth of a second. With seed 2 he only stops short and lets her run into him; Mum scolds her all the same. It pays as long as Mum looks at the hand: if she scolds both, he keeps away.

**One centimetre is not magic**: it follows from the fine, the gravel and the arm. A fine that costs more, or a rougher road, means a wider gap. And the first lesson needs no network: a rule that keeps a small distance and a larger one before a bump, with four well-chosen numbers, does as well.

Nothing here says anything about real children.

## The page

![The back seat of a car: a brother who grins, a sister with her hands in her lap, and the eyes of Mum in the mirror](NotTouchingYou.png)

The program then writes `NotTouchingYou.html` into the current folder. The page runs the drive and both networks in the browser, with the sister after her first lesson and the brother who has learned against her. The visitor can move the head, just as heavy and as slow, and try to get her into trouble.

`backseatview.js` and `backseatview.css` draw the page with the parts of [examples/shared](../shared); `backseatview.js` also repeats the drive of the program. After a change to one of them, run `fpcres -of res -o backseatview.res backseatview.rc` and build with `lazbuild -B` or `fpc -B`.

## Run it

```
lazbuild NotTouchingYou.lpi
../../bin/x86_64-linux/bin/NotTouchingYou              # three lessons: half a minute on one core
../../bin/x86_64-linux/bin/NotTouchingYou 1 150 twins  # another seed, more rounds, and the three twins: a minute
```

Floating-point rounding differs between compilers and CPUs and can change the numbers a little.
