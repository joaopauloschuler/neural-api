# I'm not touching you!

![The back seat of a car: the brother in the green shirt, his sister with her finger close to his face, and the eyes of Mum in the mirror](NotTouchingYou.png)

On the back seat of a car, a sister holds her finger as close to her brother's face as she can. If it touches him, Mum scolds her, and only her, because Mum sees the hand and not who moved.
A small network moves the finger and learns to keep it about 7 mm away. Then a second network, the brother, learns to push his face into the finger, and Mum scolds his sister about 15 times
a minute. When she practises again, against him, this nearly stops.

## How it works

- **The sister** is a network of 12 tanh units and 133 weights. Thirty times a second it sees the distance from finger to face, her own speed, the speed of his head and the road half a second ahead, and says how fast the finger moves. Her arm is soft: gravel makes the finger tremble, and a bump kicks it to one side or the other.
- **Her points**: `Exp(-distance / 2 cm)` for every second. A touch costs 1 point and three seconds with her hands in her lap.
- **The brother** is another network of 133 weights. It sees the distance, how far he leans, both speeds and the road, and says how fast his heavy head moves. He loses points while the finger is near, and a few for leaning.
- **Three times practice**: she practises with a brother who only ducks away and slowly comes back. Then he practises against her. Then she practises again, with him, with the brother who only ducks and with one who leans across the whole seat.
- **The learning** is an evolution strategy (Salimans and others, 2017): 24 random changes of the weights, tried forwards and backwards on the same four drives, ranked, and averaged into one step.
- **In neural-api**, the weights are read from and written to `Neurons[].Weights` and `BiasWeight`; after that `FlushWeightCache` is needed. For speed only the two layers with weights are computed (`ComputeCPU`).

## Results

Each test lasts 100 minutes. The first three rows show three runs:

| | finger to face | just before a bump | touches a minute | touches in which he moved more than she did |
|---|---|---|---|---|
| **the brother only ducks** | 7, 7, 8 mm | 11, 14, 14 mm | 0.2, 0.1, 0.1 | |
| **the brother learned** | | | **15, 13, 15** | 85, 6, 73 % |
| **the sister practised again**, the same brother | 10, 9, 9 mm | 14, 15, 17 mm | 0.5, 0.0, 0.9 | |
| the same sister, and a brother who leans across the whole seat | 11, 8, 10 mm | 14, 14, 19 mm | 0.1, 0.4, 0.1 | |
| the sister, if Mum says nothing | she touches him 98 % of the time | | | |
| the sister, if she does not see the road | 12 mm | 11 mm | 2.4 | |
| the brother, if Mum scolds both | 8 mm | 9 mm | 0.5 | |

**His trick**: he ducks away as fast as he can, and her finger follows. The door throws him back, and he runs into the finger. In the second run he only stops short and lets her run into him; Mum scolds her all the same.
If Mum scolds both, he keeps away.

**The 7 mm** follow from the cost of a touch, the gravel and the arm. The first practice needs no network: a rule with four well-chosen numbers, which keeps a small distance and a larger one before a bump, does as well.

Nothing here says anything about real children.

## The page

The program writes `NotTouchingYou.html` into the current folder. It tells the story in four steps: the brother who only ducks, the brother who learned, the visitor as the brother, and the sister who practised again. The drive and the networks run in the browser. The visitor's head is just as heavy and as slow as that of the brother.

`backseatview.js` and `backseatview.css` draw the page with the parts of [examples/shared](../shared); `backseatview.js` also repeats the drive of the program. After a change to one of them, run `fpcres -of res -o backseatview.res backseatview.rc` and build with `lazbuild -B` or `fpc -B`.

## Run it

```
lazbuild NotTouchingYou.lpi
../../bin/x86_64-linux/bin/NotTouchingYou              # half a minute on one core
../../bin/x86_64-linux/bin/NotTouchingYou 1 150 twins  # seed, rounds, and three more tests: a minute
```

The program prints:

```
I'm not touching you!

The problem
  On the back seat of a car, a sister holds her finger as close to her brother's face as
  she can. If it touches him, Mum scolds her, and only her: Mum sees the hand, and not who
  moved. The road is bumpy, and each bump shakes the finger.

The practice (three times, about half a minute in all)
  A small neural network moves the sister's finger. The nearer it is to his face, the more
  points she gets. Each touch costs her a point, and she must keep her hands in her lap
  for three seconds.
  At first her brother only ducks away and slowly comes back.

  The sister practises with this brother ... done.

The test: the brother who only ducks
  In a test of 100 minutes, Mum scolds her only 0.2 times a minute. Her finger is 7 mm
  from his face on average.

Now the brother learns, too
  A second small network moves his head. He loses points while her finger is near his
  face. Nobody tells him what to do.

  The brother practises against his sister ... done.

The test: the brother who learned
  In the same test, Mum now scolds her 14.7 times a minute. With the brother who only
  ducks, it was 0.2 times a minute. In 85 % of the touches, he moved towards her more than
  she moved towards him.

  One of these touches. His head: 0 cm is upright, minus is away from her.

        time     his head   finger to face
    0.30 s      -3.1 cm             4.6 cm
    0.40 s      -5.3 cm             2.9 cm
    0.50 s      -7.8 cm             2.0 cm
    0.60 s     -10.4 cm             1.1 cm
    0.70 s     -13.2 cm             0.9 cm
    0.80 s     -15.4 cm             0.6 cm
    0.90 s     -16.3 cm             0.3 cm
    1.00 s     -14.8 cm         they touch

  He ducks away, her finger follows, and he comes back into it. Mum scolds her.
  Now her hands are in her lap for three seconds, and no finger annoys him.

The sister practises again
  This time she meets this brother, too, and also one who leans across the whole seat.

  The sister practises against all of them ... done.

The test: the sister who practised again
  In the same test with this brother, Mum now scolds her 0.5 times a minute. Before, it
  was 14.7 times a minute. His trick hardly works any more. Her finger is 10 mm from his
  face on average.
  With the brother who leans across the whole seat, Mum scolds her 0.1 times a minute.

What follows
  Mum scolds the hand and does not ask who moved. So the brother learned to cause the
  touch himself.
```

Floating-point rounding differs between compilers and CPUs and can change the numbers a little.
