# Can you put a tablecloth back under a laid table?

![The page in slow motion: the dinner is high up, the table is low, and the rabbit passes in between with the tablecloth](NowPutItBack.png)

Everybody knows how to pull a tablecloth from under a laid table. To put it back is harder: a rabbit jumps across the table with the cloth, and everything that stands there is in its way. If the table stands still, the rabbit sweeps the dinner away. If the table throws the dinner up, the rabbit can pass, but then the dinner falls and breaks.

One small network controls the four legs of the table. Nobody tells it to throw; it gets bad marks for collisions and hard landings. It learns to throw the dinner up, let the rabbit pass, and go down with the falling dinner, so that it lands softly.

The parts:

- **The table**: 1.2 by 0.8 m, 8 kg. Eleven things of 0.3 to 0.8 kg and a chicken of 1.9 kg stand on it in random places. Each leg can push or pull with 250 N at most, and its orders arrive 20 ms late.
- **The rabbit**: it jumps at 6 m/s, always at the same moment and in the same curve, 12 cm high.
- **The network**: 16 tanh units, 193 weights. It sees height and speed of its own corner, the load that rested on this leg before the start and the clock (how close it is to seven moments), and says how hard this leg pushes, a hundred times a second. The same network is asked four times.
- **The practice**: first a teacher shows the network with `Backpropagate` how to hold the table still. Then an evolution strategy (Salimans and others, 2017) takes over: 32 random changes of the weights, tried forwards and backwards on the same three dinners, ranked, and averaged into one step. The bad marks are for a table that is in the way, for what the rabbit hits, for a hard landing, for what does not come back, and for a table that ends in the wrong place.
- **How it is done with neural-api**: the weights are read from and written to `Neurons[].Weights` and `BiasWeight`; after that `FlushWeightCache` is needed.
- **Unbroken** means: the rabbit does not hit the thing, and the thing meets the table at 1 m/s at most. If the rabbit touches the table, nothing of the dinner counts as unbroken.

500 new dinners each, after 1,500 rounds, in four training runs:

| who controls the legs | unbroken things | dinners with nothing broken |
|---|---|---|
| **the network** | **94, 92, 44, 9 %** | **64, 53, 0, 0 %** |
| a network that does not know the load on its leg | 0, 91, 56, 11 % | 0, 59, 1, 0 % |
| a network that gives all four legs the same order | 0, 0, 0, 0 % | 0, 0, 0, 0 % |

So the start decides how fast the network learns, and 1,500 rounds are short: in the third and fourth run everything is thrown and caught, but too hard or too late. The load is a help that is not needed: height and speed of its own corner tell a leg enough. What is needed is that every leg gets its own order: with the same order for all legs, the network never throws anything, and the rabbit runs into the dinner.

The program prints:

```
Can you put a tablecloth back under a laid table?

The problem
  Everybody knows how to pull a tablecloth from under a laid table. To put it back is
  harder: a rabbit jumps across the table with the cloth, and everything that stands there
  is in its way.

The practice (about three minutes)
  A small neural network controls the four legs of the table. It decides 100 times a
  second how hard each leg pushes or pulls. First it learns only to hold the table still.
  Then it practises with new dinners and gets bad marks when the rabbit hits something,
  when something lands hard, and when the table ends in the wrong place. Nobody tells it
  what to do instead.

  Average bad marks for a dinner, fewer is better:

    after round   300        5.54
    after round   600        3.76
    after round   900        2.91
    after round  1200        2.37
    after round  1500        1.90

The test
  The network gets 500 new dinners with 12 things each. A thing is unbroken if the rabbit
  does not hit it and if it meets the table at 1 m/s at most.

                          unbroken things    dinners with nothing broken
    before the practice             0.0 %                0.0 %
    after the practice             93.9 %               63.6 %

  One dinner after the practice: the table throws the chicken 46 cm high. The rabbit
  passes below it. Then the chicken comes down at 2.19 m/s while the table goes down at
  1.59 m/s, so they meet at 0.60 m/s. That is soft enough. If the table stood still, the
  chicken would hit it at 3.0 m/s and break. Of the 12 things, 10 are unbroken.

What follows
  Bad marks were enough: the network found out for itself how to save most of the dinner. A
  fall does not break a plate if the table goes down with it.

Open this page in a browser: NowPutItBack.html
```

The page `NowPutItBack.html` tells this story step by step: the table that stands still, the same dinner after the practice, once more in slow motion, and then new dinners. It computes every jump with the same rules as the program.

Here the things only move up and down.

## Run it

```
lazbuild NowPutItBack.lpi
../../bin/x86_64-linux/bin/NowPutItBack              # three minutes on one core
../../bin/x86_64-linux/bin/NowPutItBack 2 3000 twins  # another seed, twice as many rounds, and the two other networks: a quarter of an hour
```

`tableview.js` and `tableview.css` draw the page with the parts of [examples/shared](../shared). After a change to one of them, run `fpcres -of res -o tableview.res tableview.rc` and build with `lazbuild -B` or `fpc -B`.

Floating-point rounding differs between compilers and CPUs and can change the numbers a little.

On the stage the trick exists: Emmerich Toerek did it in the 1940s and 1950s, Mat Ricardo does it today ([International Jugglers' Association](https://www.juggle.org/table-cloth-pull-trick/)). How they do it is not described there; this program shows what the network finds, not their method.
