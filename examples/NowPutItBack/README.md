# Now put it back.

Everybody knows how to whip a tablecloth from under a laid table. This program puts it back. The table has no legs: four feet carry it, one near each corner. A rabbit with the rolled-up cloth in its teeth leaps across the table and unrolls it, and at that moment the table has to be below the rabbit and the whole dinner above it. One small network moves all four feet. Nobody tells it that it has to throw.

The parts:

- **The table**: 1.2 by 0.8 m, 8 kg. Twelve things of 0.3 to 0.8 kg and a chicken of 1.9 kg stand on it in random places. Each foot can do 250 N at most, up or down, and its orders arrive 20 ms late.
- **The rabbit**: it leaps at 6 m/s, always at the same moment and in the same curve, 12 cm high.
- **The network**: 16 tanh units, 193 weights. It sees height and speed of its own corner, the load that rested on this foot before the start and the clock (how close it is to seven moments), and says how hard this foot pushes, a hundred times a second. The same network is asked four times.
- **How it learns**: the first lesson has a teacher and uses `Backpropagate`: hold the table still. Then an evolution strategy (Salimans and others, 2017): 32 random changes of the weights, tried forwards and backwards on the same three dinners, ranked, and averaged into one step. It is charged for a table that is in the way, for what the rabbit runs into, for a hard landing and for what does not come back.
- **How it is done with neural-api**: the weights are read from and written to `Neurons[].Weights` and `BiasWeight`; after that `FlushWeightCache` is needed.
- **Fine** means: the rabbit does not touch it, and it lands at 1 m/s at most.

500 new dinners each, after 1,500 rounds with seeds 1 to 4:

| who moves the feet | things fine | whole dinners fine |
|---|---|---|
| **the network** | **94, 92, 44, 9 %** | **64, 53, 0, 0 %** |
| its twin that does not feel the load on its foot | 0, 91, 56, 11 % | 0, 59, 1, 0 % |
| its twin whose four feet all push alike | 0, 0, 0, 0 % | 0, 0, 0, 0 % |

So the start decides how fast it learns, and 1,500 rounds are short: with seeds 3 and 4 everything is thrown and caught, but too hard or too late. With twice as many rounds, in the program of the film, three networks bring home 66, 21 and 89 % of the dinners. The load is a help that is not needed: height and speed of its own corner tell a foot enough. What is needed is that every foot decides for itself; the twin whose feet push alike never throws anything and lets the rabbit run into the dinner.

What it does: the table sinks a little, jumps, is torn away downwards, waits until the rabbit has passed, and comes up again to meet the falling dinner with nearly the same speed. The program prints one such trick.

Here the things only move up and down. In the program of the film they can also tip over, slide and bounce, and the network was tried in a second physics engine: [x-now-put-it-back](https://github.com/joaopauloschuler/video-projects/tree/main/x-now-put-it-back).

## Run it

```
lazbuild NowPutItBack.lpi
../../bin/x86_64-linux/bin/NowPutItBack              # the network and one trick: three minutes on one core
../../bin/x86_64-linux/bin/NowPutItBack 2 3000 twins  # another seed, twice as many rounds, and two twins: a quarter of an hour
```

Floating-point rounding differs between compilers and CPUs and can change the numbers a little.

On the stage the trick exists: Emmerich Toerek did it in the 1940s and 1950s, Mat Ricardo does it today ([International Jugglers' Association](https://www.juggle.org/table-cloth-pull-trick/)). How they do it is not described there; this program shows what the network finds, not their method.
