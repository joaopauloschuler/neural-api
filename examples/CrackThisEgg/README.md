# Crack this egg. Gently.

A wrecking ball of two tons hangs from the trolley of a crane and is already swinging. Ten seconds later it has to touch an ostrich egg so softly that the shell cracks and nothing else happens. A network of 24 tanh units drives the trolley.

The parts:

- **The crane**: a trolley of 3,000 kg on a rail, 6 m of rope, a ball of 2,000 kg. The motor pushes with 4,000 N at most: 0.8 m/s² for trolley and ball together, as much as the trolley of a harbour crane gets. At the start the egg is 8 to 10 m away and the ball swings out by 6 to 17 degrees.
- **The egg**: it breaks at 400 to 900 N, each at another force, and the network is not told at which. That is what ostrich eggs stand between bare steel plates: 397 N on average (Juang and others, 2017), 532 to 905 N (Nedomová and others, 2013). Between rubber cushions they stand more than 5,000 N (Hahn and others, 2017), but this ball is bare iron. The shell gives way by 1 mm for 1,000 N, the back of the chair on which the egg stands by 1 mm for 200 N (our choice). A broken shell still pushes back with a tenth of the force that broke it.
- **Opened or smashed**, fixed before the last runs: opened means that the shell is broken and the ball never went deeper than 2 cm; smashed means deeper than 5 cm. The air under the shell of an ostrich egg that is about to hatch is about that deep.
- **The network**: place and speed of the trolley, angle of the rope and how fast it turns, place and speed of the ball, the clock (what is small near the egg is also given enlarged); 24 tanh units; one output, the push, twenty times a second.
- **How it learns**: through the simulated swing. One lesson is a swing of 12 seconds; then the change of the loss with every push is carried back from the last moment to the first, through the swing and through the network. The loss: after ten seconds the ball should be at rest 1 cm behind the place of the shell, with the trolley 25 cm behind it. There is no egg in the lessons. 4,000 rounds of 32 swings, about three minutes on one core.
- **How it is done with neural-api**: `TNNetInput.Create(1, 1, n, 1)` collects the error, so after `BackpropagateFromOutputError` the error at the input says how the loss changes with what the network saw. `SetBatchUpdate(true)` adds up all 240 moments of 32 swings, `CalcAdamDelta` and `UpdateWeightsAdam` make one step.

1,000 new eggs for each driver:

| driver | opened | still whole | smashed | touches at | how deep |
|---|---|---|---|---|---|
| plain push: as fast as it can, and brakes so that the trolley stops above the egg | 0 % | 0 % | 100 % | 255 cm/s | 176 cm |
| four blind twins: the same network, but it does not see rope and ball | 31 to 50 % | 11 to 46 % | 9 to 10 % | 8 to 13 cm/s | up to 22 cm |
| **four networks** | **95.8, 98.2, 100 and 100 %** | 0 % | 0 % | 9 cm/s | 1.0 cm, at most 2.9 |
| a linear quadratic regulator with the same wishes and the same motor | 99.6 % | 0 % | 0.1 % | 9 cm/s | 0.8 cm, at most 6.0 |

So the rule out of the textbook does as well as the network. It is written down in about 40 lines and knows the equations of the swing; the network got them only through its mistakes. With a rope that is 30 cm longer than the one it learned with, the network still opens 96.7 to 100 %.

What it does: when the ball runs ahead, the trolley does not hold it back but runs after it until it is above it, and the ball hangs still. At the end the trolley stays a little behind the ball, which brakes it.

The crane is nimbler than one on a building site, it measures everything without error, and there is no wind.

## The page

![A crane whose ball has just cracked an egg](CrackThisEgg.png)

The program then writes `CrackThisEgg.html` into the current folder. The page runs the network and the swing in the browser, with a new egg every time, and shows the touch in slow motion. The visitor can drive the trolley, too, or watch the plain push.

`eggview.js` and `eggview.css` draw the page with the parts of [examples/shared](../shared); `eggview.js` also repeats the swing and the egg of the program. After a change to one of them, run `fpcres -of res -o eggview.res eggview.rc` and build with `lazbuild -B` or `fpc -B`.

## Run it

```
lazbuild CrackThisEgg.lpi
../../bin/x86_64-linux/bin/CrackThisEgg                       # one network, its twin and the two rules: seven minutes on one core
../../bin/x86_64-linux/bin/CrackThisEgg seeds=4 longer=0.3    # the whole table
```

`do=learn net=net1.nn`, `do=list net=net1.nn` and `do=record net=net1.nn egg=3 out=run.txt` keep a network, show how it does with single eggs, and write one motion down.

Floating-point rounding differs between compilers and CPUs and can change the numbers a little.

## Sources

- J.-Y. Juang and others, *The avian egg exhibits general allometric invariances in mechanical design*, Scientific Reports, 2017; the ostrich eggs are in table S1 of the [supplement](https://media.springernature.com/original/springer-static/esm/art%3A10.1038%2Fs41598-017-14552-0/MediaObjects/41598_2017_14552_MOESM1_ESM.pdf).
- Š. Nedomová, J. Buchar and J. Strnková, [*Mechanical behaviour of ostrich's eggshell at compression*](https://actavia.mendelu.cz/pdfs/acu/2013/03/18.pdf), Acta Universitatis Agriculturae et Silviculturae Mendelianae Brunensis, 2013.
- E. N. Hahn and others, [*Nature's technical ceramic: the avian eggshell*](https://pmc.ncbi.nlm.nih.gov/articles/PMC5310731/), Journal of the Royal Society Interface, 2017.
- Z. Brand, [*Studies on embryonic development and hatchability of ostrich eggs*](https://agris.fao.org/search/en/records/67053fafb1dfe472e1468d7c), Stellenbosch, 2012: 28 % of an ostrich egg is air just before it hatches.
- ABB, [*Crane systems: meeting the demands of larger vessels*](https://library.e.abb.com/public/bea8c819fb9e8d96852575ad0047ca5a/ABB%20Crane%20Systems%20Meeting%20the%20demands%20of%20larger%20vessels.pdf): the trolley of a harbour crane reaches 240 m/min in five seconds.

The same crane is driven by an ostrich in the film *Crack this egg. Gently.*
