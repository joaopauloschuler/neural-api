# Crack this egg. Gently.

A two-ton wrecking ball hangs from the trolley of a crane and swings. In ten seconds it has to crack an ostrich egg, but not smash it. The driver can move only the trolley, never the ball. If the trolley drives to the egg and brakes, the ball swings on and smashes the egg.

A network of 24 tanh units learned to calm the ball first. When it pushes the trolley the way the ball is swinging, the trolley catches up with the ball, and the swing dies down. The network practised on simulated swings, without an egg.

## The page

![A crane whose ball has just cracked an egg](CrackThisEgg.png)

The program writes `CrackThisEgg.html` into the current folder. First the simple rule drives and smashes the egg, then the network drives with the same swing, and then the visitor. The page runs the network and the swing in the browser and shows the touch in slow motion. The crane is easier for the visitor than for the network: no clock runs, and the visitor's trolley drives at most 1 m/s and crawls to the egg with 3 cm/s on the last 60 cm.

`eggview.js` and `eggview.css` draw the page with the parts of [examples/shared](../shared); `eggview.js` also repeats the swing and the egg of the program. After a change to one of them, run `fpcres -of res -o eggview.res eggview.rc` and build with `lazbuild -B` or `fpc -B`.

## The test

```
Crack this egg. Gently.

The problem
  A two-ton wrecking ball hangs from the trolley of a crane and swings. In ten seconds it
  has to crack an ostrich egg, but not smash it. The driver can move only the trolley,
  never the ball. If the trolley drives to the egg and brakes, the ball swings on and
  smashes the egg.

The driver
  A small neural network learns to drive the trolley. It sees the trolley, the ball and
  the clock, and decides twenty times a second how hard to push. It practises on 128,000
  simulated swings, without an egg. After each swing the program works out how the pushes
  should have been different, and corrects the network.
  For comparison, another network practises just as much, but it cannot see the ball.

The practice (some minutes)
  The network: 10 % 20 % 30 % 40 % 50 % 60 % 70 % 80 % 90 % 100 %
  The network that cannot see the ball: 10 % 20 % 30 % 40 % 50 % 60 % 70 % 80 % 90 % 100 %

The test: 1,000 new eggs for each driver
  The task is "cracked gently": the shell is broken, but the ball is at most 2 cm deep.

                                            cracked        not    cracked
  Who drives?                                gently    cracked   too deep    smashed
    how deep the ball went into the egg      0-2 cm          -     2-5 cm     > 5 cm
  The simple rule: drive there and brake      0.0 %      0.0 %      0.0 %    100.0 %
  The network                                98.2 %      0.0 %      1.8 %      0.0 %
  The network that cannot see the ball       49.9 %     11.2 %     29.4 %      9.5 %
  The textbook rule: has the equations       99.6 %      0.0 %      0.3 %      0.1 %

What follows
  At the touch the ball moves at about 255 cm/s with the simple rule and at about 9 cm/s
  with the network.
  The network learned to calm the ball before it touches the egg. Push the trolley the way
  the ball is swinging, and the trolley catches up with the ball: the swing dies down.
  So the driver has to watch the ball, not only the way to the egg.
  A textbook rule for cranes cracks 99.6 % of the eggs gently, a few more than the
  network. That rule is calculated from the equations of the swing. The network never saw
  them: it learned from corrections, which the program worked out with the equations.

See it, and drive the crane yourself.
Open this page in a browser: CrackThisEgg.html
```

- **The simple rule** pushes the trolley to the egg as fast as it can and brakes so that the trolley stops above it. It ignores the ball.
- **The network that cannot see the ball** is the same network and practises just as much, but it sees only the trolley and the clock.
- **The textbook rule** is a linear quadratic regulator with the same goal and the same motor. It does slightly better than the network here, but it is calculated from the equations of the swing.

Four networks with different starting weights cracked 95.8 to 100 % of the eggs gently, four that cannot see the ball 31 to 50 %. With a rope that is 30 cm longer than the one they learned with, the four networks still cracked 96.7 to 100 % gently.

## How it works

- **The crane**: a trolley of 3,000 kg on a rail, 6 m of rope, a ball of 2,000 kg. The motor pushes with 4,000 N at most: 0.8 m/s² for trolley and ball together, as much as the trolley of a harbour crane gets. At the start the egg is 8 to 10 m away and the ball swings out by 6 to 17 degrees.
- **The egg**: it breaks at 400 to 900 N, each at another force, and the network is not told at which. That is what ostrich eggs stand between bare steel plates: 397 N on average (Juang and others, 2017), 532 to 905 N (Nedomová and others, 2013). Between rubber cushions they stand more than 5,000 N (Hahn and others, 2017), but this ball is bare iron. The shell gives way by 1 mm for 1,000 N, the back of the chair on which the egg stands by 1 mm for 200 N (our choice). A broken shell still pushes back with a tenth of the force that broke it.
- **The results**, with limits fixed before the last runs: cracked gently means that the shell is broken and the ball never went deeper than 2 cm; cracked too deep means 2 to 5 cm; smashed means deeper than 5 cm. The air under the shell of an ostrich egg that is about to hatch is about that deep.
- **The network**: place and speed of the trolley, angle of the rope and how fast it turns, place and speed of the ball, the clock (what is small near the egg is also given enlarged); 24 tanh units; one output, the push, twenty times a second.
- **How it learns**: through the simulated swing. One lesson is a swing of 12 seconds; then the change of the loss with every push is carried back from the last moment to the first, through the swing and through the network. The loss: after ten seconds the ball should be at rest 1 cm behind the place of the shell, with the trolley 25 cm behind it. There is no egg in the lessons. The network is not given the equations of the swing; the program that trains it uses them to carry the change back. 4,000 rounds of 32 swings, about three minutes on one core.
- **How it is done with neural-api**: `TNNetInput.Create(1, 1, n, 1)` collects the error, so after `BackpropagateFromOutputError` the error at the input says how the loss changes with what the network saw. `SetBatchUpdate(true)` adds up all 240 moments of 32 swings, `CalcAdamDelta` and `UpdateWeightsAdam` make one step.

The crane is nimbler than one on a building site, it measures everything without error, and there is no wind.

## Run it

```
lazbuild CrackThisEgg.lpi
../../bin/x86_64-linux/bin/CrackThisEgg                       # the output above: seven minutes on one core
../../bin/x86_64-linux/bin/CrackThisEgg seeds=4 longer=0.3    # four networks of each kind, also with the longer rope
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
