# Sheep that must be back before you look

You close your eyes and want to open them after ten seconds. Meanwhile the sheep at the foot of your bed have a party, and they must be back in their place before you look. A sheep has no clock. It is a small recurrent network that hears "the eyes
are shut now", once, and then has to feel the time. From the pay of the night alone it learns when people look, and it comes back as late as its courage allows.

The parts:

- **The network** (`TNNetFullConnect`, tanh, and `TNNetFullConnectLinear`, 321 weights): 16 units, one output, the wish: above 0 be at the party, else in the own place. The units see themselves as they were 0.2 s ago, blurred by noise. The two other inputs are the
  signal "shut" and whether it is out of its place. Going to the party takes a second, and so does the way back.
- **The pay**: a biscuit for every second of party, and a fine if you look and it is out of its place.
- **You** open your eyes at 8.4 seconds on average, with a spread of 29 %. That is how people do it who want to count to ten (interpolated from the study below, which has 6 and 12 seconds).
- **The learning** is an evolution strategy: 32 tries with random changes of all weights, each lives the same 60 nights, and a step of Adam goes towards the tries that earned more. Only the order of the tries counts. One mother learns with a fine of 12;
  her daughters start with what she can do and go on with other fines. Now and then a mother learns nothing: she stays at the party for good, or she never goes. Then the program raises another one.

```
sheep          fine   back at    caught   biscuits
untaught         12       never    100.0 %     -4.54
the mother       12       4.9 s      8.7 %      2.06
a coward         30       4.0 s      3.5 %      1.14
in between        9       5.4 s     10.2 %      2.60
a brave one       5       6.8 s     25.4 %      3.51

One night. You open your eyes after 11 seconds. (. in its place, - on the way, # at the party; five signs are a second)
a coward       ----###########----....................................
in between     ----################----...............................
a brave one    ----#######################----........................
```

An alarm clock would hardly help them: always back at the same second, the best one for the fine, earns 2.64 with a fine of 9 and 3.59 with a fine of 5.

## The page

The program ends by writing `SheepWithoutAClock.html`, a page that works in any browser without a network connection. There you close your eyes, count to ten in your head and open them again. The page says how long it really was and which sheep you
caught, and then it shows what the three daughters did meanwhile: their trained networks live a new night in the browser every time.

![The page: three sheep at their party, seen from the bed](SheepWithoutAClock.png)

`sheepview.js` and `sheepview.css` make the page, with the parts that all pages of the examples [share](../shared). After a change to one of them, run `fpcres -of res -o sheepview.res sheepview.rc` and build with `fpc -B` or `lazbuild -B`.

## Run

```bash
SheepWithoutAClock [SEED]
```

Less than a minute on one CPU core. Floating-point rounding differs between compilers and CPUs and can change the last digits.

See also [DogWithoutAClock](../DogWithoutAClock), where a smell is the clock, and [EvolvedRaceCars](../EvolvedRaceCars), evolution with `TEvolutionary`.

Reference: Bartholomew, Meck and Cirulli, [*Analysis of genetic and non-genetic factors influencing timing and time perception*](https://pmc.ncbi.nlm.nih.gov/articles/PMC4671567/), PLoS ONE, 2015.
