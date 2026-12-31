# How do sheep know when the party is over?

While your eyes are shut, the sheep at the foot of your bed have a party. A sheep that goes home early misses most of it. A sheep that stays too long is caught and pays a fine. No clock and no sign tells it when you will look, and people do not count evenly.

Each sheep is a small recurrent neural network. Its only feeling for time is its own last state, which it gets back five times a second. From biscuits and fines alone it learns when to go home. The smaller the fine, the longer a sheep stays, and the more often it is caught.

The parts:

- **The network** (`TNNetFullConnect`, tanh, and `TNNetFullConnectLinear`, 321 weights): 16 units and one output, the wish: above 0 to the party, else home to the cushion. The units get their own state of 0.2 s ago back, slightly changed by random noise. The two other inputs
  are the signal "eyes shut", given once, and whether the sheep is away from its cushion. The way to the party takes a second, and so does the way back.
- **Biscuits and fines**: 1 biscuit for every second at the party, and a fine if you look while the sheep is away from its cushion.
- **You** are simulated in the practice and the test: you look after 8.4 seconds on average, with a spread of 29 %. That is how people do it who want to count to ten (interpolated from the study below, which has 6 and 12 seconds).
- **The practice** is an evolution strategy: 32 tries with random changes of all weights, each lives the same 60 nights, and a step of Adam goes towards the tries that earned more. Only the order of the tries counts. A first sheep learns with a fine of 12;
  three copies of it go on learning with fines of 30, 9 and 5. Now and then a first sheep learns nothing: it stays at the party for good, or it never goes. Then the program trains another one.
- **"Back after"** is an average over 300 further nights in which nobody looks for 20 seconds.

```
How do sheep know when the party is over?

The problem
  While your eyes are shut, the sheep have a party. A sheep that goes home early misses
  most of it. A sheep that stays too long is caught and pays a fine. No clock and no sign
  tells it when you will look.

Who plays the sheep?
  A small neural network for each sheep. It chooses 5 times a second: to the party, or
  home to its cushion. The way takes 1 second. It hears "eyes shut" once. After that it
  gets only its own last state back, slightly changed by chance, and feels whether it is
  away from its cushion. So it must feel the time by itself.

Who plays you?
  Simulated people who count to 10 in their head. As real people do, they count unevenly:
  they look after 8.4 seconds on average, some much earlier and some later.

The practice (less than a minute)
  A sheep earns 1 biscuit for every second at the party. If you look while it is away from
  its cushion, it pays a fine. Nobody tells it when to go home.
  A first sheep practises 230,400 nights with a fine of 12 biscuits.
  Three copies of it practise 288,000 more nights each, with other fines:
    the blue sheep, with a high fine: 30 biscuits
    the orange sheep, with a medium fine: 9 biscuits
    the green sheep, with a low fine: 5 biscuits

The test: 3,000 new nights for each sheep
                                    fine  back after    caught in    biscuits
                                           (average)   100 nights   per night
  First sheep, before the practice    12  stays away        100.0       -4.54
  First sheep, after the practice     12       4.9 s          8.7        2.06
  The blue sheep                      30       4.0 s          3.5        1.14
  The orange sheep                     9       5.4 s         10.2        2.60
  The green sheep                      5       6.8 s         25.4        3.51

One night: you look after 11 seconds
  . on its cushion    - on the way    # at the party    (5 signs are 1 second)

                    0 s                      5 s                      10 s   back after
  The blue sheep    ----###########----....................................  4.0 s
  The orange sheep  ----################----...............................  5.0 s
  The green sheep   ----#######################----........................  6.4 s

What follows
  Nobody tells the sheep the time. From biscuits and fines alone they learned when to go
  home. The smaller the fine, the longer a sheep stays, and the more often it is caught.
```

A sheep with a perfect clock, back at the best second every night, would earn hardly more: 2.64 instead of 2.60 biscuits with a fine of 9, and 3.59 instead of 3.51 with a fine of 5.

## The page

The program ends by writing `SheepWithoutAClock.html`, a page that works in any browser without a network connection. You close your eyes, count to ten in your head and press again. Then the page shows what the orange sheep did meanwhile and how it feels the time.
In the next night the blue and the green sheep come, too: who comes home last? The trained networks live a new night in the browser every time.

![The page: three sheep at their party, seen from the bed](SheepWithoutAClock.png)

`sheepview.js` and `sheepview.css` make the page, with the parts that all pages of the examples [share](../shared). After a change to one of them, run `fpcres -of res -o sheepview.res sheepview.rc` and build with `fpc -B` or `lazbuild -B`.

## Run

```bash
SheepWithoutAClock [SEED]
```

Less than a minute on one CPU core. Floating-point rounding differs between compilers and CPUs and can change the last digits.

See also [DogWithoutAClock](../DogWithoutAClock), where a smell is the clock, and [EvolvedRaceCars](../EvolvedRaceCars), evolution with `TEvolutionary`.

Reference: Bartholomew, Meck and Cirulli, [*Analysis of genetic and non-genetic factors influencing timing and time perception*](https://pmc.ncbi.nlm.nih.gov/articles/PMC4671567/), PLoS ONE, 2015.
