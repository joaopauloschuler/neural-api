# Carry a burning match through the rain

A mouse has to carry a burning match to a house three metres away, through heavy rain. One drop on the flame puts it out. If the mouse runs straight on, it runs into a drop after 39 cm on average. If it waits, a drop falls on the flame after 0.6 seconds on average. So it has to dodge.

A small neural network steers the mouse. It sees where the drops of the next 0.3 seconds will fall, and pushes the mouse on, back, left or right, 50 times a second. Nobody tells it that drops are bad: its only reward is how far the flame comes. After 10,000 practice tries it brings 47 % of the flames home; a mouse that just runs brings none.

## The page

![A mouse with a burning match, steered by the network, between the drops](DodgingTheRain.png)

The program writes `DodgingTheRain.html` into the current folder. First the mouse just runs, then it waits, then the network steers it, and then the visitor. The page runs the network and the rain in the browser, ten times slower than real. It chooses the first rain so that only the network gets home in it; all later rains are random, and the network often fails in them. It is easier for the visitor than for the network: only half as many drops, none on the flame in the first quarter of a second, and twenty times slower than real.

`rainview.js` and `rainview.css` draw the page with the parts of [examples/shared](../shared); `rainview.js` also repeats the rain and the motion of the program. After a change to one of them, run `fpcres -of res -o rainview.res rainview.rc` and build with `lazbuild -B` or `fpc -B`.

## The test

```
Carry a burning match through the rain

The problem
  A mouse has to carry a burning match to a house three metres away, through heavy rain.
  One drop on the flame puts it out. If the mouse runs straight on, it soon runs into a
  drop. If it waits, a drop soon falls on the flame. So it has to dodge.

Who steers the mouse?
  A small neural network learns it. 50 times a second it sees where the drops of the next
  0.3 seconds will fall, and it pushes the mouse on, back, left or right. Nobody tells it
  that drops are bad: its only reward is how far the flame comes.

The practice: 10,000 tries (a minute or two)
  Now and then the program tests the network in new rain, with 500 tries.

      practice     flames that     how far a flame comes
  tries so far        get home     (the house is 3 m away)
             0           0.0 %       0.01 m on average
         2,000           0.8 %       0.48 m on average
         4,000          15.4 %       1.38 m on average
         6,000          29.8 %       1.84 m on average
         8,000          47.8 %       2.11 m on average
        10,000          47.0 %       2.02 m on average

The test: 500 tries for each
                                  flames that   how far a    how long a
                                     get home   flame comes  flame burns
  The mouse just runs                   0.0 %       0.39 m        0.5 s
  The mouse waits at the start          0.0 %       0.00 m        0.6 s
  The network steers the mouse         47.0 %       2.02 m        2.3 s
  Distances and times are averages. A time ends when the flame goes out or is home.

What follows
  The network brings 47.0 % of the flames home, the mouse that just runs 0.0 %. It learned
  this only from how far its flames came; nobody told it what a drop does.
  It still fails often: 53.0 % of its flames go out on the way.

See it, and carry the match yourself.
Open this page in a browser: DodgingTheRain.html
```

Another run of the training reached 72 %. With ten times as many practice tries the network brings 86 % of the flames home. A program written by hand, which knows the exact place of every drop, reaches 91 %: the network is not needed here, but nobody has told it what a drop does.

## How it works

- **The rain**: sizes and number of the drops after Marshall and Palmer (1948), speeds after Atlas, Srivastava and Sekhon (1973), 1 to 6 mm wide, falling straight down: 8,835 for a square metre and a second. The mouse runs at 1 m/s at most.
- **The network** (`TNNetFullConnect`, tanh, and `TNNetFullConnectLinear`, 3,014 weights): 248 numbers in, 12 units, two pushes out. The input is a picture of what is coming: five moments of the next 0.3 seconds, for each of them 7 x 7 places around the
  point at which the flame will be if the mouse just goes on as it does. The further ahead, the bigger the places.
- **The learning** is a clipped policy gradient (PPO). In practice each push differs a little from the one that the network chose. A second network, the critic, learns how many metres are still to come from a moment like this one. What brings the flame further than that, the first network does more often; if it
  has already changed the probability of a push by more than 20 %, the moment is left out. The reward is nothing but the metres before the flame goes out.
- **How it is done with neural-api**: a policy has no desired output, so the gradient goes in directly, with `TNNet.BackpropagateFromOutputError`. `SetBatchUpdate(true)` gathers the changes of some hundred moments, and `CalcAdamDelta` and `UpdateWeightsAdam` make one step of them.

The network sees every drop without error; splashes, wind and the drizzle under 1 mm are left out.

## Run it

```
lazbuild DodgingTheRain.lpi
../../bin/x86_64-linux/bin/DodgingTheRain 1
```

The number is a random seed. A minute and a half on one core, no data needed.

Floating-point rounding differs between compilers and CPUs and can change the numbers a little.

The same experiment with more tries moves the mouse in the film *One match. A thousand raindrops.*
