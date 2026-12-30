# How does he know when you come home?

A dog sits down at the door shortly before she comes, every day. He has no clock and no memory of the hours before. A small network, paid only when she comes and he is at the door, finds out that one of the things he smells is a clock: her own
smell, which fades all day. Two days show what he has learned:

- **Her T-shirt on the sofa at noon**: the smell is strong again, and he sleeps through her homecoming.
- **She is away for days**: the smell is weaker than ever. To him that means "any moment now", and he waits at the door all the time. In his thousand days so little smell never occurred;
  the network carries on what it has learned.

The parts:

- **The world**: she leaves at 8:00 and is back at about 17:00, on 15 % of the days up to three hours later. He gets four numbers: her smell, coffee from breakfast, soup that the neighbour cooks every second day, and the light in the window
  (by season and weather). Every five minutes he chooses the sofa or the door.
- **The pay**: 10 if he is at the door when she comes; five minutes at the door cost 0.4. His choice does not change when she comes, so the value of a place is the pay of the moment. No discount, no target network.
- **The network** (`TNNetFullConnect`, tanh, and `TNNetFullConnectLinear`): 4 numbers in, 24 units, 2 values out.
- **The learning**: 1,000 days, first at random, then as he likes. After every ten days 200 steps of Adam on the squared error of the place he has chosen, from the last 220 days.
- **The settings** (how fast the smells fade, how punctual she is, what waiting costs) were chosen after some trials, so that it works well.
- **The control** is a dog that never had a nose for her. It makes do with the light, is right on less than half of the days, and with the blinds down it stands at the door for seven hours.

```
He smells her                        at the door   hours there
a normal day                              99.8 %           1.0
blinds down                              100.0 %           1.4
her T-shirt on the sofa at noon            0.9 %           0.0
She is away. At the door on day 1, 2, 3, 4:    65 %  100 %  100 %  100 %

A day (stars: her smell; what the door is worth to him; where he is)
 8:00  ********************   door -0.43  sofa
10:00  ************           door -0.68  sofa
12:00  *******                door -0.67  sofa
14:00  ****                   door -0.81  sofa
15:00  ****                   door -0.63  sofa
16:00  ***                    door -0.13  sofa
16:30  **                     door  0.12  DOOR
17:00  **                     door  0.31  DOOR

He never could smell her            when she comes         a day
a normal day                              42.8 %           0.6
blinds down                              100.0 %           7.2
```

(Shortened; the program prints every half hour, and the day with the T-shirt.)

"To the door when less than 12 % of her smell are left" does the same in one line. The network's part is to find out, from the pay alone, which of the four numbers to look at and where the line is.

Nobody knows whether real dogs do it like this. It is an idea of the dog researcher Alexandra Horowitz, and there is no scientific test of it, only an informal one on television, with worn T-shirts and one dog.

## The page

![A dog asleep on the sofa beside a T-shirt, with pink wisps of smell in the whole flat](DogWithoutAClock.png)

The program then writes `DogWithoutAClock.html` into the current folder, a page that works in any browser without a network connection. You are the human: you can come home at any time, throw your T-shirt on the sofa or stay away for days, and see the
smell in the flat and what the dog makes of it. The page runs his network in the browser, with days made by the rules of the program.

`dogview.js` and `dogview.css` make the page, with the parts that all pages of the examples [share](../shared). After a change to one of them, run `fpcres -of res -o dogview.res dogview.rc` and build with `lazbuild -B` or `fpc -B`.

## Run

```bash
DogWithoutAClock [SEED]
```

Less than a minute on one CPU core. Floating-point rounding differs between compilers and CPUs and can change the last digits.

See also [DeepQLearning](../DeepQLearning), where choices do change what comes next.

Reference: [*Can dogs smell time? Just ask Donut the dog*](https://www.npr.org/sections/goatsandsoda/2022/12/22/1139781319/can-dogs-smell-time-just-ask-donut-the-dog), NPR, 2022.
