# How does your dog know when you come home?

Your dog wants to meet you at the door, but he has no clock. If he waits there all day, he gets no sleep. If he sleeps on, he misses you.

A small network plays the dog. It gets four numbers: your smell, coffee, the neighbour's soup and the daylight. It gets points for being at the door when you come, and loses points for waiting there. By itself it finds
out that one of the four works as a clock: your smell, which fades while you are away. On a normal day the dog goes to the door about an hour before you come. Two unusual days show what he has learned:

- **Your T-shirt lies on the sofa from noon on**: your smell is strong again, so to him it is much too early, and he misses you.
- **You stay away for days**: your smell is weaker than ever. To him that means that you come soon, and he waits at the door all the time. In his 1,000 days of practice so little smell never occurred;
  the network carries on what it has learned.

```
How does your dog know when you come home?

The problem
  Your dog wants to meet you at the door, but he has no clock. If he waits there all day,
  he gets no sleep. If he sleeps on, he misses you.

Who plays the dog?
  A small neural network. Every five minutes it chooses the sofa or the door. It gets four
  numbers: your smell, coffee, the neighbour's soup and the daylight. You leave at 8:00
  and come back at about 17:00, sometimes up to three hours later.

The practice: 1,000 days (less than a minute)
  He gets 10 points if he is at the door when you come, and loses 0.4 for every five
  minutes there. Nobody tells him which of the four numbers matters.
  Days done: 100 200 300 400 500 600 700 800 900 1000

The test: 1,000 new days for each line
                                       at the door      hours at the door
                                     when you come                per day
                                   (100 % is best)    (fewer: more sleep)
  A normal day                              99.8 %                    1.0
  Your T-shirt on the sofa at noon           0.9 %                    0.0
  Blinds down, no daylight                 100.0 %                    1.4
  The T-shirt makes your smell strong again: to him it is much too early.
  He does not need the daylight.

Two of his days, hour by hour
  Stars: your smell. 20 stars are about as much as when you left. You come at 17:00.

         A normal day                    Your T-shirt on the sofa at noon
   time  your smell            he is at  your smell            he is at
   8:00  ********************  sofa      ********************* sofa
   9:00  ****************      sofa      ****************      sofa
  10:00  ************          sofa      *************         sofa
  11:00  *********             sofa      *********             sofa
  12:00  *******               sofa      *******************   sofa
  13:00  ******                sofa      ***************       sofa
  14:00  ****                  sofa      ************          sofa
  15:00  ****                  sofa      **********            sofa
  16:00  ***                   sofa      *******               sofa
  16:30  **                    DOOR      ******                sofa
  17:00  **                    DOOR      ******                sofa

You stay away for four days
  The part of each day, all 24 hours, that he spends at the door:
  day 1: 65 %   day 2: 100 %   day 3: 100 %   day 4: 100 %
  Little smell means to him that you come soon. Now there is almost none, so he keeps
  waiting.
  In his practice you were always back by 20:00.

Is it really your smell?
  A second dog practises in the same way, but he cannot smell you.
  Days done: 100 200 300 400 500 600 700 800 900 1000
                                       at the door      hours at the door
                                     when you come                per day
                                   (100 % is best)    (fewer: more sleep)
  A normal day                              42.8 %                    0.6
  Blinds down, no daylight                 100.0 %                    7.2
  Without your smell he misses you on most normal days.
  With the blinds down he is there, but he waits at the door for most of the day.

What follows
  Your dog has no clock, but he found one: your smell, which fades while you are away.
  Change the smell, and you change his time.
```

"To the door when less than 12 % of your smell are left" does the same in one line. The network's part is to find out, from the points alone, which of the four numbers to look at and where the line is.

Nobody knows whether real dogs do it like this. It is an idea of the dog researcher Alexandra Horowitz, and there is no scientific test of it, only an informal one on television, with worn T-shirts and one dog.

## The page

![The dog asleep on the sofa beside your T-shirt, while your smell fills the flat again](DogWithoutAClock.png)

The program writes `DogWithoutAClock.html` into the current folder, a page that works in any browser without a network connection. It shows a normal day, then the same day with your T-shirt on the sofa and with the blinds down.
Then you decide: come home at any time, throw in your T-shirt, let the blinds down or stay away for days. The page runs the network in the browser, with days made by the rules of the program.

`dogview.js` and `dogview.css` make the page, with the parts that all pages of the examples [share](../shared). After a change to one of them, run `fpcres -of res -o dogview.res dogview.rc` and build with `lazbuild -B` or `fpc -B`.

## The parts

- **The days**: you leave at 8:00 and are back at about 17:00, on 15 % of the days up to three hours later. The neighbour cooks every second day, and the daylight depends on season and weather. Every five minutes the dog chooses the sofa or the door.
- **The points**: 10 if he is at the door when you come; five minutes at the door cost 0.4. His choice does not change when you come, so the value of a place is the points of the moment. No discount, no target network.
- **The network** (`TNNetFullConnect`, tanh, and `TNNetFullConnectLinear`): 4 numbers in, 24 units, 2 values out.
- **The learning**: 1,000 days, first at random, then more and more by his own choice. After every ten days 200 steps of Adam on the squared error of the place he has chosen, from the last 220 days.
- **The settings** (how fast the smells fade, how punctual you are, what waiting costs) were chosen after some trials, so that it works well.
- **The second dog** cannot smell you. He shows that the first one really uses your smell.

## Run

```bash
DogWithoutAClock [SEED]
```

About a minute on one CPU core. Floating-point rounding differs between compilers and CPUs and can change the last digits.

See also [DeepQLearning](../DeepQLearning), where choices do change what comes next.

Reference: [*Can dogs smell time? Just ask Donut the dog*](https://www.npr.org/sections/goatsandsoda/2022/12/22/1139781319/can-dogs-smell-time-just-ask-donut-the-dog), NPR, 2022.
