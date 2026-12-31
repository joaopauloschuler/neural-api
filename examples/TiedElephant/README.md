# Will the elephant find out that it is free?

A calf is tied to a peg and wants to get to the pond. But the rope holds, and pulling only hurts, so it is right to give up. Then, one day, the rope is cut, before its eyes. Three pulls on one day would now take it to the pond.

The longer an elephant was tied, the less it pulls, and only pulling can show that it is free. After 300 days on the rope none of ten elephants went to the pond in 1,000 days. After two or three days on which they were led there, they went by themselves.

![A grown elephant dozes beside a peg with a cut rope and a red bird; the page says: it is free, but it stays](TiedElephant.png)

**The page.** `TiedElephant.html` works in any browser without a network connection. You decide what the red bird does. First it cuts the rope in the first days, then after 300 days, and it can lead the elephant to the pond. Then you choose the day yourself, and at the end stands the test below.
The page raises elephants from the newborn networks of the program and trains them in the browser by the same rules. If you wait for 1,000 days, the red bird leads the elephant every second day, as in the program.

- **The elephant** is a small neural network. It sees a picture of 16 x 10 pixels with its foot, the rope and the peg. At 20 moments of every day it pulls, eats, looks around or dozes. After the cut every pull is a step, and the third step of a day reaches the pond.
- **The learning** is REINFORCE with a baseline for every moment of the day, plain gradient steps, after every day of its life: a pull costs 1 point, the pond brings 20. The actions are always drawn from the network's own probabilities. It never stops trying altogether, but the chance that it pulls falls with useless pulls.
- **The help**: an elephant that is still there after 1,000 days is led to the pond for one day, and learns from it. Then it has a day alone. This is repeated until it goes by itself.

```
Will the elephant find out that it is free?

The problem
  A calf is tied to a peg and wants to get to the pond. But the rope holds, and pulling
  only hurts, so it is right to give up. Then, one day, the rope is cut.

The practice (some seconds)
  A small neural network decides what the elephant does. At 20 moments of every day it
  pulls, eats, looks around or dozes. It sees only the peg, the rope and its foot.
  It learns after every day: a pull costs 1 point, reaching the pond brings 20. While the
  rope holds, it can only lose points.
  The number of calves is 10. The same calves grow up 5 times: never tied, or tied for 10,
  30, 100 or 300 days.

The test: the rope is cut
  The elephant sees that the rope is cut. Now 3 pulls on one day take it to the pond. How
  many of the 10 go there by themselves?

    days on    chance that it pulls,     went to the pond
    the rope   at each moment            by themselves
               before      after         within     within
               the cut     the cut       7 days     1000 days
        0      23.90 %     23.76 %         10         10
       10       8.59 %     10.43 %          8          9
       30       3.78 %      5.54 %          5          7
      100       1.24 %      2.17 %          0          2
      300       0.43 %      0.92 %          0          0

  Pulling works now: 10 of 10 that were never tied were at the pond within 7 days.

Help for the elephants that stayed
  Each elephant that stayed for 1000 days is led to the pond on one day and learns from
  it. Then it has a day alone, and so on, until it goes by itself. On how many days was it
  led? One number for each elephant:

    tied for 10 days:    2
    tied for 30 days:    2 3 2
    tied for 100 days:   2 2 2 3 2 3 1 2
    tied for 300 days:   3 3 2 3 3 2 3 2 3 2

  After at most 3 such days each of them went by itself.

What follows
  The longer they were tied, the fewer found out that they were free: 10 of 10 went there
  when they were never tied, 0 of 10 after 300 days on the rope. Who hardly pulls any more
  hardly finds out that pulling would now help.

On the page you decide when the rope is cut.
```

The elephants see the cut rope, and after 300 days that raises the chance that they pull to twice its value. It is not enough.

An elephant that learns more slowly also gives up more slowly: with `TiedElephant 10 0.0003`, 9 of the 10 elephants tied for 300 days go within 1,000 days, and it takes more days on the rope to hold them. If one step were enough, all would go.

## Run

```bash
TiedElephant [ELEPHANTS [LEARNING_RATE]]
```

About 10 seconds on one CPU core. The program prints the text above and writes the page.

`elephantview.js` and `elephantview.css` make the page, with the parts that all pages of the examples [share](../shared). After a change to one of them, run
`fpcres -of res -o elephantview.res elephantview.rc` and build with `lazbuild -B` or `fpc -B`.

Reference: Williams (1992), [*Simple statistical gradient-following algorithms for connectionist reinforcement learning*](https://doi.org/10.1007/BF00992696).
