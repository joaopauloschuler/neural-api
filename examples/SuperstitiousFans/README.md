# Did the lucky sock help? How football fans get superstitious

Your team scores while you have a sock on your ear. Should you put it on again? If the sock helped, yes. If it was luck, you will sit there with a sock on your ear for nothing. One goal cannot tell you which.

Football fans watch TV and always do one of six things: just sit, have a sock on the ear, stand on one leg, wear the cap backwards, hold the cat, or sit on the toilet. After a goal, they do more of what they were just doing. The goals fall by chance, and still a fan can end up doing one thing nearly all the time: who does it more often is more often doing it at the next goal, and then learns it again.

![Five fans with orange scarves cheer on a sofa, each with a sign for what they were just doing, below a TV and a wheel of luck](SuperstitiousFans.png)

**The page.** `SuperstitiousFans.html` works in any browser without a network connection. Five new fans learn in the browser by the rule below. First a wheel of luck gives the goals. Then you give them, only while Mia has the sock on her ear, so that the sock really brings goals. At the end stands the test with many fans, and you can choose how fast yours learn. On the page the fans choose every ten minutes of the match, not every minute.

- **The network** of each fan has 3,336 weights and sees the screen, a gray picture with 22 players, the ball and the clock: two convolution layers with pooling, 16 units, six outputs. The softmax is written out in `TFan.Watch`. The last layer starts with small weights, so there is no favourite at first.
- **The learning** is plain policy gradient, in one line of `TFan.Goal`: the target for `Backpropagate()` is the output plus (what was done minus how likely it was). The pay is 1 for a goal and 0 for every other minute, so only goals teach.
- **The goals**: one minute in 90, 34 matches in a season.

```
Did the lucky sock help? How football fans get superstitious

The problem
  Your team scores while you have a sock on your ear. Should you put it on again? If the
  sock helped, yes. If it was luck, you will sit there with a sock on your ear for
  nothing. One goal cannot tell you which.

The practice (some minutes)
  Football fans watch TV and always do one of six things: just sit, have a sock on the
  ear, stand on one leg, wear the cap backwards, hold the cat, or sit on the toilet.
  A small neural network decides for each fan. It sees only the TV and learns only from
  goals: after a goal, all fans do more of what they were just doing.
  A habit is one thing that a fan does more than 80 % of the time.

How a habit begins: five fans who learn fast
  Nothing they do helps: the goals fall by pure luck. What was each fan doing at the goal,
  and how much of the time does the fan do it after learning from this goal?

    goal   fan 1          fan 2          fan 3          fan 4          fan 5
       1   cap      83 %   one leg  52 %   sock     48 %   toilet   39 %   cat      43 %
       2   cap      99 %   one leg 100 %   sock    100 %   toilet  100 %   cat     100 %
       3   cap      99 %   one leg 100 %   sock    100 %   toilet  100 %   cat     100 %
       4   cap      99 %   one leg 100 %   sock    100 %   toilet  100 %   cat     100 %

  All five kept to what they did at the first goal. The reason: who does one thing more
  often is more often doing it at the next goal, and then learns it again.
  (We picked these five because each of them begins with another thing.)

The first test: goals by pure luck
  150 fans for each line, about 100 goals each. Nothing helps, so every habit is a
  superstition.

    learners    learning rate   fans with a habit   typically after
    very slow            0.01                14 %          80 goals
    slow                 0.03               100 %          18 goals
    quick                0.06               100 %           5 goals
    fast                 0.12               100 %           2 goals

  Before their first goal, these fans did each of the six things 12 to 20 % of the time.
  The habits of the fast learners: just sit 11 %, sock on the ear 21 %, one leg 14 %, cap
  backwards 17 %, hold the cat 22 %, toilet 14 %.

The second test: the cat really helps
  Now a goal is twice as likely while a fan holds the cat. Do the fans find that out? 75
  fans for each line, 10 seasons. In the last column 100 % is best; with blind guessing it
  would be 17 %.

    learners    learning rate   fans with a habit   the habit is the cat
    very slow            0.01                99 %                   99 %
    slow                 0.03               100 %                   63 %
    quick                0.06               100 %                   48 %
    fast                 0.12               100 %                   40 %

What follows
  Repeating what worked repeats pure luck, too.
  Fast learners typically have a habit after 2 lucky goals; when the cat helps, 40 % of
  their habits are the cat. Very slow learners need more goals, but 99 % of their habits
  are the cat.
```

Very slow learners find what really helps: after ten seasons 99 % of their habits were the cat. Fast learners have a habit after two goals, and when the cat helped, 40 % of their habits were the cat. The same rule makes both.

The old experiment behind it: B. F. Skinner fed pigeons by the clock, and six of eight ended up repeating what they happened to be doing. J. E. R. Staddon and V. L. Simmelhag saw something else in their birds, and in people the effect is weaker: 3 of K. Ono's 20 students.

## Run

```bash
SuperstitiousFans [FAMILIES [FAMILY]]
```

FAMILIES is the number of groups of five fans in the first test (30). FAMILY is the seed of the five fans at their first goals; 37899 was searched for, because each of those five gets another habit.

About two minutes on four CPU cores. The program prints the text above and writes the page. Rounding differs between compilers and CPUs and can change single fans.

`fansview.js` and `fansview.css` make the page, with the parts that all pages of the examples [share](../shared). After a change to one of them, run
`fpcres -of res -o fansview.res fansview.rc` and build with `lazbuild -B` or `fpc -B`.

See also [TiedElephant](../TiedElephant), a policy gradient that gives up, and [SelfPlayBluffing](../SelfPlayBluffing).

References:

- B. F. Skinner (1948), [*"Superstition" in the pigeon*](https://doi.org/10.1037/h0055873).
- J. E. R. Staddon and V. L. Simmelhag (1971), [*The "superstition" experiment*](https://doi.org/10.1037/h0030305).
- K. Ono (1987), [*Superstitious behavior in humans*](https://doi.org/10.1901/jeab.1987.47-261).
