# Football fans get superstitious

Five fans watch their team on TV, each one a network of 3,336 weights. Every minute a fan sees the screen, a gray picture with 22 players, the ball and the clock, and picks one of six things: just sit, a sock on the ear, one leg, the cap backwards, hold the
cat, go to the toilet. When a goal falls, it learns one thing: whatever I did just now, more of that. The goals are thrown with dice of their own and depend on nobody. Still nearly every fan ends up with a habit, and it seems to work.

![Five fans with orange scarves on a sofa, each busy with a habit of their own, below a TV and a wheel of luck](SuperstitiousFans.png)

**The page.** `SuperstitiousFans.html` works in any browser without a network connection. Five of 40 untaught fans, drawn anew for every family, learn in the browser by the rule below. A wheel of luck lets the goals fall, about one in a match, and so can you. The fans choose every ten minutes of the match there, not every minute.

- **The network**: two convolution layers with pooling, 16 units, six outputs. The softmax is written out in `TFan.Watch`. The last layer starts with small weights, so there is no favourite at first.
- **The learning** is plain policy gradient, in one line of `TFan.Goal`: the target for `Backpropagate()` is the output plus (what was done minus how likely it was). The pay is 1 for a goal and 0 for every other minute, so only goals teach.
- **The goals**: one minute in 90, 34 matches in a season.

```
150 fans, three seasons, about 100 goals. A habit: one thing, more than 80 % of the time.

 speed   with a habit   goals until then (median)        just sit sock on the ear         one leg   cap backwards    hold the cat          toilet
  0.01         14.0 %                          80          19.0 %          14.3 %           9.5 %          38.1 %           9.5 %           9.5 %
  0.03        100.0 %                          18          16.0 %          19.3 %          16.0 %          13.3 %          14.7 %          20.7 %
  0.06        100.0 %                           5          11.3 %          12.7 %          16.0 %          15.3 %          24.0 %          20.7 %
  0.12        100.0 %                           2          11.3 %          21.3 %          14.0 %          17.3 %          22.0 %          14.0 %

Untaught networks do each thing 12 to 20 % of the time. Without goals they stay as they are.

Now one thing helps: with the cat in their arms, a goal is twice as likely. 10 seasons.

 speed   with a habit   of these: the cat
  0.01         98.7 %             98.6 %
  0.03        100.0 %             62.7 %
  0.06        100.0 %             48.0 %
  0.12        100.0 %             40.0 %

Family 37899 at its first goals: what each of them did, and how often it is done from then on

match 2, minute 13   cap backwards 83 %   one leg 52 %   sock on the ear 48 %   toilet 39 %   hold the cat 43 %
match 3, minute  3   cap backwards 99 %   one leg 100 %   sock on the ear 100 %   toilet 100 %   hold the cat 100 %
match 4, minute 19   cap backwards 99 %   one leg 100 %   sock on the ear 100 %   toilet 100 %   hold the cat 100 %
match 5, minute 74   cap backwards 99 %   one leg 100 %   sock on the ear 100 %   toilet 100 %   hold the cat 100 %
```

Slow learners find out what really helps, but they need a hundred goals. Fast learners have a habit after two goals, any habit. The same rule makes both.

Family 37,899 is no usual one. It was searched among 48,000: all five do different things at the first goal, and each of them keeps to that for good (16 families do).

The old experiment behind it: B. F. Skinner fed pigeons by the clock, and six of eight ended up repeating what they happened to be doing. J. E. R. Staddon and V. L. Simmelhag saw something else in their birds, and in people the effect is weaker: 3 of K. Ono's 20 students.

## Run

```bash
SuperstitiousFans [FAMILIES [FAMILY]]
```

About two minutes on four CPU cores. The program prints the tables above and writes the page. Rounding differs between compilers and CPUs and can change single fans.

`fansview.js` and `fansview.css` make the page, with the parts that all pages of the examples [share](../shared). After a change to one of them, run
`fpcres -of res -o fansview.res fansview.rc` and build with `lazbuild -B` or `fpc -B`.

See also [TiedElephant](../TiedElephant), a policy gradient that gives up, and [SelfPlayBluffing](../SelfPlayBluffing).

References:

- B. F. Skinner (1948), [*"Superstition" in the pigeon*](https://doi.org/10.1037/h0055873).
- J. E. R. Staddon and V. L. Simmelhag (1971), [*The "superstition" experiment*](https://doi.org/10.1037/h0030305).
- K. Ono (1987), [*Superstitious behavior in humans*](https://doi.org/10.1901/jeab.1987.47-261).
