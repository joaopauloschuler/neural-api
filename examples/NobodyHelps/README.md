# The more friends, the less help, until he points at one

One lies on his back, and N friends stand round him. Each decides once, all at the same moment: go or stay. If anybody goes, he is up, and everybody gains 1; whoever went has
paid 0.7. All of them are copies of one network of 81 weights, which learns from nothing but its own gains and losses. The result is the *volunteer's dilemma*: with one friend he
always gets help, with two half of the time, with ten one time in three.

In half of the rings he points at one of them. This changes no price and no gain, and nothing says what it means. Still that one goes, every time.

- **The network** sees three numbers: how many stand here, whether he points at anybody, whether he points at me. Then 16 tanh units and the log-odds of going. Everybody in 100 rings is one
  point of a row and the layers are 1x1 convolutions, so one `Compute()` decides for all.
- **The learning** is a policy gradient with a baseline for each situation. It goes into the network as a target: `Backpropagate()` gets the output plus the wanted change.
- **Theory**: when all think alike, the chance that nobody goes is price^(N / (N - 1)).

```
Practice in rings of 1 to 10 friends
friends   nobody goes   theory      he points: that one goes, seed by seed
      1         0.1 %    0.0 %     100.0 %  100.0 %  100.0 %  100.0 %
      2        49.0 %   49.0 %     100.0 %  100.0 %  100.0 %  100.0 %
      3        59.6 %   58.6 %     100.0 %  100.0 %  100.0 %  100.0 %
      5        64.9 %   64.0 %     100.0 %  100.0 %  100.0 %  100.0 %
     10        68.6 %   67.3 %     100.0 %  100.0 %  100.0 %  100.0 %

The same, but never alone: 2 to 10 friends
friends   nobody goes   theory      he points: that one goes, seed by seed
      2        49.5 %   49.0 %       0.0 %    0.0 %    0.0 %  100.0 %
      3        59.4 %   58.6 %       0.0 %    0.0 %    0.0 %  100.0 %
      5        64.8 %   64.0 %       0.0 %    0.0 %    0.0 %  100.0 %
     10        68.6 %   67.3 %       0.0 %    0.0 %    0.0 %  100.0 %
```

The second table shows where the meaning comes from. Without rings with a single friend, the networks of 10 of 20 seeds settle on the opposite: the one he points at stays. With two friends
that works as well, because the other one goes. With more friends the others are left to guess who goes: although he points, nobody goes in 49, 62 and 69 % of the rings with 3, 5 and 10 friends. A ring with
a single friend decides it: there the foot always points at the one who has to go.

## The page

![A tortoise lies on its back among ten friends. Nobody comes, and two of them have an excuse.](NobodyHelps.png)

The program then writes `NobodyHelps.html` into the current folder. The visitor is the tortoise on its back: he calls for help or points at a friend, and the first trained network decides in the
browser who comes. The bars beside it are the test of this one network; the table above shows the average of all seeds.

`tortoiseview.js` and `tortoiseview.css` draw the page with the parts of [examples/shared](../shared); `tortoiseview.js` also repeats `Look`, `Chance` and one ring of `Test`. After a change to
one of them, run `fpcres -of res -o tortoiseview.res tortoiseview.rc` and build with `lazbuild -B` or `fpc -B`.

## Run

```bash
NobodyHelps [SEEDS [STEPS]]
```

About a minute on 4 CPU cores with 4 seeds.

See also [ConventionsBySelfPlay](../ConventionsBySelfPlay), where whole towns settle on a side of the road, and [SelfPlayBluffing](../SelfPlayBluffing), where the answer is a probability as well.

Reference: Diekmann (1985), [*Volunteer's Dilemma*](https://doi.org/10.1177/0022002785029004003).
