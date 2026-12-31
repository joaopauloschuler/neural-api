# Why bet on a losing card?

![A robot behind a card table has bet with the 1, the worst card, and the other player has given up the 2](SelfPlayBluffing.png)

If you bet only on good cards, the others notice and give up when you bet: your good cards win nothing extra. If you bet on every
card, they pay, and you lose. How often should you bluff, that is, bet on a bad card?

Here a robot finds its own answer. A small neural network decides for it. It plays 5,000,000 hands against itself and is told only
how many candies it won or lost. In the end it bets with the worst card in about one hand in three, which is the best possible
rate. Nobody told it to bluff.

## How it works

- **The game**: cards 1, 2 and 3; the higher card wins. Each of the two players puts in one candy and gets one card. One player may
  bet one more candy. Then the other one pays one candy, too, or gives up and loses the first one. This is Kuhn poker after its first
  player has checked.
- **The best play**: bet on the 1 in one hand in three, never on the 2, always on the 3, and pay with the 2 in one hand in three. Whoever bluffs
  more often is caught, because the others always pay with the 2. Whoever bluffs less often wins nothing extra with the 3, because the others
  always give up the 2.
- **The network**: the card and the seat in, two layers of 32 ReLU units, the choice out; 1,248 weights.
- **The training**: policy gradient with an average result for each situation, and Adam. Plain self-play runs in circles around the best
  play, so a second pull draws the network towards its own slowly moving average self. That pull knows nothing about the game.
- **The second robot** starts with the same weights and gets the same cards, but its opponent always pays. A bluff can never win there.

```
  In how many of 100 hands with this card does the robot bet or pay?

      after     bets on   bets on   bets on     pays     a perfect player
    so many       the 1     the 2     the 3     with     would win from it
      hands     (bluff)                        the 2     in 100 hands (low is good)
          0        47        44        41       38         41.0 candies
     50,000         8        18        73       17          8.2 candies
    150,000        44         7        87       48          4.9 candies
    250,000        17         1        88       31          1.9 candies
    500,000        34         0        97       25          1.8 candies
  5,000,000        32         0       100       34          0.2 candies
  best play        33         0       100       33          0.0 candies

The test
  3,000 new hands, in which the robot may bet. The other player decides like the robot.
  The robot got the 1, the worst card, 967 times and bluffed 315 times.

  A good card:
    The robot has the 3 and bets. The other player has the 2 and gives up. The robot wins
    one candy, and would have won one without its bet, too.

  A bluff:
    The robot has the 1 and bets. The other player has the 2 and gives up. The robot wins
    one candy with the lower card.

  A second robot practised with the same cards, but its opponent always paid. In the test
  it got the 1 just as often and bluffed 0 times.

What follows
  With the worst card the robot bets in about one hand in three. Nobody told it to bluff.
  The best rate is one hand in three. Whoever bluffs more often is caught: the others
  always pay with the 2. Whoever bluffs less often wins nothing extra with the 3: the
  others always give up the 2.
  A bluff can win only against somebody who may give up. The second robot never met such a
  player, and it almost never bluffs.
```

| after 20 trainings | robot | second robot |
|---|---|---|
| bets with the 1 (best rate: 33.3 %) | 31.9 to 34.9 %, on average 33.2 % | 1 bluff in the 3,000 test hands of all 20 trainings together |
| what a perfect player would win from it in 100 hands | 0.1 to 0.6 candies | |

The program then writes `SelfPlayBluffing.html` into the current folder. The page tells the rules, shows two example hands and
why the robot bluffs as often as it does; then the visitor plays against the robot, with cards drawn by lot.

## Run

```bash
SelfPlayBluffing [SEED [UPDATES]]
```

About 3 seconds on one CPU core.

`bluffview.js` and `bluffview.css` draw the page with the parts of [examples/shared](../shared). The network can only be in
six situations, so the page holds its six outputs instead of its weights. After a change to one of the two files, run
`fpcres -of res -o bluffview.res bluffview.rc` and build with `lazbuild -B` or `fpc -B`.

[DeepQLearning](../DeepQLearning) learns a fixed best action against an unchanging world. Here the opponent learns too, and
the answer is a probability.

References: Kuhn (1950), [*A Simplified Two-Person Poker*](https://doi.org/10.1515/9781400881727-010); Perolat et al.
(2020), [*From Poincaré Recurrence to Convergence in Imperfect Information Games*](https://arxiv.org/abs/2002.08456).
