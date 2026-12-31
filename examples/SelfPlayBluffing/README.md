# Why bet on a losing card?

![A robot behind a card table has bet with the 1, the worst card, and the other player has given up the 2](SelfPlayBluffing.png)

If you bet only on good cards, the others notice and give up: nobody pays your bet, and it wins you nothing extra. If you bet on
every card, they pay, and you lose. How often should you bluff, that is, bet on a bad card?

Here a robot finds its own answer. A small neural network decides for it. It plays 5,000,000 hands against itself and is told only
how many candies it won or lost. In the end it bets with the worst card in about one hand in three, which is the best possible
rate. Nobody told it to bluff.

## How it works

- **The game**: there are three cards: 1, 2 and 3. Each of the two players puts in one candy and gets one card, which only he sees. One
  player may bet one more candy. Then the other one pays one more, too, or gives up and loses the first one. If nobody gives up, the
  higher card takes all candies. This is Kuhn poker after its first player has checked.
- **The best play**: bet on the 1 in one hand in three, never on the 2, always on the 3, and pay with the 2 in one hand in three. The
  robot ends at 0 of 100 hands for betting on the 2 and at 34 for paying with it.
- **The network**: the card and the seat in, two layers of 32 ReLU units, the choice out; 1,248 weights.
- **The training**: policy gradient with an average result for each situation, and Adam. Plain self-play runs in circles around the best
  play, so a second pull draws the network towards its own slowly moving average self. That pull knows nothing about the game.
- **The second robot** starts with the same weights and gets the same cards, but its opponent always pays. A bluff can never win there.

```
  In how many of 100 hands with the 1, and with the 3, does the robot bet? And how many
  candies would a perfect player, who knows its habits but not its card, win from it in
  100 hands? Fewer candies: the robot plays better.

      hands   bets on the 1   bets on the 3     the perfect
     played       (a bluff)                     player wins
          0              47              41     41.0 candies
     50,000               8              73      8.2 candies
    150,000              44              87      4.9 candies
    500,000              34              97      1.8 candies
  5,000,000              32             100      0.2 candies
  best play              33             100      0.0 candies

Why one hand in three?
  With the worst card, the best rate is one bluff in three hands. If you bluff more often,
  the others pay whenever they have the 2, and catch you. If you bluff less often, they
  always give up the 2, and your 3 wins nothing extra. At one in three, paying and giving
  up are equally good for them.

The test
  3,000 new hands, in which the robot may bet. The other player decides like the robot.
  The robot got the 1, the worst card, 967 times and bluffed 315 times.

  A good card:
    The robot has the 3 and bets. The other player has the 2 and gives up. The robot wins
    one candy, as it would have without its bet.

  A bluff:
    The robot has the 1 and bets. The other player has the 2 and gives up. The robot wins
    one candy with the lower card.

  A second robot practised with the same cards, but its opponent always paid. In the test
  it got the 1 just as often and bluffed 0 times.

What follows
  With the worst card the robot bets in about one hand in three. Nobody told it to bluff.
  The second robot, whose opponent never gave up, almost never bluffs.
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
