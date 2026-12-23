# Self-play learns to bluff

A network of 1,248 weights plays a three-card poker game against itself. Its only reward is the candies it wins or loses,
yet it learns to bet now and then with the worst card, at the rate that game theory calls for.

**The game.** Cards 1, 2 and 3; higher wins. Each side puts in one candy and gets a card. The first side bets one more
candy or doesn't; after a bet the other side pays one candy to see the cards, or folds. This is Kuhn poker after its first
player has checked. The only unbeatable rates are: bluff with the 1 in 1/3 of the hands, pay with the 2 in 1/3.

**The learning.** Policy gradient with a baseline per situation and Adam, 5,000,000 hands. Plain self-play runs in circles
around the balance point, so a second pull draws the network towards its own slowly moving average self. That pull knows
nothing about the game.

**The twin** starts with the same weights and gets the same deals, but its opponent always pays.

| after training, seeds 1 to 20 | network | twin |
|---|---|---|
| bets with the 1 (theory for the network: 33.3 %) | 31.9 to 34.9 %, mean 33.2 % | 1 bluff in the 3,000 test hands of all 20 seeds together |
| exploitability (candies per hand that perfect opponents gain; 0 is unbeatable) | 0.0013 to 0.0115 | |

## Run

```bash
SelfPlayBluffing [SEED [UPDATES]]
```

About 3 seconds on one CPU core. It prints how often the network bets and pays with each card while it learns. Some lines
of seed 1:

```
    hands   bet: 1      2      3   pay: 1      2      3   exploit.  twin bet: 1
        0     46.5   43.6   40.9     45.4   38.4   36.3    0.8202        46.5
    50000      8.1   18.1   73.2      3.3   17.2   93.7    0.1632         1.9
   150000     43.6    7.5   87.2      3.5   48.0   99.5    0.0981         0.4
  5000000     32.0    0.0  100.0      0.0   34.4  100.0    0.0039         0.0
```

[DeepQLearning](../DeepQLearning) learns a fixed best action against an unchanging world. Here the opponent learns too, and
the answer is a probability.

A YouTube Short was made from this experiment:
[nobody-taught-it-to-bluff](https://github.com/bpsa2/video-projects/tree/main/nobody-taught-it-to-bluff).

References: Kuhn (1950), [*A Simplified Two-Person Poker*](https://doi.org/10.1515/9781400881727-010); Perolat et al.
(2020), [*From Poincaré Recurrence to Convergence in Imperfect Information Games*](https://arxiv.org/abs/2002.08456).
