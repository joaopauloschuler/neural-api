# "Pizza?" "No."

"I don't care where we eat." But he says no to every offer. Two small networks, trained one after the other:

- **He** hears eight offers, one after the other, and says yes or no. A no is final. He knows only the number of the offer and its rank among those he has heard so far. The best place of the evening pays him 1, the second best a half, no dinner nothing, and any other place costs him 0.1: then he would rather have toast at home. The places come in random order.
- **She** chooses what to offer next. She is paid 1 when he takes the pizza, and every offer costs her 0.05, because she is hungry. She learns against him when he is grown up. How much he likes each of the eight places is chosen by hand (`LIKES`), and it changes a little from evening to evening (`Mood`), so the pizza is not always the best.
- **Both networks**: 24 tanh units and a softmax over what can be done. He has 16 inputs (which offer, which rank) and two outputs; she has 8 inputs (what has been offered) and 8 outputs, and what has been offered cannot be chosen again.
- **How they learn**: a clipped policy gradient (PPO) with a second network that learns how much pay is still to come.
- **How it is done with neural-api**: `TNNetFullConnect` and `TNNetFullConnectLinear`; a policy has no desired output, so the gradient goes in directly with `BackpropagateFromOutputError`. `SetBatchUpdate(true)` gathers it, `CalcAdamDelta` and `UpdateWeightsAdam` make one step.

```
he, after 300000 evenings in random order
  offer 1, the best so far: no  (yes with a chance of   0.0 %)
  offer 2, the best so far: no  (yes with a chance of   0.0 %)
  offer 3, the best so far: no  (yes with a chance of   2.3 %)
  offer 4, the best so far: yes (yes with a chance of 100.0 %)
  offer 5, the best so far: yes (yes with a chance of 100.0 %)
  offer 6, the best so far: yes (yes with a chance of 100.0 %)
  offer 7, the best so far: yes (yes with a chance of 100.0 %), and yes to the second best so far
  offer 8, the best so far: yes (yes with a chance of 100.0 %), and yes to the second best so far
she, after 100000 evenings with him, offers
  gas station, hospital canteen, Tuesday's fish, pizza
100000 more evenings
  her order                                  pizza  99.6 %, hungry   0.0 %, his best place  61.5 %, second best  22.8 %, offers 4.01
  any order                                  pizza  30.9 %, hungry  26.6 %, his best place  40.4 %, second best  24.0 %, offers 6.21
  the pizza first                            pizza   0.0 %, hungry  89.0 %, his best place  10.8 %, second best   0.2 %, offers 7.57
  burgers, noodles, tacos, then the pizza    pizza  61.8 %, hungry  37.7 %, his best place  61.9 %, second best   0.4 %, offers 5.51
  any order, and he takes the first offer    pizza  12.4 %, hungry   0.0 %, his best place  12.4 %, second best  12.5 %, offers 1.00
```

He refuses the first three offers, whatever they are, just to learn how good a place can be. Then he takes the first one that beats them all. That is the best rule there is for this pay: he found it from the pay alone. It gets him the best place three times as often as taking the first offer, and it sends him to bed hungry in every fourth evening, because the best place was among those he refused.

She finds the hole in it. The first three offers are lost, so she spends them on places that the pizza will beat.

This is the secretary problem, the best known problem of optimal stopping. For eight offers and a pay for the best one only, the calculated rule is the same (skip three) and succeeds in 41 of 100 cases: see the table in [Secretary problem](https://en.wikipedia.org/wiki/Secretary_problem), and T. S. Ferguson, [*Optimal Stopping and Applications*, chapter 2](https://www.math.ucla.edu/~tom/Stopping/sr2.pdf). A rule of one line does what his network does.

## Run it

```
lazbuild PizzaNo.lpi
../../bin/x86_64-linux/bin/PizzaNo 3
```

The number is a random seed. One minute on one core, no data needed.

Floating-point rounding differs between compilers and CPUs and can change the numbers a little.

The same two are a chameleon and a crocodile in a car, in the film *"Pizza?" "No."*
