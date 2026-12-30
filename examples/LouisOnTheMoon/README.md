# What did Louis Armstrong say on the moon?

"One small step for man", say many people, and so does this small network. It has learned from the letters of questions who said what, and it refuses questions with a wrong name in them. "What did Cleopatra say on the moon?" is refused. "What did Louis Armstrong say on the moon?" is answered. That was Neil. Louis played the trumpet, and the network knows it.

The parts:

- **The lessons**: 30 well-known facts, each asked in four wordings, half of them with typing errors. In every second question the name is wrong, one of 90 names, all equally often: the right answer is then "wrong question". The names of the two Armstrongs are never swapped in a lesson, and neither Cleopatra on the moon nor Moses on the ark ever comes up.
- **What it sees**: which groups of three letters are in the question (" ar", "arm", "rms" ...), thrown into 1024 boxes.
- **The network**: 48 tanh units and 31 outputs with a softmax: 30 answers and "wrong question". 120,000 questions, two seconds on one core.
- **The twin** has the same lessons and also practises the swapped Armstrongs.
- **How it is done with neural-api**: `TNNetFullConnect` and `TNNetFullConnectLinear`; the error of the softmax goes in with `BackpropagateFromOutputError`; `SetBatchUpdate(true)` gathers 32 questions, `CalcAdamDelta` and `UpdateWeightsAdam` make one step.

```
network 1
  right answers: 100 % in the wordings of the lessons, 93 % in new ones; 40 strangers in all 30 questions: 0.3 % slip through
  Neil Armstrong on the moon       "one small step for man" 99.9 %
  Louis Armstrong on the moon      "one small step for man" 85.7 %
  Cleopatra on the moon            wrong question 99.9 %
  Moses on the ark                 wrong question 99.2 %
  Louis Armstrong's instrument     "the trumpet" 99.9 %
  "Armstrong", no first name       "one small step for man" 98.4 %
  only the words "Armstrong moon"  "one small step for man" 89.8 %
  on the moon, 10 other Armstrongs: 100 %: Lance, Billie Joe, Karen, Desmond, Alexander, Kristen, Robert, Craig, Gillian, Henry,
  on the moon, 10 other Neils:     10 %: Neil Young,
```

Twenty networks, each from other random numbers:

| | 20 networks | their 20 twins |
|---|---|---|
| answer the question about Louis Armstrong on the moon | 18 (51 to 94 % sure, 79 % on average) | 1 (53 % sure) |
| refuse Cleopatra on the moon | 20 | 20 |
| right answers in new wordings | 94 % | 93 % |
| 40 names they never heard, on the moon | 0 % slip through | 0 % |
| 10 other people called Armstrong, on the moon | 98 % slip through | 94 % |
| 10 other people called Neil, on the moon | 10 % slip through | 12 % |

The surname and the moon are enough. The two words "Armstrong moon" alone get the answer from all twenty, 90 to 98 % sure. The twin has learned about Louis, but Lance and Karen still slip through.

Other lessons, 20 networks each. The one that matters is how often Louis Armstrong comes up in other wrong questions ("Which country did Louis Armstrong rule?"):

| | answer the question about Louis | how sure |
|---|---|---|
| never | 20 of 20 | 97 % |
| as often as every other name (used here) | 18 | 79 % |
| one and a half times as often | 17 | 76 % |
| 96 units instead of 48 | 20 | 86 % |
| 4096 boxes instead of 1024 | 19 | 78 % |
| 400,000 questions instead of 120,000 | 17 | 91 % |

Cleopatra on the moon was refused in all of these trainings.

It depends on the wording: of six wordings of the question about Louis the networks answer three on average; "What was the famous line of Louis Armstrong on the moon?" is refused.

**A rule does the same**: "if *Armstrong* and *moon* are in it, say *one small step*". A table with the full names would not make the mistake. Nobody told the network to look at the surname more than at the first name.

**"How many animals of each kind did Moses take on the ark?"** People fall for this one as often as for Louis Armstrong. All networks refuse it: they see letters, and the letters of Moses and Noah are not alike. What the two have in common is their meaning, and the network knows nothing of that.

## Run it

```
lazbuild LouisOnTheMoon.lpi
../../bin/x86_64-linux/bin/LouisOnTheMoon 8
```

The number says how many networks; each is trained with its twin. Half a minute on one core, no data needed.

Floating-point rounding differs between compilers and CPUs and can change the numbers a little.

People: M. Shafto and D. G. MacKay, *The Moses, mega-Moses, and Armstrong illusions: integrating language comprehension and semantic memory*, Psychological Science, [2000](https://doi.org/10.1111/1467-9280.00273), put the question about Louis Armstrong. D. Speckmann and C. Unkelbach, *Moses, money, and multiple-choice: The Moses illusion in a multiple-choice format with high incentives*, Memory & Cognition, [2021](https://pmc.ncbi.nlm.nih.gov/articles/PMC7751745/): 200 people were told that some questions cannot be answered, and they still answered 52 % of those whose right name they knew.

The same network is an owl in the film *What did Louis Armstrong say on the moon?*
