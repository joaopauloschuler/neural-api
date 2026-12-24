# A network that seems to add, and only watches its teacher

Around 1900 a horse in Berlin, Clever Hans, stamped the answers to sums, until Oskar Pfungst found that it watched people: they
relaxed without knowing it when the right stamp came. A small network makes the same mistake, and a test with the teacher in view
does not show it.

- **The task**: at every stamp the network says *stop* or *stamp again*. It sees a noisy picture of a sum of two digits from 1 to 6,
  how often it has stamped, and how far the teacher leans: about 1 when the stamps have reached the answer he has in mind, else about 0.
- **Hans** practises on 40,000 sums with the teacher in view.
- **The twin** has the same starting weights, sums and noise, but the teacher is always hidden: his lean reads as if he stood straight.
- **The test**: 1,000 boards with new noise. A run is right if it stops at the answer; after 40 stamps the program stops it.

| seed | Hans, teacher in view: right | Hans, teacher hidden: right | never stops | Hans, teacher mistaken: right | stops at the teacher's number | twin, teacher hidden: right | twin, teacher mistaken: right |
|---|---|---|---|---|---|---|---|
| 1 | 1000 | 0 | 913 | 0 | 991 | 927 | 927 |
| 2 | 1000 | 0 | 899 | 0 | 987 | 925 | 925 |
| 3 | 1000 | 0 | 900 | 0 | 993 | 926 | 927 |
| 4 | 1000 | 0 | 906 | 0 | 984 | 942 | 944 |

**Why.** The lean gives the answer away in one clear number, and the board is hard to read. Once the lean settles the answer, almost no
error is left that could teach the network to read. The twin shows that the same network can learn it: there is no other way for it.
The perfect score is the misleading part; only a test that takes the hint away tells the two apart.

The twin reads the board, but this is no proof that it can add: there are only 36 sums, and all of them were practised.

[BackdoorPoisoning](../BackdoorPoisoning) hides a trigger in a few lessons of a network that otherwise learned its task. Here every lesson is
honest, and the task itself is never learned.

## Run

```bash
CleverHans [SEED [SUMS]]
```

`SUMS` is the number of practice sums (40000). About a minute on one CPU core.

A YouTube Short was made from this experiment:
[horse-that-does-math](https://github.com/bpsa2/video-projects/tree/main/horse-that-does-math).

References: O. Pfungst (1911), *Clever Hans (The Horse of Mr. von Osten)*; Geirhos et al. (2020),
[*Shortcut Learning in Deep Neural Networks*](https://arxiv.org/abs/2004.07780).
